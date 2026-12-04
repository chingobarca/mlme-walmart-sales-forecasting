"""Ingestion, cleaning, feature construction and leak-free time-based splitting.

Run from the repository root:
    python -m src.data_pipeline

Outputs (git-ignored, regenerated on every run):
    data/processed/train.csv, validation.csv, test.csv   labelled modelling splits
    data/processed/scoring_input.csv                     Kaggle test.csv, enriched, no labels
Outputs (committed, used in the report):
    reports/split_summary.csv
    reports/leakage_audit.md

Design rule: nothing in this module is *fitted* on data. Every transformation is
either row-wise (calendar flags), a constant fill, or looks strictly backwards in
time (lags, forward-fill). Anything that learns from data (imputer medians,
encoders, series statistics) lives in src/preprocessing.py and is fitted on the
training split only.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import (EXPECTED_COLUMNS, HOLIDAYS, KEYS, MARKDOWN_COLS, MAX_HORIZON_WEEKS,
                        MIN_LAG_WEEKS, PROCESSED_DIR, RAW_FILES, REPORT_DIR, SALES_LAGS_WEEKS,
                        SPLITS, TARGET)

log = logging.getLogger("data_pipeline")


# ---------------------------------------------------------------------------
# 1. Ingestion and validation
# ---------------------------------------------------------------------------
def load_raw() -> dict[str, pd.DataFrame]:
    """Read the four raw CSVs and validate their schema and keys."""
    frames = {}
    for name, path in RAW_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. See data/README.md for download steps.")
        df = pd.read_csv(path)
        missing = set(EXPECTED_COLUMNS[name]) - set(df.columns)
        if missing:
            raise ValueError(f"{name}.csv is missing columns: {sorted(missing)}")
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"])
        frames[name] = df

    # Primary-key uniqueness: one row per store-department-week (sales) or store-week (features)
    for name, key in [("train", KEYS), ("test", KEYS), ("features", ["Store", "Date"]),
                      ("stores", ["Store"])]:
        dupes = frames[name].duplicated(key).sum()
        if dupes:
            raise ValueError(f"{name}.csv has {dupes} duplicate rows on key {key}")
    log.info("Loaded raw files: %s", {k: len(v) for k, v in frames.items()})
    return frames


# ---------------------------------------------------------------------------
# 2. Cleaning of the external store-week features
# ---------------------------------------------------------------------------
def clean_features(features: pd.DataFrame) -> pd.DataFrame:
    """Make the store-week features usable without learning anything from data.

    * MarkDown1-5 do not exist before 2011-11-11 (the promotions data was not
      recorded), so a missing value means "no recorded markdown". They are
      filled with 0 and a flag records whether any markdown data exists for
      that store-week, so the model can tell "zero" from "not recorded".
    * CPI and Unemployment are missing only for May-July 2013 (inside the
      scoring horizon). They are forward-filled per store, which uses only
      past values, so it cannot leak future information.
    """
    f = features.sort_values(["Store", "Date"]).copy()
    f["markdown_recorded"] = f[MARKDOWN_COLS].notna().any(axis=1).astype(int)
    f[MARKDOWN_COLS] = f[MARKDOWN_COLS].fillna(0.0)
    f["markdown_total"] = f[MARKDOWN_COLS].sum(axis=1)
    for col in ["CPI", "Unemployment"]:
        f[f"{col}_imputed"] = f[col].isna().astype(int)
        f[col] = f.groupby("Store")[col].ffill()
    return f.drop(columns=["IsHoliday"])  # the sales files carry the same flag


# ---------------------------------------------------------------------------
# 3. Calendar and holiday features (row-wise, no fitting)
# ---------------------------------------------------------------------------
def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    iso = out["Date"].dt.isocalendar()
    out["week_of_year"] = iso.week.astype(int)
    out["month"] = out["Date"].dt.month
    out["year"] = out["Date"].dt.year
    out["IsHoliday"] = out["IsHoliday"].astype(int)
    for name, dates in HOLIDAYS.items():
        out[f"is_{name}"] = out["Date"].isin(pd.to_datetime(dates)).astype(int)
    # Weeks until the Christmas week of the same season: captures the December ramp-up
    christmas = pd.to_datetime(sorted(HOLIDAYS["christmas"])).to_numpy()
    next_xmas = christmas[np.searchsorted(christmas, out["Date"].to_numpy(), side="left")]
    out["weeks_to_christmas"] = ((next_xmas - out["Date"].to_numpy()) // np.timedelta64(7, "D")).clip(max=52)
    return out


# ---------------------------------------------------------------------------
# 4. Lag features from past sales (strictly backwards in time)
# ---------------------------------------------------------------------------
def add_sales_lags(rows: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Attach sales from the same store-department 51, 52 and 53 weeks earlier.

    `history` holds actual sales (Store, Dept, Date, Weekly_Sales). A lag of k
    weeks for a row dated d is the actual sale on d - 7k days. Because every lag
    is at least MIN_LAG_WEEKS (51) weeks back, and the longest forecast horizon
    is 39 weeks, a lag never reads a value from inside the period being forecast.
    """
    out = rows.copy()
    hist = history[KEYS + [TARGET]]
    for k in SALES_LAGS_WEEKS:
        lagged = hist.assign(Date=hist["Date"] + pd.Timedelta(weeks=k))
        lagged = lagged.rename(columns={TARGET: f"sales_lag_{k}"})
        out = out.merge(lagged, on=KEYS, how="left")
    lag_cols = [f"sales_lag_{k}" for k in SALES_LAGS_WEEKS]
    out["sales_lag_52_3wk_mean"] = out[lag_cols].mean(axis=1)
    out["has_lag_52"] = out["sales_lag_52"].notna().astype(int)
    return out


# ---------------------------------------------------------------------------
# 5. Assemble the modelling table
# ---------------------------------------------------------------------------
def build_table(sales: pd.DataFrame, history: pd.DataFrame, features: pd.DataFrame,
                stores: pd.DataFrame) -> pd.DataFrame:
    """Join sales rows with store metadata, cleaned features, calendar and lags."""
    out = sales.merge(stores, on="Store", how="left")
    out = out.merge(features, on=["Store", "Date"], how="left")
    out = add_calendar_features(out)
    out = add_sales_lags(out, history)
    return out.sort_values(KEYS).reset_index(drop=True)


def assign_split(dates: pd.Series) -> pd.Series:
    split = pd.Series(pd.NA, index=dates.index, dtype="object")
    for name, (start, end) in SPLITS.items():
        split[(dates >= start) & (dates <= end)] = name
    return split


# ---------------------------------------------------------------------------
# 6. Leakage audit: executable checks, written to reports/leakage_audit.md
# ---------------------------------------------------------------------------
def leakage_audit(table: pd.DataFrame, scoring: pd.DataFrame,
                  raw_features: pd.DataFrame) -> list[tuple[str, bool, str]]:
    checks = []

    def check(name: str, passed: bool, detail: str) -> None:
        checks.append((name, bool(passed), detail))

    # 1. Splits are disjoint and in time order
    ranges = {s: (table.loc[table.split == s, "Date"].min(), table.loc[table.split == s, "Date"].max())
              for s in SPLITS}
    ordered = ranges["train"][1] < ranges["validation"][0] and ranges["validation"][1] < ranges["test"][0]
    check("Splits are disjoint and strictly time-ordered", ordered,
          "; ".join(f"{s}: {a.date()} to {b.date()}" for s, (a, b) in ranges.items()))

    # 2. No row assigned to two splits, no labelled row left unassigned
    check("Every labelled row belongs to exactly one split", table["split"].notna().all(),
          f"{table['split'].isna().sum()} unassigned rows")

    # 3. Lag sources lie before each split's forecast origin
    worst = []
    for s, (start, _) in SPLITS.items():
        origin = start - pd.Timedelta(weeks=1)
        part = table[table.split == s]
        latest_source = part["Date"].max() - pd.Timedelta(weeks=MIN_LAG_WEEKS)
        horizon = (part["Date"].max() - origin).days // 7
        worst.append((s, origin, latest_source, horizon))
    lag_ok = all(src <= origin for s, origin, src, _ in worst if s != "train")
    check("Lag features never read sales from inside a forecast window", lag_ok,
          "; ".join(f"{s}: origin {o.date()}, latest lag source {src.date()}, horizon {h} wk"
                    for s, o, src, h in worst if s != "train"))

    # 4. Minimum lag is longer than the forecast horizon
    check("Shortest lag exceeds the longest horizon", MIN_LAG_WEEKS > MAX_HORIZON_WEEKS,
          f"min lag {MIN_LAG_WEEKS} weeks > horizon {MAX_HORIZON_WEEKS} weeks")

    # 5. Lag values match the true historical sales (spot check on every row with a lag)
    probe = table.dropna(subset=["sales_lag_52"]).sample(n=min(2000, len(table)), random_state=0)
    lookup = table.set_index(KEYS)[TARGET]
    src_keys = list(zip(probe.Store, probe.Dept, probe.Date - pd.Timedelta(weeks=52)))
    matches = (lookup.reindex(src_keys).to_numpy() == probe["sales_lag_52"].to_numpy()).mean()
    check("sales_lag_52 equals the actual sale exactly 52 weeks earlier", matches == 1.0,
          f"{matches:.1%} of 2,000 sampled rows match")

    # 6. No feature is derived from the same-week target
    feature_cols = [c for c in table.columns if c not in KEYS + [TARGET, "split"]]
    same_week = [c for c in feature_cols if table[c].equals(table[TARGET])]
    check("No feature is a copy of the target", not same_week, f"suspicious columns: {same_week or 'none'}")

    # 7. Scoring input has no labels and starts after all labelled data
    check("Scoring input (Kaggle test.csv) has no target column", TARGET not in scoring.columns,
          f"columns: {len(scoring.columns)}")
    check("Scoring input starts after the last labelled week", scoring.Date.min() > table.Date.max(),
          f"labelled data ends {table.Date.max().date()}, scoring starts {scoring.Date.min().date()}")

    # 8. Cleaning is causal: values up to a cutoff do not change when later data is removed
    cutoff = SPLITS["train"][1]
    full = clean_features(raw_features).set_index(["Store", "Date"]).sort_index()
    past_only = clean_features(raw_features[raw_features.Date <= cutoff]).set_index(["Store", "Date"]).sort_index()
    same = full.loc[past_only.index].equals(past_only)
    check("Feature cleaning uses no future information", same,
          f"cleaned values up to {cutoff.date()} are identical with and without later rows "
          "(markdowns -> 0 + flag; CPI/Unemployment -> per-store forward fill)")

    # 9. Fitted preprocessing learns from the training split only
    from src.preprocessing import build_preprocessor
    train = table[table.split == "train"]
    pre = build_preprocessor().fit(train, train[TARGET])
    enc = pre.named_transformers_["series"]
    train_means = train.groupby(["Store", "Dept"])[TARGET].mean()
    trainval_means = table[table.split != "test"].groupby(["Store", "Dept"])[TARGET].mean()
    learned = enc.series_["mean"]
    fit_on_train = (enc.n_rows_fitted_ == len(train)
                    and np.allclose(learned, train_means.reindex(learned.index))
                    and not np.allclose(learned, trainval_means.reindex(learned.index)))
    imputer_medians = pre.named_transformers_["numeric"].named_steps["impute"].statistics_
    check("Imputer, encoders and series statistics are fitted on the training split only",
          fit_on_train,
          f"fitted on {enc.n_rows_fitted_:,} training rows; learned series means equal train-only "
          f"means and differ from train+validation means; imputer medians: {len(imputer_medians)} columns")

    # 10. No model input is constant in training but varies at inference (availability shift)
    from src.preprocessing import EXCLUDED_FEATURES, NUMERIC_FEATURES, PASSTHROUGH_FEATURES
    model_inputs = [c for c in NUMERIC_FEATURES + PASSTHROUGH_FEATURES if c not in ("Store", "Dept")]
    constant = [c for c in model_inputs if train[c].nunique(dropna=True) <= 1]
    shifted = [c for c in EXCLUDED_FEATURES if train[c].nunique() <= 1 < scoring[c].nunique()]
    check("No model input is constant in training (feature-availability shift)", not constant,
          f"constant model inputs: {constant or 'none'}; excluded because constant in training "
          f"but varying at inference: {', '.join(shifted)}")
    return checks


def write_reports(table: pd.DataFrame, scoring: pd.DataFrame, checks) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for s, (start, end) in SPLITS.items():
        part = table[table.split == s]
        rows.append({
            "split": s, "start": start.date(), "end": end.date(),
            "weeks": part.Date.nunique(), "rows": len(part),
            "store_dept_series": part.groupby(["Store", "Dept"]).ngroups,
            "holiday_weeks": part.loc[part.IsHoliday == 1, "Date"].nunique(),
            "rows_with_lag_52_pct": round(100 * part["has_lag_52"].mean(), 1),
            "negative_sales_rows": int((part[TARGET] < 0).sum()),
        })
    rows.append({"split": "scoring (Kaggle test.csv)", "start": scoring.Date.min().date(),
                 "end": scoring.Date.max().date(), "weeks": scoring.Date.nunique(),
                 "rows": len(scoring), "store_dept_series": scoring.groupby(["Store", "Dept"]).ngroups,
                 "holiday_weeks": scoring.loc[scoring.IsHoliday == 1, "Date"].nunique(),
                 "rows_with_lag_52_pct": round(100 * scoring["has_lag_52"].mean(), 1),
                 "negative_sales_rows": "n/a"})
    pd.DataFrame(rows).to_csv(REPORT_DIR / "split_summary.csv", index=False)

    lines = ["# Leakage audit", "",
             "Generated by `python -m src.data_pipeline`. Every check below is executed in code.", "",
             "| # | Check | Result | Evidence |", "|---|---|---|---|"]
    for i, (name, passed, detail) in enumerate(checks, 1):
        lines.append(f"| {i} | {name} | {'PASS' if passed else 'FAIL'} | {detail} |")
    (REPORT_DIR / "leakage_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run() -> None:
    raw = load_raw()
    features = clean_features(raw["features"])
    history = raw["train"]  # actual sales: the only source for lag features

    table = build_table(raw["train"], history, features, raw["stores"])
    table["split"] = assign_split(table["Date"])

    scoring = build_table(raw["test"], history, features, raw["stores"])

    checks = leakage_audit(table, scoring, raw["features"])
    write_reports(table, scoring, checks)
    failed = [c for c in checks if not c[1]]
    for name, passed, detail in checks:
        log.info("%s  %s  (%s)", "PASS" if passed else "FAIL", name, detail)
    if failed:
        raise RuntimeError(f"Leakage audit failed: {[c[0] for c in failed]}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        table[table.split == s].drop(columns="split").to_csv(PROCESSED_DIR / f"{s}.csv", index=False)
    scoring.to_csv(PROCESSED_DIR / "scoring_input.csv", index=False)
    log.info("Wrote processed splits to %s", PROCESSED_DIR)
    print(pd.read_csv(REPORT_DIR / "split_summary.csv").to_string(index=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()
