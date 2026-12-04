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
def leakage_audit(table: pd.DataFrame, scoring: pd.DataFrame, raw_sales: pd.DataFrame,
                  raw_features: pd.DataFrame) -> list[tuple[str, str, str]]:
    """Run every leakage check. Each returns (name, status, evidence).

    status is PASS or FAIL for executable checks; WARN marks a known limitation
    that is disclosed rather than silently accepted. Any FAIL stops the pipeline.
    """
    checks = []

    def check(name: str, passed: bool, detail: str) -> None:
        checks.append((name, "PASS" if passed else "FAIL", detail))

    # 1. Splits are disjoint and in time order
    ranges = {s: (table.loc[table.split == s, "Date"].min(), table.loc[table.split == s, "Date"].max())
              for s in SPLITS}
    ordered = ranges["train"][1] < ranges["validation"][0] and ranges["validation"][1] < ranges["test"][0]
    check("Splits are disjoint and strictly time-ordered", ordered,
          "; ".join(f"{s}: {a.date()} to {b.date()}" for s, (a, b) in ranges.items()))

    # 2. Every labelled row is in exactly one split
    check("Every labelled row belongs to exactly one split", table["split"].notna().all(),
          f"{table['split'].isna().sum()} unassigned rows")

    # 3. Lag sources lie before each forecast origin
    windows = []
    for s, (start, _) in SPLITS.items():
        if s == "train":
            continue
        origin = start - pd.Timedelta(weeks=1)
        part = table[table.split == s]
        latest_source = part["Date"].max() - pd.Timedelta(weeks=MIN_LAG_WEEKS)
        horizon = (part["Date"].max() - origin).days // 7
        windows.append((s, origin, latest_source, horizon))
    check("Lag features never read sales from inside a forecast window",
          all(src <= origin for _, origin, src, _ in windows),
          "; ".join(f"{s}: origin {o.date()}, latest lag source {src.date()}, horizon {h} wk"
                    for s, o, src, h in windows))

    # 4. Minimum lag is longer than the forecast horizon
    check("Shortest lag exceeds the longest horizon", MIN_LAG_WEEKS > MAX_HORIZON_WEEKS,
          f"min lag {MIN_LAG_WEEKS} weeks > horizon {MAX_HORIZON_WEEKS} weeks")

    # 5. Every lag value equals the actual sale exactly k weeks earlier (all rows, all lags)
    lookup = raw_sales.set_index(KEYS)[TARGET]
    verified, total = 0, 0
    for k in SALES_LAGS_WEEKS:
        rows = table.dropna(subset=[f"sales_lag_{k}"])
        src = pd.MultiIndex.from_arrays([rows.Store, rows.Dept, rows.Date - pd.Timedelta(weeks=k)])
        verified += int((lookup.reindex(src).to_numpy() == rows[f"sales_lag_{k}"].to_numpy()).sum())
        total += len(rows)
    check("Every lag value equals the actual sale exactly k weeks earlier", verified == total,
          f"{verified:,} of {total:,} lag values verified (lags {SALES_LAGS_WEEKS})")

    # 6. Target-perturbation test: features of a forecast window do not depend on that
    #    window's sales. Replace every sale from the window start onwards with random
    #    numbers, rebuild the features, and require them to be identical.
    rng = np.random.default_rng(0)
    sales_cols = [f"sales_lag_{k}" for k in SALES_LAGS_WEEKS] + ["sales_lag_52_3wk_mean", "has_lag_52"]
    unchanged = []
    for s in ("validation", "test"):
        start = SPLITS[s][0]
        scrambled = raw_sales.copy()
        future = scrambled.Date >= start
        scrambled.loc[future, TARGET] = rng.normal(0, 1e6, future.sum())
        rows = table.loc[table.split == s, KEYS]
        original = add_sales_lags(rows, raw_sales)[sales_cols].reset_index(drop=True)
        rebuilt = add_sales_lags(rows, scrambled)[sales_cols].reset_index(drop=True)
        unchanged.append((s, len(rows), original.equals(rebuilt)))
    check("No input is computed from same-week or future sales (target-perturbation test)",
          all(ok for _, _, ok in unchanged),
          "; ".join(f"{s}: features of {n:,} rows unchanged after replacing all sales from "
                    f"{SPLITS[s][0].date()} onwards with random values" for s, n, ok in unchanged))

    # 7. Scoring input has no labels and starts after all labelled data
    check("Scoring input (Kaggle test.csv) has no target column", TARGET not in scoring.columns,
          f"columns: {len(scoring.columns)}")
    check("Scoring input starts after the last labelled week", scoring.Date.min() > table.Date.max(),
          f"labelled data ends {table.Date.max().date()}, scoring starts {scoring.Date.min().date()}")

    # 8. Cleaning is causal: values up to a cutoff do not change when later data is removed
    cutoff = SPLITS["train"][1]
    full = clean_features(raw_features).set_index(["Store", "Date"]).sort_index()
    past_only = clean_features(raw_features[raw_features.Date <= cutoff]).set_index(["Store", "Date"]).sort_index()
    check("Feature cleaning uses no future information", full.loc[past_only.index].equals(past_only),
          f"cleaned values up to {cutoff.date()} are identical with and without later rows "
          "(markdowns -> 0 + flag; CPI/Unemployment -> per-store forward fill)")

    # 9. Fitted preprocessing learns from the training split only
    from src.preprocessing import (EXCLUDED_FEATURES, NUMERIC_FEATURES, PASSTHROUGH_FEATURES,
                                   build_preprocessor)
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
          f"means and differ from train+validation means; imputer medians learned for {len(imputer_medians)} column{'s' if len(imputer_medians) != 1 else ''}")

    # 10. Feature-availability shift: no model input is constant in training, and every
    #     column whose training values differ from its scoring values is excluded
    model_inputs = [c for c in NUMERIC_FEATURES + PASSTHROUGH_FEATURES if c not in ("Store", "Dept")]
    constant = [c for c in model_inputs if train[c].nunique(dropna=True) <= 1]
    shifted = [c for c in EXCLUDED_FEATURES
               if train[c].nunique() <= 1 and set(scoring[c].dropna().unique()) != set(train[c].dropna().unique())]
    check("No model input is constant in training (feature-availability shift)", not constant,
          f"constant model inputs: {constant or 'none'}; excluded because constant in training "
          f"but different at inference: {', '.join(shifted)}")

    # 11. Future external covariates: excluded from the model, or disclosed if used
    from src.config import EXTERNAL_COVARIATES, USE_EXTERNAL_COVARIATES
    used = [c for c in EXTERNAL_COVARIATES if c in NUMERIC_FEATURES + PASSTHROUGH_FEATURES]
    if USE_EXTERNAL_COVARIATES:
        checks.append(("External covariates for future weeks are actual values, not forecasts", "WARN",
                       f"{', '.join(used)} come from features.csv as observed values; at a real forecast "
                       "origin they would be forecasts"))
    else:
        check("Model uses no future external covariates", not used,
              f"{', '.join(EXTERNAL_COVARIATES)} are excluded from model inputs: features.csv holds their "
              "actual future values, and the validation ablation showed no measurable benefit "
              "(reports/model_report.md)")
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

    n_pass = sum(st == "PASS" for _, st, _ in checks)
    n_exec = sum(st in ("PASS", "FAIL") for _, st, _ in checks)
    n_warn = sum(st == "WARN" for _, st, _ in checks)
    lines = ["# Leakage audit", "",
             "Generated by `python -m src.data_pipeline`. PASS/FAIL rows are executed in code and any "
             "FAIL stops the pipeline; WARN rows are known limitations, disclosed rather than hidden.", "",
             f"Result: {n_pass} of {n_exec} executable checks pass"
             + (f"; {n_warn} disclosed limitation{'s' if n_warn != 1 else ''}." if n_warn else "."), "",
             "| # | Check | Result | Evidence |", "|---|---|---|---|"]
    for i, (name, status, detail) in enumerate(checks, 1):
        lines.append(f"| {i} | {name} | {status} | {detail} |")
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

    checks = leakage_audit(table, scoring, raw["train"], raw["features"])
    write_reports(table, scoring, checks)
    failed = [c for c in checks if c[1] == "FAIL"]
    for name, status, detail in checks:
        log.info("%s  %s  (%s)", status, name, detail)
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
