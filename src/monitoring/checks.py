"""Monitoring checks: each returns plain numbers plus a status of OK, WARN or ALERT.

Four layers (thresholds in config.MONITORING, reasoning in docs/monitoring.md):
    1. Data drift      inputs and forecasts against the same weeks one year earlier
                       (PSI, the KS statistic and an out-of-range share). Retail data is seasonal, so comparing
                       November inputs with the whole training year would always "drift".
    2. Data quality    incoming sales history: impossible spikes, weekly totals far from
                       last year, store-departments that stopped reporting
    3. Performance     once actual sales arrive: rolling skill against the seasonal-naive
                       forecast, bias, and prediction-interval coverage (concept drift)
    4. System health   batch run status, rejected and fallback rows, speed
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import HOLIDAY_WEIGHT, MONITORING as T

OK, WARN, ALERT = "OK", "WARN", "ALERT"
EPS = 1e-4  # floor for empty bins, so PSI stays finite


def level(value: float, warn: float, alert: float) -> str:
    """Status for a metric where larger is worse."""
    if value is None or not np.isfinite(value):
        return ALERT
    return ALERT if value > alert else WARN if value > warn else OK


def worst(statuses) -> str:
    statuses = list(statuses)
    return ALERT if ALERT in statuses else WARN if WARN in statuses else OK


# ------------------------------------------------------------------ drift metrics
def psi_numeric(reference, current, bins: int = 10) -> float:
    """Population Stability Index over deciles of the reference distribution.

    PSI = sum over bins of (cur% - ref%) * ln(cur% / ref%). Below 0.10 is usually read as
    stable, 0.10-0.25 as a moderate shift, above 0.25 as a major shift.
    """
    ref = pd.Series(reference).dropna().to_numpy(float)
    cur = pd.Series(current).dropna().to_numpy(float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    ref_p = np.bincount(np.searchsorted(edges, ref, side="right"), minlength=len(edges) + 1) / len(ref)
    cur_p = np.bincount(np.searchsorted(edges, cur, side="right"), minlength=len(edges) + 1) / len(cur)
    ref_p, cur_p = np.clip(ref_p, EPS, None), np.clip(cur_p, EPS, None)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def psi_categorical(reference, current) -> float:
    """PSI over category shares (e.g. the mix of stores or departments)."""
    ref, cur = pd.Series(reference).astype(str), pd.Series(current).astype(str)
    cats = sorted(set(ref) | set(cur))
    ref_p = ref.value_counts(normalize=True).reindex(cats, fill_value=0).clip(lower=EPS).to_numpy()
    cur_p = cur.value_counts(normalize=True).reindex(cats, fill_value=0).clip(lower=EPS).to_numpy()
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def out_of_range_share(reference, current) -> float:
    """Share of current values outside the reference minimum-maximum.

    PSI and KS can under-react to a scale error in part of the data (for example one
    feed loaded in cents): every inflated value lands in the top bin. A range check
    sees it directly.
    """
    ref = pd.Series(reference).dropna()
    cur = pd.Series(current).dropna()
    return float(((cur < ref.min()) | (cur > ref.max())).mean())


def ks_statistic(reference, current) -> float:
    """Kolmogorov-Smirnov statistic D: the largest gap between the two cumulative distributions."""
    return float(ks_2samp(pd.Series(reference).dropna(), pd.Series(current).dropna()).statistic)


# ---------------------------------------------------------------- 1. data drift
NUMERIC_DRIFT_FEATURES = ["sales_lag_52", "sales_lag_52_3wk_mean", "sales_lag_51", "sales_lag_53", "Size"]
CATEGORICAL_DRIFT_FEATURES = ["Store", "Dept", "Type", "IsHoliday", "has_lag_52"]


def feature_drift(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """PSI (and KS for numbers) per model input. Calendar features are excluded on purpose:
    comparing against the same weeks last year makes them identical by construction."""
    rows = []
    for f in NUMERIC_DRIFT_FEATURES:
        psi, ks = psi_numeric(reference[f], current[f]), ks_statistic(reference[f], current[f])
        oor = out_of_range_share(reference[f], current[f])
        rows.append({"feature": f, "type": "numeric", "psi": psi, "ks": ks, "out_of_range": oor,
                     "status": worst([level(psi, **T["psi"]), level(ks, **T["ks"]),
                                      level(oor, **T["out_of_range_share"])])})
    for f in CATEGORICAL_DRIFT_FEATURES:
        psi = psi_categorical(reference[f], current[f])
        rows.append({"feature": f, "type": "category mix", "psi": psi, "ks": np.nan, "out_of_range": np.nan,
                     "status": level(psi, **T["psi"])})
    return pd.DataFrame(rows)


def prediction_drift(last_year_actuals, forecasts) -> dict:
    """Forecasts against actual sales in the same weeks last year: an early warning before actuals arrive."""
    psi, ks = psi_numeric(last_year_actuals, forecasts), ks_statistic(last_year_actuals, forecasts)
    return {"psi": psi, "ks": ks, "status": worst([level(psi, **T["psi"]), level(ks, **T["ks"])])}


def new_series_share(current: pd.DataFrame, known_pairs: pd.MultiIndex) -> dict:
    share = float(np.mean(~pd.MultiIndex.from_frame(current[["Store", "Dept"]]).isin(known_pairs)))
    return {"share": share, "status": level(share, **T["new_series_share"])}


# -------------------------------------------------------------- 2. data quality
def history_quality(history: pd.DataFrame, min_weeks: int = 26) -> dict:
    """Check every week of sales history the way each new week would be checked on arrival.

    spikes        a value above k x the series' largest earlier value (series with at
                  least min_weeks of history; floor of $1,000 so tiny series are not flagged)
    weekly totals total sales of a week against the same week one year earlier
    reporting     store-departments present last week but missing this week
    """
    h = history.sort_values(["Store", "Dept", "Date"])
    grouped = h.groupby(["Store", "Dept"])["Weekly_Sales"]
    previous_max = grouped.transform(lambda s: s.shift(1).cummax()).clip(lower=1000)
    enough = grouped.cumcount() >= min_weeks
    ratio = (h["Weekly_Sales"] / previous_max).where(enough)
    spikes = h.assign(ratio_to_previous_max=ratio)[ratio > T["spike_vs_previous_max"]["warn"]]
    spikes = spikes.assign(status=[level(r, **T["spike_vs_previous_max"]) for r in spikes["ratio_to_previous_max"]])

    totals = h.groupby("Date")["Weekly_Sales"].sum()
    yoy = (totals / totals.shift(52) - 1).dropna()  # weekly rows, so 52 rows back = same week last year
    yoy_status = [level(abs(v), **T["weekly_total_yoy_change"]) for v in yoy]

    counts = h.groupby("Date").size()
    drop = (1 - counts / counts.shift(1)).clip(lower=0).dropna()
    drop_status = [level(v, **T["series_reporting_drop"]) for v in drop]
    return {
        "weeks_checked": int(h["Date"].nunique()),
        "spikes": spikes[["Store", "Dept", "Date", "Weekly_Sales", "ratio_to_previous_max", "status"]],
        "weekly_total_yoy": pd.DataFrame({"Date": yoy.index, "change": yoy.to_numpy(), "status": yoy_status}),
        "reporting_drop": pd.DataFrame({"Date": drop.index, "drop": drop.to_numpy(), "status": drop_status}),
    }


# ----------------------------------------------------------- 3. performance
def weekly_performance(df: pd.DataFrame, rolling_weeks: int = T["rolling_weeks"]) -> pd.DataFrame:
    """Per-week and rolling metrics once actuals are known.

    df columns: Date, IsHoliday, actual, forecast, naive (same week last year), lower, upper.
    skill_ratio = model WMAE / naive WMAE over the rolling window: below 1 means the model
    beats the simple benchmark. It removes the seasonal swing in error levels (holiday
    weeks are harder for every method), so one threshold works all year.
    """
    d = df.assign(w=np.where(df["IsHoliday"].astype(bool), HOLIDAY_WEIGHT, 1.0),
                  err=lambda x: (x["actual"] - x["forecast"]).abs(),
                  naive_err=lambda x: (x["actual"] - x["naive"]).abs(),
                  signed=lambda x: x["forecast"] - x["actual"],
                  inside=lambda x: ((x["actual"] >= x["lower"]) & (x["actual"] <= x["upper"])).astype(float))
    wk = d.groupby("Date").apply(lambda g: pd.Series({
        "w_err": (g.w * g.err).sum(), "w_naive": (g.w * g.naive_err).sum(), "w": g.w.sum(),
        "signed": g.signed.sum(), "actual": g.actual.sum(), "inside": g.inside.sum(), "n": len(g)}),
        include_groups=False).sort_index()
    roll = wk.rolling(rolling_weeks, min_periods=rolling_weeks).sum()
    out = pd.DataFrame({
        "wmae": wk.w_err / wk.w,
        "skill_ratio_week": wk.w_err / wk.w_naive,
        "skill_ratio": roll.w_err / roll.w_naive,
        "bias": roll.signed / roll.actual,
        "coverage": roll.inside / roll.n,
    })
    out["status"] = [
        OK if np.isnan(s) else worst([level(s, **T["skill_ratio"]), level(abs(b), **T["abs_bias"]),
                                      WARN if not (T["coverage"]["low"] <= c <= T["coverage"]["high"]) else OK])
        for s, b, c in zip(out.skill_ratio, out.bias, out.coverage)]
    return out.reset_index()


def retraining_trigger(perf: pd.DataFrame, consecutive: int = 2) -> pd.Timestamp | None:
    """First week on which performance has been at ALERT for `consecutive` weeks in a row."""
    run = 0
    for date, status in zip(perf["Date"], perf["status"]):
        run = run + 1 if status == ALERT else 0
        if run >= consecutive:
            return date
    return None


# ------------------------------------------------------------ 4. system health
def batch_run_health(summary: dict, benchmark_rows_per_s: float | None = None) -> pd.DataFrame:
    """Rules applied to one batch run summary (outputs/*_run_summary.json)."""
    rows = [{"check": "run status", "value": summary.get("status"),
             "status": ALERT if summary.get("status") == "failed" else OK}]
    if summary.get("status") != "failed":
        n = summary["rows"]
        rejected = n["rejected"] / max(n["read"], 1)
        fallback = n["fallback"] / max(n["scored"], 1)
        rows += [{"check": "rejected rows", "value": f"{rejected:.2%}", "status": level(rejected, **T["rejected_share"])},
                 {"check": "fallback rows", "value": f"{fallback:.2%}", "status": level(fallback, **T["fallback_share"])},
                 {"check": "wall time", "value": f"{summary['seconds']['total']:.1f} s",
                  "status": level(summary["seconds"]["total"], **T["wall_time_s"])}]
        if benchmark_rows_per_s:
            speed = summary["throughput_rows_per_s"]["end_to_end"] / benchmark_rows_per_s
            rows.append({"check": "throughput vs benchmark", "value": f"{speed:.0%}",
                         "status": WARN if speed < T["throughput_vs_benchmark"]["warn"] else OK})
    return pd.DataFrame(rows)
