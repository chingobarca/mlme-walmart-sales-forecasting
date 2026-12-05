"""Run the monitoring checks on the real data and on simulated incidents.

Run from the repository root (about 3 minutes; needs the data and a trained model):
    python -m src.monitoring.report

Part A applies every check to the real system, as a weekly monitoring job would:
    A1 input drift      Kaggle's scoring weeks vs the same weeks one year earlier
    A2 forecast drift   forecasts vs last year's actual sales in the same weeks
    A3 data quality     every week of sales history, checked as if it had just arrived
    A4 performance      a replay of the 39-week test window, week by week, with the
                        model trained up to January 2012 (as in the model report)
    A5 system health    a real batch scoring run
Part B injects five incidents and shows which check catches each, and when.

Outputs
    reports/monitoring.md, reports/monitoring.json,
    reports/figures/monitoring_performance.png, reports/figures/monitoring_drift.png
"""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from src.config import FIGURE_DIR, MONITORING as T, PROCESSED_DIR, RAW_FILES, REPORT_DIR, TARGET
from src.intervals import IntervalCalibrator
from src.monitoring.checks import (ALERT, OK, WARN, batch_run_health, feature_drift, history_quality,
                                   new_series_share, prediction_drift, retraining_trigger, weekly_performance, worst)
from src.serving import predict_batch
from src.serving.service import ForecastService
from src.serving.validation import validate_records
from src.train import baseline_predictions, build_model, fit, load_split, predict

NAIVE = "Seasonal naive (same week last year)"
SHOCK_START = pd.Timestamp("2012-05-04")  # week 14 of the test window
SHOCK_SIZE = 0.15


def seasonal_reference(labelled: pd.DataFrame, dates) -> pd.DataFrame:
    """Labelled rows from the same calendar weeks one year earlier."""
    return labelled[labelled["Date"].isin(pd.DatetimeIndex(dates).unique() - pd.Timedelta(weeks=52))]


# ======================================================================= part A
def performance_replay() -> pd.DataFrame:
    """Week-by-week forecasts, naive forecasts and 80% intervals for the test window."""
    n_trees = json.loads((REPORT_DIR / "metrics.json").read_text(encoding="utf-8"))["chosen_trees"]
    train, valid, test = load_split("train"), load_split("validation"), load_split("test")
    print("  fitting the train-only model (for interval calibration)...", flush=True)
    calibrator = IntervalCalibrator().fit(predict(fit(build_model(n_trees), train), valid), valid[TARGET])
    print("  fitting the train + validation model (forecasts for the test window)...", flush=True)
    fit_df = pd.concat([train, valid], ignore_index=True)
    forecast = predict(fit(build_model(n_trees), fit_df), test)
    lower, upper = calibrator.predict(forecast)
    return pd.DataFrame({"Date": test["Date"], "IsHoliday": test["IsHoliday"], "actual": test[TARGET],
                         "forecast": forecast, "naive": baseline_predictions(fit_df, test)[NAIVE],
                         "lower": lower, "upper": upper})


def run_batch_job(tmp: Path) -> dict:
    out = tmp / "forecasts.csv"
    with contextlib.redirect_stdout(io.StringIO()):
        predict_batch.main(["--input", str(RAW_FILES["test"]), "--output", str(out), "--log-file", str(tmp / "run.log")])
    return json.loads(out.with_name("forecasts_run_summary.json").read_text(encoding="utf-8"))


# ======================================================================= runner
def run() -> None:
    t0 = time.time()
    service = ForecastService.load()
    labelled = pd.concat([pd.read_csv(PROCESSED_DIR / f"{s}.csv", parse_dates=["Date"])
                          for s in ["train", "validation", "test"]], ignore_index=True)
    scoring = pd.read_csv(PROCESSED_DIR / "scoring_input.csv", parse_dates=["Date"])
    reference = seasonal_reference(labelled, scoring["Date"])
    known = service._series_level.index
    res: dict = {}

    print("A1-A2 input and forecast drift", flush=True)
    res["A1_feature_drift"] = feature_drift(reference, scoring)
    res["A1_new_series"] = new_series_share(scoring, known)
    valid, _, _ = validate_records(pd.read_csv(RAW_FILES["test"]), service.last_sales_week, service.stores["Store"])
    forecasts, _ = service.predict(valid)
    res["A2_forecast_drift"] = prediction_drift(reference[TARGET], forecasts["forecast"])

    print("A3 data quality of the sales history", flush=True)
    res["A3_quality"] = history_quality(service.history)

    print("A4 performance replay over the test window", flush=True)
    replay = performance_replay()
    res["A4_performance"] = weekly_performance(replay)
    res["A4_overall"] = {"wmae": float(np.average((replay.actual - replay.forecast).abs(),
                                                  weights=np.where(replay.IsHoliday, 5, 1))),
                         "reported_test_wmae": json.loads((REPORT_DIR / "metrics.json").read_text())["test"]["LightGBM"]["WMAE"]}

    print("A5 system health of a real batch run", flush=True)
    bench = json.loads((REPORT_DIR / "benchmark.json").read_text()) if (REPORT_DIR / "benchmark.json").exists() else None
    bench_rate = bench["batch_cli"]["rows"] / bench["batch_cli"]["median_seconds"]["total"] if bench else None
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        summary = run_batch_job(Path(tmp))
    res["A5_system"] = batch_run_health(summary, bench_rate)

    print("B  simulated incidents", flush=True)
    res["B"] = simulate(service, labelled, scoring, reference, replay, summary, bench_rate)

    plot_performance(res["A4_performance"], res["B"]["concept_drift"]["perf"])
    plot_drift(res["A1_feature_drift"], res["B"]["unit_error"]["drift"])
    write_report(res, time.time() - t0)
    print(f"Done in {time.time() - t0:.0f} s. Report: reports/monitoring.md", flush=True)


# ======================================================================= part B
def simulate(service, labelled, scoring, reference, replay, summary, bench_rate) -> dict:
    out = {}

    # B1. History for five stores re-loaded in cents instead of dollars
    stores = [1, 2, 3, 4, 5]
    lag_cols = [c for c in scoring.columns if c.startswith("sales_lag_")]
    bad = scoring.copy()
    bad.loc[bad.Store.isin(stores), lag_cols] *= 100
    drift = feature_drift(reference, bad)
    q = history_quality(service.history.assign(Weekly_Sales=np.where(service.history.Store.isin(stores),
                                                                    service.history.Weekly_Sales * 100,
                                                                    service.history.Weekly_Sales)))
    out["unit_error"] = {"drift": drift, "quality_spike_alerts": int((q["spikes"].status == ALERT).sum()),
                         "share_rows": float(bad.Store.isin(stores).mean())}

    # B2. Demand falls 15% from week 14 of the test window (concept drift)
    shocked = replay.assign(actual=np.where(replay.Date >= SHOCK_START, replay.actual * (1 - SHOCK_SIZE), replay.actual))
    perf = weekly_performance(shocked)
    first_warn = perf.loc[(perf.Date >= SHOCK_START) & (perf.status != OK), "Date"].min()
    out["concept_drift"] = {"perf": perf, "first_flag": first_warn, "retrain": retraining_trigger(perf)}

    # B3. New assortment: 10% of scoring rows are departments never sold in those stores
    rng = np.random.default_rng(0)
    idx = rng.choice(len(scoring), size=len(scoring) // 10, replace=False)
    assortment = scoring.copy()
    assortment.loc[assortment.index[idx], "Dept"] += 100
    out["new_assortment"] = {"new_series": new_series_share(assortment, service._series_level.index),
                             "dept_psi": float(feature_drift(reference, assortment).set_index("feature").loc["Dept", "psi"])}

    # B4. One corrupted value of $1 billion arrives in the weekly sales feed
    h = service.history.copy()
    h.loc[(h.Store == 1) & (h.Dept == 1) & (h.Date == h.Date.max()), TARGET] = 1e9
    q = history_quality(h)
    hit = q["spikes"][(q["spikes"].Store == 1) & (q["spikes"].Dept == 1) & (q["spikes"].Date == h.Date.max())]
    out["corrupted_value"] = {"caught": len(hit) == 1, "status": hit.status.iloc[0] if len(hit) else OK,
                              "yoy_status": q["weekly_total_yoy"].iloc[-1]["status"]}

    # B5. Batch runs that go wrong
    rows = summary["rows"]
    failing = {
        "8% of rows rejected (bad upstream file)": {**summary, "status": "completed_with_warnings",
                                                    "rows": {**rows, "rejected": int(rows["read"] * 0.08),
                                                             "scored": int(rows["read"] * 0.92)}},
        "model failing, all rows on the fallback": {**summary, "status": "completed_with_warnings",
                                                    "rows": {**rows, "fallback": rows["scored"], "model": 0}},
        "run failed (artifact checksum mismatch)": {"status": "failed"},
    }
    out["system"] = {name: worst(batch_run_health(s, bench_rate).status) for name, s in failing.items()}
    return out


# ======================================================================= figures
def plot_performance(clean: pd.DataFrame, shocked: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, col, title, lines in [
        (axes[0], "skill_ratio", "Rolling 4-week skill ratio (model WMAE / naive WMAE)",
         [(T["skill_ratio"]["warn"], "warn"), (T["skill_ratio"]["alert"], "alert")]),
        (axes[1], "bias", "Rolling 4-week bias (forecast - actual) / actual",
         [(T["abs_bias"]["warn"], "warn"), (T["abs_bias"]["alert"], "alert"),
          (-T["abs_bias"]["warn"], None), (-T["abs_bias"]["alert"], None)])]:
        ax.plot(clean.Date, clean[col], color="#2b8cbe", lw=1.8, label="Real test window")
        ax.plot(shocked.Date, shocked[col], color="#d95f0e", lw=1.8, label=f"Simulated: demand -{SHOCK_SIZE:.0%} from {SHOCK_START:%d %b}")
        for y, name in lines:
            ax.axhline(y, color="#7f0000" if abs(y) in (T["skill_ratio"]["alert"], T["abs_bias"]["alert"]) else "#b8860b",
                       ls="--", lw=1)
            if name:
                ax.text(clean.Date.iloc[3], y, f" {name}", va="bottom", fontsize=8)
        ax.axvline(SHOCK_START, color="#999999", lw=0.8)
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelsize=8)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Concept-drift monitoring once actual sales arrive", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "monitoring_performance.png", dpi=160)
    plt.close(fig)


def plot_drift(real: pd.DataFrame, incident: pd.DataFrame) -> None:
    """PSI for every input, and the out-of-range share for numeric inputs: real weeks vs the incident."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.7, 1]})
    panels = [(axes[0], real, incident, "psi", "PSI (log scale)",
               "Population Stability Index vs the same weeks last year", T["psi"], True),
              (axes[1], real[real.type == "numeric"], incident[incident.type == "numeric"], "out_of_range",
               "Share outside reference range", "Out-of-range share (numeric inputs)", T["out_of_range_share"], False)]
    for ax, r, inc, col, ylabel, title, thr, log in panels:
        x = np.arange(len(r))
        floor = 1e-4 if log else 0
        ax.bar(x - 0.2, np.maximum(r[col], floor), width=0.4, color="#2b8cbe", label="Real scoring weeks")
        ax.bar(x + 0.2, np.maximum(inc[col], floor), width=0.4, color="#d95f0e",
               label="Simulated incident: 5 stores loaded in cents")
        for y, name, color in [(thr["warn"], "warn", "#b8860b"), (thr["alert"], "alert", "#7f0000")]:
            ax.axhline(y, color=color, ls="--", lw=1)
            ax.text(-0.45, y, name, fontsize=8, va="bottom", color=color)
        if log:
            ax.set_yscale("log")
        else:
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_xticks(x, r.feature, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIGURE_DIR / "monitoring_drift.png", dpi=160)
    plt.close(fig)


# ======================================================================= report
def write_report(res: dict, seconds: float) -> None:
    fd, perf, q, b = res["A1_feature_drift"], res["A4_performance"], res["A3_quality"], res["B"]
    statuses = perf.status.value_counts().to_dict()
    ns, pdrift = res["A1_new_series"], res["A2_forecast_drift"]
    lines = ["# Monitoring report", "",
             "Generated by `python -m src.monitoring.report`. Thresholds are in `src/config.py` (`MONITORING`) and "
             "explained in `docs/monitoring.md`. Status levels: OK, WARN (investigate), ALERT (act).", "",
             "## A. Checks on the real system", "",
             "### A1. Input drift: Kaggle scoring weeks vs the same weeks one year earlier", "",
             "| Feature | Type | PSI | KS statistic | Out of reference range | Status |", "|---|---|---|---|---|---|"]
    for r in fd.itertuples():
        ks = "" if np.isnan(r.ks) else f"{r.ks:.3f}"
        oor = "" if np.isnan(r.out_of_range) else f"{r.out_of_range:.2%}"
        lines.append(f"| `{r.feature}` | {r.type} | {r.psi:.4f} | {ks} | {oor} | {r.status} |")
    lines += ["", f"New store-department pairs: {ns['share']:.2%} of scoring rows ({ns['status']}).", "",
              "### A2. Forecast drift", "",
              f"Forecasts vs actual sales in the same weeks last year: PSI {pdrift['psi']:.4f}, KS {pdrift['ks']:.3f} "
              f"({pdrift['status']}). This is the early warning available before any actual sales arrive.", "",
              "### A3. Data quality of the sales history", "",
              f"All {q['weeks_checked']} weeks were checked as if each had just arrived.", "",
              "| Check | WARN | ALERT |", "|---|---|---|"]
    for name, df in [("Value far above the series' previous maximum", q["spikes"]),
                     ("Weekly total far from the same week last year", q["weekly_total_yoy"]),
                     ("Store-departments stopped reporting", q["reporting_drop"])]:
        lines.append(f"| {name} | {(df.status == WARN).sum()} | {(df.status == ALERT).sum()} |")
    spikes = q["spikes"]
    if len(spikes):
        lines += ["", "Flagged values: " + "; ".join(
            f"Store {r.Store} Dept {r.Dept}, {r.Date:%d %b %Y}: ${r.Weekly_Sales:,.0f} "
            f"({r.ratio_to_previous_max:.1f}x its previous maximum, {r.status})" for r in spikes.itertuples())
            + ". A WARN asks for a look, not an action."]
    ov = res["A4_overall"]
    lines += ["", "### A4. Performance replay over the test window (39 weeks)", "",
              f"Weekly forecasts from the model trained up to January 2012 (overall WMAE {ov['wmae']:,.0f}; the model "
              f"report gives {ov['reported_test_wmae']:,.0f}). Rolling {T['rolling_weeks']}-week metrics, from week "
              f"{T['rolling_weeks']} onward:", "",
              "| Metric | Range over the window | Threshold |", "|---|---|---|",
              f"| Skill ratio (model WMAE / naive WMAE) | {perf.skill_ratio.min():.2f} – {perf.skill_ratio.max():.2f} | "
              f"WARN > {T['skill_ratio']['warn']}, ALERT > {T['skill_ratio']['alert']} |",
              f"| Bias | {perf.bias.min():+.1%} – {perf.bias.max():+.1%} | WARN beyond ±{T['abs_bias']['warn']:.0%}, "
              f"ALERT beyond ±{T['abs_bias']['alert']:.0%} |",
              f"| 80% interval coverage | {perf.coverage.min():.1%} – {perf.coverage.max():.1%} | WARN outside "
              f"{T['coverage']['low']:.0%} – {T['coverage']['high']:.0%} |", "",
              f"Weekly status: {statuses.get(OK, 0)} OK, {statuses.get(WARN, 0)} WARN, {statuses.get(ALERT, 0)} ALERT "
              f"(the first {T['rolling_weeks'] - 1} weeks have no full rolling window and count as OK)."]
    flagged = perf[perf.status != OK]
    if len(flagged):
        lines.append("")
        lines.append("Flagged windows: " + "; ".join(
            f"4 weeks to {r.Date:%d %b %Y} ({r.status}: bias {r.bias:+.1%}, skill {r.skill_ratio:.2f}, "
            f"coverage {r.coverage:.0%})" for r in flagged.itertuples()) + ".")
    lines += ["",
              "### A5. System health of a real batch run", "",
              "| Check | Value | Status |", "|---|---|---|"]
    lines += [f"| {r.check} | {r.value} | {r.status} |" for r in res["A5_system"].itertuples()]

    cd, ue, na, cv = b["concept_drift"], b["unit_error"], b["new_assortment"], b["corrupted_value"]
    ue_alerts = ue["drift"][ue["drift"].status == ALERT].feature.tolist()
    lag = ue["drift"].set_index("feature").loc["sales_lag_52"]
    weeks_to_flag = int((cd["first_flag"] - SHOCK_START).days / 7) + 1 if pd.notna(cd["first_flag"]) else None
    weeks_to_retrain = int((cd["retrain"] - SHOCK_START).days / 7) + 1 if cd["retrain"] is not None else None
    lines += ["", "## B. Simulated incidents: does each one get caught?", "",
              "| Incident | Caught by | Result | Action |", "|---|---|---|---|",
              f"| Sales history for 5 stores ({ue['share_rows']:.0%} of rows) re-loaded in cents instead of dollars | "
              f"Input drift (A1) | ALERT on {', '.join(f'`{f}`' for f in ue_alerts) or 'no feature'}. For `sales_lag_52`: "
              f"{lag.out_of_range:.1%} of values outside the reference range, while PSI was only {lag.psi:.3f} and KS "
              f"{lag.ks:.3f}, so the range check is what catches it. The data-quality spike check raised "
              f"{ue['quality_spike_alerts']} alerts, because a uniform re-scale has no single spike | Block the scoring run, "
              "fix the feed, re-score |",
              f"| Demand falls {SHOCK_SIZE:.0%} from {SHOCK_START:%d %b %Y} (concept drift) | Performance (A4) | "
              f"first flagged in week {weeks_to_flag} after the change; retraining triggered in week "
              f"{weeks_to_retrain} (ALERT two weeks running) | Retrain on recent data, "
              "promote only if it beats the current model |",
              f"| New assortment: 10% of rows are departments new to their store | New-series share (A1) | "
              f"{na['new_series']['share']:.1%} new series ({na['new_series']['status']}); Dept mix PSI "
              f"{na['dept_psi']:.3f} | Confirm with the business; these rows use fallback levels until they have history |",
              f"| One corrupted value of $1 billion in the weekly sales feed | Data quality (A3) | "
              f"{'caught' if cv['caught'] else 'missed'} ({cv['status']}); weekly total vs last year: {cv['yoy_status']} | "
              "Quarantine the value before it becomes a lag feature |"]
    for name, status in b["system"].items():
        lines.append(f"| Batch run: {name} | System health (A5) | {status} | Page the on-call engineer; "
                     "do not publish affected forecasts |")
    lines += ["", "Figures: `reports/figures/monitoring_drift.png`, `reports/figures/monitoring_performance.png`.", "",
              f"Generated in {seconds:.0f} s.", ""]
    (REPORT_DIR / "monitoring.md").write_text("\n".join(lines), encoding="utf-8")

    def table(df):
        return json.loads(df.to_json(orient="records", date_format="iso"))
    (REPORT_DIR / "monitoring.json").write_text(json.dumps({
        "feature_drift": table(fd), "new_series": ns, "forecast_drift": pdrift,
        "quality": {k: (table(v) if isinstance(v, pd.DataFrame) else v) for k, v in q.items()},
        "performance": table(perf), "overall": ov, "system": table(res["A5_system"]),
        "incidents": {"unit_error_alert_features": ue_alerts, "concept_drift_weeks_to_flag": weeks_to_flag,
                      "concept_drift_weeks_to_retrain": weeks_to_retrain, "new_assortment": na,
                      "corrupted_value": cv, "system": b["system"]}}, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    run()
