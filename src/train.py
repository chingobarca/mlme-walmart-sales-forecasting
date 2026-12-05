"""Baselines, model training, evaluation and artifact export.

Run after the data pipeline, from the repository root:
    python -m src.train

What it does
    1. Baselines: seasonal naive ("same week last year") and per-series mean.
    2. LightGBM on the validation split: picks the number of trees by validation WMAE
       and runs three ablations (holiday weighting, trend feature, external covariates).
       Validation errors also calibrate the 80% prediction intervals.
    3. Test evaluation: refits on train + validation with the chosen settings and
       scores the untouched 39-week test window; breaks errors down by segment and
       checks how often actuals fall inside the prediction intervals.
    4. Production model: refits on all labelled data and saves the whole pipeline
       (fitted preprocessing + model) to artifacts/, with the interval calibration
       and a metadata file.

Outputs
    artifacts/model.joblib, artifacts/prediction_intervals.json, artifacts/model_metadata.json
    reports/metrics.json, reports/model_report.md, reports/figures/*.png
"""
from __future__ import annotations

import hashlib
import json
import logging
import platform
import textwrap
import time
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline

from src.config import (ARTIFACT_DIR, CATEGORICAL_IDS, EXTERNAL_COVARIATES, FIGURE_DIR,
                        HOLIDAY_WEIGHT, INTERVAL_BINS, INTERVAL_LEVEL, LGBM_PARAMS, MAX_TREES,
                        PROCESSED_DIR, REPORT_DIR, SPLITS, TARGET, TREE_CHECKPOINTS,
                        USE_EXTERNAL_COVARIATES)
from src.intervals import IntervalCalibrator, coverage, mean_width
from src.metrics import breakdown, evaluate, holiday_weights
from src.preprocessing import EXCLUDED_FEATURES, NUMERIC_FEATURES, build_preprocessor

log = logging.getLogger("train")


# ---------------------------------------------------------------------------
# Data and model builders
# ---------------------------------------------------------------------------
def load_split(name: str) -> pd.DataFrame:
    path = PROCESSED_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python -m src.data_pipeline` first.")
    return pd.read_csv(path, parse_dates=["Date"])


def build_model(n_trees: int = MAX_TREES, numeric_features: list[str] | None = None,
                trend: bool = True) -> Pipeline:
    """Preprocessing + LightGBM as one scikit-learn pipeline (one artifact to serve)."""
    return Pipeline([
        ("preprocess", build_preprocessor(numeric_features, trend=trend)),
        ("model", lgb.LGBMRegressor(n_estimators=n_trees, **LGBM_PARAMS)),
    ])


def fit(model: Pipeline, df: pd.DataFrame, weighted: bool = True) -> Pipeline:
    """Fit with holiday weeks weighted HOLIDAY_WEIGHT x, mirroring the WMAE business metric."""
    weights = holiday_weights(df["IsHoliday"]) if weighted else None
    model.fit(df, df[TARGET], model__sample_weight=weights,
              model__categorical_feature=CATEGORICAL_IDS)
    return model


def predict(model: Pipeline, df: pd.DataFrame, n_trees: int | None = None) -> np.ndarray:
    X = model.named_steps["preprocess"].transform(df)
    return model.named_steps["model"].predict(X, num_iteration=n_trees)


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
def baseline_predictions(fit_df: pd.DataFrame, eval_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Two interpretable heuristics; series statistics come from fit_df only."""
    pre = build_preprocessor().fit(fit_df, fit_df[TARGET])
    series_mean = pre.named_transformers_["series"].transform(eval_df)["series_mean"].to_numpy()
    last_year = eval_df["sales_lag_52"].to_numpy()
    return {
        "Seasonal naive (same week last year)": np.where(np.isnan(last_year), series_mean, last_year),
        "Series mean (store-department average)": series_mean,
    }


def select_trees(model: Pipeline, valid: pd.DataFrame) -> tuple[int, dict, list[dict]]:
    """Evaluate the fitted model at several tree counts; keep the best validation WMAE."""
    curve = []
    for n in TREE_CHECKPOINTS:
        m = evaluate(valid[TARGET], predict(model, valid, n), valid["IsHoliday"])
        curve.append({"trees": n, **m})
    best = min(curve, key=lambda r: r["WMAE"])
    return best["trees"], {k: v for k, v in best.items() if k != "trees"}, curve


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_test_forecast(test: pd.DataFrame) -> None:
    weekly = test.groupby("Date")[[TARGET, "pred_model", "pred_naive"]].sum() / 1e6
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(weekly.index, weekly[TARGET], color="#1f2d3d", lw=2, label="Actual")
    ax.plot(weekly.index, weekly["pred_model"], color="#2b8cbe", lw=1.6, label="LightGBM forecast")
    ax.plot(weekly.index, weekly["pred_naive"], color="#d95f0e", lw=1.2, ls="--",
            label="Seasonal naive baseline")
    for d in test.loc[test.IsHoliday == 1, "Date"].unique():
        ax.axvline(d, color="#c51b1b", lw=0.8, ls=":")
    ax.set_ylabel("Total weekly sales (USD million)")
    ax.set_title("Test window (Feb – Oct 2012): forecast vs actual, all stores combined "
                 "(dotted lines = holiday weeks)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "test_forecast_vs_actual.png", dpi=160)
    plt.close(fig)


def plot_segment_errors(seg: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.8))
    labels = [textwrap.fill(label, 12) for label in seg["segment"]]
    x = np.arange(len(labels))
    ax.bar(x - 0.2, seg["naive_WMAE"], width=0.4, color="#d95f0e", label="Seasonal naive")
    ax.bar(x + 0.2, seg["model_WMAE"], width=0.4, color="#2b8cbe", label="LightGBM")
    ax.set_xticks(x, labels, fontsize=8.5)
    ax.set_ylabel("WMAE (USD per store-dept-week)")
    ax.set_title("Test error by segment: model vs baseline")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "test_error_by_segment.png", dpi=160)
    plt.close(fig)


def plot_interval_examples(test: pd.DataFrame, pairs=((1, 1), (20, 92))) -> None:
    """Forecast and 80% interval against actual sales for two example series."""
    fig, axes = plt.subplots(1, len(pairs), figsize=(11, 3.4))
    for ax, (store, dept) in zip(axes, pairs):
        s = test[(test.Store == store) & (test.Dept == dept)].sort_values("Date")
        ax.fill_between(s.Date, s.pi_lower / 1e3, s.pi_upper / 1e3, color="#2b8cbe", alpha=0.18,
                        label=f"{INTERVAL_LEVEL:.0%} prediction interval")
        ax.plot(s.Date, s[TARGET] / 1e3, color="#1f2d3d", lw=1.8, label="Actual")
        ax.plot(s.Date, s.pred_model / 1e3, color="#2b8cbe", lw=1.4, label="Forecast")
        ax.set_title(f"Store {store}, Dept {dept}", fontsize=10)
        ax.set_ylabel("Weekly sales (USD thousand)")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.tick_params(axis="x", labelsize=8)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Test window: forecast with prediction interval (two example series)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "test_prediction_intervals.png", dpi=160)
    plt.close(fig)


def interval_check(calibrator: IntervalCalibrator, df: pd.DataFrame) -> dict:
    """Coverage and width on df (columns pred_model and the target)."""
    lower, upper = calibrator.predict(df["pred_model"])
    hol = df["IsHoliday"].to_numpy() == 1
    size_band = pd.qcut(df["pred_model"], 10, labels=False).to_numpy()
    inside = (df[TARGET].to_numpy() >= lower) & (df[TARGET].to_numpy() <= upper)
    return {"coverage": coverage(df[TARGET], lower, upper), "mean_width": mean_width(lower, upper),
            "coverage_holiday_weeks": float(inside[hol].mean()),
            "coverage_normal_weeks": float(inside[~hol].mean()),
            "coverage_by_forecast_decile": [float(inside[size_band == b].mean()) for b in range(10)]}


def plot_importance(model: Pipeline) -> pd.DataFrame:
    booster = model.named_steps["model"].booster_
    imp = pd.DataFrame({"feature": booster.feature_name(),
                        "gain": booster.feature_importance("gain")})
    imp["share"] = imp["gain"] / imp["gain"].sum()
    imp = imp.sort_values("share", ascending=False)
    top = imp.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(top["feature"], top["share"] * 100, color="#2b8cbe")
    ax.set_xlabel("Share of total split gain (%)")
    ax.set_title("What the production model relies on (top 12 features)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "feature_importance.png", dpi=160)
    plt.close(fig)
    return imp


# ---------------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------------
def fmt(m: dict) -> str:
    return f"| {m['WMAE']:,.0f} | {m['MAE']:,.0f} | {m['WAPE']:.2%} | {m['Bias']:+.2%} |"


def run() -> None:
    t0 = time.time()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    train, valid, test = load_split("train"), load_split("validation"), load_split("test")

    # 1. Validation: baselines, model, tree count, ablations -------------------
    log.info("Validation stage: fitting on %s training rows", f"{len(train):,}")
    val_baselines = {k: evaluate(valid[TARGET], p, valid["IsHoliday"])
                     for k, p in baseline_predictions(train, valid).items()}
    main = fit(build_model(), train)
    best_trees, val_model, curve = select_trees(main, valid)
    log.info("Best tree count on validation: %d (WMAE %.0f)", best_trees, val_model["WMAE"])

    log.info("Ablation: no holiday weighting")
    _, val_unweighted, _ = select_trees(fit(build_model(), train, weighted=False), valid)
    log.info("Ablation: no trend feature")
    _, val_no_trend, _ = select_trees(fit(build_model(trend=False), train), valid)
    log.info("Ablation: %s external covariates", "without" if USE_EXTERNAL_COVARIATES else "with")
    alt_numeric = (["Size"] if USE_EXTERNAL_COVARIATES else ["Size"] + EXTERNAL_COVARIATES)
    _, val_alt_cov, _ = select_trees(fit(build_model(numeric_features=alt_numeric), train), valid)

    # Prediction intervals: calibrate on validation errors of the train-only model
    val_calibrator = IntervalCalibrator().fit(predict(main, valid, best_trees), valid[TARGET])

    # 2. Test: refit on train + validation, score the untouched test window ----
    train_valid = pd.concat([train, valid], ignore_index=True)
    log.info("Test stage: refitting on %s train+validation rows with %d trees",
             f"{len(train_valid):,}", best_trees)
    eval_model = fit(build_model(best_trees), train_valid)
    test = test.copy()
    test["pred_model"] = predict(eval_model, test)
    test_baselines = baseline_predictions(train_valid, test)
    test["pred_naive"] = test_baselines["Seasonal naive (same week last year)"]
    test_metrics = {"LightGBM": evaluate(test[TARGET], test["pred_model"], test["IsHoliday"])}
    test_metrics.update({k: evaluate(test[TARGET], p, test["IsHoliday"]) for k, p in test_baselines.items()})

    # Interval check on test: banded calibration vs one band for all forecast sizes
    test["pi_lower"], test["pi_upper"] = val_calibrator.predict(test["pred_model"])
    intervals = {"validation_calibrated": interval_check(val_calibrator, test),
                 "single_band": interval_check(
                     IntervalCalibrator(n_bins=1).fit(predict(main, valid, best_trees), valid[TARGET]), test)}

    # Segment breakdowns on test
    test["week_type"] = np.where(test.IsHoliday == 1, "Holiday weeks", "Normal weeks")
    test["history"] = np.where(test.has_lag_52 == 1, "Has year-ago sales", "No year-ago sales")
    segments = []
    for col in ["week_type", "Type", "history"]:
        m = breakdown(test, "pred_model", col).set_index(col)
        n = breakdown(test, "pred_naive", col).set_index(col)
        for key in m.index:
            label = f"Store type {key}" if col == "Type" else key
            segments.append({"segment": label, "rows": int(m.loc[key, "rows"]),
                             "model_WMAE": m.loc[key, "WMAE"], "naive_WMAE": n.loc[key, "WMAE"],
                             "model_WAPE": m.loc[key, "WAPE"], "naive_WAPE": n.loc[key, "WAPE"]})
    seg = pd.DataFrame(segments)

    # Business view: absolute forecast error in dollars over the test window
    abs_err_model = float(np.abs(test[TARGET] - test["pred_model"]).sum())
    abs_err_naive = float(np.abs(test[TARGET] - test["pred_naive"]).sum())
    hol = test.IsHoliday == 1
    hol_err_model = float(np.abs(test.loc[hol, TARGET] - test.loc[hol, "pred_model"]).sum())
    hol_err_naive = float(np.abs(test.loc[hol, TARGET] - test.loc[hol, "pred_naive"]).sum())

    # 3. Production model: refit on all labelled data and export ----------------
    all_labelled = pd.concat([train, valid, test.drop(columns=[c for c in test.columns
                                                              if c.startswith(("pred_", "pi_")) or c in ("week_type", "history")])],
                             ignore_index=True)
    log.info("Production stage: refitting on all %s labelled rows", f"{len(all_labelled):,}")
    prod_model = fit(build_model(best_trees), all_labelled)
    model_path = ARTIFACT_DIR / "model.joblib"
    joblib.dump(prod_model, model_path, compress=3)
    sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
    importance = plot_importance(prod_model)

    # Production intervals: recalibrated on the test-stage errors, i.e. a model forecasting
    # 39 weeks ahead of its last training week, exactly like the production scoring run
    prod_calibrator = IntervalCalibrator().fit(test["pred_model"], test[TARGET])
    interval_path = ARTIFACT_DIR / "prediction_intervals.json"
    prod_calibrator.save(interval_path, calibrated_on=f"test-window errors ({SPLITS['test'][0].date()} to "
                         f"{SPLITS['test'][1].date()}) of the model trained up to {SPLITS['validation'][1].date()}")

    feature_names = list(prod_model.named_steps["preprocess"].get_feature_names_out())
    metadata = {
        "model_name": "walmart-weekly-sales-lgbm",
        "model_version": datetime.now(timezone.utc).strftime("%Y%m%d"),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "artifact": {"file": "model.joblib", "sha256": sha256,
                     "size_mb": round(model_path.stat().st_size / 1e6, 2)},
        "prediction_intervals": {"file": interval_path.name, "level": INTERVAL_LEVEL, "bands": INTERVAL_BINS,
                                 "sha256": hashlib.sha256(interval_path.read_bytes()).hexdigest(),
                                 "method": "empirical error quantiles per band of forecast size"},
        "task": "weekly sales regression per store-department, horizon 1-39 weeks",
        "training_data": {"start": str(all_labelled.Date.min().date()),
                          "end": str(all_labelled.Date.max().date()), "rows": len(all_labelled),
                          "series": int(all_labelled.groupby(["Store", "Dept"]).ngroups)},
        "split_used_for_evaluation": {k: [str(a.date()), str(b.date())] for k, (a, b) in SPLITS.items()},
        "algorithm": "LightGBM gradient-boosted trees inside a scikit-learn Pipeline",
        "hyperparameters": {**LGBM_PARAMS, "n_estimators": best_trees,
                            "categorical_features": CATEGORICAL_IDS},
        "sample_weighting": f"holiday weeks x{HOLIDAY_WEIGHT} (matches WMAE)",
        "input_features": feature_names,
        "raw_numeric_inputs": NUMERIC_FEATURES,
        "excluded_columns": EXCLUDED_FEATURES + ([] if USE_EXTERNAL_COVARIATES else EXTERNAL_COVARIATES),
        "fallbacks": "unseen store-dept -> department average -> global average, trend 0; "
                     "missing year-ago sales handled natively by LightGBM",
        "metrics": {"validation": val_model, "test": test_metrics["LightGBM"],
                    "test_interval_coverage": intervals["validation_calibrated"]["coverage"]},
        "library_versions": {"python": platform.python_version(), "lightgbm": lgb.__version__,
                             "scikit-learn": sklearn.__version__, "pandas": pd.__version__,
                             "numpy": np.__version__},
    }
    (ARTIFACT_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8", newline="\n")

    # 4. Reports ----------------------------------------------------------------
    plot_test_forecast(test)
    plot_segment_errors(seg)
    plot_interval_examples(test)
    metrics = {"validation": {"LightGBM": val_model, **val_baselines,
                              "LightGBM without holiday weighting": val_unweighted,
                              "LightGBM without trend feature": val_no_trend,
                              ("LightGBM without external covariates" if USE_EXTERNAL_COVARIATES
                               else "LightGBM with external covariates"): val_alt_cov},
               "validation_tree_curve": curve, "chosen_trees": best_trees,
               "test": test_metrics,
               "test_segments": seg.to_dict(orient="records"),
               "test_prediction_intervals": intervals,
               "test_absolute_error_usd": {"model_total": abs_err_model, "naive_total": abs_err_naive,
                                           "model_holiday_weeks": hol_err_model,
                                           "naive_holiday_weeks": hol_err_naive}}
    (REPORT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_model_report(metrics, seg, importance, metadata)
    log.info("Done in %.0f s. Test WMAE: model %.0f vs seasonal naive %.0f", time.time() - t0,
             test_metrics["LightGBM"]["WMAE"], test_metrics["Seasonal naive (same week last year)"]["WMAE"])


def write_model_report(metrics: dict, seg: pd.DataFrame, importance: pd.DataFrame, meta: dict) -> None:
    v, t = metrics["validation"], metrics["test"]
    naive_t = t["Seasonal naive (same week last year)"]
    gain = 1 - t["LightGBM"]["WMAE"] / naive_t["WMAE"]
    err = metrics["test_absolute_error_usd"]
    alt_name = [k for k in v if "external covariates" in k][0]
    lines = [
        "# Model report", "",
        "Generated by `python -m src.train`. All numbers come from `reports/metrics.json`.", "",
        "## Test results (39 untouched weeks, Feb – Oct 2012)", "",
        "Model refitted on train + validation with the settings chosen on validation, then scored once on test.", "",
        "| Model | WMAE | MAE | WAPE | Bias |", "|---|---|---|---|---|",
        f"| **LightGBM (holiday-weighted)** {fmt(t['LightGBM'])}",
    ]
    lines += [f"| {k} {fmt(m)}" for k, m in t.items() if k != "LightGBM"]
    lines += [
        "",
        f"LightGBM lowers the business-weighted error (WMAE) by **{gain:.1%}** against the strongest baseline. "
        f"Over the test window its total absolute forecast error is ${err['model_total'] / 1e6:,.1f}M versus "
        f"${err['naive_total'] / 1e6:,.1f}M for the seasonal naive baseline, and in the two holiday weeks "
        f"${err['model_holiday_weeks'] / 1e6:,.2f}M versus ${err['naive_holiday_weeks'] / 1e6:,.2f}M.", "",
        "WMAE and MAE are in USD per store-department-week. WAPE is total absolute error divided by total sales. "
        "Bias is mean (forecast − actual) as a share of mean sales: positive means over-forecasting.", "",
        "## Validation results and design choices (Nov 2011 – Jan 2012)", "",
        "| Variant | WMAE | MAE | WAPE | Bias |", "|---|---|---|---|---|",
    ]
    lines += [f"| {k} {fmt(m)}" for k, m in v.items()]
    lines += [
        "",
        f"* **Number of trees:** {metrics['chosen_trees']} (lowest validation WMAE among "
        f"{', '.join(str(r['trees']) for r in metrics['validation_tree_curve'])}).",
        f"* **Holiday weighting:** training with holiday weeks weighted ×{HOLIDAY_WEIGHT} changes validation WMAE "
        f"from {v['LightGBM without holiday weighting']['WMAE']:,.0f} (unweighted) to {v['LightGBM']['WMAE']:,.0f}. "
        "This is the regression counterpart of a class-weighted loss: the rare, high-cost weeks get proportionally more "
        "influence on the fitted trees.",
        f"* **Trend feature:** each series' yearly growth rate (`series_trend`, fitted on training data only) "
        f"changes validation WMAE from {v['LightGBM without trend feature']['WMAE']:,.0f} (without) to "
        f"{v['LightGBM']['WMAE']:,.0f} (with). The year-ago lags carry most of the trend information; the explicit "
        "slope adds a small refinement and is kept because validation is where all model choices are made.",
        f"* **External covariates:** {alt_name} gives WMAE {v[alt_name]['WMAE']:,.0f} versus {v['LightGBM']['WMAE']:,.0f} "
        f"for the chosen model ({'with' if USE_EXTERNAL_COVARIATES else 'without'} them). They bring no improvement, "
        "so the production model leaves them out and does not depend on future weather or economic values.",
        "", "## Test error by segment", "",
        "| Segment | Rows | Model WMAE | Naive WMAE | Model WAPE | Naive WAPE |", "|---|---|---|---|---|---|",
    ]
    lines += [f"| {r.segment} | {r.rows:,} | {r.model_WMAE:,.0f} | {r.naive_WMAE:,.0f} | {r.model_WAPE:.2%} | "
              f"{r.naive_WAPE:.2%} |" for r in seg.itertuples()]
    pi, single = metrics["test_prediction_intervals"]["validation_calibrated"], metrics["test_prediction_intervals"]["single_band"]
    lines += ["", f"## Prediction intervals ({INTERVAL_LEVEL:.0%})", "",
              f"Each forecast gets a range: forecast + the {(1 - INTERVAL_LEVEL) / 2:.0%} and "
              f"{1 - (1 - INTERVAL_LEVEL) / 2:.0%} quantiles of past errors, calibrated separately for "
              f"{INTERVAL_BINS} bands of forecast size (`src/intervals.py`). The intervals below were calibrated on "
              "validation errors and checked on the untouched test window.", "",
              "| Check on test | Value |", "|---|---|",
              f"| Coverage (target {INTERVAL_LEVEL:.0%}) | {pi['coverage']:.1%} |",
              f"| Coverage in holiday weeks | {pi['coverage_holiday_weeks']:.1%} |",
              f"| Coverage in normal weeks | {pi['coverage_normal_weeks']:.1%} |",
              f"| Average interval width | ${pi['mean_width']:,.0f} |",
              f"| Coverage range across forecast-size deciles | {min(pi['coverage_by_forecast_decile']):.0%} – "
              f"{max(pi['coverage_by_forecast_decile']):.0%} |", "",
              f"Why bands: a single error range for all series gives similar overall coverage ({single['coverage']:.1%}) "
              f"but is wrong at both ends: {single['coverage_by_forecast_decile'][0]:.0%} coverage for the smallest "
              f"tenth of forecasts and only {single['coverage_by_forecast_decile'][-1]:.0%} for the largest tenth. "
              "Coverage above the target is expected here, because validation contains the volatile "
              "Thanksgiving–Christmas weeks and so produces slightly wide ranges.", "",
              "The production calibration (`artifacts/prediction_intervals.json`) is refitted on the test-window errors, "
              "which come from a model forecasting 39 weeks beyond its training data, exactly like the production scoring run."]
    top = importance.head(8)
    lines += ["", "## Most important features (production model, share of split gain)", "",
              "| Feature | Share |", "|---|---|"]
    lines += [f"| {r.feature} | {r.share:.1%} |" for r in top.itertuples()]
    lines += ["", "## Known limitations", "",
              f"* **Moving holidays that the dataset does not flag.** Easter moved from 24 Apr 2011 to 8 Apr 2012, so "
              "the year-ago lags point at the wrong week; the early-April 2012 peak is visibly under-forecast "
              "(see `reports/figures/test_forecast_vs_actual.png`). An Easter flag would be the next feature to add.",
              f"* **Slight under-forecasting on test** (bias {t['LightGBM']['Bias']:+.2%}). The model is trained up to "
              "Jan 2012 and does not extrapolate year-on-year growth; the seasonal naive baseline shows the same pattern "
              f"({naive_t['Bias']:+.2%}). Monitoring of bias is part of the monitoring plan.",
              "* **Short or new series** (no year-ago sales) have high relative error, although the absolute error is "
              "small because these series sell little; they rely on department-level fallbacks.",
              "", "## Saved artifact", "",
              f"`artifacts/model.joblib` ({meta['artifact']['size_mb']} MB, sha256 `{meta['artifact']['sha256'][:16]}…`): "
              "the fitted preprocessing and the LightGBM model in one scikit-learn pipeline, refitted on all labelled "
              f"data ({meta['training_data']['start']} to {meta['training_data']['end']}, "
              f"{meta['training_data']['rows']:,} rows). The interval calibration is in "
              "`artifacts/prediction_intervals.json`, and lineage, parameters, features and metrics are in "
              "`artifacts/model_metadata.json`.", ""]
    (REPORT_DIR / "model_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()
