# Model development: baselines, model, evaluation and artifacts

This document explains the Phase 2 decisions. The numbers it refers to are produced by `python -m src.train` (written to `reports/model_report.md` and `reports/metrics.json`) and `python -m src.backtest` (`reports/backtest.md`).

## 1. Baselines

Two interpretable heuristics set the bar that any model must clear:

| Baseline | Rule | Why it is a fair benchmark |
|---|---|---|
| **Seasonal naive** | Forecast = sales of the same store-department 52 weeks earlier; if there is no such week, the series' historical mean | The standard benchmark for weekly retail data with a strong annual cycle. Holiday weeks line up exactly 52 weeks apart in this dataset, so it is hard to beat |
| **Series mean** | Forecast = the store-department's average sales in the training data (department, then global average for unseen pairs) | Shows how much the annual pattern is worth on top of each series' typical level |

Both use only information available at the forecast origin, and the series averages are learned from the fitting data only.

## 2. Model

**Choice: LightGBM gradient-boosted trees, one global model for all 3,331 series**, wrapped with the fitted preprocessing in a single scikit-learn `Pipeline`.

* **Why a global model:** many series are short or new. A single model learns shared patterns (holiday effects, department behaviour, store size) from every series, instead of fitting 3,331 separate time-series models.
* **Why gradient-boosted trees:** they handle mixed feature types, non-linear interactions (a holiday affects departments differently) and missing values natively (year-ago sales are missing for young series), with no scaling needed.
* **Store and Dept as categorical features:** they are identifiers, not quantities, so LightGBM splits on groups of categories rather than on numeric order.
* **Lag and trend features:** "same week last year" lags (51–53 weeks back) carry the annual pattern and the year-on-year level. A per-series trend (`series_trend`: the slope of a straight line through the series' training sales, expressed as yearly growth relative to its level) tells the model whether a department is growing or shrinking. It is fitted on training data only, is 0 for series with under 26 weeks of history, and is kept because it lowers validation WMAE (ablation in the model report). Projecting the trend line forward as a feature was also tried during development and made forecasts worse, so the model uses the growth rate, not an extrapolated line.
* **Hyperparameters:** a small, documented configuration (`src/config.py`): learning rate 0.05, 127 leaves, row and column subsampling 0.8. The number of trees is chosen on validation WMAE from a fixed grid (500 to 3,000). Other settings were tried during development (learning rate 0.1, absolute and Huber loss, a scaled target); none gave a gain large enough to justify the extra complexity, so the simple configuration was kept.

## 3. Handling the dataset's skew: business-weighted training

This is a regression problem, so there are no classes. The equivalent challenge is that **the most important weeks are rare**: 10 holiday weeks out of 143 carry the highest business cost.

Following the brief's instruction to use weighted loss terms rather than naive resampling, every holiday-week row gets **sample weight 5** during training, the same weight it carries in the WMAE metric. The training objective (weighted squared error) therefore matches how the model is judged. Oversampling holiday rows would duplicate data and distort the series statistics, so it was not used.

The effect is measured by an ablation in the model report (training with and without the weights). The target's heavy right tail (a few departments sell far more than others) is handled by the tree model and by the per-series level features, so no target transformation is needed.

## 4. Metrics and why

| Metric | Role | Business meaning |
|---|---|---|
| **WMAE** | Primary: model selection and reporting | Average dollar error per store-department-week, with holiday weeks counting 5×, mirroring their higher cost |
| **MAE** | Supporting | The same error without weighting, in plain dollars |
| **WAPE** | Supporting | Total error as a share of total sales: comparable across store types and easy to communicate ("forecasts miss about X% of sales") |
| **Bias** | Diagnostic | Systematic over- or under-forecasting: over-forecasting costs surplus stock, under-forecasting costs stock-outs |
| **Interval coverage and width** | Uncertainty check | Whether the 80% ranges planners use for safety stock really contain about 80% of outcomes, and how wide (costly) they are |

Absolute-error metrics are used instead of RMSE because the business cost of a forecast miss grows roughly in proportion to the dollars missed, and squared error would let a few very large departments dominate the evaluation. The report also converts errors into total dollars over the test window, and breaks them down by holiday/normal weeks, store type and history length.

## 5. Prediction intervals

A point forecast says "about $20,000"; a planner sizing safety stock also needs "most likely between $17,000 and $24,000". Each forecast therefore comes with an **80% prediction interval** (`src/intervals.py`):

1. Collect forecast errors (actual − forecast) from weeks the model was not trained on.
2. Group them into 10 bands of forecast size, because a large department misses by more dollars than a small one.
3. In each band, take the 10th and 90th percentiles of the errors.
4. A new forecast's interval is the forecast plus those two percentiles from its band.

The method is simple, makes no assumption about the shape of the error distribution, and is checked empirically: intervals calibrated on validation errors are scored on the untouched test window by **coverage** (share of actuals inside; target 80%) and average width. The model report also shows why the size bands are needed: a single error range for all series reaches similar overall coverage but is far too wide for small departments and far too narrow for large ones.

The calibration is saved as its own small artifact (`artifacts/prediction_intervals.json`), separate from the model, so it can be recalibrated as new errors arrive without retraining.

## 6. Evaluation protocol

1. **Validation (Nov 2011 – Jan 2012):** fit on train, choose the number of trees, run the ablations, calibrate the intervals.
2. **Test (Feb – Oct 2012):** refit on train + validation with the chosen settings, score the untouched 39-week window once, and check interval coverage.
3. **Rolling-origin backtest (`python -m src.backtest`):** repeat the forecast from four origins (expanding window, 13 weeks each), refitting model and baselines at each origin, to confirm that the gain over the baseline is stable over time rather than a feature of one window. The interval coverage is checked in each fold using only the previous fold's errors.
4. **Production:** refit on all labelled data (Feb 2010 – Oct 2012) with the same settings, so the deployed model has seen every store-department pair that has history and needs fallbacks only for the 11 genuinely new pairs. The production intervals are recalibrated on the test-window errors, which come from a model forecasting 39 weeks past its training data, just like the production run.

At every stage the preprocessing (series statistics, trend, imputer, encoder) is refitted together with the model on that stage's training data only; the window being evaluated is never seen.

## 7. Saved artifacts

| File | Content |
|---|---|
| `artifacts/model.joblib` | The complete fitted pipeline: series encoder, imputer, one-hot encoder and LightGBM model. Inference loads this one file; no training code is needed |
| `artifacts/prediction_intervals.json` | The interval calibration: forecast-size band edges and the lower/upper error offsets for each band |
| `artifacts/model_metadata.json` | Lineage: version, creation time, training window and rows, hyperparameters, input features, excluded columns, fallbacks, validation and test metrics, library versions, and SHA-256 checksums of both artifact files |

Keeping preprocessing and model in one serialised pipeline guarantees that inference applies exactly the statistics learned at training time, which removes a common source of training-serving skew.
