# Model development: baselines, model, evaluation and artifacts

This document explains the Phase 2 decisions. The numbers it refers to are produced by `python -m src.train` and written to `reports/model_report.md` and `reports/metrics.json`.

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

Absolute-error metrics are used instead of RMSE because the business cost of a forecast miss grows roughly in proportion to the dollars missed, and squared error would let a few very large departments dominate the evaluation. The report also converts errors into total dollars over the test window, and breaks them down by holiday/normal weeks, store type and history length.

## 5. Evaluation protocol

1. **Validation (Nov 2011 – Jan 2012):** fit on train, choose the number of trees, run the ablations.
2. **Test (Feb – Oct 2012):** refit on train + validation with the chosen settings, score the untouched 39-week window once.
3. **Production:** refit on all labelled data (Feb 2010 – Oct 2012) with the same settings, so the deployed model has seen every store-department pair that has history and needs fallbacks only for the 11 genuinely new pairs.

## 6. Saved artifacts

| File | Content |
|---|---|
| `artifacts/model.joblib` | The complete fitted pipeline: series encoder, imputer, one-hot encoder and LightGBM model. Inference loads this one file; no training code is needed |
| `artifacts/model_metadata.json` | Lineage: version, creation time, training window and rows, hyperparameters, input features, excluded columns, fallbacks, validation and test metrics, library versions, and the file's SHA-256 checksum |

Keeping preprocessing and model in one serialised pipeline guarantees that inference applies exactly the statistics learned at training time, which removes a common source of training-serving skew.
