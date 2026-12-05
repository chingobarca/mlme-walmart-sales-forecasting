"""Central configuration: file paths, dataset constants and the time-based split."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

RAW_FILES = {
    "train": RAW_DIR / "train.csv",
    "test": RAW_DIR / "test.csv",
    "features": RAW_DIR / "features.csv",
    "stores": RAW_DIR / "stores.csv",
}

# Expected schema of each raw file (used by check_data and the pipeline's input validation)
EXPECTED_COLUMNS = {
    "train": ["Store", "Dept", "Date", "Weekly_Sales", "IsHoliday"],
    "test": ["Store", "Dept", "Date", "IsHoliday"],
    "features": ["Store", "Date", "Temperature", "Fuel_Price", "MarkDown1", "MarkDown2",
                 "MarkDown3", "MarkDown4", "MarkDown5", "CPI", "Unemployment", "IsHoliday"],
    "stores": ["Store", "Type", "Size"],
}

TARGET = "Weekly_Sales"
KEYS = ["Store", "Dept", "Date"]
HOLIDAY_WEIGHT = 5  # holiday weeks count 5x in the business metric (WMAE)
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Time-based split (no shuffling). Each period starts the week after the
# previous one ends. Dates are the Friday that closes each sales week.
#   train      : 91 weeks, 2010-02-05 .. 2011-10-28
#   validation : 13 weeks, 2011-11-04 .. 2012-01-27  (Thanksgiving + Christmas 2011)
#   test       : 39 weeks, 2012-02-03 .. 2012-10-26  (Super Bowl + Labor Day 2012)
# The 39-week test window matches the 39-week horizon of Kaggle's test.csv.
# ---------------------------------------------------------------------------
SPLITS = {
    "train": (pd.Timestamp("2010-02-05"), pd.Timestamp("2011-10-28")),
    "validation": (pd.Timestamp("2011-11-04"), pd.Timestamp("2012-01-27")),
    "test": (pd.Timestamp("2012-02-03"), pd.Timestamp("2012-10-26")),
}

# Forecast horizon: the model must forecast up to 39 weeks ahead without
# seeing any sales inside that window. Every lag feature therefore looks back
# at least MIN_LAG_WEEKS weeks, which is longer than the horizon.
MAX_HORIZON_WEEKS = 39
SALES_LAGS_WEEKS = [51, 52, 53]  # "same week last year" and its two neighbours
MIN_LAG_WEEKS = min(SALES_LAGS_WEEKS)

# Holiday weeks as defined by the dataset publisher (the week ending on these Fridays)
HOLIDAYS = {
    "super_bowl": ["2010-02-12", "2011-02-11", "2012-02-10", "2013-02-08"],
    "labor_day": ["2010-09-10", "2011-09-09", "2012-09-07", "2013-09-06"],
    "thanksgiving": ["2010-11-26", "2011-11-25", "2012-11-23", "2013-11-29"],
    "christmas": ["2010-12-31", "2011-12-30", "2012-12-28", "2013-12-27"],
}

MARKDOWN_COLS = [f"MarkDown{i}" for i in range(1, 6)]

# ---------------------------------------------------------------------------
# Model configuration (step 3)
# ---------------------------------------------------------------------------
# Store-week covariates whose future values come from features.csv as actuals.
# The validation ablation in reports/model_report.md showed they do not improve
# WMAE, so the production model does not use them: this removes the
# "future covariates are known" assumption at no cost in accuracy.
EXTERNAL_COVARIATES = ["Temperature", "Fuel_Price", "CPI", "Unemployment"]
USE_EXTERNAL_COVARIATES = False

LGBM_PARAMS = {
    "objective": "regression",   # squared error; holiday weighting is applied via sample weights
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_SEED,
    "verbose": -1,
}
MAX_TREES = 3000
TREE_CHECKPOINTS = [500, 1000, 1500, 2000, 2500, 3000]  # number of trees chosen on validation WMAE
CATEGORICAL_IDS = ["Store", "Dept"]  # treated as categories by LightGBM, not as numbers

# Trend feature: each series' linear growth over its training history. Series with
# fewer weeks than this get a trend of 0 (too short for a reliable slope).
TREND_MIN_WEEKS = 26

# Prediction intervals: empirical quantiles of past forecast errors, calibrated
# separately for INTERVAL_BINS bands of forecast size (errors grow with sales level).
INTERVAL_LEVEL = 0.80
INTERVAL_BINS = 10

# Rolling-origin backtest (src/backtest.py): four expanding-window folds, each
# forecasting the 13 weeks after its origin. The first fold is the validation window.
BACKTEST_ORIGINS = [pd.Timestamp(d) for d in ["2011-10-28", "2012-01-27", "2012-04-27", "2012-07-27"]]
BACKTEST_WEEKS = 13

# ---------------------------------------------------------------------------
# Monitoring thresholds (docs/monitoring.md explains each choice)
# ---------------------------------------------------------------------------
MONITORING = {
    # Data drift: each scoring file against the same weeks one year earlier
    "psi": {"warn": 0.10, "alert": 0.25},          # Population Stability Index, industry convention
    "ks": {"warn": 0.10, "alert": 0.20},           # KS statistic D (not the p-value: with 100k rows
                                                   # every tiny difference is "significant")
    "out_of_range_share": {"warn": 0.01, "alert": 0.05},  # values beyond the reference min-max: catches
                                                   # scale errors that PSI misses (all land in one bin)
    "new_series_share": {"warn": 0.02, "alert": 0.05},
    # Data quality of incoming sales history
    "spike_vs_previous_max": {"warn": 5, "alert": 10},  # a week above k x the series' previous maximum
    "weekly_total_yoy_change": {"warn": 0.20, "alert": 0.50},
    "series_reporting_drop": {"warn": 0.02, "alert": 0.10},
    # Model performance once actual sales arrive (rolling window, in weeks)
    "rolling_weeks": 4,
    "skill_ratio": {"warn": 0.95, "alert": 1.00},  # model WMAE / seasonal-naive WMAE on the same weeks
    "abs_bias": {"warn": 0.05, "alert": 0.10},
    "coverage": {"low": 0.70, "high": 0.90},       # 80% intervals should contain 70-90% of actuals
    # System health of a batch run
    "rejected_share": {"warn": 0.01, "alert": 0.05},
    "fallback_share": {"warn": 0.0, "alert": 0.01},
    "throughput_vs_benchmark": {"warn": 0.50},     # below half the benchmarked rows/s
    "wall_time_s": {"warn": 300, "alert": 1800},
}

