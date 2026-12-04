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
