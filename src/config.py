"""Central configuration: file paths and dataset constants used across the pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"

RAW_FILES = {
    "train": RAW_DIR / "train.csv",
    "test": RAW_DIR / "test.csv",
    "features": RAW_DIR / "features.csv",
    "stores": RAW_DIR / "stores.csv",
}

# Expected schema of each raw file (used by check_data and, later, input validation)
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
