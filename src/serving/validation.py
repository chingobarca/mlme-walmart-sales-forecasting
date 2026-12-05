"""Input validation for scoring: the data contract, applied to whole columns at once.

Problems with the FILE (unreadable, empty, required columns missing) raise
InputFileError: nothing can be scored. Problems with individual ROWS are
collected with a plain-language reason; those rows are written to a rejected
file and every valid row is still scored.

Row rules
    Store, Dept   whole numbers >= 1; Store must exist in the store master data
                  (stores.csv). A new department in a known store is allowed and
                  forecast from department-level averages (flagged new_series)
    Date          an ISO date (YYYY-MM-DD; ambiguous forms such as 02/11/2012 are
                  rejected rather than guessed) that is a Friday (weeks are labelled by the Friday
                  that ends them), after the last week of known sales and at most
                  MAX_HORIZON_WEEKS (39) weeks after it: the horizon the model was
                  designed and tested for
    IsHoliday     optional; true/false/1/0. If it disagrees with the holiday
                  calendar, the calendar value is used and a warning is logged
    duplicates    a repeated (Store, Dept, Date) is rejected after its first row
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import HOLIDAYS, KEYS, MAX_HORIZON_WEEKS

REQUIRED_COLUMNS = ["Store", "Dept", "Date"]
OPTIONAL_COLUMNS = ["IsHoliday"]
_TRUE = {"true", "1", "1.0", "yes"}
_FALSE = {"false", "0", "0.0", "no"}
_HOLIDAY_DATES = pd.to_datetime(sorted(d for dates in HOLIDAYS.values() for d in dates))


class InputFileError(ValueError):
    """The input as a whole cannot be scored."""


def check_columns(df: pd.DataFrame) -> list[str]:
    """Raise if required columns are missing; return the names of ignored extra columns."""
    if df.empty:
        raise InputFileError("input has no rows")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise InputFileError(f"required column(s) missing: {', '.join(missing)} "
                             f"(expected {', '.join(REQUIRED_COLUMNS)} and optionally IsHoliday)")
    return [c for c in df.columns if c not in REQUIRED_COLUMNS + OPTIONAL_COLUMNS]


def forecast_window(last_sales_week: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    return (last_sales_week + pd.Timedelta(weeks=1), last_sales_week + pd.Timedelta(weeks=MAX_HORIZON_WEEKS))


def validate_records(df: pd.DataFrame, last_sales_week: pd.Timestamp,
                     known_stores=None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Split input rows into (valid, rejected, warnings).

    valid has clean Store, Dept (int), Date (datetime) and IsHoliday (bool) plus
    a `position` column (row number in the input). rejected has position, the
    original values and a `reason`.
    """
    check_columns(df)
    raw = df.reset_index(drop=True)
    reason = pd.Series("", index=raw.index, dtype=object)

    def reject(mask, text):
        mask = mask & (reason == "")  # keep the first problem found for each row
        reason[mask] = text

    clean = pd.DataFrame({"position": raw.index})
    for col in ["Store", "Dept"]:
        num = pd.to_numeric(raw[col], errors="coerce")
        reject(raw[col].isna(), f"{col} is missing")
        bad = num.isna() | (num < 1) | (num != np.floor(num))
        reject(bad, f"{col} must be a whole number of at least 1")
        clean[col] = num.where(~bad, 0).astype(int)
    if known_stores is not None:
        reject(~clean["Store"].isin(list(known_stores)), "Store is not in the store master data (stores.csv)")

    dates = pd.to_datetime(raw["Date"], errors="coerce", format="ISO8601")
    reject(dates.isna(), "Date is missing or not a valid YYYY-MM-DD date")
    reject(dates.notna() & (dates.dt.dayofweek != 4), "Date must be a Friday (the day that ends the sales week)")
    first, last = forecast_window(last_sales_week)
    reject(dates.notna() & (dates < first),
           f"Date must be after the last week of known sales ({last_sales_week.date()})")
    reject(dates.notna() & (dates > last),
           f"Date is beyond the supported horizon of {MAX_HORIZON_WEEKS} weeks (latest allowed {last.date()})")
    clean["Date"] = dates

    calendar_holiday = dates.isin(_HOLIDAY_DATES)
    warnings = {}
    if "IsHoliday" in raw.columns:
        text = raw["IsHoliday"].astype(str).str.strip().str.lower()
        given = pd.Series(np.where(text.isin(_TRUE), 1, np.where(text.isin(_FALSE), 0, -1)), index=raw.index)
        missing = raw["IsHoliday"].isna()
        reject(~missing & (given == -1), "IsHoliday must be true/false or 1/0")
        disagree = ~missing & (given >= 0) & (given.astype(bool) != calendar_holiday) & (reason == "")
        if disagree.any():
            warnings["IsHoliday corrected to match the holiday calendar"] = int(disagree.sum())
        if (missing & (reason == "")).any():
            warnings["IsHoliday missing, taken from the holiday calendar"] = int((missing & (reason == "")).sum())
    else:
        warnings["IsHoliday column absent, taken from the holiday calendar"] = len(raw)
    clean["IsHoliday"] = calendar_holiday

    ok_so_far = reason == ""
    dup = clean[KEYS].duplicated(keep="first") & ok_so_far
    reject(dup, "duplicate of an earlier row with the same Store, Dept and Date")

    valid_mask = reason == ""
    rejected = raw.loc[~valid_mask].assign(position=raw.index[~valid_mask], reason=reason[~valid_mask])
    return clean.loc[valid_mask].reset_index(drop=True), rejected.reset_index(drop=True), warnings
