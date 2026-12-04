"""Forecast error metrics.

WMAE is the primary, business-weighted metric: holiday weeks count HOLIDAY_WEIGHT (5x)
because forecast errors in those weeks cost the most. MAE reports the same error in
plain dollars per store-department-week, and WAPE expresses the total error as a share
of total sales so stores of different size can be compared.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import HOLIDAY_WEIGHT


def holiday_weights(is_holiday) -> np.ndarray:
    return np.where(np.asarray(is_holiday).astype(bool), HOLIDAY_WEIGHT, 1.0)


def wmae(y_true, y_pred, is_holiday) -> float:
    w = holiday_weights(is_holiday)
    return float(np.sum(w * np.abs(np.asarray(y_true) - np.asarray(y_pred))) / np.sum(w))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def wape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    return float(np.sum(np.abs(y_true - np.asarray(y_pred))) / np.sum(np.abs(y_true)))


def bias(y_true, y_pred) -> float:
    """Mean of (forecast - actual) as a share of mean actual: > 0 means over-forecasting."""
    y_true = np.asarray(y_true)
    return float(np.mean(np.asarray(y_pred) - y_true) / np.mean(y_true))


def evaluate(y_true, y_pred, is_holiday) -> dict:
    return {"WMAE": wmae(y_true, y_pred, is_holiday), "MAE": mae(y_true, y_pred),
            "WAPE": wape(y_true, y_pred), "Bias": bias(y_true, y_pred)}


def breakdown(df: pd.DataFrame, pred_col: str, by: str, target: str = "Weekly_Sales") -> pd.DataFrame:
    """Metrics per group (e.g. holiday vs normal weeks, store type)."""
    rows = []
    for key, part in df.groupby(by):
        m = evaluate(part[target], part[pred_col], part["IsHoliday"])
        rows.append({by: key, "rows": len(part), **m})
    return pd.DataFrame(rows)
