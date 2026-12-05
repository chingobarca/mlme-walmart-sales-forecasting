"""Prediction intervals from past forecast errors.

The point model gives one number per store-department-week. Planners also need a
range ("80% of the time, sales will fall between X and Y") to size safety stock.

Method: empirical error quantiles, calibrated per band of forecast size.
    1. Take forecasts and actuals from a period the model did NOT train on.
    2. Split the forecasts into INTERVAL_BINS bands of equal row count (small to
       large forecasts), because a $50,000 department misses by more dollars than a
       $500 one.
    3. In each band, store the 10th and 90th percentiles of (actual - forecast).
    4. A new forecast gets: forecast + those two percentiles from its band.

The calibration is a small JSON file (artifacts/prediction_intervals.json), kept
separate from the model so it can be recalibrated without retraining.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.config import INTERVAL_BINS, INTERVAL_LEVEL


class IntervalCalibrator:
    def __init__(self, level: float = INTERVAL_LEVEL, n_bins: int = INTERVAL_BINS):
        self.level = level
        self.n_bins = n_bins

    def fit(self, y_pred, y_true) -> "IntervalCalibrator":
        y_pred, residual = np.asarray(y_pred, float), np.asarray(y_true, float) - np.asarray(y_pred, float)
        inner = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges_ = np.unique(np.quantile(y_pred, inner))  # band boundaries on the forecast
        band = np.searchsorted(self.edges_, y_pred, side="right")
        alpha = (1 - self.level) / 2
        self.offsets_ = np.array([np.quantile(residual[band == b], [alpha, 1 - alpha])
                                  for b in range(len(self.edges_) + 1)])
        self.n_rows_fitted_ = len(y_pred)
        return self

    def predict(self, y_pred) -> tuple[np.ndarray, np.ndarray]:
        """Return (lower, upper) bounds for each forecast."""
        y_pred = np.asarray(y_pred, float)
        band = np.searchsorted(self.edges_, y_pred, side="right")
        return y_pred + self.offsets_[band, 0], y_pred + self.offsets_[band, 1]

    def to_dict(self) -> dict:
        return {"level": self.level, "n_bins": self.n_bins, "rows_calibrated": self.n_rows_fitted_,
                "band_edges": self.edges_.round(2).tolist(),
                "lower_offsets": self.offsets_[:, 0].round(2).tolist(),
                "upper_offsets": self.offsets_[:, 1].round(2).tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "IntervalCalibrator":
        cal = cls(level=d["level"], n_bins=d["n_bins"])
        cal.edges_ = np.asarray(d["band_edges"], float)
        cal.offsets_ = np.column_stack([d["lower_offsets"], d["upper_offsets"]])
        cal.n_rows_fitted_ = d["rows_calibrated"]
        return cal

    def save(self, path: Path, **extra) -> None:
        # Always "\n" line endings: the file's checksum must be identical on Windows, macOS and Linux
        path.write_text(json.dumps({**self.to_dict(), **extra}, indent=2), encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, path: Path) -> "IntervalCalibrator":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def coverage(y_true, lower, upper) -> float:
    """Share of actuals that fall inside their interval (target: the nominal level)."""
    y_true = np.asarray(y_true)
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


def mean_width(lower, upper) -> float:
    return float(np.mean(np.asarray(upper) - np.asarray(lower)))
