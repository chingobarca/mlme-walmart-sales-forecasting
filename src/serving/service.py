"""The forecasting service: load artifacts once, then score validated records.

Both entry points use this class:
    src/serving/predict_batch.py   batch CLI (the primary, production path)
    src/serving/app.py             REST API (secondary, for on-demand requests)

Design
    * Loading is separate from scoring. load() reads the model, the interval
      calibration and the sales history, and checks the SHA-256 checksums recorded
      in model_metadata.json, so a corrupted or swapped file is caught before any
      forecast is made.
    * Features are built with the SAME functions as training (add_calendar_features,
      add_sales_lags from src/data_pipeline.py), and the fitted preprocessing is
      inside the model pipeline, so serving cannot drift from training.
    * Speed: the year-ago lags only ever read 41 weeks of history (lags of 51-53
      weeks for dates 1-39 weeks ahead), so load() keeps just that window, and a
      small request is given only the history of the store-departments it asks
      for. The feature function is unchanged; it simply searches less data.
    * Fallback: if the model fails on a chunk, or returns a non-finite value, those
      rows get a heuristic forecast (same week last year, else the series' average,
      else the department's, else the global average) and are marked
      prediction_source = "fallback". Interval bounds are left empty for them,
      because the calibration describes the model's errors, not the heuristic's.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import (ARTIFACT_DIR, KEYS, MAX_HORIZON_WEEKS, RAW_FILES, SALES_LAGS_WEEKS, TARGET,
                        USE_EXTERNAL_COVARIATES)
from src.data_pipeline import add_calendar_features, add_sales_lags
from src.intervals import IntervalCalibrator

log = logging.getLogger("serving")
CHUNK_ROWS = 50_000  # scored per call; limits memory and isolates a failure to one chunk
SMALL_REQUEST_PAIRS = 500  # up to this many store-departments: look up their history directly
OUTPUT_COLUMNS = ["Id", "Store", "Dept", "Date", "forecast", "lower_80", "upper_80",
                  "prediction_source", "new_series", "has_year_ago_sales", "model_version"]


class ArtifactError(RuntimeError):
    """A model artifact is missing, unreadable or does not match its recorded checksum."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class ForecastService:
    history: pd.DataFrame                 # actual sales: Store, Dept, Date, Weekly_Sales
    stores: pd.DataFrame                  # Store, Type, Size
    model: object | None = None           # fitted sklearn Pipeline (None = degraded mode)
    intervals: IntervalCalibrator | None = None
    metadata: dict = field(default_factory=dict)
    load_seconds: float = 0.0
    predict_params: dict = field(default_factory=dict)  # e.g. {"num_threads": 1} in the API

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, artifact_dir: Path = ARTIFACT_DIR, history_path: Path = RAW_FILES["train"],
             stores_path: Path = RAW_FILES["stores"], allow_degraded: bool = False) -> "ForecastService":
        """Load and verify everything needed to score.

        allow_degraded=True (used by the API) keeps the service running with the
        heuristic fallback if the model artifacts are broken; the batch CLI uses
        False so a broken model stops the job with a clear error instead.
        """
        t0 = time.perf_counter()
        if USE_EXTERNAL_COVARIATES:
            raise ArtifactError("this scorer serves models without external covariates "
                                "(USE_EXTERNAL_COVARIATES must be False)")
        for path in (history_path, stores_path):
            if not Path(path).exists():
                raise FileNotFoundError(f"{path} not found (needed for lag features and store attributes)")
        history = pd.read_csv(history_path, usecols=KEYS + [TARGET], parse_dates=["Date"])
        stores = pd.read_csv(stores_path, usecols=["Store", "Type", "Size"])
        service = cls(history=history, stores=stores)
        try:
            service._load_model(Path(artifact_dir))
        except ArtifactError:
            if not allow_degraded:
                raise
            log.exception("Model artifacts unusable: running in DEGRADED mode (heuristic forecasts only)")
        service._index_lag_history()
        service._series_level = history.groupby(["Store", "Dept"])[TARGET].mean()
        service._dept_level = history.groupby("Dept")[TARGET].mean()
        service._global_level = float(history[TARGET].mean())
        service.load_seconds = time.perf_counter() - t0
        log.info("Service ready in %.2f s: model %s, %s history rows up to %s",
                 service.load_seconds, service.model_version, f"{len(history):,}",
                 service.last_sales_week.date())
        return service

    def _load_model(self, artifact_dir: Path) -> None:
        meta_path = artifact_dir / "model_metadata.json"
        if not meta_path.exists():
            raise ArtifactError(f"{meta_path} not found: run `python -m src.train` first")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        files = {"model": (artifact_dir / meta["artifact"]["file"], meta["artifact"]["sha256"]),
                 "intervals": (artifact_dir / meta["prediction_intervals"]["file"],
                               meta["prediction_intervals"]["sha256"])}
        for name, (path, expected) in files.items():
            if not path.exists():
                raise ArtifactError(f"{path} not found")
            if sha256(path) != expected:
                raise ArtifactError(f"{path.name} does not match the checksum in model_metadata.json "
                                    "(file corrupted or replaced); refusing to load it")
        try:
            self.model = joblib.load(files["model"][0])
            self.intervals = IntervalCalibrator.load(files["intervals"][0])
        except Exception as exc:  # unreadable pickle, incompatible library version, ...
            raise ArtifactError(f"could not load model artifacts: {exc}") from exc
        self.metadata = meta

    # --------------------------------------------------------------- properties
    @property
    def model_version(self) -> str:
        return self.metadata.get("model_version", "fallback-heuristic")

    @property
    def last_sales_week(self) -> pd.Timestamp:
        return self.history["Date"].max()

    # ------------------------------------------------------------------ scoring
    def _index_lag_history(self) -> None:
        """Keep only the history weeks any forecastable date can need, grouped by series."""
        end = self.last_sales_week
        first = end + pd.Timedelta(weeks=1 - max(SALES_LAGS_WEEKS))
        last = end + pd.Timedelta(weeks=MAX_HORIZON_WEEKS - min(SALES_LAGS_WEEKS))
        window = self.history[(self.history["Date"] >= first) & (self.history["Date"] <= last)]
        self._lag_history = window.reset_index(drop=True)
        self._lag_by_pair = dict(tuple(window.groupby(["Store", "Dept"])))
        self._forecastable = (end + pd.Timedelta(weeks=1), end + pd.Timedelta(weeks=MAX_HORIZON_WEEKS))

    def _history_for(self, records: pd.DataFrame) -> pd.DataFrame:
        """The smallest slice of sales history that gives the records their exact lag values."""
        if not hasattr(self, "_lag_history"):
            self._index_lag_history()
        lo, hi = self._forecastable
        if records["Date"].min() < lo or records["Date"].max() > hi:
            return self.history  # dates outside the validated window: search everything
        pairs = records[["Store", "Dept"]].drop_duplicates().itertuples(index=False, name=None)
        pairs = list(pairs)
        if len(pairs) > SMALL_REQUEST_PAIRS:
            return self._lag_history
        frames = [self._lag_by_pair[p] for p in pairs if p in self._lag_by_pair]
        return pd.concat(frames, ignore_index=True) if frames else self._lag_history.iloc[:0]

    def build_features(self, records: pd.DataFrame) -> pd.DataFrame:
        """Same feature steps as training: store attributes, calendar, year-ago lags."""
        rows = records.merge(self.stores, on="Store", how="left")  # stores are checked by validation
        rows = add_calendar_features(rows)
        return add_sales_lags(rows, self._history_for(records))

    def heuristic(self, features: pd.DataFrame) -> np.ndarray:
        """Fallback forecast that needs no model: last year's sale, else the best-known average."""
        keys = pd.MultiIndex.from_frame(features[["Store", "Dept"]])
        level = self._series_level.reindex(keys).to_numpy()
        level = np.where(np.isnan(level), self._dept_level.reindex(features["Dept"]).to_numpy(), level)
        level = np.where(np.isnan(level), self._global_level, level)
        last_year = features["sales_lag_52"].to_numpy()
        return np.where(np.isnan(last_year), level, last_year)

    def predict(self, records: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Score validated records (Store, Dept, Date, IsHoliday). Returns (forecasts, stage timings)."""
        timings = {}
        t0 = time.perf_counter()
        feats = self.build_features(records[["Store", "Dept", "Date", "IsHoliday"]])
        timings["features_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        pred = np.full(len(feats), np.nan)
        if self.model is not None:
            for start in range(0, len(feats), CHUNK_ROWS):
                chunk = slice(start, start + CHUNK_ROWS)
                try:
                    pred[chunk] = self.model.predict(feats.iloc[chunk], **self.predict_params)
                except Exception:
                    log.exception("Model failed on rows %d-%d; using the fallback for this chunk",
                                  start, min(start + CHUNK_ROWS, len(feats)) - 1)
        use_model = np.isfinite(pred)
        pred = np.where(use_model, pred, self.heuristic(feats))
        timings["predict_s"] = time.perf_counter() - t0

        lower = np.full(len(feats), np.nan)
        upper = np.full(len(feats), np.nan)
        if self.intervals is not None and use_model.any():
            lower[use_model], upper[use_model] = self.intervals.predict(pred[use_model])
        new_series = ~pd.MultiIndex.from_frame(feats[["Store", "Dept"]]).isin(self._series_level.index)
        out = pd.DataFrame({
            "Id": feats["Store"].astype(str) + "_" + feats["Dept"].astype(str) + "_" + feats["Date"].dt.strftime("%Y-%m-%d"),
            "Store": feats["Store"], "Dept": feats["Dept"], "Date": feats["Date"].dt.date,
            "forecast": pred.round(2), "lower_80": lower.round(2), "upper_80": upper.round(2),
            "prediction_source": np.where(use_model, "model", "fallback"),
            "new_series": new_series, "has_year_ago_sales": feats["has_lag_52"].astype(bool).to_numpy(),
            "model_version": self.model_version,
        })
        return out[OUTPUT_COLUMNS], timings
