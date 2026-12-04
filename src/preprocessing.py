"""Fitted preprocessing: everything that learns statistics from data.

These transformers are fitted on the TRAINING split only and then merely applied
(transform) to validation, test and scoring data. They are serialised together
with the model in step 3, so inference uses exactly the statistics learned at
training time.

    SeriesStatsEncoder  learns each store-department's typical sales level
                        (mean, median, std) with fallbacks for unseen pairs
    build_preprocessor  combines it with a median imputer for numeric inputs and
                        a one-hot encoder for store Type
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import (EXTERNAL_COVARIATES, MARKDOWN_COLS, SALES_LAGS_WEEKS, TARGET,
                        USE_EXTERNAL_COVARIATES)

# Inputs used by the model, grouped by how they are preprocessed.
#
# Deliberately EXCLUDED (kept in the data for monitoring only):
#   MarkDown1-5, markdown_total, markdown_recorded: no markdown is recorded at any
#       point in the training split (data starts 2011-11-11), so these columns are
#       constant there; the model could not learn their effect, yet they would be
#       non-zero at inference, a guaranteed training-serving mismatch.
#   CPI_imputed, Unemployment_imputed: also constant (0) in training.
#   Temperature, Fuel_Price, CPI, Unemployment: switched off by USE_EXTERNAL_COVARIATES
#       (see config.py); the step 3 ablation found no measurable benefit.
NUMERIC_FEATURES = ["Size"] + (EXTERNAL_COVARIATES if USE_EXTERNAL_COVARIATES else [])
PASSTHROUGH_FEATURES = (
    ["Store", "Dept", "IsHoliday", "is_super_bowl", "is_labor_day", "is_thanksgiving",
     "is_christmas", "week_of_year", "month", "year", "weeks_to_christmas", "has_lag_52",
     "sales_lag_52_3wk_mean"]
    + [f"sales_lag_{k}" for k in SALES_LAGS_WEEKS]
)  # lags stay NaN when history is missing; LightGBM handles NaN natively
EXCLUDED_FEATURES = MARKDOWN_COLS + ["markdown_total", "markdown_recorded",
                                     "CPI_imputed", "Unemployment_imputed"]
UNUSED_COVARIATES = [] if USE_EXTERNAL_COVARIATES else list(EXTERNAL_COVARIATES)
CATEGORICAL_FEATURES = ["Type"]
SERIES_KEYS = ["Store", "Dept"]


class SeriesStatsEncoder(BaseEstimator, TransformerMixin):
    """Encode each (Store, Dept) by its sales level learned on the training split.

    fit(X, y) needs X[Store, Dept] and the target y. For a pair never seen in
    training (11 such pairs appear in Kaggle's test.csv) it falls back to the
    department average, then to the global average, and sets series_seen = 0.
    """

    def fit(self, X: pd.DataFrame, y: pd.Series):
        df = X[SERIES_KEYS].copy()
        df[TARGET] = np.asarray(y)
        self.series_ = df.groupby(SERIES_KEYS)[TARGET].agg(["mean", "median", "std"]).fillna(0.0)
        self.dept_ = df.groupby("Dept")[TARGET].agg(["mean", "median", "std"]).fillna(0.0)
        self.global_ = df[TARGET].agg(["mean", "median", "std"])
        self.n_rows_fitted_ = len(df)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        keys = pd.MultiIndex.from_frame(X[SERIES_KEYS])
        series = self.series_.reindex(keys)
        dept = self.dept_.reindex(X["Dept"].to_numpy())
        out = pd.DataFrame(index=X.index)
        for stat in ["mean", "median", "std"]:
            values = series[stat].to_numpy()
            values = np.where(np.isnan(values), dept[stat].to_numpy(), values)
            values = np.where(np.isnan(values), self.global_[stat], values)
            out[f"series_{stat}"] = values
        out["series_seen"] = (~series["mean"].isna()).to_numpy().astype(int)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(["series_mean", "series_median", "series_std", "series_seen"])


def build_preprocessor(numeric_features: list[str] | None = None) -> ColumnTransformer:
    """Return an unfitted preprocessor. Fit it on the training split only.

    numeric_features overrides NUMERIC_FEATURES (used by the covariate ablation).
    """
    numeric_features = NUMERIC_FEATURES if numeric_features is None else numeric_features
    numeric = Pipeline([("impute", SimpleImputer(strategy="median"))])
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer(
        transformers=[
            ("series", SeriesStatsEncoder(), SERIES_KEYS),
            ("numeric", numeric, numeric_features),
            ("categorical", categorical, CATEGORICAL_FEATURES),
            ("passthrough", "passthrough", PASSTHROUGH_FEATURES),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


ALL_INPUT_COLUMNS = SERIES_KEYS + NUMERIC_FEATURES + CATEGORICAL_FEATURES + [
    c for c in PASSTHROUGH_FEATURES if c not in SERIES_KEYS]
