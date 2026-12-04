"""Unit tests for the leak-free data pipeline and fitted preprocessing.

They use small synthetic tables, so they run without the Kaggle files:
    pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from src.config import SPLITS, TARGET
from src.data_pipeline import add_calendar_features, add_sales_lags, assign_split, clean_features
from src.preprocessing import SeriesStatsEncoder


def weekly_sales(store=1, dept=1, start="2010-02-05", weeks=120):
    dates = pd.date_range(start, periods=weeks, freq="7D")
    return pd.DataFrame({"Store": store, "Dept": dept, "Date": dates,
                         TARGET: np.arange(weeks, dtype=float), "IsHoliday": False})


def test_splits_are_disjoint_and_ordered():
    dates = pd.Series(pd.date_range("2010-02-05", "2012-10-26", freq="7D"))
    split = assign_split(dates)
    assert split.notna().all()
    assert set(split.unique()) == {"train", "validation", "test"}
    last = {s: dates[split == s].max() for s in SPLITS}
    first = {s: dates[split == s].min() for s in SPLITS}
    assert last["train"] < first["validation"] and last["validation"] < first["test"]


def test_lag_52_is_exactly_one_year_back():
    sales = weekly_sales()
    out = add_sales_lags(sales, sales)
    row = out.iloc[60]
    assert row["sales_lag_52"] == sales.iloc[60 - 52][TARGET]
    assert row["sales_lag_51"] == sales.iloc[60 - 51][TARGET]
    assert pd.isna(out.iloc[10]["sales_lag_52"])  # no history a year earlier
    assert out.iloc[10]["has_lag_52"] == 0


def test_lags_ignore_future_history():
    sales = weekly_sales()
    future_removed = sales[sales.Date <= sales.Date.iloc[80]]
    full = add_sales_lags(sales, sales).set_index("Date")
    cut = add_sales_lags(sales, future_removed).set_index("Date")
    # Rows up to week 80 + 51 only depend on history up to week 80
    horizon = sales.Date.iloc[80] + pd.Timedelta(weeks=51)
    cols = ["sales_lag_51", "sales_lag_52", "sales_lag_53"]
    pd.testing.assert_frame_equal(full.loc[:horizon, cols], cut.loc[:horizon, cols])


def test_clean_features_is_causal_and_flags_markdowns():
    dates = pd.date_range("2011-10-28", periods=6, freq="7D")
    feats = pd.DataFrame({
        "Store": 1, "Date": dates, "Temperature": 50.0, "Fuel_Price": 3.0,
        "MarkDown1": [np.nan, np.nan, 100.0, np.nan, 50.0, np.nan],
        "MarkDown2": np.nan, "MarkDown3": np.nan, "MarkDown4": np.nan, "MarkDown5": np.nan,
        "CPI": [200.0, 201.0, np.nan, np.nan, 205.0, np.nan],
        "Unemployment": [7.0, 7.1, np.nan, np.nan, 7.3, np.nan], "IsHoliday": False})
    out = clean_features(feats)
    assert out["markdown_recorded"].tolist() == [0, 0, 1, 0, 1, 0]
    assert out["MarkDown1"].isna().sum() == 0
    assert out["CPI"].tolist() == [200.0, 201.0, 201.0, 201.0, 205.0, 205.0]  # forward fill only
    first_three = clean_features(feats.iloc[:3]).reset_index(drop=True)
    pd.testing.assert_frame_equal(out.iloc[:3].reset_index(drop=True), first_three)


def test_holiday_flags_and_christmas_countdown():
    df = pd.DataFrame({"Date": pd.to_datetime(["2011-11-25", "2011-12-30", "2011-12-02"]),
                       "IsHoliday": [True, True, False]})
    out = add_calendar_features(df)
    assert out["is_thanksgiving"].tolist() == [1, 0, 0]
    assert out["is_christmas"].tolist() == [0, 1, 0]
    assert out["weeks_to_christmas"].tolist() == [5, 0, 4]


def test_series_encoder_fallbacks_and_train_only_fit():
    X = pd.DataFrame({"Store": [1, 1, 2, 2], "Dept": [1, 1, 1, 1],
                      "Date": pd.to_datetime(["2011-01-07", "2011-01-14"] * 2)})
    y = pd.Series([10.0, 20.0, 100.0, 300.0])
    enc = SeriesStatsEncoder().fit(X, y)
    assert enc.n_rows_fitted_ == 4
    new = pd.DataFrame({"Store": [1, 3, 9], "Dept": [1, 1, 99],
                        "Date": pd.to_datetime(["2012-01-06"] * 3)})
    out = enc.transform(new)
    assert out["series_mean"].tolist() == pytest.approx([15.0, 107.5, 107.5])
    assert out["series_seen"].tolist() == [1, 0, 0]  # unseen pair -> dept mean; unseen dept -> global
    assert out["series_trend"].tolist() == [0.0, 0.0, 0.0]  # 2 weeks is too short for a trend; unseen -> 0


def test_series_trend_measures_yearly_growth():
    dates = pd.date_range("2011-01-07", periods=52, freq="7D")
    X = pd.DataFrame({"Store": 1, "Dept": [1] * 52 + [2] * 52, "Date": list(dates) * 2})
    growing = 1000 + 2.0 * np.arange(52)  # +2 USD per week around a mean of 1051 -> about +9.9% a year
    y = pd.Series(np.concatenate([growing, np.full(52, 500.0)]))
    trend = SeriesStatsEncoder().fit(X, y).transform(X.iloc[[0, 52]])["series_trend"].tolist()
    assert trend[0] == pytest.approx(2.0 * 52 / growing.mean())
    assert trend[1] == pytest.approx(0.0)


def test_perturbation_check_detects_a_leaky_lag(monkeypatch):
    """Negative control: a 1-week lag must change when the forecast window's sales change."""
    import src.data_pipeline as dp
    sales = weekly_sales()
    start = sales.Date.iloc[100]
    rows = sales.loc[sales.Date >= start, ["Store", "Dept", "Date"]]
    scrambled = sales.copy()
    scrambled.loc[scrambled.Date >= start, TARGET] = -1.0
    safe = dp.add_sales_lags(rows, sales).reset_index(drop=True)
    assert safe.equals(dp.add_sales_lags(rows, scrambled).reset_index(drop=True))
    monkeypatch.setattr(dp, "SALES_LAGS_WEEKS", [1, 52])
    leaky = dp.add_sales_lags(rows, sales).reset_index(drop=True)
    assert not leaky.equals(dp.add_sales_lags(rows, scrambled).reset_index(drop=True))
