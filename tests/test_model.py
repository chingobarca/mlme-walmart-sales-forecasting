"""Unit tests for the metrics and the model pipeline (synthetic data, no download needed)."""
import numpy as np
import pandas as pd
import pytest

from src.config import SALES_LAGS_WEEKS, TARGET
from src.intervals import IntervalCalibrator, coverage
from src.evaluate import bias, evaluate, mae, wape, wmae
from src.train import baseline_predictions, build_model, fit, predict


def test_wmae_weights_holiday_weeks_five_times():
    y, p = np.array([100.0, 100.0]), np.array([90.0, 70.0])  # errors 10 (normal) and 30 (holiday)
    assert wmae(y, p, [False, True]) == pytest.approx((10 + 5 * 30) / 6)
    assert mae(y, p) == pytest.approx(20.0)
    assert wape(y, p) == pytest.approx(40 / 200)
    assert bias(y, p) == pytest.approx(-0.2)


def synthetic_frame(n_weeks=60, stores=2, depts=3, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(1, stores + 1):
        for d in range(1, depts + 1):
            for w, date in enumerate(pd.date_range("2011-01-07", periods=n_weeks, freq="7D")):
                level = 1000 * s * d
                rows.append({"Store": s, "Dept": d, "Date": date, "Type": "A" if s == 1 else "B",
                             "Size": 150000 + 1000 * s, "IsHoliday": int(w % 13 == 0),
                             TARGET: level + 200 * np.sin(w / 8) + rng.normal(0, 20)})
    df = pd.DataFrame(rows)
    for col in ["is_super_bowl", "is_labor_day", "is_thanksgiving", "is_christmas"]:
        df[col] = 0
    df["week_of_year"] = df.Date.dt.isocalendar().week.astype(int)
    df["month"], df["year"] = df.Date.dt.month, df.Date.dt.year
    df["weeks_to_christmas"] = 10
    for k in SALES_LAGS_WEEKS:
        df[f"sales_lag_{k}"] = df[TARGET] * 0.95
    df["sales_lag_52_3wk_mean"] = df["sales_lag_52"]
    df["has_lag_52"] = 1
    return df


def test_pipeline_fits_and_predicts_on_unseen_series():
    df = synthetic_frame()
    model = fit(build_model(n_trees=50), df)
    unseen = df.head(3).assign(Store=99)  # a store the model never saw
    preds = predict(model, unseen)
    assert preds.shape == (3,) and np.isfinite(preds).all()
    assert evaluate(df[TARGET], predict(model, df), df["IsHoliday"])["WAPE"] < 0.05


def test_seasonal_naive_falls_back_to_series_mean():
    df = synthetic_frame()
    eval_df = df.head(2).copy()
    eval_df.loc[eval_df.index[0], "sales_lag_52"] = np.nan
    preds = baseline_predictions(df, eval_df)["Seasonal naive (same week last year)"]
    series_mean = df[(df.Store == 1) & (df.Dept == 1)][TARGET].mean()
    assert preds[0] == pytest.approx(series_mean)
    assert preds[1] == pytest.approx(eval_df["sales_lag_52"].iloc[1])


def test_intervals_reach_target_coverage_and_scale_with_forecast_size(tmp_path):
    rng = np.random.default_rng(1)
    pred = rng.uniform(100, 10000, 20000)
    actual = pred + rng.normal(0, 0.1 * pred)  # errors grow with the forecast
    cal = IntervalCalibrator(level=0.8, n_bins=10).fit(pred[:10000], actual[:10000])
    lower, upper = cal.predict(pred[10000:])
    assert coverage(actual[10000:], lower, upper) == pytest.approx(0.8, abs=0.02)
    lo, hi = cal.predict(np.array([200.0, 9000.0]))
    width = hi - lo
    assert 0 < width[0] < width[1]  # a large forecast gets a wider range than a small one
    cal.save(tmp_path / "intervals.json")
    assert b"\r" not in (tmp_path / "intervals.json").read_bytes()  # same bytes (and checksum) on every OS
    restored = IntervalCalibrator.load(tmp_path / "intervals.json")  # JSON round trip used by the artifact
    assert np.allclose(restored.predict(pred[:5])[0], cal.predict(pred[:5])[0], atol=0.01)
