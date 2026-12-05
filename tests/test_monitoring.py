"""Tests for the monitoring checks, on synthetic data (no download needed)."""
import numpy as np
import pandas as pd
import pytest

from src.config import MONITORING as T
from src.monitoring.checks import (ALERT, OK, WARN, batch_run_health, history_quality, ks_statistic, level,
                                   out_of_range_share, psi_categorical, psi_numeric, retraining_trigger,
                                   weekly_performance, worst)

rng = np.random.default_rng(0)


def test_drift_metrics_separate_stable_from_shifted_data():
    ref = rng.normal(100, 10, 20000)
    same = rng.normal(100, 10, 20000)
    shifted = rng.normal(115, 10, 20000)
    assert psi_numeric(ref, same) < 0.01 and ks_statistic(ref, same) < 0.03
    assert psi_numeric(ref, shifted) > 0.25 and ks_statistic(ref, shifted) > 0.5
    mix_ref = pd.Series(["A"] * 50 + ["B"] * 50)
    assert psi_categorical(mix_ref, mix_ref) == pytest.approx(0)
    assert psi_categorical(mix_ref, pd.Series(["A"] * 90 + ["B"] * 10)) > 0.25


def test_range_check_catches_a_scale_error_that_psi_misses():
    ref = rng.lognormal(9, 1, 20000)
    cur = rng.lognormal(9, 1, 20000)
    cur[:1200] *= 100  # 6% of values loaded in cents instead of dollars
    psi, oor = psi_numeric(ref, cur), out_of_range_share(ref, cur)
    assert level(psi, **T["psi"]) == OK  # the inflated values all land in the top bin
    assert level(oor, **T["out_of_range_share"]) in (WARN, ALERT) and oor > 0.03


def test_history_quality_flags_impossible_spikes_but_not_seasonal_peaks():
    dates = pd.date_range("2010-02-05", periods=120, freq="7D")
    base = 1000 + 100 * np.sin(np.arange(120) / 8)
    base[42] *= 3  # a genuine holiday peak (3x)
    corrupted = base.copy()
    corrupted[100] = 1e9
    h = pd.concat([pd.DataFrame({"Store": 1, "Dept": 1, "Date": dates, "Weekly_Sales": base}),
                   pd.DataFrame({"Store": 1, "Dept": 2, "Date": dates, "Weekly_Sales": corrupted})])
    spikes = history_quality(h)["spikes"]
    assert len(spikes) == 1
    assert spikes.iloc[0]["Dept"] == 2 and spikes.iloc[0]["status"] == ALERT


def test_history_quality_detects_series_that_stop_reporting():
    dates = pd.date_range("2012-01-06", periods=10, freq="7D")
    h = pd.DataFrame([{"Store": 1, "Dept": d, "Date": t, "Weekly_Sales": 500.0}
                      for d in range(1, 21) for t in dates if not (d > 15 and t == dates[-1])])
    drop = history_quality(h)["reporting_drop"]
    assert drop.iloc[-1]["status"] == ALERT  # 5 of 20 series (25%) missing in the last week


def _weeks(n, forecast_scale=1.0):
    rows = []
    for i, date in enumerate(pd.date_range("2012-02-03", periods=n, freq="7D")):
        actual = rng.uniform(800, 1200, 200)
        forecast = actual * (1 + rng.normal(0, 0.05, 200)) * (forecast_scale if i >= 6 else 1)
        rows.append(pd.DataFrame({"Date": date, "IsHoliday": False, "actual": actual, "forecast": forecast,
                                  "naive": actual * (1 + rng.normal(0, 0.10, 200)),
                                  "lower": forecast * (1 - 0.064), "upper": forecast * (1 + 0.064)}))  # about 80%
    return pd.concat(rows, ignore_index=True)


def test_performance_stays_ok_when_the_model_beats_the_naive_forecast():
    perf = weekly_performance(_weeks(12))
    assert (perf.status == OK).all() and (perf.skill_ratio.dropna() < 0.95).all()
    assert retraining_trigger(perf) is None


def test_a_lasting_bias_raises_alerts_and_triggers_retraining():
    perf = weekly_performance(_weeks(14, forecast_scale=1.2))  # forecasts 20% too high from week 7
    assert ALERT in set(perf.status)
    trigger = retraining_trigger(perf)
    assert trigger is not None and trigger >= pd.Timestamp("2012-03-16")  # not before the change


def test_batch_run_health_rules():
    ok = {"status": "success", "rows": {"read": 1000, "scored": 1000, "rejected": 0, "fallback": 0},
          "seconds": {"total": 5.0}, "throughput_rows_per_s": {"end_to_end": 20000}}
    assert worst(batch_run_health(ok, 20000).status) == OK
    rejected = {**ok, "rows": {**ok["rows"], "rejected": 80, "scored": 920}}
    assert worst(batch_run_health(rejected).status) == ALERT
    fallback = {**ok, "rows": {**ok["rows"], "fallback": 5}}
    assert worst(batch_run_health(fallback).status) == WARN
    slow = {**ok, "throughput_rows_per_s": {"end_to_end": 5000}}
    assert worst(batch_run_health(slow, 20000).status) == WARN
    assert worst(batch_run_health({"status": "failed"}).status) == ALERT
