"""Tests for the serving layer: validation, batch CLI, fallback and REST API.

Most tests build a tiny model on synthetic data in a temporary folder, so they need
no download. The last test checks training-serving parity on the real data and is
skipped when the data or the trained model is not present.
"""
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.config import ARTIFACT_DIR, PROCESSED_DIR, RAW_FILES, TARGET
from src.intervals import IntervalCalibrator
from src.serving import app as api
from src.serving import predict_batch
from src.serving.service import ForecastService, sha256
from src.serving.validation import InputFileError, validate_records
from src.train import build_model, fit

HISTORY_END = pd.Timestamp("2012-02-24")  # last week of the synthetic history


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    """Synthetic history, store data and a small trained model with valid artifacts."""
    root = tmp_path_factory.mktemp("serving")
    rng = np.random.default_rng(0)
    dates = pd.date_range("2011-01-07", HISTORY_END, freq="7D")
    history = pd.DataFrame([{"Store": s, "Dept": d, "Date": t, TARGET: 1000 * s * d + rng.normal(0, 50)}
                            for s in (1, 2) for d in (1, 2, 3) for t in dates])
    stores = pd.DataFrame({"Store": [1, 2], "Type": ["A", "B"], "Size": [150000, 120000]})
    history.to_csv(root / "history.csv", index=False)
    stores.to_csv(root / "stores.csv", index=False)

    service = ForecastService(history=history, stores=stores)
    train = service.build_features(history.assign(IsHoliday=False)).assign(**{TARGET: history[TARGET]})
    model = fit(build_model(n_trees=30), train)
    artifacts = root / "artifacts"
    artifacts.mkdir()
    joblib.dump(model, artifacts / "model.joblib")
    IntervalCalibrator(n_bins=2).fit(model.predict(train), train[TARGET]).save(artifacts / "prediction_intervals.json")
    meta = {"model_version": "test",
            "artifact": {"file": "model.joblib", "sha256": sha256(artifacts / "model.joblib")},
            "prediction_intervals": {"file": "prediction_intervals.json",
                                     "sha256": sha256(artifacts / "prediction_intervals.json")}}
    (artifacts / "model_metadata.json").write_text(json.dumps(meta))
    return root


def load(root, **kw):
    return ForecastService.load(root / "artifacts", root / "history.csv", root / "stores.csv", **kw)


def cli(root, input_path, output="out/forecasts.csv"):
    return predict_batch.main(["--input", str(input_path), "--output", str(root / output),
                               "--artifacts", str(root / "artifacts"), "--history", str(root / "history.csv"),
                               "--stores", str(root / "stores.csv"), "--log-file", str(root / "test.log")])


# ----------------------------------------------------------------- validation
def test_validation_rejects_bad_rows_with_reasons():
    df = pd.DataFrame({
        "Store": [1, 1, 1, 1, "x", 1, 7, 1],
        "Dept": [1, 1, 1, 1, 1, 1, 1, 1],
        "Date": ["2012-03-02", "2012-03-03", "2012-02-24", "2013-03-01", "2012-03-02", "2012-03-09",
                 "2012-03-02", "2012-03-02"],
        "IsHoliday": [False, False, False, False, False, "maybe", False, True],
    })
    valid, rejected, warnings = validate_records(df, HISTORY_END, known_stores=[1, 2])
    reasons = dict(zip(rejected.position, rejected.reason))
    assert valid.position.tolist() == [0]
    assert "Friday" in reasons[1]
    assert "after the last week of known sales" in reasons[2]
    assert "beyond the supported horizon" in reasons[3]
    assert "whole number" in reasons[4]
    assert "true/false" in reasons[5]
    assert "master data" in reasons[6]
    assert "duplicate" in reasons[7]


def test_validation_corrects_holiday_flag_and_requires_columns():
    df = pd.DataFrame({"Store": [1, 1], "Dept": [1, 1], "Date": ["2012-09-07", "2012-09-14"], "IsHoliday": [0, 1]})
    valid, _, warnings = validate_records(df, HISTORY_END)
    assert valid.IsHoliday.tolist() == [True, False]  # 2012-09-07 is Labor Day week in the calendar
    assert sum(warnings.values()) == 2
    with pytest.raises(InputFileError, match="Date"):
        validate_records(df.drop(columns="Date"), HISTORY_END)


# ------------------------------------------------------------------ batch CLI
def test_batch_cli_scores_file_and_writes_outputs(setup):
    inp = setup / "input_ok.csv"
    pd.DataFrame({"Store": [1, 2, 2], "Dept": [1, 3, 9], "Date": ["2012-03-02", "2012-03-09", "2012-03-09"],
                  "Extra": [1, 2, 3]}).to_csv(inp, index=False)
    assert cli(setup, inp) == predict_batch.EXIT_OK
    out = pd.read_csv(setup / "out/forecasts.csv")
    assert out.Id.tolist() == ["1_1_2012-03-02", "2_3_2012-03-09", "2_9_2012-03-09"]
    assert (out.lower_80 <= out.upper_80).all() and out.forecast.notna().all()
    assert out.new_series.tolist() == [False, False, True]  # Dept 9 has no history: fallback levels
    summary = json.loads((setup / "out/forecasts_run_summary.json").read_text())
    assert summary["status"] == "success" and summary["rows"]["scored"] == 3
    import logging
    open_logs = [h for h in logging.getLogger().handlers if isinstance(h, logging.FileHandler)]
    assert not open_logs  # the CLI released its log file (otherwise Windows locks it)


def test_batch_cli_exit_codes(setup, tmp_path):
    partial = tmp_path / "partial.csv"
    pd.DataFrame({"Store": [1, 1], "Dept": [1, 1], "Date": ["2012-03-02", "2012-03-05"]}).to_csv(partial, index=False)
    assert cli(setup, partial, "out2/f.csv") == predict_batch.EXIT_WARNINGS
    rejected = pd.read_csv(setup / "out2/f_rejected.csv")
    assert rejected.reason.str.contains("Friday").all() and rejected.line_in_file.tolist() == [3]

    no_date = tmp_path / "no_date.csv"
    pd.DataFrame({"Store": [1], "Dept": [1]}).to_csv(no_date, index=False)
    assert cli(setup, no_date, "out3/f.csv") == predict_batch.EXIT_INPUT
    failed = json.loads((setup / "out3/f_run_summary.json").read_text())
    assert failed["status"] == "failed" and failed["exit_code"] == 2 and "Date" in failed["error"]
    assert cli(setup, tmp_path / "missing.csv") == predict_batch.EXIT_INPUT

    tampered = setup.parent / "tampered"
    (tampered / "artifacts").mkdir(parents=True)
    for f in ("history.csv", "stores.csv"):
        (tampered / f).write_bytes((setup / f).read_bytes())
    for f in ("model_metadata.json", "prediction_intervals.json"):
        (tampered / "artifacts" / f).write_bytes((setup / "artifacts" / f).read_bytes())
    (tampered / "artifacts/model.joblib").write_bytes((setup / "artifacts/model.joblib").read_bytes() + b"x")
    assert cli(tampered, partial) == predict_batch.EXIT_ARTIFACT  # checksum mismatch


# ------------------------------------------------------------ fast lag lookup
def test_fast_history_lookup_gives_identical_features(setup):
    from src.data_pipeline import add_calendar_features, add_sales_lags
    service = load(setup)
    records = pd.DataFrame({"Store": [1, 2, 2, 1], "Dept": [1, 3, 9, 2], "IsHoliday": False,
                            "Date": pd.to_datetime(["2012-03-02", "2012-06-01", "2012-03-09", "2012-11-23"])})
    slow = add_sales_lags(add_calendar_features(records.merge(service.stores, on="Store", how="left")), service.history)
    assert service.build_features(records).equals(slow)  # same values, searching far less history


# ------------------------------------------------------------------- fallback
def test_fallback_when_the_model_fails(setup, monkeypatch):
    service = load(setup)

    def broken(_):
        raise RuntimeError("simulated scoring failure")
    monkeypatch.setattr(service.model, "predict", broken)
    records = pd.DataFrame({"Store": [1, 1], "Dept": [1, 9], "Date": pd.to_datetime(["2012-03-02"] * 2),
                            "IsHoliday": [False, False]})
    out, _ = service.predict(records)
    assert (out.prediction_source == "fallback").all() and out.forecast.notna().all()
    assert out.lower_80.isna().all()  # no interval for heuristic forecasts
    hist = service.history
    last_year = hist[(hist.Store == 1) & (hist.Dept == 1) & (hist.Date == "2011-03-04")][TARGET].iloc[0]
    assert out.forecast.iloc[0] == pytest.approx(last_year, abs=0.01)  # same week last year
    assert out.forecast.iloc[1] == pytest.approx(hist[hist.Dept == 9][TARGET].mean() if (hist.Dept == 9).any()
                                                 else hist[TARGET].mean(), abs=0.01)  # unknown dept -> global


# ------------------------------------------------------------------------ API
class StubLoader:
    """Stands in for ForecastService inside the API so it loads the synthetic artifacts."""
    def __init__(self, make):
        self.load = make


def test_api_health_predict_and_error_codes(setup, monkeypatch):
    monkeypatch.setattr(api, "ForecastService", StubLoader(lambda **kw: load(setup, **kw)))
    with TestClient(api.app) as client:
        health = client.get("/health").json()
        assert health["status"] == "ok" and health["forecastable_weeks"][0] == "2012-03-02"
        ok = client.post("/predict", json={"records": [{"Store": 1, "Dept": 1, "Date": "2012-03-02"},
                                                       {"Store": 1, "Dept": 1, "Date": "2012-03-03"}]})
        assert ok.status_code == 200
        body = ok.json()
        assert body["n_forecasts"] == 1 and body["rejected"][0]["position"] == 1
        assert client.post("/predict", json={"records": [{"Store": "abc", "Dept": 1, "Date": "2012-03-02"}]}).status_code == 422
        assert client.post("/predict", json={"records": [{"Store": 1, "Dept": 1, "Date": "2012-03-02", "x": 1}]}).status_code == 422
        assert client.post("/predict", json={"records": []}).status_code == 422
        assert client.post("/predict", json={"records": [{"Store": 1, "Dept": 1, "Date": "2014-01-03"}]}).status_code == 422


def test_api_degraded_mode_serves_fallback(setup, monkeypatch):
    def degraded(**kw):
        service = load(setup)
        service.model, service.intervals = None, None  # as if the model artifacts were unusable
        return service
    monkeypatch.setattr(api, "ForecastService", StubLoader(degraded))
    with TestClient(api.app) as client:
        assert client.get("/health").json()["status"] == "degraded"
        r = client.post("/predict", json={"records": [{"Store": 1, "Dept": 1, "Date": "2012-03-02"}]}).json()
        assert r["forecasts"][0]["prediction_source"] == "fallback" and r["forecasts"][0]["lower_80"] is None


# ------------------------------------------------- parity on the real data
@pytest.mark.skipif(not ((ARTIFACT_DIR / "model.joblib").exists() and (PROCESSED_DIR / "scoring_input.csv").exists()
                         and RAW_FILES["test"].exists()), reason="needs the real data and a trained model")
def test_serving_features_and_forecasts_match_the_training_pipeline():
    service = ForecastService.load()
    raw = pd.read_csv(RAW_FILES["test"])
    valid, rejected, _ = validate_records(raw, service.last_sales_week, service.stores["Store"])
    assert rejected.empty
    serving = service.build_features(valid).sort_values(["Store", "Dept", "Date"]).reset_index(drop=True)
    pipeline = pd.read_csv(PROCESSED_DIR / "scoring_input.csv", parse_dates=["Date"]) \
        .sort_values(["Store", "Dept", "Date"]).reset_index(drop=True)
    assert np.array_equal(service.model.predict(serving), service.model.predict(pipeline))
