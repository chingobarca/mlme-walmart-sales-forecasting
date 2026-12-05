# System architecture and inference design

This document describes how the system turns raw data into a saved model, and how that model is served. The training side is covered in `problem_formulation.md` and `model_development.md`; this document focuses on the inference workflow.

## 1. Overview

```mermaid
flowchart LR
    subgraph OFFLINE["Offline: build and evaluate (run when retraining)"]
        RAW[("Raw CSVs<br/>train, test, features, stores")] --> DP["data_pipeline.py<br/>validate, clean, calendar,<br/>year-ago lags, time split,<br/>leakage audit"]
        DP --> TR["train.py<br/>baselines, LightGBM pipeline,<br/>ablations, intervals"]
        DP --> BT["backtest.py<br/>rolling-origin check"]
        TR --> ART[("artifacts/<br/>model.joblib<br/>prediction_intervals.json<br/>model_metadata.json")]
    end

    subgraph SERVE["Inference: decoupled from training code"]
        IN[/"Input CSV<br/>Store, Dept, Date"/] --> CLI["predict_batch.py<br/>batch CLI (primary)"]
        REQ[/"JSON request"/] --> API["app.py<br/>REST API (secondary)<br/>Pydantic schemas"]
        CLI --> VAL["validation.py<br/>data contract"]
        API --> VAL
        VAL --> SVC["service.py: ForecastService<br/>shared feature functions,<br/>model or fallback,<br/>80% intervals"]
        SVC --> OUT[/"forecasts.csv + rejected.csv<br/>run_summary.json + log"/]
        SVC --> RESP[/"JSON response"/]
    end

    ART -- "loaded once,<br/>checksums verified" --> SVC
    HIST[("Sales history and<br/>store master data")] --> SVC
```

**Why batch is the primary path.** Forecasts are needed once per planning cycle for every store-department pair (about 115,000 rows), and nobody waits on a single prediction. A batch job scores the whole file in one vectorised pass and is judged by throughput (rows per second). The REST API reuses the same service for occasional on-demand requests; it adds no separate logic.

## 2. Components

| Component | File | Responsibility |
|---|---|---|
| Batch CLI | `src/serving/predict_batch.py` | Parse arguments, read the input file, call validation and the service, write outputs, log the run, return an exit code |
| REST API | `src/serving/app.py` | `GET /health`, `POST /predict`; request and response schemas enforced by Pydantic |
| Schemas | `src/serving/schemas.py` | The API's input and output contracts |
| Validation | `src/serving/validation.py` | Business rules shared by both entry points; rejects bad rows with a reason instead of failing the whole batch |
| Forecast service | `src/serving/service.py` | Loads and verifies artifacts once; builds features; scores in chunks; applies the fallback and the intervals |
| Shared features | `src/data_pipeline.py` | `add_calendar_features` and `add_sales_lags`: the same functions build features for training and for serving |
| Artifacts | `artifacts/` | The fitted pipeline (preprocessing + model), the interval calibration and the metadata with checksums |

**Decoupling.** Serving needs no training code: it loads `model.joblib`, a complete scikit-learn pipeline whose fitted preprocessing (series statistics, trend, imputer, encoder) travels with the model. The only shared code is the two row-wise feature functions, which is deliberate: using the same functions makes training-serving skew impossible, and a test confirms that serving features and forecasts for Kaggle's `test.csv` are identical to the training pipeline's.

## 3. Data contract

**Input** (CSV for the batch CLI, JSON records for the API):

| Field | Rule | If broken |
|---|---|---|
| `Store` | whole number ≥ 1, present in the store master data | row rejected |
| `Dept` | whole number ≥ 1; a department with no history is allowed | new department: forecast from department-level averages, flagged `new_series` |
| `Date` | valid date, a Friday, 1 to 39 weeks after the last week of known sales | row rejected (reason names the rule and the allowed range) |
| `IsHoliday` | optional; true/false or 1/0 | invalid value: row rejected; disagrees with the holiday calendar: calendar value used, warning logged |
| repeated `Store, Dept, Date` | only the first is kept | later copies rejected |
| missing required column, empty or unreadable file | | whole run stops with exit code 2 |
| extra columns | ignored | listed in the log |

**Output** (one row per valid record):

| Column | Meaning |
|---|---|
| `Id` | record ID, `Store_Dept_Date` |
| `Store`, `Dept`, `Date` | the record |
| `forecast` | forecast weekly sales, USD |
| `lower_80`, `upper_80` | 80% prediction interval (empty for fallback rows) |
| `prediction_source` | `model`, or `fallback` if the heuristic was used |
| `new_series` | the store-department has no sales history |
| `has_year_ago_sales` | the "same week last year" value was available |
| `model_version` | version of the model that produced the forecast |

## 4. Status codes

| Batch CLI exit code | Meaning |
|---|---|
| 0 | success: every row scored by the model |
| 3 | completed with warnings: some rows rejected (see `*_rejected.csv`) or scored by the fallback |
| 2 | input error: file missing or unreadable, no rows, required columns missing, or no valid rows |
| 4 | artifact error: model files missing, unreadable or failing their checksum |
| 1 | unexpected error (full traceback in the log) |

| API response | Meaning |
|---|---|
| 200 | forecasts returned; any rejected records are listed with their position and reason |
| 422 | malformed request (wrong types, unknown fields, empty or oversized list) or every record rejected |
| 503 | service not ready (sales history or store data could not be loaded) |

## 5. Failure modes and fallback

| Failure | Behaviour |
|---|---|
| Model file corrupted or replaced | SHA-256 check fails at load. Batch: stop with exit code 4, so the scheduler alerts and nothing wrong is published. API: start in **degraded** mode (`/health` says so) and serve fallback forecasts |
| Model raises an error while scoring | That chunk of 50,000 rows is scored by the fallback; the run continues, exit code 3 |
| Model returns a non-finite value | That row uses the fallback |
| New store-department pair | Model still scores it, using department-level, then global, averages for the series features |
| No sales from a year ago (young series) | Model handles the missing lag natively; flagged `has_year_ago_sales = false` |
| Bad rows in an otherwise good file | Rejected with a reason; all other rows scored |

**Fallback forecast:** sales in the same week last year; if unavailable, the series' average; then the department's; then the overall average. It needs no model, so it keeps working when the model does not. Fallback rows are marked `prediction_source = fallback` and get no interval, because the interval calibration describes the model's errors, not the heuristic's.

## 6. Logging and run records

Every batch run gets a short run ID that appears on every log line (console and `logs/predict_batch.log`). The run summary (`<output>_run_summary.json`) records the counts (read, scored, rejected, fallback, new series), the reasons for rejection, the time spent in each stage, the throughput in rows per second, and the model version and checksum, so any output file can be traced back to the exact model that produced it. The API logs each request with its status code and latency.
