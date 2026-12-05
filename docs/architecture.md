# System architecture and inference design

This document describes how the system turns raw data into a saved model, and how that model is served. The training side is covered in `problem_formulation.md` and `model_development.md`; this document focuses on the inference workflow.

## 1. Overview

![System architecture](figures/architecture.png)

*Diagram source: `docs/figures/architecture.dot` (Graphviz).*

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
| `Date` | ISO date (`YYYY-MM-DD`), a Friday, 1 to 39 weeks after the last week of known sales; ambiguous forms such as `02/11/2012` are rejected, not guessed | row rejected (reason names the rule and the allowed range) |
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
| Bad rows in an otherwise good file | Rejected with a reason and their line number in the file; all other rows scored |

**Fallback forecast:** sales in the same week last year; if unavailable, the series' average; then the department's; then the overall average. It needs no model, so it keeps working when the model does not. Fallback rows are marked `prediction_source = fallback` and get no interval, because the interval calibration describes the model's errors, not the heuristic's.

## 6. Logging and run records

Every batch run gets a short run ID that appears on every log line (console and `logs/predict_batch.log`). The run summary (`<output>_run_summary.json`) is written for every run, including failed ones (`status: failed`, with the error and exit code), so a scheduler or monitoring job always has a machine-readable result. For completed runs it records the counts (read, scored, rejected, fallback, new series), the reasons for rejection, the time spent in each stage, the throughput in rows per second, and the model version and checksum, so any output file can be traced back to the exact model that produced it. The API logs each request with its status code and latency.

## 7. Performance and robustness

Measured by `python -m src.serving.benchmark` and `python -m src.serving.robustness`; results in `reports/benchmark.md` and `reports/robustness.md`.

* **Throughput:** measured rows per second for batches of 1,000 to 115,064 rows, the time spent in each stage and an end-to-end run of the CLI are in `reports/benchmark.md`, with the hardware they were measured on. A full 39-week forecast for every store and department completes in seconds.
* **Latency:** profiling showed that the year-ago lag lookup originally searched the full 143-week sales history for every request, close to 90% of single-record scoring time. The service now keeps only the 41 weeks a forecast can need and, for small requests, only the requested store-departments' history. The feature function is unchanged and a test confirms identical features; API latency fell about threefold (measured during development).
* **Robustness:** 26 edge cases across missing values, unobserved categories, extreme outliers, malformed inputs and system failures, each run against the real model through the user-facing path and checked against the expected behaviour.
* **Under load:** the API answers one request at a time per server process, so capacity is raised by adding processes (`uvicorn --workers N`). In the API each prediction uses one CPU thread, so several processes can share the cores. The measured effect is in `reports/benchmark.md`.
* **Monitoring:** what is watched in production, the alert thresholds and the retraining policy are in `docs/monitoring.md`.

