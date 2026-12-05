# Mini Production ML System: Walmart Weekly Sales Forecasting

ML Model Engineering · Graded Assignment 1 · Option C: Retail Demand / Sales Forecasting

Repository: https://github.com/chingobarca/mlme-walmart-sales-forecasting

## Problem in one line

Forecast weekly sales for each Walmart store-department pair, using a strict time-based split and a holiday-weighted error metric, and serve forecasts through a production-style batch scoring pipeline.

## Project roadmap

| Step | Scope | Status |
|---|---|---|
| 1 | Project setup: structure, pinned environment, data check | Done |
| 2 | Problem formulation, data pipeline, time-based split, leakage audit | Done |
| 3 | Baselines, LightGBM model, prediction intervals, rolling backtest, saved artifacts | Done |
| 4 | Batch scoring CLI and REST API: validation, logging, error codes, fallback | Done |
| 5 | Throughput and latency benchmark, robustness evaluation | Done |
| 6 | Monitoring blueprint and checks: data quality, drift, performance, system health; API load test | Done |
| 7 | Final report and repository polish | Planned |

## Repository layout

The layout follows the assignment's recommended structure (`data/`, `artifacts/`, `src/`, `serving/`, `tests/`), with `docs/` and `reports/` added for the design documents and generated evidence.

```
mlme-walmart-sales-forecasting/
├── README.md            # this file: setup, run commands, curl and batch examples
├── requirements.txt     # pinned dependencies
├── data/
│   ├── README.md        # how to download the Kaggle data
│   ├── raw/             # the four CSVs go here (not committed)
│   └── processed/       # pipeline outputs (generated, not committed)
├── artifacts/
│   ├── model.joblib             # fitted preprocessing + LightGBM pipeline (one file)
│   ├── prediction_intervals.json  # calibration for the 80% prediction intervals
│   └── model_metadata.json      # version, training window, metrics, library versions, SHA-256
├── src/
│   ├── data_pipeline.py # ingestion, cleaning, features, leak-free time split, leakage audit
│   ├── train.py         # baselines, model training, tree selection, evaluation, artifact export
│   ├── evaluate.py      # metric calculations: WMAE, MAE, WAPE, bias, segment breakdowns
│   ├── config.py        # paths, constants, split dates, monitoring thresholds
│   ├── check_data.py    # verifies the raw data files and schema
│   ├── preprocessing.py # fitted transformers (fit on the training split only)
│   ├── eda.py           # figures and data profile for the report
│   ├── intervals.py     # 80% prediction intervals from past forecast errors
│   ├── backtest.py      # rolling-origin backtest (four expanding-window folds)
│   └── monitoring/
│       ├── checks.py    # PSI, KS, range, data-quality, performance and run-health checks
│       └── report.py    # applies the checks to the real system and simulated incidents
├── serving/
│   ├── app.py           # REST API: /health, /predict (FastAPI)
│   ├── predict_batch.py # batch scoring CLI (primary inference path)
│   ├── schemas.py       # Pydantic request and response schemas
│   ├── benchmark.py     # throughput, latency percentiles and load test
│   ├── service.py       # loads artifacts once; features, model, fallback, intervals
│   ├── validation.py    # input data contract shared by CLI and API
│   └── robustness.py    # edge-case evaluation against the real model
├── tests/
│   ├── test_data_pipeline.py    # pipeline and leakage tests (synthetic data, no download needed)
│   ├── test_model.py            # metric, model, baseline and interval tests (synthetic data)
│   ├── test_serving.py          # schemas, validation, CLI exit codes, fallback, API, training-serving parity
│   └── test_monitoring.py       # drift metrics, data-quality, performance and run-health rules
├── docs/
│   ├── problem_formulation.md   # objective, maths, split and leakage design
│   ├── model_development.md     # baselines, model choice, metrics, evaluation protocol
│   ├── architecture.md          # system diagram, data contract, status codes, fallback
│   ├── monitoring.md            # monitoring blueprint: signals, thresholds, alerts, retraining
│   └── figures/architecture.png # architecture diagram (source: architecture.dot)
├── reports/                     # generated evidence (every number in the docs comes from here)
│   ├── figures/                 # charts used in the PDF report
│   ├── data_profile.md, split_summary.csv, leakage_audit.md     # data and split (src.data_pipeline, src.eda)
│   ├── model_report.md, metrics.json                           # model evaluation (src.train)
│   ├── backtest.md, backtest.json                              # rolling-origin backtest (src.backtest)
│   ├── benchmark.md, benchmark.json                            # profiling (serving.benchmark)
│   ├── robustness.md, robustness.json                          # 26 edge cases (serving.robustness)
│   └── monitoring.md, monitoring.json                          # monitoring checks (src.monitoring.report)
├── pytest.ini           # test settings (test folder, warning filter)
└── .gitignore           # keeps data, environments, outputs and caches out of Git
```

## Setup

Requires Python 3.10 or newer (tested on Python 3.12 on Windows and Python 3.13 on Linux).

```bash
# 1. Clone the repository
git clone https://github.com/chingobarca/mlme-walmart-sales-forecasting.git
cd mlme-walmart-sales-forecasting

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux

# 3. Install pinned dependencies (into the activated environment)
python -m pip install -r requirements.txt

# 4. Download the data (see data/README.md), then verify it
python -m src.check_data
```

Windows PowerShell note: if activation fails with "running scripts is disabled on this system", run
`Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once, or use Command Prompt instead.

Expected output of the data check:

```
[OK] train      421,570 rows  5 columns  2010-02-05 to 2012-10-26
[OK] test       115,064 rows  4 columns  2012-11-02 to 2013-07-26
[OK] features     8,190 rows  12 columns  2010-02-05 to 2013-07-26
[OK] stores          45 rows  3 columns
All files present and valid.
```

## Run the pipeline

```bash
python -m src.data_pipeline   # build features, split by time, run the leakage audit
python -m src.eda             # figures and data profile for the report
python -m src.train           # baselines, model, intervals, saved artifacts (about 6 minutes)
python -m src.backtest        # rolling-origin backtest over four origins (about 2 minutes)
pytest -q                     # unit tests
```

Expected: the pipeline logs 12 `PASS` lines, training ends with `Test WMAE: model 1632 vs seasonal naive 1813`, the backtest ends with `Model beats seasonal naive in 4 of 4 folds`, and the tests report `28 passed`. LightGBM uses parallel threads, so the last digit of some validation numbers can differ slightly between computers; the committed reports come from the run that produced the committed model. The pipeline stops with an error if any leakage check fails. Resulting split:

| Split | Dates | Weeks | Rows | Holiday weeks |
|---|---|---|---|---|
| Train | 5 Feb 2010 – 28 Oct 2011 | 91 | 267,184 | 6 |
| Validation | 4 Nov 2011 – 27 Jan 2012 | 13 | 38,798 | 2 |
| Test | 3 Feb 2012 – 26 Oct 2012 | 39 | 115,588 | 2 |
| Scoring (Kaggle test.csv) | 2 Nov 2012 – 26 Jul 2013 | 39 | 115,064 | 3 |

See `docs/problem_formulation.md` for the reasoning and `reports/leakage_audit.md` for the 12 automated checks.

## Results

Forecast accuracy on the test window (39 untouched weeks):

| Model | WMAE | WAPE |
|---|---|---|
| **LightGBM (holiday-weighted)** | **1,632** | **10.23%** |
| Seasonal naive (same week last year) | 1,813 | 11.44% |
| Series mean (store-department average) | 2,633 | 16.31% |

* LightGBM lowers the business-weighted error by 10.0% against the strongest baseline.
* Its 80% prediction intervals contain 83.0% of actual test sales.
* A rolling-origin backtest over four time origins confirms the gain: the model beats the baseline in all four folds.

Details, ablations, segment errors and interval checks are in `reports/model_report.md`, the backtest in `reports/backtest.md`, and the design choices in `docs/model_development.md`.

Operational results, measured on the development laptop (16 logical CPUs, Windows 11; details in `reports/benchmark.md`, `reports/robustness.md` and `reports/monitoring.md`):

| Measure | Result |
|---|---|
| Batch scoring of all 115,064 rows, end to end (median of 3) | 4.2 s |
| API latency, 1 record per request | p50 36 ms, p95 39 ms, p99 42 ms |
| API under load, 16 concurrent clients | 15 requests/s with 1 server process, 41 with 4 (p95 1,278 ms → 378 ms) |
| Robustness edge cases behaving as expected | 26 of 26 |
| Simulated incidents caught by monitoring | 5 of 5 incident types (7 scenarios, including three kinds of failed batch run) |

## Score new data (batch CLI)

The primary inference path scores a whole file of store-department-weeks with the committed model (no retraining needed; only the raw data must be downloaded). Kaggle's `test.csv` (39 unseen weeks, no sales) is the example input:

```bash
python -m serving.predict_batch --input data/raw/test.csv --output outputs/forecasts.csv
```

It loads the model once (checking the artifact checksums), validates every row, scores the valid ones in one vectorised pass and writes:

| File | Content |
|---|---|
| `outputs/forecasts.csv` | one row per record: `Id`, forecast, 80% interval, prediction source and flags |
| `outputs/forecasts_rejected.csv` | rows that failed validation, with their line number in the input file and the reason (only if any) |
| `outputs/forecasts_run_summary.json` | run ID, status, row counts, time per stage, rows per second, model version and checksum (written for failed runs too) |
| `logs/predict_batch.log` | the run log |

Example output:

```
Id,Store,Dept,Date,forecast,lower_80,upper_80,prediction_source,new_series,has_year_ago_sales,model_version
1_1_2012-11-02,1,1,2012-11-02,38955.39,35451.81,44327.11,model,False,True,20261205
1_1_2012-11-09,1,1,2012-11-09,20745.57,18402.65,24775.48,model,False,True,20261205
```

Exit codes: `0` success, `3` completed with rejected or fallback rows, `2` input error, `4` model artifact error, `1` unexpected error. The input contract, fallback behaviour and architecture diagram are in `docs/architecture.md`.

![System architecture](docs/figures/architecture.png)

## Serve on demand (REST API, optional)

The same model and validation are also available over HTTP:

```bash
uvicorn serving.app:app --port 8000
```

Interactive documentation: http://127.0.0.1:8000/docs. Example request from a second terminal (macOS / Linux):

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"records": [{"Store": 1, "Dept": 1, "Date": "2012-11-02"}]}'
```

Windows PowerShell:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" `
  -Body '{"records": [{"Store": 1, "Dept": 1, "Date": "2012-11-02"}]}' | ConvertTo-Json -Depth 5
```

`GET /health` reports whether the model is loaded and which weeks can be forecast. Malformed requests return `422` with the reason.

## Measure performance and robustness

```bash
python -m serving.benchmark     # batch throughput, API latency and load test (about 3 minutes)
python -m serving.benchmark --report-only   # rebuild the report from the saved measurements
python -m serving.robustness    # 26 edge cases against the real model (about 30 seconds)
```

* `reports/benchmark.md`: batch throughput in rows per second for batches of 1,000 to 115,064 rows (median and range over repeated runs, time per stage), the end-to-end CLI run, `POST /predict` latency percentiles (p50, p95, p99) from a real local server, and latency and capacity under 1 to 16 concurrent clients with one and several server processes. Numbers depend on the machine; the hardware is recorded with them.
* `reports/robustness.md`: how the system handles missing values, unobserved categories, extreme numeric outliers, malformed inputs and system failures, as expected versus observed behaviour for each case. The script exits with code 1 if any case misbehaves.

## Monitor

```bash
python -m src.monitoring.report     # checks on the real system and five simulated incidents (about 1-3 minutes)
```

`docs/monitoring.md` is the monitoring blueprint:
* what is measured, in four layers: data quality, data drift, concept drift and system health
* the warning and alert thresholds, with the reasoning behind each
* the response to each alert, and the retraining, promotion and rollback policy

`reports/monitoring.md` applies the checks to the real system (input and forecast drift against the same weeks last year, every week of sales history, a week-by-week replay of the test window, and a real batch run) and to five simulated incidents, showing which check catches each one and when.

## Data

Walmart Recruiting – Store Sales Forecasting (Kaggle). The raw files are not redistributed in this repository, in line with the competition rules; see `data/README.md` for download steps.
