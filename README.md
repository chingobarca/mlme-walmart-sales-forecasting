# Mini Production ML System: Walmart Weekly Sales Forecasting

ML Model Engineering · Graded Assignment 1 · Option C: Retail Demand / Sales Forecasting

Repository: https://github.com/chingobarca/mlme-walmart-sales-forecasting

## Problem in one line

Forecast weekly sales for each Walmart store-department pair, using a strict time-based split and a holiday-weighted error metric, and serve forecasts through a production-style batch scoring pipeline.

## Project roadmap

| Step | Scope | Status |
|---|---|---|
| 1 | Project setup: structure, pinned environment, data check | Done |
| 2 | Problem formulation, data pipeline, time-based split, leakage audit | Planned |
| 3 | Baselines, LightGBM model, evaluation, saved artifacts | Planned |
| 4 | Batch scoring CLI with input validation and logging | Planned |
| 5 | Throughput benchmark, edge-case tests, fallback logic | Planned |
| 6 | Monitoring blueprint: drift, system metrics, retraining triggers | Planned |
| 7 | Final report and repository polish | Planned |

## Repository layout

```
mlme-walmart-sales-forecasting/
├── README.md            # this file: setup and run commands
├── requirements.txt     # pinned dependencies
├── .gitignore           # keeps data, environments and caches out of Git
├── data/
│   ├── README.md        # how to download the Kaggle data
│   └── raw/             # the four CSVs go here (not committed)
├── artifacts/           # serialised preprocessing + model files
├── reports/figures/     # charts used in the PDF report
├── src/
│   ├── config.py        # paths and constants
│   ├── check_data.py    # verifies the raw data files and schema
│   └── serving/         # batch scoring entry point (step 4)
└── tests/               # unit tests (step 5)
```

## Setup

Requires Python 3.10 or newer (developed and tested on Python 3.13).

```bash
# 1. Clone the repository
git clone https://github.com/chingobarca/mlme-walmart-sales-forecasting.git
cd mlme-walmart-sales-forecasting

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux

# 3. Install pinned dependencies
pip install -r requirements.txt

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

## Data

Walmart Recruiting – Store Sales Forecasting (Kaggle). The raw files are not redistributed in this repository, in line with the competition rules; see `data/README.md` for download steps.
