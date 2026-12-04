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
│   ├── raw/             # the four CSVs go here (not committed)
│   └── processed/       # pipeline outputs (generated, not committed)
├── docs/
│   └── problem_formulation.md   # objective, maths, split and leakage design
├── artifacts/           # serialised preprocessing + model files
├── reports/
│   ├── figures/         # charts used in the PDF report
│   ├── data_profile.md  # data-quality facts (generated)
│   ├── split_summary.csv  # rows, weeks and holidays per split (generated)
│   └── leakage_audit.md # executable leakage checks (generated)
├── src/
│   ├── config.py        # paths, constants and split dates
│   ├── check_data.py    # verifies the raw data files and schema
│   ├── data_pipeline.py # ingestion, cleaning, features, time split, leakage audit
│   ├── preprocessing.py # fitted transformers (fit on training split only)
│   ├── eda.py           # figures and data profile for the report
│   └── serving/         # batch scoring entry point (step 4)
└── tests/
    └── test_data_pipeline.py    # unit tests (synthetic data, no download needed)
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

## Run the pipeline

```bash
python -m src.data_pipeline   # build features, split by time, run the leakage audit
python -m src.eda             # figures and data profile for the report
pytest -q                     # unit tests
```

Expected: the pipeline logs 11 `PASS` lines and 1 `WARN` (a disclosed limitation), and the tests report `7 passed`. The pipeline stops with an error if any leakage check fails. Resulting split:

| Split | Dates | Weeks | Rows | Holiday weeks |
|---|---|---|---|---|
| Train | 5 Feb 2010 – 28 Oct 2011 | 91 | 267,184 | 6 |
| Validation | 4 Nov 2011 – 27 Jan 2012 | 13 | 38,798 | 2 |
| Test | 3 Feb 2012 – 26 Oct 2012 | 39 | 115,588 | 2 |
| Scoring (Kaggle test.csv) | 2 Nov 2012 – 26 Jul 2013 | 39 | 115,064 | 3 |

See `docs/problem_formulation.md` for the reasoning and `reports/leakage_audit.md` for the 11 automated checks and 1 disclosed limitation.

## Data

Walmart Recruiting – Store Sales Forecasting (Kaggle). The raw files are not redistributed in this repository, in line with the competition rules; see `data/README.md` for download steps.
