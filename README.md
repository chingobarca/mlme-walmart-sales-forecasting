# Mini Production ML System: Walmart Weekly Sales Forecasting

ML Model Engineering (BITS Pilani WILP) · Graded Assignment 1 · Option C: Retail Demand / Sales Forecasting

> Status: **Step 1 – project setup.** Later steps add the data pipeline, models, batch scoring, benchmarks and monitoring.

## Problem in one line

Forecast weekly sales for each Walmart store-department pair, using a strict time-based split and a holiday-weighted error metric, and serve forecasts through a production-style batch scoring pipeline.

## Repository layout

```
mlme-walmart-sales-forecasting/
├── README.md            # this file: setup and run commands
├── requirements.txt     # pinned dependencies
├── data/
│   ├── README.md        # how to download the Kaggle data
│   └── raw/             # the four CSVs go here (not committed)
├── artifacts/           # serialised preprocessing + model files
├── reports/figures/     # charts used in the PDF report
├── src/
│   ├── config.py        # paths and constants
│   ├── check_data.py    # step 1: verify the raw data
│   └── serving/         # batch scoring / API (later steps)
└── tests/               # unit tests (later steps)
```

## Setup

Requires Python 3.10–3.13.

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/mlme-walmart-sales-forecasting.git
cd mlme-walmart-sales-forecasting

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install pinned dependencies
pip install -r requirements.txt

# 4. Download the data (see data/README.md), then verify it
python -m src.check_data
```

## Data

Walmart Recruiting – Store Sales Forecasting (Kaggle). Raw files are not redistributed; see `data/README.md`.
