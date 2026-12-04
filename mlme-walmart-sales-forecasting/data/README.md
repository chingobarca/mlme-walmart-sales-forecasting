# Data

This project uses the **Walmart Recruiting – Store Sales Forecasting** dataset from Kaggle:
https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting/data

The competition rules do not allow the raw files to be re-published, so they are **not** stored in this repository.

## How to get the data

1. Sign in to Kaggle, open the link above and accept the competition rules.
2. Download `train.csv`, `test.csv`, `features.csv` and `stores.csv`
   (in some downloads they arrive as `.csv.zip`; unzip them).
3. Place the four CSV files in `data/raw/`:

```
data/raw/train.csv
data/raw/test.csv
data/raw/features.csv
data/raw/stores.csv
```

4. Check them with:

```
python -m src.check_data
```

## What the files contain

| File | Rows | Columns |
|---|---|---|
| train.csv | 421,570 | Store, Dept, Date, Weekly_Sales, IsHoliday |
| test.csv | 115,064 | Store, Dept, Date, IsHoliday (no sales: used as unseen input for batch scoring) |
| features.csv | 8,190 | Store, Date, Temperature, Fuel_Price, MarkDown1–5, CPI, Unemployment, IsHoliday |
| stores.csv | 45 | Store, Type, Size |
