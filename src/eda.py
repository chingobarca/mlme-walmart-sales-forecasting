"""Exploratory figures and a data profile for the report.

Run after the data pipeline:
    python -m src.eda

Writes:
    reports/figures/sales_timeline_splits.png   weekly sales with split windows and holidays
    reports/figures/feature_availability.png    when markdowns / CPI exist over time
    reports/data_profile.md                     data-quality facts used in the report
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from src.config import FIGURE_DIR, HOLIDAYS, MARKDOWN_COLS, RAW_FILES, REPORT_DIR, SPLITS, TARGET

SPLIT_COLOURS = {"train": "#d9e6f2", "validation": "#fde2b8", "test": "#d6ecd2"}
HOLIDAY_COLOURS = {"super_bowl": "#6a51a3", "labor_day": "#2b8cbe",
                   "thanksgiving": "#d95f0e", "christmas": "#c51b1b"}


def sales_timeline(train: pd.DataFrame, scoring_dates: pd.Series) -> None:
    weekly = train.groupby("Date")[TARGET].sum() / 1e6
    fig, ax = plt.subplots(figsize=(11, 5.0))
    for name, (start, end) in SPLITS.items():
        ax.axvspan(start - pd.Timedelta(days=3), end + pd.Timedelta(days=3),
                   color=SPLIT_COLOURS[name], label=f"{name} ({start:%b %Y} – {end:%b %Y})")
    ax.axvspan(scoring_dates.min() - pd.Timedelta(days=3), scoring_dates.max(), color="#eeeeee",
               label="scoring: Kaggle test.csv (no labels)")
    ax.plot(weekly.index, weekly.values, color="#1f2d3d", lw=1.4)
    for name, dates in HOLIDAYS.items():
        for i, d in enumerate(pd.to_datetime(dates)):
            if d <= scoring_dates.max():
                ax.axvline(d, color=HOLIDAY_COLOURS[name], lw=0.9, ls="--",
                           label=name.replace("_", " ").title() if i == 0 else None)
    ax.set_ylabel("Total weekly sales (USD million)")
    ax.set_title("Weekly sales across all 45 stores, with the time-based split")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8, ncol=4, frameon=False)
    ax.set_xlim(weekly.index.min() - pd.Timedelta(days=7), scoring_dates.max() + pd.Timedelta(days=7))
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "sales_timeline_splits.png", dpi=160)
    plt.close(fig)


def feature_availability(features: pd.DataFrame) -> None:
    f = features.copy()
    f["markdown_recorded"] = f[MARKDOWN_COLS].notna().any(axis=1)
    f["cpi_present"] = f["CPI"].notna()
    by_date = f.groupby("Date")[["markdown_recorded", "cpi_present"]].mean() * 100
    fig, ax = plt.subplots(figsize=(11, 3.0))
    ax.plot(by_date.index, by_date["markdown_recorded"], color="#d95f0e", lw=1.6,
            label="Stores with any MarkDown value recorded (%)")
    ax.plot(by_date.index, by_date["cpi_present"], color="#2b8cbe", lw=1.6,
            label="Stores with CPI / Unemployment recorded (%)")
    ax.axvline(SPLITS["train"][1], color="#555555", lw=0.8, ls=":")
    ax.text(SPLITS["train"][1], 50, "  end of training split", fontsize=8, color="#555555")
    ax.set_ylim(-5, 105)
    ax.set_ylabel("% of stores")
    ax.set_title("Feature availability over time: markdowns start in Nov 2011, CPI stops in May 2013")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(loc="center left", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "feature_availability.png", dpi=160)
    plt.close(fig)


def data_profile(train, test, features, stores) -> str:
    series_len = train.groupby(["Store", "Dept"]).size()
    train_pairs = set(map(tuple, train[["Store", "Dept"]].drop_duplicates().to_numpy()))
    test_pairs = set(map(tuple, test[["Store", "Dept"]].drop_duplicates().to_numpy()))
    md = features[MARKDOWN_COLS].notna().any(axis=1)
    rows = [
        ("Labelled rows (train.csv)", f"{len(train):,}"),
        ("Store-department series", f"{len(series_len):,} (45 stores x up to 81 departments)"),
        ("Weeks of labelled history", f"{train.Date.nunique()} ({train.Date.min():%d %b %Y} – {train.Date.max():%d %b %Y})"),
        ("Series with full 143-week history", f"{(series_len == 143).sum():,}"),
        ("Series with under 52 weeks of history", f"{(series_len < 52).sum():,}"),
        ("Negative weekly sales rows (returns)", f"{(train[TARGET] < 0).sum():,} ({(train[TARGET] < 0).mean():.2%})"),
        ("Zero weekly sales rows", f"{(train[TARGET] == 0).sum():,}"),
        ("Weekly sales median / mean / max", f"{train[TARGET].median():,.0f} / {train[TARGET].mean():,.0f} / {train[TARGET].max():,.0f}"),
        ("Holiday weeks in labelled data", f"{train.loc[train.IsHoliday, 'Date'].nunique()}"),
        ("MarkDown1–5 missing in features.csv", ", ".join(f"{features[c].isna().mean():.0%}" for c in MARKDOWN_COLS)),
        ("First week with any markdown recorded", f"{features.loc[md, 'Date'].min():%d %b %Y}"),
        ("CPI / Unemployment missing", f"{features.CPI.isna().mean():.1%} of store-weeks, all between "
                                       f"{features.loc[features.CPI.isna(), 'Date'].min():%d %b %Y} and "
                                       f"{features.loc[features.CPI.isna(), 'Date'].max():%d %b %Y}"),
        ("Store-dept pairs in test.csv never seen in train.csv", f"{len(test_pairs - train_pairs)}"),
        ("Store types", ", ".join(f"{t}: {n}" for t, n in stores.Type.value_counts().items())),
    ]
    lines = ["# Data profile", "", "Generated by `python -m src.eda`.", "", "| Fact | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in rows]
    return "\n".join(lines) + "\n"


def run() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(RAW_FILES["train"], parse_dates=["Date"])
    test = pd.read_csv(RAW_FILES["test"], parse_dates=["Date"])
    features = pd.read_csv(RAW_FILES["features"], parse_dates=["Date"])
    stores = pd.read_csv(RAW_FILES["stores"])
    sales_timeline(train, test["Date"])
    feature_availability(features)
    (REPORT_DIR / "data_profile.md").write_text(data_profile(train, test, features, stores), encoding="utf-8")
    print("Wrote figures to", FIGURE_DIR, "and", REPORT_DIR / "data_profile.md")


if __name__ == "__main__":
    run()
