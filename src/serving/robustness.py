"""Robustness evaluation: how the inference system handles bad and unusual inputs.

Run from the repository root (about 30 seconds; needs the data and the trained model):
    python -m src.serving.robustness

Each case feeds a deliberately difficult input to the REAL model through the path a
user would take (batch CLI, scoring service or REST API), records what happened, and
checks it against the expected behaviour. Categories follow the assignment brief:
missing values, unobserved categories, extreme numeric outliers, malformed inputs;
plus system failures (corrupted model, model error, degraded API).

Outputs
    reports/robustness.md, reports/robustness.json
The script exits with code 1 if any case does not behave as expected.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.config import ARTIFACT_DIR, RAW_FILES, REPORT_DIR, TARGET
from src.serving import app as api
from src.serving import predict_batch
from src.serving.service import ForecastService
from src.serving.validation import validate_records

CASES: list[tuple[str, str, str, callable]] = []  # (category, case, expected, function)
MISSING, UNSEEN, OUTLIER, MALFORMED, FAILURE = ("Missing values", "Unobserved categories",
                                               "Extreme numeric outliers", "Malformed inputs", "System failures")


def case(category: str, name: str, expected: str):
    def register(fn):
        CASES.append((category, name, expected, fn))
        return fn
    return register


class Ctx:
    """Shared state: the real service, the real scoring file, a temp folder."""
    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.service = ForecastService.load()
        self.test = pd.read_csv(RAW_FILES["test"])
        self.good = self.test.head(3)  # three valid rows to mix with bad ones
        self.max_train_sales = float(self.service.history[TARGET].max())

    def cli(self, df_or_bytes, name: str, artifacts: Path = ARTIFACT_DIR) -> tuple[int, Path]:
        path = self.tmp / f"{name}.csv"
        if isinstance(df_or_bytes, bytes):
            path.write_bytes(df_or_bytes)
        else:
            df_or_bytes.to_csv(path, index=False)
        out = self.tmp / "out" / f"{name}.csv"
        with contextlib.redirect_stdout(io.StringIO()):  # keep the CLI's console log out of this report
            code = predict_batch.main(["--input", str(path), "--output", str(out), "--artifacts", str(artifacts),
                                       "--log-file", str(self.tmp / "cli.log")])
        return code, out

    def rejected(self, out: Path) -> pd.DataFrame:
        path = out.with_name(out.stem + "_rejected.csv")
        return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["reason"])

    def score(self, records: pd.DataFrame, service: ForecastService | None = None) -> pd.DataFrame:
        service = service or self.service
        valid, _, _ = validate_records(records, service.last_sales_week, service.stores["Store"])
        return service.predict(valid)[0]

    def variant(self, history: pd.DataFrame | None = None, stores: pd.DataFrame | None = None) -> ForecastService:
        """A copy of the service with modified sales history or store master data."""
        s = copy.copy(self.service)
        if history is not None:
            s.history = history
            s._index_lag_history()
        if stores is not None:
            s.stores = stores
        return s


def rows(*records) -> pd.DataFrame:
    return pd.DataFrame(records, columns=["Store", "Dept", "Date"])


def reason_of(rejected: pd.DataFrame) -> str:
    return "; ".join(sorted(set(rejected["reason"]))) if len(rejected) else "none"


# ============================================================== missing values
@case(MISSING, "Empty Date cell", "Row rejected with a reason; other rows still scored (exit 3)")
def _(c):
    code, out = c.cli(pd.concat([c.good, rows((1, 1, None))]), "missing_date")
    rej = c.rejected(out)
    scored = len(pd.read_csv(out))
    return f"exit {code}; {scored} scored; rejected: {reason_of(rej)}", code == 3 and scored == 3 and len(rej) == 1


@case(MISSING, "Empty Store cell", "Row rejected with a reason; other rows still scored")
def _(c):
    code, out = c.cli(pd.concat([c.good, rows((None, 1, "2012-11-02"))]), "missing_store")
    rej = c.rejected(out)
    return f"exit {code}; rejected: {reason_of(rej)}", code == 3 and reason_of(rej) == "Store is missing"


@case(MISSING, "IsHoliday column absent", "Holiday flag taken from the holiday calendar; all rows scored")
def _(c):
    df = c.test[c.test.Date.isin(["2012-11-16", "2012-11-23"])].drop(columns="IsHoliday")
    out = c.score(df)
    flagged = sorted(set(pd.to_datetime(out.Date[c.service.build_features(
        validate_records(df, c.service.last_sales_week)[0])["IsHoliday"].astype(bool).to_numpy()]).dt.date.astype(str)))
    return f"{len(out):,} of {len(df):,} scored; weeks flagged as holiday: {', '.join(flagged)}", \
        len(out) == len(df) and flagged == ["2012-11-23"]


@case(MISSING, "No sales a year earlier (young series)", "Model scores them (missing lag handled natively); "
      "flagged has_year_ago_sales = false")
def _(c):
    out = c.score(c.test)
    young = out[~out.has_year_ago_sales & ~out.new_series]
    ok = len(young) > 0 and young.forecast.notna().all() and (young.prediction_source == "model").all()
    return f"{len(young):,} rows without year-ago sales, all scored by the model with finite forecasts", ok


@case(MISSING, "Store size missing in store master data", "Size imputed with the training median; forecast finite")
def _(c):
    stores = c.service.stores.copy()
    stores.loc[stores.Store == 1, "Size"] = np.nan
    before = c.score(rows((1, 1, "2012-11-09")))
    after = c.score(rows((1, 1, "2012-11-09")), c.variant(stores=stores))
    return f"forecast {before.forecast[0]:,.0f} with size, {after.forecast[0]:,.0f} with size imputed", \
        np.isfinite(after.forecast[0]) and after.prediction_source[0] == "model"


# ======================================================= unobserved categories
@case(UNSEEN, "New department in a known store (Kaggle test has 11 such pairs)",
      "Scored by the model using department-level averages; flagged new_series; interval given")
def _(c):
    out = c.score(c.test)
    new = out[out.new_series]
    ok = len(new) > 0 and new.forecast.notna().all() and new.lower_80.notna().all()
    pairs = new[["Store", "Dept"]].drop_duplicates().shape[0]
    return f"{len(new)} rows from {pairs} new pairs scored, all with forecast and interval", ok


@case(UNSEEN, "Department never seen in any store (Dept 999)", "Scored using the global average level; flagged new_series")
def _(c):
    out = c.score(rows((1, 999, "2012-11-09")))
    return f"forecast {out.forecast[0]:,.0f}, new_series = {bool(out.new_series[0])}", \
        np.isfinite(out.forecast[0]) and bool(out.new_series[0])


@case(UNSEEN, "Store not in the store master data (Store 46)", "Row rejected: store attributes unknown")
def _(c):
    code, out = c.cli(pd.concat([c.good, rows((46, 1, "2012-11-02"))]), "unknown_store")
    rej = c.rejected(out)
    return f"exit {code}; rejected: {reason_of(rej)}", code == 3 and "master data" in reason_of(rej)


@case(UNSEEN, "Store type never seen in training (Type 'D')", "Unknown category ignored by the encoder; forecast finite")
def _(c):
    stores = c.service.stores.copy()
    stores.loc[stores.Store == 1, "Type"] = "D"
    out = c.score(rows((1, 1, "2012-11-09")), c.variant(stores=stores))
    return f"forecast {out.forecast[0]:,.0f}", np.isfinite(out.forecast[0])


# ===================================================== extreme numeric outliers
@case(OUTLIER, "Huge store number (10^12)", "Row rejected (not a real store); no overflow or crash")
def _(c):
    code, out = c.cli(pd.concat([c.good, rows((10 ** 12, 1, "2012-11-02"))]), "huge_store")
    return f"exit {code}; rejected: {reason_of(c.rejected(out))}", code == 3


@case(OUTLIER, "Negative, zero and fractional Dept (-5, 0, 1.5)", "All three rows rejected with a reason")
def _(c):
    code, out = c.cli(pd.concat([c.good, rows((1, -5, "2012-11-02"), (1, 0, "2012-11-02"), (1, 1.5, "2012-11-02"))]),
                      "bad_dept")
    rej = c.rejected(out)
    return f"exit {code}; {len(rej)} rejected: {reason_of(rej)}", code == 3 and len(rej) == 3


@case(OUTLIER, "Sales spike of $1 billion in last year's history",
      "Forecast stays within the range of sales seen in training (trees cannot extrapolate)")
def _(c):
    hist = c.service.history.copy()
    hist.loc[(hist.Store == 1) & (hist.Dept == 1) & (hist.Date == "2011-11-11"), TARGET] = 1e9
    normal = c.score(rows((1, 1, "2012-11-09")))
    spiked = c.score(rows((1, 1, "2012-11-09")), c.variant(history=hist))
    f = spiked.forecast[0]
    return (f"forecast {normal.forecast[0]:,.0f} normally, {f:,.0f} with the spike "
            f"(training maximum {c.max_train_sales:,.0f})"), np.isfinite(f) and f <= c.max_train_sales


@case(OUTLIER, "Store size of 10^12 square feet", "Forecast finite and within the training range")
def _(c):
    stores = c.service.stores.copy()
    stores.loc[stores.Store == 1, "Size"] = 1e12
    out = c.score(rows((1, 1, "2012-11-09")), c.variant(stores=stores))
    f = out.forecast[0]
    return f"forecast {f:,.0f}", np.isfinite(f) and f <= c.max_train_sales


# ============================================================ malformed inputs
@case(MALFORMED, "Empty file (0 bytes)", "Run stops with exit 2 and a failure summary")
def _(c):
    code, out = c.cli(b"", "empty")
    summary = json.loads(out.with_name(out.stem + "_run_summary.json").read_text())
    return f"exit {code}; summary status '{summary['status']}': {summary['error']}", code == 2 and summary["status"] == "failed"


@case(MALFORMED, "Header only, no rows", "Exit 2: input has no rows")
def _(c):
    code, _ = c.cli(b"Store,Dept,Date\n", "header_only")
    return f"exit {code}", code == 2


@case(MALFORMED, "Semicolon-separated file", "Exit 2: required columns missing")
def _(c):
    code, out = c.cli(b"Store;Dept;Date\n1;1;2012-11-02\n", "semicolon")
    error = json.loads(out.with_name(out.stem + "_run_summary.json").read_text())["error"]
    return f"exit {code}: {error}", code == 2 and "missing" in error


@case(MALFORMED, "Binary garbage instead of CSV", "Exit 2: not a readable CSV (no crash)")
def _(c):
    code, _ = c.cli(bytes(np.random.default_rng(0).integers(0, 256, 2000, dtype=np.uint8)), "garbage")
    return f"exit {code}", code == 2


@case(MALFORMED, "Text in a number field (Store = 'abc')", "Row rejected with a reason")
def _(c):
    code, out = c.cli(pd.concat([c.good, rows(("abc", 1, "2012-11-02"))]), "text_store")
    return f"exit {code}; rejected: {reason_of(c.rejected(out))}", code == 3


@case(MALFORMED, "Ambiguous date format (02/11/2012)", "Row rejected, not guessed as 11 Feb or 2 Nov")
def _(c):
    code, out = c.cli(pd.concat([c.good, rows((1, 1, "02/11/2012"))]), "ambiguous_date")
    rej = c.rejected(out)
    return f"exit {code}; rejected: {reason_of(rej)}", code == 3 and "YYYY-MM-DD" in reason_of(rej)


@case(MALFORMED, "Dates that are not Fridays, in the past, or beyond 39 weeks",
      "Each row rejected with its own reason")
def _(c):
    code, out = c.cli(pd.concat([c.good, rows((1, 1, "2012-11-03"), (1, 1, "2012-10-26"), (1, 1, "2013-08-02"))]),
                      "bad_dates")
    rej = c.rejected(out)
    return f"exit {code}; {len(rej)} rejected: {reason_of(rej)}", code == 3 and len(rej) == 3 and len(set(rej.reason)) == 3


@case(MALFORMED, "Duplicate rows", "First copy scored, repeats rejected")
def _(c):
    code, out = c.cli(pd.concat([c.good, c.good.head(1), c.good.head(1)]), "duplicates")
    rej = c.rejected(out)
    return f"exit {code}; {len(pd.read_csv(out))} scored, {len(rej)} rejected as duplicates", code == 3 and len(rej) == 2


@case(MALFORMED, "Extra unexpected columns", "Ignored (listed in the log); all rows scored, exit 0")
def _(c):
    code, out = c.cli(c.good.assign(Comment="x", Weekly_Sales=1), "extra_cols")
    return f"exit {code}; {len(pd.read_csv(out))} scored", code == 0


@case(MALFORMED, "API: broken JSON, wrong types, unknown field, empty or oversized list",
      "Each request refused with 422 and a reason; service keeps running")
def _(c):
    bad = [b'{"records": [', {"records": [{"Store": "abc", "Dept": 1, "Date": "2012-11-02"}]},
           {"records": [{"Store": 1, "Dept": 1, "Date": "2012-11-02", "Price": 3}]}, {"records": []},
           {"records": [{"Store": 1, "Dept": 1, "Date": "2012-11-02"}] * 5001},
           {"records": [{"Store": 1, "Dept": 1, "Date": "2012-11-03"}]}]
    with TestClient(api.app) as client:
        codes = [client.post("/predict", content=b, headers={"Content-Type": "application/json"}).status_code
                 if isinstance(b, bytes) else client.post("/predict", json=b).status_code for b in bad]
        still_ok = client.post("/predict", json={"records": [{"Store": 1, "Dept": 1, "Date": "2012-11-02"}]}).status_code
    return f"status codes {codes}; next valid request {still_ok}", all(x == 422 for x in codes) and still_ok == 200


# ============================================================= system failures
@case(FAILURE, "Model file corrupted (one byte changed)", "Checksum check refuses to load it; exit 4; no forecasts written")
def _(c):
    broken = c.tmp / "broken_artifacts"
    shutil.copytree(ARTIFACT_DIR, broken)
    data = bytearray((broken / "model.joblib").read_bytes())
    data[len(data) // 2] ^= 0xFF
    (broken / "model.joblib").write_bytes(bytes(data))
    code, out = c.cli(c.good, "corrupt_model", artifacts=broken)
    return f"exit {code}; forecasts file written: {out.exists()}", code == 4 and not out.exists()


@case(FAILURE, "Model raises an error while scoring", "Every row gets the fallback forecast, marked 'fallback', no interval")
def _(c):
    s = copy.copy(c.service)
    s.model = copy.copy(c.service.model)

    def broken(_):
        raise RuntimeError("simulated failure")
    s.model.predict = broken
    out = c.score(c.test.head(1000), s)
    ok = (out.prediction_source == "fallback").all() and out.forecast.notna().all() and out.lower_80.isna().all()
    return f"{len(out):,} rows, all fallback with finite forecasts", ok


@case(FAILURE, "API started with unusable model artifacts", "/health reports 'degraded'; /predict still answers with fallback forecasts")
def _(c):
    def degraded(**_):
        s = copy.copy(c.service)
        s.model, s.intervals = None, None
        return s
    original = api.ForecastService
    api.ForecastService = type("Loader", (), {"load": staticmethod(degraded)})
    try:
        with TestClient(api.app) as client:
            status = client.get("/health").json()["status"]
            source = client.post("/predict", json={"records": [{"Store": 1, "Dept": 1, "Date": "2012-11-02"}]}
                                 ).json()["forecasts"][0]["prediction_source"]
    finally:
        api.ForecastService = original
    return f"health '{status}', prediction_source '{source}'", status == "degraded" and source == "fallback"


# ==================================================================== runner
def run() -> int:
    results = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        ctx = Ctx(Path(tmp))
        for category, name, expected, fn in CASES:
            try:
                observed, passed = fn(ctx)
            except Exception as exc:  # a crash is itself a failed case
                observed, passed = f"crashed: {exc!r}", False
            results.append({"category": category, "case": name, "expected": expected,
                            "observed": observed, "passed": bool(passed)})
            print(f"  [{'PASS' if passed else 'FAIL'}] {category}: {name}", flush=True)
    write_report(results)
    n_pass = sum(r["passed"] for r in results)
    print(f"{n_pass} of {len(results)} cases behave as expected. Report: reports/robustness.md")
    return 0 if n_pass == len(results) else 1


def write_report(results: list[dict]) -> None:
    n_pass = sum(r["passed"] for r in results)
    lines = ["# Robustness evaluation", "",
             "Generated by `python -m src.serving.robustness`. Each case sends a deliberately difficult input to the "
             "real model through the path a user would take (batch CLI, scoring service or REST API) and checks "
             "the observed behaviour against the expected one.", "",
             f"**Result: {n_pass} of {len(results)} cases behave as expected.**", ""]
    for category in dict.fromkeys(r["category"] for r in results):
        lines += [f"## {category}", "", "| Case | Expected behaviour | Observed | Result |", "|---|---|---|---|"]
        for r in (r for r in results if r["category"] == category):
            observed = r["observed"].replace("|", "/")
            lines.append(f"| {r['case']} | {r['expected']} | {observed} | {'PASS' if r['passed'] else '**FAIL**'} |")
        lines.append("")
    lines += ["## Design principles behind these results", "",
              "* **Reject what cannot be trusted, score everything else.** A bad row never stops a batch; it is "
              "written to the rejected file with its line number and reason.",
              "* **Never guess silently.** Ambiguous dates and unknown stores are rejected; where a safe default "
              "exists (holiday calendar, department-level averages, median store size) it is used and logged or flagged.",
              "* **Bounded, but not immune.** Tree models predict within the range of sales seen in training, so an "
              "extreme input value cannot produce an absurd forecast. A corrupted value in the sales history can still "
              "move a forecast within that range (see the sales-spike case), which is why incoming sales history is "
              "checked for anomalies in the monitoring plan.",
              "* **Fail safely.** A corrupted model is refused before any forecast is written; a model error falls "
              "back to a simple, clearly labelled forecast.", ""]
    (REPORT_DIR / "robustness.md").write_text("\n".join(lines), encoding="utf-8")
    (REPORT_DIR / "robustness.json").write_text(json.dumps({"passed": n_pass, "total": len(results), "cases": results},
                                                           indent=2), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(run())
