"""Batch scoring CLI: forecast every store-department-week in an input file.

Usage (from the repository root):
    python -m src.serving.predict_batch --input data/raw/test.csv --output outputs/forecasts.csv

Input   CSV with Store, Dept, Date (and optionally IsHoliday); extra columns are ignored.
Output  <output>.csv                one row per valid record, keyed by Id (Store_Dept_Date):
                                    forecast, 80% interval, prediction source and flags
        <output>_rejected.csv       rows that failed validation, with their line number in the
                                    input file and the reason (only if any)
        <output>_run_summary.json   run ID, status, counts, timings, throughput, model version;
                                    also written for failed runs (status "failed", error, exit code)
        logs/predict_batch.log      the run log (appended)

Exit codes (for schedulers and CI)
    0  success: every row scored by the model
    3  completed with warnings: some rows rejected, or some rows used the fallback
    2  input error: file missing or unreadable, no rows, required columns missing,
       or no valid rows at all
    4  artifact error: model files missing, unreadable or failing their checksum
    1  unexpected error (see the log)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import ARTIFACT_DIR, RAW_FILES, ROOT
from src.serving.service import ArtifactError, ForecastService
from src.serving.validation import InputFileError, check_columns, validate_records

EXIT_OK, EXIT_UNEXPECTED, EXIT_INPUT, EXIT_WARNINGS, EXIT_ARTIFACT = 0, 1, 2, 3, 4
log = logging.getLogger("predict_batch")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Score a file of store-department-weeks with the saved model.")
    p.add_argument("--input", required=True, type=Path, help="CSV with Store, Dept, Date[, IsHoliday]")
    p.add_argument("--output", required=True, type=Path, help="where to write the forecasts CSV")
    p.add_argument("--artifacts", type=Path, default=ARTIFACT_DIR, help="folder with model artifacts")
    p.add_argument("--history", type=Path, default=RAW_FILES["train"], help="CSV of actual sales (for lags)")
    p.add_argument("--stores", type=Path, default=RAW_FILES["stores"], help="CSV of store attributes")
    p.add_argument("--log-file", type=Path, default=ROOT / "logs" / "predict_batch.log")
    return p.parse_args(argv)


def setup_logging(log_file: Path, run_id: str) -> list[logging.Handler]:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter(f"%(asctime)s %(levelname)s run={run_id} %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for handler in list(root.handlers):
        root.removeHandler(handler)
    handlers = [logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, encoding="utf-8")]
    for handler in handlers:
        handler.setFormatter(fmt)
        root.addHandler(handler)
    return handlers


def close_logging(handlers: list[logging.Handler]) -> None:
    """Release the log file (Windows cannot move or delete a file that is still open)."""
    root = logging.getLogger()
    for handler in handlers:
        root.removeHandler(handler)
        handler.close()


def run(args: argparse.Namespace, run_id: str) -> int:
    started = datetime.now(timezone.utc)
    t_start = time.perf_counter()
    summary = {"run_id": run_id, "started_utc": started.isoformat(timespec="seconds"),
               "input": str(args.input), "output": str(args.output)}

    # 1. Load artifacts once (separate from scoring)
    service = ForecastService.load(args.artifacts, args.history, args.stores)

    # 2. Read and validate the input
    t0 = time.perf_counter()
    try:
        raw = pd.read_csv(args.input)
    except FileNotFoundError:
        raise InputFileError(f"input file not found: {args.input}")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, OSError) as exc:
        raise InputFileError(f"input file is not a readable CSV: {exc}")
    extra = check_columns(raw)
    if extra:
        log.info("Ignoring extra input columns: %s", ", ".join(extra))
    valid, rejected, warnings = validate_records(raw, service.last_sales_week, service.stores["Store"])
    read_validate_s = time.perf_counter() - t0
    for text, count in warnings.items():
        log.warning("%s: %s rows", text, f"{count:,}")
    log.info("Input: %s rows read, %s valid, %s rejected", f"{len(raw):,}", f"{len(valid):,}", f"{len(rejected):,}")
    if valid.empty:
        _write_rejected(rejected, args.output)
        raise InputFileError("no valid rows to score; see the rejected file for reasons")

    # 3. Score
    forecasts, timings = service.predict(valid)
    n_fallback = int((forecasts["prediction_source"] == "fallback").sum())
    if n_fallback:
        log.warning("%s rows used the fallback forecast", f"{n_fallback:,}")

    # 4. Write outputs
    t0 = time.perf_counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(args.output, index=False)
    _write_rejected(rejected, args.output)
    write_s = time.perf_counter() - t0

    total_s = time.perf_counter() - t_start
    scoring_s = timings["features_s"] + timings["predict_s"]
    status = "completed_with_warnings" if (len(rejected) or n_fallback) else "success"
    summary.update({
        "status": status, "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_version": service.model_version,
        "model_sha256": service.metadata.get("artifact", {}).get("sha256"),
        "rows": {"read": len(raw), "scored": len(forecasts), "rejected": len(rejected),
                 "model": len(forecasts) - n_fallback, "fallback": n_fallback,
                 "new_series": int(forecasts["new_series"].sum())},
        "rejection_reasons": rejected["reason"].value_counts().to_dict() if len(rejected) else {},
        "warnings": warnings,
        "seconds": {"load_artifacts": round(service.load_seconds, 3), "read_and_validate": round(read_validate_s, 3),
                    "build_features": round(timings["features_s"], 3), "predict": round(timings["predict_s"], 3),
                    "write_output": round(write_s, 3), "total": round(total_s, 3)},
        "throughput_rows_per_s": {"scoring": round(len(forecasts) / scoring_s), "end_to_end": round(len(forecasts) / total_s)},
    })
    write_summary(summary, args.output)
    log.info("Wrote %s forecasts to %s in %.1f s (%s rows/s end to end, %s rows/s scoring); status: %s",
             f"{len(forecasts):,}", args.output, total_s, f"{summary['throughput_rows_per_s']['end_to_end']:,}",
             f"{summary['throughput_rows_per_s']['scoring']:,}", status)
    return EXIT_WARNINGS if status != "success" else EXIT_OK


def write_summary(summary: dict, output: Path) -> None:
    path = output.with_name(output.stem + "_run_summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _write_rejected(rejected: pd.DataFrame, output: Path) -> None:
    if len(rejected):
        path = output.with_name(output.stem + "_rejected.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        # line_in_file counts the header as line 1, as a spreadsheet or text editor shows it
        rejected.insert(0, "line_in_file", rejected["position"] + 2)
        rejected.drop(columns="position").to_csv(path, index=False)
        log.warning("Wrote %s rejected rows with reasons to %s", f"{len(rejected):,}", path)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_id = uuid.uuid4().hex[:8]
    handlers = setup_logging(args.log_file, run_id)
    try:
        return _main(args, run_id)
    finally:
        close_logging(handlers)


def _main(args: argparse.Namespace, run_id: str) -> int:
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        return run(args, run_id)
    except InputFileError as exc:
        log.error("Input error: %s", exc)
        code, error = EXIT_INPUT, f"input error: {exc}"
    except (ArtifactError, FileNotFoundError) as exc:
        log.error("Artifact error: %s", exc)
        code, error = EXIT_ARTIFACT, f"artifact error: {exc}"
    except Exception as exc:
        log.exception("Unexpected error")
        code, error = EXIT_UNEXPECTED, f"unexpected error: {exc!r}"
    try:  # a machine-readable record of the failure for the scheduler / monitoring
        write_summary({"run_id": run_id, "started_utc": started, "input": str(args.input),
                       "output": str(args.output), "status": "failed", "exit_code": code, "error": error}, args.output)
    except OSError:
        log.exception("Could not write the run summary")
    return code


if __name__ == "__main__":
    sys.exit(main())
