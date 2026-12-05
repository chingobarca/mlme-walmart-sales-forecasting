"""Empirical performance profiling of the inference system.

Run from the repository root (about 2 minutes):
    python -m src.serving.benchmark
    python -m src.serving.benchmark --report-only   # rebuild the report from reports/benchmark.json

What it measures (on the machine it runs on; hardware is recorded with the results)
    1. Batch throughput, in process: validation + features + model + intervals for
       batches of 1,000 to 115,064 rows (Kaggle's full test.csv), repeated, median
       rows per second, with the time split by stage.
    2. Batch end to end: the real CLI as a separate process (Python start-up, artifact
       loading, reading, scoring, writing), repeated on the full file.
    3. API latency: a real uvicorn server on localhost; after warm-up, repeated
       sequential POST /predict requests of 1 and 100 records; p50, p95, p99.
    4. API under load: 1, 4 and 16 concurrent clients sending 1-record requests to
       one server process, then 4 and 16 clients to several processes (uvicorn
       --workers, up to 4); latency percentiles and requests per second.

Outputs
    reports/benchmark.json, reports/benchmark.md,
    reports/figures/benchmark_api_latency.png, reports/figures/benchmark_api_load.png
"""
from __future__ import annotations

import contextlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURE_DIR, RAW_FILES, REPORT_DIR, ROOT
from src.serving.service import ForecastService
from src.serving.validation import validate_records

BATCH_SIZES = [1_000, 10_000, 50_000, None]  # None = the full file
REPEATS_IN_PROCESS = 5
REPEATS_CLI = 3
API_PORT = 8765
API_CASES = [(1, 300), (100, 100)]  # (records per request, number of timed requests)
API_WARMUP = 10
LOAD_CONCURRENCY = [1, 4, 16]  # simultaneous clients
LOAD_REQUESTS = 200            # timed requests per concurrency level
# Server processes for the scaled load test: at most half the logical CPUs (the other half runs the
# load-generating clients), up to 4. With fewer than 4 CPUs the test is skipped: servers and clients
# would starve each other, and uvicorn restarts a worker that cannot answer its 5-second health ping.
API_WORKERS = min(4, (os.cpu_count() or 1) // 2)


def hardware() -> dict:
    return {"platform": platform.platform(), "processor": platform.processor() or platform.machine(),
            "logical_cpus": os.cpu_count(), "python": platform.python_version()}


def percentiles(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {"p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean()), "max_ms": float(a.max()),
            "requests": len(a)}


# ---------------------------------------------------------------- batch: in process
def bench_in_process(service: ForecastService, raw: pd.DataFrame) -> list[dict]:
    results = []
    for size in BATCH_SIZES:
        batch = raw if size is None else raw.sample(n=size, random_state=0)
        runs = []
        for _ in range(REPEATS_IN_PROCESS):
            t0 = time.perf_counter()
            valid, _, _ = validate_records(batch, service.last_sales_week, service.stores["Store"])
            t1 = time.perf_counter()
            out, stages = service.predict(valid)
            total = time.perf_counter() - t0
            runs.append({"total_s": total, "validate_s": t1 - t0, **stages})
        median = {k: statistics.median(r[k] for r in runs) for k in runs[0]}
        results.append({"rows": len(batch), "repeats": REPEATS_IN_PROCESS,
                        "median_seconds": {k: round(v, 4) for k, v in median.items()},
                        "rows_per_s": round(len(batch) / median["total_s"]),
                        "rows_per_s_range": [round(len(batch) / max(r["total_s"] for r in runs)),
                                             round(len(batch) / min(r["total_s"] for r in runs))]})
        print(f"  in process  {len(batch):>7,} rows: {results[-1]['rows_per_s']:>7,} rows/s "
              f"(median of {REPEATS_IN_PROCESS})", flush=True)
    return results


# ----------------------------------------------------------------- batch: CLI
def bench_cli(tmp: Path) -> dict:
    runs = []
    for i in range(REPEATS_CLI):
        out = tmp / f"cli_{i}.csv"
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, "-m", "src.serving.predict_batch", "--input", str(RAW_FILES["test"]),
                               "--output", str(out), "--log-file", str(tmp / "cli.log")],
                              cwd=ROOT, capture_output=True, text=True)
        wall = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"CLI failed with exit code {proc.returncode}:\n{proc.stdout[-2000:]}")
        summary = json.loads(out.with_name(out.stem + "_run_summary.json").read_text(encoding="utf-8"))
        runs.append({"wall_s": wall, **summary["seconds"]})
    median = {k: round(statistics.median(r[k] for r in runs), 3) for k in runs[0]}
    rows = summary["rows"]["scored"]
    result = {"rows": rows, "repeats": REPEATS_CLI, "median_seconds": median,
              "wall_s_range": [round(min(r["wall_s"] for r in runs), 2), round(max(r["wall_s"] for r in runs), 2)],
              "rows_per_s_including_startup": round(rows / median["wall_s"])}
    print(f"  CLI end to end {rows:,} rows: {median['wall_s']:.1f} s wall time "
          f"({result['rows_per_s_including_startup']:,} rows/s including Python start-up)", flush=True)
    return result


# ------------------------------------------------------------------------- API
@contextlib.contextmanager
def api_server(workers: int, port: int, log_path: Path):
    """Start uvicorn in a separate process, wait until /health answers, and always stop it."""
    cmd = [sys.executable, "-m", "uvicorn", "src.serving.app:app", "--port", str(port), "--log-level", "warning"]
    if workers > 1:  # info level shows worker restarts; access logs off to keep the file small
        cmd = cmd[:-1] + ["info", "--no-access-log", "--workers", str(workers)]
    # Windows: run the server in its own hidden console. Stopping uvicorn workers sends Ctrl+Break, which on
    # Windows reaches every program sharing the console (PowerShell would drop into its debugger and this
    # script would be stopped); a separate console keeps it contained.
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
        base = f"http://127.0.0.1:{port}"
        try:
            t0 = time.perf_counter()
            with httpx.Client(base_url=base, timeout=10) as client:
                while True:
                    try:
                        if client.get("/health").status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    if proc.poll() is not None or time.perf_counter() - t0 > 120:
                        raise RuntimeError(f"API did not start; see {log_path}")
                    time.sleep(0.25)
            startup = time.perf_counter() - t0
            if workers > 1:
                time.sleep(2 + workers)  # the other worker processes finish loading the model
            yield base, startup
        finally:
            if os.name == "nt":  # stop the server and all its worker processes
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
            else:
                proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)


def bench_api(raw: pd.DataFrame, tmp: Path) -> dict:
    rng = np.random.default_rng(0)
    records = raw[["Store", "Dept", "Date"]].to_dict("records")
    with api_server(1, API_PORT, tmp / "uvicorn.log") as (base, startup_s):
        print(f"  API ready in {startup_s:.1f} s", flush=True)
        results = {"startup_s": round(startup_s, 2), "cases": []}
        with httpx.Client(base_url=base, timeout=30) as client:
            for size, n in API_CASES:
                payloads = [{"records": [records[i] for i in rng.choice(len(records), size, replace=False)]}
                            for _ in range(API_WARMUP + n)]
                times = []
                for i, payload in enumerate(payloads):
                    t = time.perf_counter()
                    r = client.post("/predict", json=payload)
                    elapsed = (time.perf_counter() - t) * 1000
                    if r.status_code != 200:
                        raise RuntimeError(f"/predict returned {r.status_code}: {r.text[:300]}")
                    if i >= API_WARMUP:
                        times.append(elapsed)
                stats = percentiles(times)
                results["cases"].append({"records_per_request": size, **{k: round(v, 2) if isinstance(v, float) else v
                                                                         for k, v in stats.items()},
                                         "latencies_ms": [round(t, 2) for t in times]})
                print(f"  API {size:>3} record{'s' if size > 1 else ' '} per request: p50 {stats['p50_ms']:.1f} ms, "
                      f"p95 {stats['p95_ms']:.1f} ms, p99 {stats['p99_ms']:.1f} ms over {n} requests", flush=True)
            assert all(client.get("/health").status_code == 200 for _ in range(50))
        results["load"] = bench_load(base, records, LOAD_CONCURRENCY, workers=1)
    if API_WORKERS > 1:  # optional stage: a failure here must not discard the measurements above
        log_path = tmp / "uvicorn_workers.log"
        try:
            with api_server(API_WORKERS, API_PORT + 1, log_path) as (base, _):
                results["load"] += bench_load(base, records, LOAD_CONCURRENCY[1:], workers=API_WORKERS)
        except Exception as exc:
            tail = " | ".join(log_path.read_text(errors="replace").strip().splitlines()[-3:]) if log_path.exists() else ""
            results["load_multi_process_note"] = f"failed: {exc!r}; server log: {tail}"
            print(f"  WARNING: multi-process load test failed: {exc!r}\n  server log: {tail}", flush=True)
    else:
        results["load_multi_process_note"] = (f"skipped: needs at least 4 logical CPUs (this machine has "
                                              f"{os.cpu_count()})")
        print(f"  Multi-process load test {results['load_multi_process_note']}", flush=True)
    return results


def bench_load(base: str, records: list[dict], levels: list[int], workers: int) -> list[dict]:
    """Concurrent clients, each with its own connection, sending 1-record requests."""
    rng = np.random.default_rng(1)
    out = []
    for clients in levels:
        payloads = [{"records": [records[i]]} for i in rng.choice(len(records), LOAD_REQUESTS, replace=False)]
        chunks = [payloads[i::clients] for i in range(clients)]

        def worker(chunk):
            times = []
            with httpx.Client(base_url=base, timeout=60) as c:
                c.post("/predict", json=chunk[0])  # warm this connection
                for p in chunk:
                    t = time.perf_counter()
                    r = c.post("/predict", json=p)
                    times.append((time.perf_counter() - t) * 1000)
                    if r.status_code != 200:
                        raise RuntimeError(f"/predict returned {r.status_code} under load: {r.text[:200]}")
            return times

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=clients) as pool:
            times = [t for chunk_times in pool.map(worker, chunks) for t in chunk_times]
        wall = time.perf_counter() - t0
        stats = percentiles(times)
        out.append({"server_processes": workers, "concurrent_clients": clients, "requests": len(times),
                    "requests_per_s": round(len(times) / wall, 1),
                    **{k: round(v, 2) for k, v in stats.items() if k != "requests"}})
        print(f"  API load, {workers} server process{'es' if workers > 1 else ''}, {clients:>2} concurrent clients: "
              f"{out[-1]['requests_per_s']:.1f} requests/s, p50 {stats['p50_ms']:.1f} ms, "
              f"p95 {stats['p95_ms']:.1f} ms, p99 {stats['p99_ms']:.1f} ms", flush=True)
    return out


def plot_load(load: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for procs, color in zip(sorted({l["server_processes"] for l in load}), ["#2b8cbe", "#d95f0e"]):
        rows = [l for l in load if l["server_processes"] == procs]
        label = f"{procs} server process{'es' if procs > 1 else ''}"
        clients = [l["concurrent_clients"] for l in rows]
        axes[0].plot(clients, [l["requests_per_s"] for l in rows], "-o", color=color, label=label)
        axes[1].plot(clients, [l["p95_ms"] for l in rows], "-o", color=color, label=label)
    for ax, ylabel, title in [(axes[0], "Requests per second", "Capacity"),
                              (axes[1], "p95 latency (ms)", "p95 latency")]:
        ax.set_xscale("log", base=2)
        ticks = sorted({l["concurrent_clients"] for l in load})
        ax.set_xticks(ticks, [str(c) for c in ticks])
        ax.set_xlabel("Concurrent clients")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("POST /predict under concurrent load (1 record per request)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "benchmark_api_load.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------- report
def plot_api(api: dict) -> None:
    fig, axes = plt.subplots(1, len(api["cases"]), figsize=(10, 3.3))
    for ax, case in zip(axes, api["cases"]):
        ax.hist(case["latencies_ms"], bins=40, color="#2b8cbe", alpha=0.85)
        for p, style in [("p50_ms", "-"), ("p95_ms", "--"), ("p99_ms", ":")]:
            ax.axvline(case[p], color="#1f2d3d", ls=style, lw=1.2, label=f"{p[:3]} {case[p]:.1f} ms")
        n = case["records_per_request"]
        ax.set_title(f"{n} record{'s' if n > 1 else ''} per request, {case['requests']} requests", fontsize=10)
        ax.set_xlabel("Latency (ms)")
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Requests")
    fig.suptitle("POST /predict latency (local uvicorn server, sequential requests after warm-up)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "benchmark_api_latency.png", dpi=160)
    plt.close(fig)


def observations(res: dict) -> list[str]:
    """Plain-language findings computed from this machine's measurements."""
    batches, cli, api = res["batch_in_process"], res["batch_cli"], res["api"]
    full, peak = batches[-1], max(batches, key=lambda b: b["rows_per_s"])
    s = full["median_seconds"]
    out = [f"* **Throughput by batch size:** from {batches[0]['rows_per_s']:,} rows/s at {batches[0]['rows']:,} rows to a "
           f"peak of {peak['rows_per_s']:,} rows/s at {peak['rows']:,} rows. Small batches are dominated by a fixed "
           "per-call cost, which larger batches spread over more rows.",
           f"* **Where batch time goes:** for the full file, the model step takes {s['predict_s'] / s['total_s']:.0%} of "
           f"in-process time; validation and feature building take "
           f"{(s['validate_s'] + s['features_s']) / s['total_s']:.0%}, and attaching the intervals and flags the rest."]
    m = cli["median_seconds"]
    one_time = (m["wall_s"] - m["total"]) + m["load_artifacts"]
    out.append(f"* **End to end:** one-time costs (Python start-up, loading and verifying the model and sales history) "
               f"take {one_time:.1f} s of the {m['wall_s']:.1f} s wall time ({one_time / m['wall_s']:.0%}); reading, "
               f"scoring and writing {cli['rows']:,} forecasts take the remaining {m['wall_s'] - one_time:.1f} s.")
    widest = max(batches, key=lambda b: b["rows_per_s_range"][1] / b["rows_per_s_range"][0])
    lo, hi = widest["rows_per_s_range"]
    if hi / lo > 1.2:
        out.append(f"* **Run-to-run variation:** the widest spread was at {widest['rows']:,} rows ({lo:,} – {hi:,} rows/s), "
                   "typical when CPU speed and background load vary between runs (for example on a laptop); this is "
                   "why medians are reported.")
    if api.get("load"):
        single = [l for l in api["load"] if l.get("server_processes", 1) == 1]
        multi = [l for l in api["load"] if l.get("server_processes", 1) > 1]
        first, busiest = single[0], single[-1]
        out.append(f"* **Under load, one server process:** with {busiest['concurrent_clients']} concurrent clients "
                   f"capacity is {busiest['requests_per_s']:.0f} requests/s (vs {first['requests_per_s']:.0f} with one "
                   f"client) and p95 latency rises from {first['p95_ms']:.0f} to {busiest['p95_ms']:.0f} ms. Each request "
                   "needs a fixed slice of CPU time in Python, and one process handles one at a time, so extra "
                   "clients mostly queue.")
        if multi:
            m = [l for l in multi if l["concurrent_clients"] == busiest["concurrent_clients"]][0]
            out.append(f"* **Scaling out:** with {m['server_processes']} server processes and "
                       f"{m['concurrent_clients']} clients, capacity is {m['requests_per_s']:.0f} requests/s "
                       f"({m['requests_per_s'] / busiest['requests_per_s']:.1f}x one process) and p95 latency "
                       f"{m['p95_ms']:.0f} ms. Capacity grows by adding processes, up to the number of CPU cores; "
                       "for bulk volumes the batch path remains the right tool. The load-generating clients run on "
                       "the same machine and compete for its cores, so a dedicated server would do somewhat better.")
    one, many = api["cases"][0], api["cases"][-1]
    out.append(f"* **API:** p95 latency is {one['p95_ms']:.0f} ms for {one['records_per_request']} record and "
               f"{many['p95_ms']:.0f} ms for {many['records_per_request']} records: the cost is mostly fixed per request "
               "(validation, features, preprocessing, HTTP handling), so the batch path remains the efficient way to "
               "score large volumes.")
    return out


def write_report(res: dict) -> None:
    hw, cli, api = res["hardware"], res["batch_cli"], res["api"]
    lines = ["# Performance benchmark", "",
             "Generated by `python -m src.serving.benchmark`. All numbers come from `reports/benchmark.json`.", "",
             f"Machine: {hw['platform']}, {hw['logical_cpus']} logical CPUs, Python {hw['python']}. "
             f"Model loading (artifacts, checksums, sales history) takes {res['load_seconds']:.2f} s once per run.", "",
             "## Batch throughput (primary path)", "",
             f"In process: validation, features, model and intervals; median of {REPEATS_IN_PROCESS} runs per size.", "",
             "| Rows per batch | Rows per second (median) | Range over runs | Total (s) | Validate (s) | "
             "Features (s) | Model (s) | Model share |",
             "|---|---|---|---|---|---|---|---|"]
    for b in res["batch_in_process"]:
        s, (lo, hi) = b["median_seconds"], b["rows_per_s_range"]
        lines.append(f"| {b['rows']:,} | **{b['rows_per_s']:,}** | {lo:,} – {hi:,} | {s['total_s']:.3f} | "
                     f"{s['validate_s']:.3f} | {s['features_s']:.3f} | {s['predict_s']:.3f} | "
                     f"{s['predict_s'] / s['total_s']:.0%} |")
    lines += ["", "Model = fitted preprocessing plus the LightGBM trees. Validate and Features are the data-contract "
              "checks and the feature building that run before the model."]
    m = cli["median_seconds"]
    lines += ["", f"End to end, as a scheduler would run it (separate process, full {cli['rows']:,}-row file, "
              f"median of {REPEATS_CLI} runs):", "",
              "| Stage | Seconds |", "|---|---|",
              f"| Python start-up and imports | {m['wall_s'] - m['total']:.2f} |",
              f"| Load and verify artifacts, sales history | {m['load_artifacts']:.2f} |",
              f"| Read and validate input | {m['read_and_validate']:.2f} |",
              f"| Build features | {m['build_features']:.2f} |",
              f"| Model and intervals | {m['predict']:.2f} |",
              f"| Write outputs | {m['write_output']:.2f} |",
              f"| **Total wall time** | **{m['wall_s']:.2f}** (range {cli['wall_s_range'][0]:.2f} – "
              f"{cli['wall_s_range'][1]:.2f}) |", "",
              f"That is **{cli['rows_per_s_including_startup']:,} rows/s** including start-up: a full 39-week "
              "forecast for every store and department takes seconds, far inside any weekly planning window.", "",
              "## API latency (secondary path)", "",
              f"Real uvicorn server on localhost, sequential requests after {API_WARMUP} warm-up requests. "
              f"Server start-up (including model loading) took {api['startup_s']:.1f} s.", "",
              "| Records per request | Requests | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) |", "|---|---|---|---|---|---|"]
    for c in api["cases"]:
        lines.append(f"| {c['records_per_request']} | {c['requests']} | {c['p50_ms']:.1f} | {c['p95_ms']:.1f} | "
                     f"{c['p99_ms']:.1f} | {c['max_ms']:.1f} |")
    lines += ["", "Figure: `reports/figures/benchmark_api_latency.png`."]
    if api.get("load"):
        lines += ["", "### Under concurrent load", "",
                  f"Several clients send 1-record requests at the same time ({LOAD_REQUESTS} timed requests per level), "
                  "first to one server process, then to several (`uvicorn --workers`).", "",
                  "| Server processes | Concurrent clients | Requests per second | p50 (ms) | p95 (ms) | p99 (ms) |",
                  "|---|---|---|---|---|---|"]
        lines += [f"| {l.get('server_processes', 1)} | {l['concurrent_clients']} | {l['requests_per_s']:.1f} | "
                  f"{l['p50_ms']:.1f} | {l['p95_ms']:.1f} | {l['p99_ms']:.1f} |" for l in api["load"]]
        if api.get("load_multi_process_note"):
            lines += ["", f"Multi-process test {api['load_multi_process_note']}."]
        lines += ["", "Figure: `reports/figures/benchmark_api_load.png`."]
    lines += ["", "## What the numbers show", ""]
    lines += observations(res)
    lines += ["* An earlier version searched the full 143-week sales history for every request; profiling showed "
              "this took close to 90% of single-record scoring time. The service now searches only the 41 weeks "
              "that year-ago lags can need, which cut API latency about threefold with identical features "
              "(verified by a test).",
              "* Numbers depend on the machine; they are measured, not estimated, and the hardware is recorded above.", ""]
    (REPORT_DIR / "benchmark.md").write_text("\n".join(lines), encoding="utf-8")


def run() -> None:
    if "--report-only" in sys.argv:  # rebuild the report and figure from the saved measurements
        results = json.loads((REPORT_DIR / "benchmark.json").read_text(encoding="utf-8"))
        plot_api(results["api"])
        if results["api"].get("load"):
            plot_load(results["api"]["load"])
        write_report(results)
        print("Rebuilt reports/benchmark.md and the latency figure from reports/benchmark.json")
        return
    t0 = time.time()
    print("Loading service...", flush=True)
    service = ForecastService.load()
    raw = pd.read_csv(RAW_FILES["test"])
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        print("Batch throughput:", flush=True)
        in_process = bench_in_process(service, raw)
        cli = bench_cli(tmp)
        print("API latency:", flush=True)
        api = bench_api(raw, tmp)
    results = {"hardware": hardware(), "model_version": service.model_version,
               "load_seconds": round(service.load_seconds, 3),
               "batch_in_process": in_process, "batch_cli": cli, "api": api}
    plot_api(api)
    plot_load(api["load"])
    write_report(results)
    (REPORT_DIR / "benchmark.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Done in {time.time() - t0:.0f} s. Full file: {in_process[-1]['rows_per_s']:,} rows/s in process, "
          f"{cli['rows_per_s_including_startup']:,} rows/s end to end; API p95 (1 record): "
          f"{api['cases'][0]['p95_ms']:.1f} ms", flush=True)


if __name__ == "__main__":
    run()
