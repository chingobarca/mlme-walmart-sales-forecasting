# Operational monitoring blueprint

This is the plan for keeping the forecasting system healthy in production: what is measured, the thresholds that raise a warning or an alert, what happens next, and when the model is retrained or rolled back.

The checks are implemented in `src/monitoring/checks.py` and the thresholds live in one place (`MONITORING` in `src/config.py`). `python -m src.monitoring.report` applies every check to the real system and to five simulated incidents; its output, `reports/monitoring.md`, is the evidence for the choices below.

## 1. Four layers, each answering one question

| Layer | Question | When it can run | Main signals |
|---|---|---|---|
| **Data quality** | Is the incoming sales history believable? | As each week of actual sales is loaded, before it is used | Impossible spikes, weekly totals far from last year, store-departments that stopped reporting |
| **Data drift** | Do the model's inputs and outputs look like what it was trained on? | Every scoring run, before forecasts are published | PSI, KS statistic and out-of-range share per input; share of new store-departments; forecast distribution |
| **Concept drift (performance)** | Is the model still accurate? | Weekly, once actual sales for forecast weeks arrive | Rolling skill against the seasonal-naive forecast, bias, prediction-interval coverage |
| **System health** | Is the service running correctly and fast enough? | Every batch run; continuously for the API | Run status, rejected and fallback rows, run time, throughput; API latency, error rates, degraded mode |

Data drift gives the earliest warning (no actual sales needed). Concept drift is the definitive signal but arrives with a delay of at least a week. The layers overlap on purpose: the simulations show incidents that one layer misses and another catches.

## 2. What is logged

| Source | Content | Produced by |
|---|---|---|
| Run summary (`outputs/*_run_summary.json`) | Status and exit code, rows read, scored, rejected and on the fallback, new series, time per stage, rows per second, model version and checksum. Written for failed runs too | Batch CLI |
| Run log (`logs/predict_batch.log`) | Every step of every run, tagged with the run ID | Batch CLI |
| Rejected rows (`*_rejected.csv`) | Line number and reason for each rejected row | Batch CLI |
| Forecast file | Each forecast with its interval, prediction source and model version | Batch CLI |
| API request log | Method, path, status code and latency of every request | REST API |
| Weekly actuals | Actual sales once known, joined to the forecasts by `Id` (Store_Dept_Date) | Sales feed |

Because each forecast carries its model version and each run summary carries the model checksum, any number in a dashboard can be traced back to the exact model that produced it.

## 3. Signals and thresholds

WARN means investigate within a working day; ALERT means act now (see section 4).

### 3.1 Data quality: each weekly load of actual sales

| Signal | WARN | ALERT | Why this threshold |
|---|---|---|---|
| A value above k × the store-department's largest earlier value (series with ≥ 26 weeks of history) | k = 5 | k = 10 | Tested on all 143 weeks of real history: k = 3 flags 34 genuine first-Black-Friday spikes; k = 5 flags one genuine value; k = 10 flags nothing. The $1 billion corrupted value is flagged at ALERT |
| Total sales of the week vs the same week last year | ±20% | ±50% | Over the whole history the company's weekly total stayed within −14% to +17% of the same week last year, so ±20% deserves a look and ±50% means missing or duplicated data |
| Store-departments present last week but missing this week | 2% | 10% | Detects a store or a feed that stopped reporting |

A uniform re-scale of a whole series (for example a feed re-loaded in cents) has no single spike, so these checks miss it. The out-of-range check in 3.2 catches it.

### 3.2 Data drift: every scoring run

**Reference: the same calendar weeks one year earlier.** Retail inputs are strongly seasonal, so comparing November's inputs with the whole training year would always look like drift. Each scoring week is therefore compared with the same week 52 weeks earlier. Calendar features are excluded, because they are identical by construction.

| Signal | Inputs | WARN | ALERT | Why |
|---|---|---|---|---|
| **PSI** (Population Stability Index) | Year-ago sales lags, store size; store, department, store type, holiday and has-history mix | 0.10 | 0.25 | Standard reading: below 0.10 stable, 0.10–0.25 moderate shift, above 0.25 major shift |
| **KS statistic D** (Kolmogorov–Smirnov) | Numeric inputs | 0.10 | 0.20 | The statistic, not the p-value: with about 115,000 rows, any tiny difference is "statistically significant", so a p-value would alert on every run |
| **Out-of-range share** | Numeric inputs | 1% | 5% | Share of values outside the reference minimum–maximum. PSI and KS under-react when part of the data is scaled wrongly, because the inflated values all fall in the top bin. In the cents simulation PSI was 0.078 (below WARN) while 6% of values were out of range |
| **New store-department share** | Rows with no sales history | 2% | 5% | Kaggle's real scoring file has 0.03%; a higher share means an assortment change that relies on fallback levels |
| **Forecast drift** | Forecasts vs last year's actual sales in the same weeks | PSI 0.10, KS 0.10 | PSI 0.25, KS 0.20 | Catches problems in the model or its features before any actual sales arrive |

On the real scoring file every input has PSI ≤ 0.008 and no out-of-range values: Walmart's year-on-year data is very stable, so these checks stay quiet unless something genuinely changes.

### 3.3 Concept drift: weekly, once actual sales arrive

| Signal | WARN | ALERT | Why |
|---|---|---|---|
| **Skill ratio** = model WMAE / seasonal-naive WMAE over the last 4 weeks | > 0.95 | > 1.00 | Raw error swings with the season (13-week WMAE ranged from 1,336 to 2,044 in the backtest, highest over the holidays), so a fixed error threshold would alarm every Christmas. Both forecasts face the same weeks, so their ratio removes the season. Backtest folds: 0.78–0.91. Above 1.00 the model is no better than "same week last year" |
| **Bias** = (forecast − actual) / actual over the last 4 weeks | beyond ±5% | beyond ±10% | Bias was within ±4.1% on every 13-week backtest fold. Bias reacts fastest to a level shift: in the −15% demand simulation it reached WARN in the second week and ALERT in the fourth, while the skill ratio rose slowly |
| **80% interval coverage** over the last 4 weeks | outside 70%–90% | | Intervals that no longer contain about 80% of outcomes mislead safety-stock decisions. The fix is to recalibrate the intervals, which is cheap and needs no retraining |

In the replay of the real test window the only warnings were four consecutive weeks around Easter 2012 (bias down to about −8%). Easter is not flagged in the dataset and moved by 16 days between 2011 and 2012; it is listed as a known limitation in `reports/model_report.md`. Surfacing a real, known blind spot is exactly what a WARN is for.

### 3.4 System health

| Signal | WARN | ALERT | Why |
|---|---|---|---|
| Batch run status | | `failed` (exit code 2, 4 or 1) | Nothing was published; the run summary carries the error |
| Rejected rows | > 1% | > 5% | A few bad rows are normal; many mean the upstream file is broken |
| Rows on the fallback forecast | any | > 1% | Any fallback means the model failed on part of the data |
| Batch wall time | > 5 min | > 30 min | The full 115,064-row file takes about 5 seconds on the development laptop (`reports/benchmark.md`) |
| Throughput vs the benchmark | < 50% | | Catches a slowed machine or an unexpectedly large input |
| API p95 latency (5-minute window) | > 300 ms | > 1 s | Benchmarked p95 is under 100 ms for sequential requests of 1 or 100 records. The load test in `reports/benchmark.md` shows how many concurrent clients one server process can take before p95 crosses these lines; the response is to add server processes (`uvicorn --workers N`) |
| API server errors (5xx) | | > 1% of requests | The API should not fail on valid requests |
| API client errors (422) | > 10% of requests | | A caller is sending malformed data |
| `/health` reports `degraded` | | always | The model is unusable and every forecast is the fallback |

The batch rules are implemented in `batch_run_health`; the API rules are designed to be applied to the request log by the log and metrics platform.

## 4. Response playbook

| Status | Meaning | Response |
|---|---|---|
| OK | Within normal variation | None |
| WARN | Unusual; may be genuine | Ticket for the model owner; investigate within one working day. Forecasts are still published |
| ALERT on data quality or data drift | Inputs cannot be trusted | Do not publish the affected forecasts. Fix or quarantine the data, then re-run scoring |
| ALERT on system health | The service misbehaved | Page the on-call engineer; publish nothing from a failed or mostly-fallback run |
| ALERT on performance, 2 weeks running | The model has gone stale | Start retraining (section 5); keep serving the current model meanwhile |

## 5. Retraining policy

**Scheduled:** retrain every 13 weeks, when a new quarter of actual sales is available, so the year-ago lags and the trend feature stay current.

**Triggered** earlier when any of these happens:

| Trigger | Rationale |
|---|---|
| Performance ALERT (skill ratio or bias) for 2 consecutive weeks | One bad week can be noise; two in a row is a pattern. In the −15% demand simulation this fired in week 5 after the change |
| Input-drift ALERT on the sales lags that persists after data quality has been ruled out | Real-world sales have shifted, not just the feed |
| New-series share ALERT for 4 weeks or more | A lasting assortment change; the new departments need their own history in the model |
| Interval coverage outside 70%–90% for 4 weeks | Recalibrate the intervals only (refit `prediction_intervals.json` on recent errors); no full retrain needed |

**Retraining runs the existing pipeline**, `data_pipeline` → `train` → `backtest` → tests and robustness evaluation, on all data up to the latest week.

**A new model is promoted only if it passes this gate:**
1. All 12 leakage checks and all tests pass.
2. It beats the seasonal-naive baseline in every rolling-origin backtest fold.
3. It beats the current production model on the most recent 13 weeks, scored as a shadow model without publishing its forecasts.
4. Its 80% intervals cover 75%–85% on the holdout.

**Rollback.** Artifacts are versioned (`model_version`, checksums in `model_metadata.json`). Promotion swaps the whole `artifacts/` folder, and the previous version is kept. Rolling back means restoring the previous folder; the scorer verifies its checksums on the next load.

## 6. Fallback and graceful degradation

How the service degrades when scoring fails (corrupted model, model error, non-finite output, unknown inputs) is described in `docs/architecture.md`, section 5. In short: a broken model stops the batch job before anything is published (exit code 4); a model error on part of the data switches those rows to a clearly labelled heuristic forecast (same week last year, else the best-known average); and the API keeps answering in a degraded mode that `/health` reports. Each of these is exercised in `reports/robustness.md`.

## 7. Dashboard

One page, refreshed after each scoring run and each weekly actuals load:

1. **Status strip:** the worst status per layer (data quality, data drift, performance, system).
2. **Performance:** rolling skill ratio and bias with their thresholds (as in `reports/figures/monitoring_performance.png`), plus interval coverage.
3. **Drift:** PSI and out-of-range share per input for the latest run (as in `reports/figures/monitoring_drift.png`).
4. **Operations:** runs per day by status, rejected and fallback rows, run time and throughput; API p95 latency and error rates.
5. **Model:** version in production, training window, date of last retraining, and the next scheduled retraining.

## 8. What is implemented and what is design

| Part | Status |
|---|---|
| All data-quality, drift, performance and batch-health checks, with thresholds | Implemented and tested (`src/monitoring/checks.py`, `tests/test_monitoring.py`) |
| Applying them to the real system and to five simulated incidents | Implemented (`python -m src.monitoring.report`) |
| Run summaries, run logs, rejected-row files, API request logs | Implemented (steps 4–5) |
| Scheduling the checks, alert routing, the dashboard, automatic retraining and promotion | Designed here; in production these would run in the team's scheduler and monitoring platform |
