"""REST API (secondary path): on-demand forecasts for a few records.

The primary path is the batch CLI; this API serves the same model through the same
ForecastService, for a planner who needs a quick forecast for a handful of
store-department-weeks without running a batch job.

Run (from the repository root):
    uvicorn src.serving.app:app --port 8000
Docs: http://127.0.0.1:8000/docs

Endpoints and status codes
    GET  /health    200, with status "ok" or "degraded" (model unusable, heuristic fallback active)
    POST /predict   200  forecasts (and any rejected records with reasons)
                    422  malformed request (wrong types, unknown fields, empty list),
                         or every record rejected by the business rules
                    503  service not ready (startup failed)
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from src.serving.schemas import (Forecast, ForecastRequest, ForecastResponse, HealthResponse,
                                 RejectedRecord)
from src.serving.service import ForecastService
from src.serving.validation import forecast_window, validate_records

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")  # no-op if already set
log = logging.getLogger("api")
STATE: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:  # load once at startup; keep serving the fallback if the model itself is broken
        service = ForecastService.load(allow_degraded=True)
        # Requests are small: one CPU thread per prediction avoids thread start-up cost and lets
        # several server processes (uvicorn --workers N) share the cores without oversubscribing them.
        service.predict_params = {"num_threads": 1}
        STATE["service"] = service
    except Exception:
        log.exception("Startup failed: /predict will return 503")
    yield
    STATE.clear()


app = FastAPI(title="Walmart weekly sales forecast API", version="1.0", lifespan=lifespan)


def get_service() -> ForecastService:
    service = STATE.get("service")
    if service is None:
        raise HTTPException(status_code=503, detail="service not ready: sales history or store data could not be loaded")
    return service


@app.middleware("http")
async def log_requests(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    log.info("%s %s -> %d in %.1f ms", request.method, request.url.path, response.status_code,
             (time.perf_counter() - t0) * 1000)
    return response


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    service = get_service()
    first, last = forecast_window(service.last_sales_week)
    return HealthResponse(status="ok" if service.model is not None else "degraded",
                          model_loaded=service.model is not None,
                          model_version=service.model_version if service.model is not None else None,
                          last_known_sales_week=service.last_sales_week.date(),
                          forecastable_weeks=[first.date(), last.date()])


@app.post("/predict", response_model=ForecastResponse)
def predict(request: ForecastRequest) -> ForecastResponse:
    service = get_service()
    records = pd.DataFrame([r.model_dump() for r in request.records])
    valid, rejected, _ = validate_records(records, service.last_sales_week, service.stores["Store"])
    rejected_out = [RejectedRecord(position=int(r.position), reason=r.reason) for r in rejected.itertuples()]
    if valid.empty:
        raise HTTPException(status_code=422, detail=[r.model_dump() for r in rejected_out])
    forecasts, _ = service.predict(valid)
    forecasts = forecasts.astype(object).where(forecasts.notna(), None)  # NaN bounds -> null in JSON
    return ForecastResponse(model_version=service.model_version, n_forecasts=len(forecasts),
                            n_rejected=len(rejected_out),
                            forecasts=[Forecast(**row) for row in forecasts.drop(columns="model_version").to_dict("records")],
                            rejected=rejected_out)
