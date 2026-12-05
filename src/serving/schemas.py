"""Input and output contracts (Pydantic) for the REST API.

The batch CLI reads CSV files, so it validates whole columns at once
(src/serving/validation.py) using the same rules; these schemas define the
contract for single JSON requests and are reused in the API documentation.
"""
from __future__ import annotations

import datetime as dt
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_RECORDS_PER_REQUEST = 5000


class ForecastRecord(BaseModel):
    """One store-department-week to forecast."""
    model_config = ConfigDict(extra="forbid")  # unknown fields are a client error, not silently ignored

    Store: int = Field(ge=1, description="Store number")
    Dept: int = Field(ge=1, description="Department number")
    Date: dt.date = Field(description="Friday that ends the sales week (YYYY-MM-DD)")
    IsHoliday: bool | None = Field(default=None, description="Optional; derived from the holiday calendar if omitted")


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: list[ForecastRecord] = Field(min_length=1, max_length=MAX_RECORDS_PER_REQUEST)


class Forecast(BaseModel):
    Id: str = Field(description="Store_Dept_Date, the record ID")
    Store: int
    Dept: int
    Date: dt.date
    forecast: float = Field(description="Forecast weekly sales in USD")
    lower_80: float | None = Field(description="Lower bound of the 80% prediction interval")
    upper_80: float | None = Field(description="Upper bound of the 80% prediction interval")
    prediction_source: Literal["model", "fallback"]
    new_series: bool = Field(description="True if this store-department has no sales history")
    has_year_ago_sales: bool


class RejectedRecord(BaseModel):
    position: int = Field(description="0-based position of the record in the request")
    reason: str


class ForecastResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())  # allow field names starting with "model_"
    model_version: str
    n_forecasts: int
    n_rejected: int
    forecasts: list[Forecast]
    rejected: list[RejectedRecord]


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None
    last_known_sales_week: dt.date
    forecastable_weeks: list[dt.date] = Field(description="First and last week that can be forecast")
