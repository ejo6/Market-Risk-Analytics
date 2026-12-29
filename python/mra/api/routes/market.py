"""Health, price data, and the estimators a report can use."""

import math
from datetime import date
from typing import Literal

from fastapi import APIRouter, HTTPException

from mra import _core
from mra.api.deps import LakeDep, ServicesDep
from mra.api.schemas import Bar, Health, ModelInfo, SymbolCoverage
from mra.market import coverage, daily_bars
from mra.views import connect_lake

router = APIRouter(tags=["market"])


@router.get("/health")
def health(services: ServicesDep) -> Health:
    try:
        with connect_lake(services.paths) as conn:
            data_through = max(row["last"] for row in coverage(conn))
    except FileNotFoundError:
        data_through = None
    return Health(core_version=_core.version(), data_through=data_through)


@router.get("/symbols")
def list_symbols(conn: LakeDep) -> list[SymbolCoverage]:
    return coverage(conn)


@router.get("/symbols/{symbol}/bars")
def get_bars(symbol: str, conn: LakeDep, start: date | None = None, end: date | None = None) -> list[Bar]:
    bars = daily_bars(conn, symbol, start, end)
    if not bars and symbol not in {row["symbol"] for row in coverage(conn)}:
        raise HTTPException(404, f"no bars for {symbol}")
    return bars


@router.get("/models")
def list_models(family: Literal["covariance", "tail_risk", "vol_forecast"]) -> list[ModelInfo]:
    return [
        {**info, "defaults": {k: None if math.isnan(v) else v for k, v in info["defaults"].items()}}
        for info in _core.list_models(family)
    ]
