"""Health, price data, tickers, and the estimators a report can use."""

import math
from datetime import date
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query

from mra import _core
from mra.api.deps import LakeDep, ServicesDep
from mra.api.schemas import Bar, Health, ModelInfo, SymbolCoverage, TickerInfo
from mra.ingest.tickers import load_tickers, search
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


@router.get("/tickers")
def find_tickers(services: ServicesDep, prefix: str = "", limit: Annotated[int, Query(ge=1, le=100)] = 20) -> list[TickerInfo]:
    """US stocks and ETFs on Tiingo, by the start of the symbol. No API key needed."""
    try:
        tickers = load_tickers(services.paths)
    except Exception as e:  # offline, or the file changed shape: the caller can still type a symbol
        raise HTTPException(503, "Tiingo's ticker list isn't available right now") from e
    return [TickerInfo(symbol=t.symbol, kind=t.kind, exchange=t.exchange, first=t.first)
            for t in search(tickers, prefix, limit)]


@router.get("/models")
def list_models(family: Literal["covariance", "tail_risk", "vol_forecast"]) -> list[ModelInfo]:
    return [
        {**info, "defaults": {k: None if math.isnan(v) else v for k, v in info["defaults"].items()}}
        for info in _core.list_models(family)
    ]
