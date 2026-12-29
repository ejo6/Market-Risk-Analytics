"""Request and response bodies: the public contract, and the source of the OpenAPI spec.

Conventions: figures are fractions (0.02 = 2%), losses are positive, and a volatility says
whether it is daily or annualized. known_at is when data was ingested; first, last and
data_through are market dates.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Annotated, Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints

from mra.ml.evaluate import Score

# Also keeps path separators out: symbols end up in vendor URLs and raw file names.
Symbol = Annotated[str, StringConstraints(pattern=r"^[A-Z0-9][A-Z0-9.\-]{0,15}$")]
Finite = Annotated[float, Field(allow_inf_nan=False)]
Weights = Annotated[dict[Symbol, Finite], Field(min_length=1)]


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a typo is an error, not a silent default


# ---- market data ----


class Health(BaseModel):
    core_version: str
    data_through: date | None  # None: nothing ingested yet


class SymbolCoverage(BaseModel):
    symbol: str
    first: date
    last: date
    days: int


class Bar(BaseModel):
    date: date
    open: float
    high: float
    low: float
    close: float
    volume: int
    ret: float | None  # total return, adjusted for splits and dividends; prices are raw


class ModelInfo(BaseModel):
    name: str
    description: str
    defaults: dict[str, float | None]  # None: supplied by training, not by the caller


# ---- risk ----


class EstimatorChoice(Request):
    model: str
    params: dict[str, Finite] = {}


class RiskRequest(Request):
    weights: Weights
    covariance: EstimatorChoice = EstimatorChoice(model="ledoit_wolf")
    tail_risk: EstimatorChoice = EstimatorChoice(model="historical")
    start: date | None = None
    known_at: AwareDatetime | None = None


class Window(BaseModel):
    first: date
    last: date
    days: int
    dates_dropped: int
    known_at: datetime


class Volatility(BaseModel):
    daily: float
    annualized: float


class AssetRisk(BaseModel):
    symbol: str
    weight: float
    daily_contribution: float  # sums to the portfolio's daily volatility
    share: float               # sums to 1, or all 0 for a riskless portfolio
    estimated_days: int        # days before it listed, filled with estimated returns


class TailRisk(BaseModel):
    var: float
    es: float


class Drawdown(BaseModel):
    max: float
    peak: date | None    # None: the fall began at the start of the window
    trough: date | None  # None: the portfolio never fell
    longest_underwater_days: int


class Correlation(BaseModel):
    symbols: list[str]
    matrix: list[list[float]]


class RiskResponse(BaseModel):
    window: Window
    volatility: Volatility
    assets: list[AssetRisk]
    tail_risk: TailRisk  # one day ahead
    drawdown: Drawdown
    correlation: Correlation


# ---- volatility forecasts and the models behind them ----


class ForecastRequest(Request):
    weights: Weights | None = None  # None: equal weight
    known_at: AwareDatetime | None = None


class HorizonForecast(BaseModel):
    horizon_days: int
    model: str
    version: str
    portfolio: float
    assets: dict[str, float]


class ForecastResponse(BaseModel):
    data_through: date
    known_at: datetime
    annualized_volatility: list[HorizonForecast]


class ModelVersion(BaseModel):
    model: str
    version: str


class ChampionInfo(ModelVersion):
    horizon_days: int
    reason: str
    promoted_at: datetime


class ModelVersionDetail(ModelVersion):
    metrics: dict[int, Score]  # by horizon
    card: dict[str, Any]


# ---- jobs ----


class IngestRequest(Request):
    symbols: Annotated[list[Symbol], Field(min_length=1)]


class TrainRequest(Request):
    snapshot_id: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{16}$")] | None = None


class JobInfo(BaseModel):
    id: str
    kind: str
    status: Literal["running", "succeeded", "failed"]
    started_at: datetime
    finished_at: datetime | None
    result: dict[str, Any] | None
    error: str | None
