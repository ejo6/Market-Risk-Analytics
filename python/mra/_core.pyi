from typing import Literal, TypedDict

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]

class ModelInfo(TypedDict):
    name: str
    description: str
    defaults: dict[str, float]
    status: Literal["ready", "stub"]
    source: str

class TailRisk:
    @property
    def var(self) -> float: ...
    @property
    def es(self) -> float: ...

class DrawdownStats:
    @property
    def max_drawdown(self) -> float: ...
    @property
    def peak(self) -> int: ...
    @property
    def trough(self) -> int: ...
    @property
    def longest_underwater(self) -> int: ...

def version() -> str:
    """Version of the C++ core library."""

def list_models(family: Literal["covariance", "tail_risk", "vol_forecast"]) -> list[ModelInfo]:
    """Models in a family, in registration order."""

def covariance(returns: Array, model: str = "sample", **params: float) -> Array:
    """N x N covariance of a T x N returns panel (rows = dates, oldest first)."""

def tail_risk(returns: Array, model: str = "historical", **params: float) -> TailRisk:
    """One-day VaR and ES of a return series, as positive loss fractions."""

def vol_forecast(returns: Array, rv: Array, model: str = "ewma", **params: float) -> Array:
    """Forecast for one asset at every row t: the average daily variance over t+1 .. t+h.

    returns and rv are aligned T-vectors, oldest first. Fitted parameters (NaN defaults
    in list_models) must be passed; leaving one out raises ValueError.
    """

def har_features(returns: Array, rv: Array) -> Array:
    """T x 4 HAR features of one asset: log mean rv over 1, 5, 22 days, then min(r, 0).

    Rows without enough history are NaN.
    """

def portfolio_volatility(weights: Array, cov: Array) -> float:
    """Daily portfolio volatility sqrt(w' S w)."""

def risk_contributions(weights: Array, cov: Array) -> Array:
    """Euler risk contributions; they sum to portfolio volatility."""

def correlation(cov: Array) -> Array:
    """Correlation matrix of a covariance matrix; the diagonal is exactly 1."""

def vol_scaled_covariance(sigma: Array, corr: Array) -> Array:
    """Covariance diag(sigma) R diag(sigma) from N daily volatilities and an N x N correlation.

    Feed it forecast volatilities and correlations from covariance(..., "ewma") to get a
    forecast covariance that portfolio_volatility and risk_contributions accept.
    """

def drawdown_stats(returns: Array) -> DrawdownStats:
    """Max drawdown and time underwater of a daily return series."""
