"""A portfolio risk report: weights in, every risk figure out, all on one data window.

Historical figures assume the portfolio is rebalanced to these weights every day. Weights
are fractions of portfolio value and needn't sum to 1: the rest is cash earning 0.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime

import duckdb
import numpy as np

from mra import _core
from mra.history import DEFAULT_PROXIES, History, fill_history, load_history


@dataclass(frozen=True)
class ModelChoice:
    model: str
    params: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # The core rejects unknown parameters, but these two would clash with its own arguments.
        clash = {"returns", "model"} & set(self.params)
        if clash:
            raise ValueError(f"model '{self.model}' has no parameter {sorted(clash)}")


@dataclass(frozen=True)
class RiskReport:
    dates: np.ndarray           # (T,) the window every figure is computed on
    dates_dropped: int          # dates removed because a listed symbol had no bar
    symbols: tuple[str, ...]    # (N,) sorted
    weights: np.ndarray         # (N,)
    estimated_days: np.ndarray  # (N,) days before the symbol listed, with an estimated return
    returns: np.ndarray         # (T,) the portfolio's daily returns, estimated days included
    volatility: float           # daily
    contributions: np.ndarray   # (N,) daily; sums to volatility
    correlation: np.ndarray     # (N, N)
    tail: _core.TailRisk
    drawdown: _core.DrawdownStats

    def drawdown_path(self) -> np.ndarray:
        """(T,) how far below its previous peak the portfolio was each day, as a positive fraction."""
        wealth = np.cumprod(1 + self.returns)
        peak = np.maximum.accumulate(np.maximum(wealth, 1.0))  # the starting value counts as a peak
        return 1 - wealth / peak


def risk_report(
    conn: duckdb.DuckDBPyConnection,
    weights: Mapping[str, float],
    covariance: ModelChoice = ModelChoice("ledoit_wolf"),
    tail_risk: ModelChoice = ModelChoice("historical"),
    as_of: datetime | None = None,
    start: date | None = None,
) -> RiskReport:
    """`conn` must have the lake views registered (mra.views.register_views)."""
    symbols = tuple(sorted(weights))
    w = np.array([weights[s] for s in symbols], dtype=float)

    history = _load_covered(conn, symbols, as_of, start)
    held = [history.symbols.index(s) for s in symbols]  # leaves out a proxy that isn't held
    returns = fill_history(history)[:, held]
    portfolio = returns @ w

    cov = _core.covariance(returns, covariance.model, **covariance.params)
    return RiskReport(
        dates=history.dates,
        dates_dropped=history.dates_dropped,
        symbols=symbols,
        weights=w,
        estimated_days=(~history.observed[:, held]).sum(axis=0),
        returns=portfolio,
        volatility=_core.portfolio_volatility(w, cov),
        contributions=_core.risk_contributions(w, cov),
        correlation=_core.correlation(cov),
        tail=_core.tail_risk(portfolio, tail_risk.model, **tail_risk.params),
        drawdown=_core.drawdown_stats(portfolio),
    )


def _load_covered(
    conn: duckdb.DuckDBPyConnection, symbols: Sequence[str], as_of: datetime | None, start: date | None
) -> History:
    """The held symbols' history, plus the proxies if a late listing has to be filled in.

    The window starts at the oldest holding's first return, or the proxies' if that is
    later: before it there is nothing to estimate from.
    """
    history = load_history(conn, symbols, as_of, start)
    if history.observed.all():
        return history
    proxies = load_history(conn, DEFAULT_PROXIES, as_of, start)
    first = max(history.dates[0], proxies.dates[0]).item()
    return load_history(conn, {*symbols, *DEFAULT_PROXIES}, as_of, first)
