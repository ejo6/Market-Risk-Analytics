"""One full portfolio analysis: refresh prices, build the risk report, forecast volatility.

The latest one is kept in MRA_DATA_DIR/analysis/latest.json, so it survives a restart.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import duckdb

from mra.history import DEFAULT_PROXIES
from mra.ingest.meta import Meta
from mra.ingest.providers.base import PriceProvider
from mra.ingest.run import refresh_daily
from mra.market import coverage, trading_days_since
from mra.ml.config import VolForecastConfig
from mra.ml.forecast import Forecast, forecast_portfolio
from mra.ml.registry import ModelRegistry
from mra.paths import DataPaths
from mra.risk import ModelChoice, RiskReport, risk_report
from mra.views import connect_lake


@dataclass(frozen=True)
class ForecastGap:
    """Why there is no volatility forecast, and what retraining on the holdings would take."""

    uncovered: tuple[str, ...]  # holdings the live models weren't trained on; empty: no models yet
    train_from: date            # training only uses dates every symbol has
    limited_by: str | None      # the holding that pushes train_from past the configured start
    can_train: bool             # enough history is left to train and test on


@dataclass(frozen=True)
class Analysis:
    report: RiskReport
    forecast: Forecast | None
    gap: ForecastGap | None     # set when forecast is None
    warnings: tuple[str, ...]   # prices that couldn't be refreshed


def analyze(
    weights: Mapping[str, float],
    provider: PriceProvider,
    paths: DataPaths,
    config: VolForecastConfig,
    covariance: ModelChoice,
    tail_risk: ModelChoice,
) -> Analysis:
    registry = ModelRegistry(paths)
    covered = _covered_symbols(registry)
    # The forecast only uses dates every trained symbol has, so a stale one would hold it back.
    also = [s for s in covered if s not in weights] if set(weights) <= set(covered) else []
    issues = refresh(paths, provider, [*weights, *also])

    with _lake(paths, issues) as conn:
        _require_prices(conn, weights, issues)
        now = datetime.now(UTC)
        report = risk_report(conn, weights, covariance, tail_risk, now)
        gap = forecast_gap(conn, config, covered, weights)
        forecast = None if gap else forecast_portfolio(conn, registry, weights, now)
    return Analysis(report, forecast, gap, describe(issues))


def refresh(paths: DataPaths, provider: PriceProvider, symbols: Sequence[str]) -> dict[str, str]:
    """Fetch new prices. Returns what went wrong, by symbol."""
    with Meta(paths.meta_db) as meta:
        run_id = refresh_daily(symbols, provider, paths, meta)
        if run_id is None:
            return {}
        return {symbol: text for symbol, severity, text in meta.issues(run_id) if severity != "warn"}


def describe(issues: Mapping[str, str]) -> tuple[str, ...]:
    """One line per problem, not per symbol: being offline is a single problem."""
    symbols: dict[str, list[str]] = {}
    for symbol, text in issues.items():
        symbols.setdefault(text, []).append(symbol)
    return tuple(text if names == [n for n in names if n in text] else f"{text} ({', '.join(names)})"
                 for text, names in symbols.items())


def with_holdings(config: VolForecastConfig, holdings: Sequence[str]) -> VolForecastConfig:
    """The training config with the holdings added to its symbols."""
    return dataclasses.replace(config, symbols=tuple(dict.fromkeys([*config.symbols, *holdings])))


def forecast_gap(
    conn: duckdb.DuckDBPyConnection,
    config: VolForecastConfig,
    covered: Sequence[str],
    holdings: Sequence[str],
) -> ForecastGap | None:
    """None when the live models cover every holding."""
    uncovered = tuple(s for s in holdings if s not in covered)
    if covered and not uncovered:
        return None
    # Configured symbols may not be ingested yet, but the config already starts after they list.
    listed = {row["symbol"]: row["first"] for row in coverage(conn) if row["symbol"] in set(holdings)}
    youngest = max(listed, key=listed.__getitem__)
    start = max(listed[youngest], config.start or date.min)
    limited = start > (config.start or date.min)
    days = trading_days_since(conn, DEFAULT_PROXIES[0], start)
    return ForecastGap(
        uncovered=uncovered if covered else (),
        train_from=start,
        limited_by=youngest if limited else None,
        can_train=days > config.min_train_days + config.refit_every_days,
    )


def _covered_symbols(registry: ModelRegistry) -> list[str]:
    champions = registry.champions()
    return registry.card(next(iter(champions.values())).ref)["symbols"] if champions else []


def _lake(paths: DataPaths, issues: Mapping[str, str]) -> duckdb.DuckDBPyConnection:
    try:
        return connect_lake(paths)
    except FileNotFoundError:
        raise ValueError("; ".join(describe(issues)) or "no prices could be fetched") from None


def _require_prices(conn: duckdb.DuckDBPyConnection, symbols: Sequence[str], issues: Mapping[str, str]) -> None:
    have = {row["symbol"] for row in coverage(conn)}
    missing = [s for s in symbols if s not in have]
    if missing:
        raise ValueError("; ".join(describe({s: issues.get(s, "no prices found") for s in missing})))


# ---- the latest analysis ----


def save_latest(paths: DataPaths, analysis: dict[str, Any]) -> None:
    file = paths.latest_analysis
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".json.tmp")  # write then rename, so a reader never sees half a file
    tmp.write_text(json.dumps(analysis))
    tmp.replace(file)


def load_latest(paths: DataPaths) -> dict[str, Any] | None:
    file = paths.latest_analysis
    return json.loads(file.read_text()) if file.exists() else None
