"""Today's volatility forecasts from the live champions.

This is the serving path, run from Python: champion params from the registry in, one
forecast per symbol and horizon out, computed by the same core code the C++ API will run.
The portfolio line is step 6 at work: per-asset forecasts recombined with EWMA
correlations into a forecast covariance.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime

import duckdb
import numpy as np

from mra import _core
from mra.ml.data import Panel, read_panel
from mra.ml.models import build_model
from mra.ml.registry import ModelRegistry, VersionRef

TRADING_DAYS = 252
NO_CHAMPIONS = "no champions yet; run `mra-train train` first"
CORRELATION_DECAY = 0.94  # RiskMetrics: correlations from roughly the last 75 days


@dataclass(frozen=True)
class Forecast:
    as_of: np.datetime64            # last date in the panel; forecasts cover the days after it
    symbols: tuple[str, ...]
    horizons: tuple[int, ...]
    champions: dict[int, VersionRef]
    variance: np.ndarray            # (H, N) average daily variance over the next h days
    portfolio_variance: np.ndarray  # (H,) same, for the portfolio

    def annualized_vol(self) -> np.ndarray:
        return np.sqrt(TRADING_DAYS * self.variance)

    def annualized_portfolio_vol(self) -> np.ndarray:
        return np.sqrt(TRADING_DAYS * self.portfolio_variance)


def latest_forecast(registry: ModelRegistry, panel: Panel, weights: np.ndarray | None = None) -> Forecast:
    """Forecast every champion horizon from the panel's last row.

    weights: portfolio weights in panel.symbols order; default equal weight.
    """
    champions = registry.champions()
    if not champions:
        raise LookupError(NO_CHAMPIONS)

    n_assets = len(panel.symbols)
    weights = np.full(n_assets, 1.0 / n_assets) if weights is None else np.asarray(weights, float)
    correlation = _core.correlation(_core.covariance(panel.returns, "ewma", decay=CORRELATION_DECAY))

    horizons = tuple(sorted(champions))
    variance = np.empty((len(horizons), n_assets))
    portfolio_variance = np.empty(len(horizons))
    for i, horizon in enumerate(horizons):
        ref = champions[horizon].ref
        card = registry.card(ref)
        if tuple(card["symbols"]) != panel.symbols:
            raise ValueError(f"{ref} was trained on {card['symbols']}, not {list(panel.symbols)}; "
                             "retrain with `mra-train train`")

        model = build_model(ref.model, card["options"])
        variance[i] = model.predict(panel, registry.params(ref, horizon), horizon)[-1]

        forecast_cov = _core.vol_scaled_covariance(np.sqrt(variance[i]), correlation)
        portfolio_variance[i] = _core.portfolio_volatility(weights, forecast_cov) ** 2

    return Forecast(
        as_of=panel.dates[-1],
        symbols=panel.symbols,
        horizons=horizons,
        champions={h: champions[h].ref for h in horizons},
        variance=variance,
        portfolio_variance=portfolio_variance,
    )


def forecast_portfolio(
    conn: duckdb.DuckDBPyConnection,
    registry: ModelRegistry,
    weights: Mapping[str, float] | None = None,
    as_of: datetime | None = None,
) -> Forecast:
    """latest_forecast on fresh lake data, with weights by symbol (None = equal weight).

    Champions only cover the symbols they were trained on: one that isn't held gets weight
    0, and holding anything else is an error.
    """
    champions = registry.champions()
    if not champions:
        raise LookupError(NO_CHAMPIONS)
    card = registry.card(next(iter(champions.values())).ref)
    symbols = tuple(card["symbols"])

    vector = None
    if weights is not None:
        unknown = sorted(set(weights) - set(symbols))
        if unknown:
            raise ValueError(f"no forecast for {unknown}; the live models cover {list(symbols)}")
        vector = np.array([weights.get(s, 0.0) for s in symbols])

    # GARCH's initial variance belongs to the first training row, so start there too.
    start = date.fromisoformat(card["train_window"]["first"])
    return latest_forecast(registry, read_panel(conn, symbols, as_of, start), vector)


def format_forecast(forecast: Forecast) -> str:
    vol = forecast.annualized_vol()
    header = f"{'symbol':<12}" + "".join(f"{f'{h}d':>9}" for h in forecast.horizons)
    lines = [
        f"forecast after the close of {forecast.as_of}, annualized vol = sqrt(252 x daily variance)",
        header,
        "-" * len(header),
    ]
    for j, symbol in enumerate(forecast.symbols):
        lines.append(f"{symbol:<12}" + "".join(f"{vol[i, j]:>9.1%}" for i in range(len(forecast.horizons))))
    lines.append("-" * len(header))
    lines.append(f"{'portfolio':<12}" + "".join(f"{v:>9.1%}" for v in forecast.annualized_portfolio_vol()))
    lines.append("")
    lines += [f"{h:>3}d  {forecast.champions[h]}" for h in forecast.horizons]
    return "\n".join(lines)