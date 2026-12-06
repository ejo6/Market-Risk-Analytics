"""How variance forecasts are scored and compared.

All functions take variances (not vols). `actual` is the realized-variance target and
`forecast` the model's prediction for the same rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import erfc, sqrt

import numpy as np


def qlike_loss(actual: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """Per-observation QLIKE, scaled so a perfect forecast scores 0:

        L = y/f - ln(y/f) - 1

    Primary loss for volatility forecasts, for two reasons:
    - It ranks forecasts correctly even when y is a noisy but unbiased proxy for the
      true variance (Patton 2011). MSE does not.
    - It depends on the ratio y/f, so one crash day doesn't swamp years of calm.
      Under-forecasting (ratio > 1) costs more than over-forecasting by the same factor,
      which is the right asymmetry for risk.
    """
    ratio = actual / forecast
    return ratio - np.log(ratio) - 1.0


@dataclass(frozen=True)
class MincerZarnowitz:
    intercept: float
    slope: float
    r_squared: float


def mincer_zarnowitz(actual: np.ndarray, forecast: np.ndarray) -> MincerZarnowitz:
    """Regress log(actual) on log(forecast). A calibrated forecaster has slope ~1 (and an
    intercept near 0, up to the log-proxy bias). Slope < 1: the model overreacts, its highs
    are too high and its lows too low. Slope > 1: it underreacts.
    """
    y, x = np.log(actual).ravel(), np.log(forecast).ravel()
    design = np.column_stack([np.ones_like(x), x])
    (intercept, slope), *_ = np.linalg.lstsq(design, y, rcond=None)
    residuals = y - design @ (intercept, slope)
    r_squared = 1.0 - residuals.var() / y.var()
    return MincerZarnowitz(float(intercept), float(slope), float(r_squared))


@dataclass(frozen=True)
class DieboldMariano:
    mean_loss_difference: float  # negative: model A has lower loss than B
    statistic: float
    p_value: float               # two-sided: is the loss difference real or noise?


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, horizon: int) -> DieboldMariano:
    """Test whether two forecasters' losses differ, from one loss per date for each.

    h-day targets overlap between neighbouring rows, so loss differences are autocorrelated
    up to lag h-1. The variance uses a Newey-West estimate with that many lags (Bartlett
    weights), otherwise the test is overconfident for h > 1.
    """
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = d.size
    mean_d = d.mean()
    centered = d - mean_d

    long_run_var = centered @ centered / n
    for lag in range(1, horizon):
        weight = 1.0 - lag / horizon
        long_run_var += 2.0 * weight * (centered[lag:] @ centered[:-lag]) / n

    if long_run_var <= 0:
        return DieboldMariano(float(mean_d), 0.0, 1.0)
    statistic = mean_d / sqrt(long_run_var / n)
    p_value = erfc(abs(statistic) / sqrt(2.0))  # two-sided normal tail
    return DieboldMariano(float(mean_d), float(statistic), float(p_value))


def proxy_bias(rv: np.ndarray, returns: np.ndarray) -> np.ndarray:
    """Per-asset mean(rv) / mean(r^2). Near 1 means the range-based proxy and squared
    returns agree on the level of variance.

    This matters because GARCH and EWMA forecast E[r^2] while HAR is fitted on rv. If the
    proxy is biased (range estimators tend to read low), QLIKE punishes the r^2 models for
    the proxy's bias, not for their dynamics.
    """
    return rv.mean(axis=0) / (returns**2).mean(axis=0)