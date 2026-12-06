"""GJR-GARCH(1,1): mean-reverting variance with a bigger response to drops.

    var[t+1] = omega + (alpha + gamma * 1[r_t < 0]) * r_t^2 + beta * var[t]

The model is fitted per asset by maximum likelihood in `arch`, with Student-t innovations
so fat tails don't distort the estimates. Prediction is a recursion done here and, from
step 3 on, in the C++ core. That is why the model is stored as plain parameters, not ONNX.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from mra.ml.data import Panel
from mra.ml.models.base import Params
from mra.ml.splits import Fold

# arch's optimizer expects returns in percent. Parameters that scale with variance
# (only omega here) come back multiplied by 100^2 and must be scaled back.
ARCH_SCALE = 100.0


@dataclass(frozen=True)
class GjrGarch:
    dist: str = "t"
    name: str = "gjr_garch"

    def fit(self, panel: Panel, fold: Fold, horizon: int) -> Params:
        # Fitted on returns, not targets, so the full history is fair game. The fit
        # doesn't depend on the horizon; only the forecast does.
        history = panel.returns[fold.history]
        return {
            symbol: fit_gjr_garch(history[:, i], self.dist)
            for i, symbol in enumerate(panel.symbols)
        }

    def predict(self, panel: Panel, params: Params, horizon: int) -> np.ndarray:
        forecasts = np.empty_like(panel.returns)
        for i, symbol in enumerate(panel.symbols):
            p = params[symbol]
            next_day = next_day_variance(panel.returns[:, i], p)
            forecasts[:, i] = mean_variance_over_horizon(next_day, p, horizon)
        return forecasts


def fit_gjr_garch(returns: np.ndarray, dist: str) -> Params:
    from arch import arch_model  # optional dependency: pip install -e ".[ml]"

    model = arch_model(returns * ARCH_SCALE, mean="Zero", vol="GARCH", p=1, o=1, q=1, dist=dist)
    result = model.fit(disp="off")
    if result.convergence_flag != 0:
        warnings.warn(f"GJR-GARCH fit did not converge (flag {result.convergence_flag})", stacklevel=2)

    return {
        "omega": float(result.params["omega"]) / ARCH_SCALE**2,
        "alpha": float(result.params["alpha[1]"]),
        "gamma": float(result.params["gamma[1]"]),
        "beta": float(result.params["beta[1]"]),
        # Starting point for the recursion, stored so predict() needs only the params.
        "initial_var": float(np.mean(returns**2)),
    }


def next_day_variance(returns: np.ndarray, p: Params) -> np.ndarray:
    """out[t] = var[t+1], the variance for the next day, known at the close of day t."""
    out = np.empty_like(returns)
    variance = p["initial_var"]
    for t, r in enumerate(returns):
        shock_weight = p["alpha"] + (p["gamma"] if r < 0 else 0.0)
        variance = p["omega"] + shock_weight * r * r + p["beta"] * variance
        out[t] = variance
    return out


def mean_variance_over_horizon(next_day: np.ndarray, p: Params, horizon: int) -> np.ndarray:
    """Average of the k-step forecasts for k = 1 .. h.

    GJR reverts to long_run = omega / (1 - phi) at rate phi = alpha + beta + gamma/2
    (gamma/2: half the shocks are negative under a symmetric distribution):

        E_t[var[t+k]] = long_run + phi^(k-1) * (var[t+1] - long_run)

    Averaging k = 1 .. h turns phi^(k-1) into a geometric sum.
    """
    phi = p["alpha"] + p["beta"] + p["gamma"] / 2
    if horizon == 1 or phi >= 1.0:
        return next_day  # phi >= 1: the fit has no long-run level, so forecast flat like EWMA
    long_run = p["omega"] / (1.0 - phi)
    weight_on_today = (1.0 - phi**horizon) / (horizon * (1.0 - phi))
    return long_run + weight_on_today * (next_day - long_run)