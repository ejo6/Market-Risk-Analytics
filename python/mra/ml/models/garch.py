"""GJR-GARCH(1,1): mean-reverting variance with a bigger response to drops.

    var[t+1] = omega + (alpha + gamma * 1[r_t < 0]) * r_t^2 + beta * var[t]

The model is fitted per asset by maximum likelihood in `arch`, with Student-t innovations
so fat tails don't distort the estimates. The forecast is the core's "gjr_garch"
vol_forecast: a recursion over plain parameters, which is why the model is stored as
numbers, not ONNX.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from mra.ml.data import Panel
from mra.ml.models.base import Params, core_forecast
from mra.ml.splits import Fold

# arch's optimizer expects returns in percent. Parameters that scale with variance
# (only omega here) come back multiplied by 100^2 and must be scaled back.
ARCH_SCALE = 100.0


@dataclass(frozen=True)
class GjrGarch:
    dist: str = "t"
    name: str = "gjr_garch"
    fit_uses_horizon: ClassVar[bool] = False  # the horizon only enters in predict()

    def fit(self, panel: Panel, fold: Fold, horizon: int) -> Params:
        # Fitted on returns, not targets, so the full history is fair game. The fit
        # doesn't depend on the horizon; only the forecast does.
        history = panel.returns[fold.history]
        return {
            symbol: fit_gjr_garch(history[:, i], self.dist)
            for i, symbol in enumerate(panel.symbols)
        }

    def predict(self, panel: Panel, params: Params, horizon: int) -> np.ndarray:
        # One fit serves every horizon: the horizon only changes how far the
        # forecast reverts toward the long-run level.
        per_asset = [{**params[symbol], "horizon": horizon} for symbol in panel.symbols]
        return core_forecast(panel, "gjr_garch", per_asset)


def fit_gjr_garch(returns: np.ndarray, dist: str) -> Params:
    from arch import arch_model  # optional dependency: pip install -e ".[ml]"

    model = arch_model(returns * ARCH_SCALE, mean="Zero", vol="GARCH", p=1, o=1, q=1, dist=dist)
    result = model.fit(disp="off")
    if result.convergence_flag != 0:
        warnings.warn(f"GJR-GARCH fit did not converge (flag {result.convergence_flag})", stacklevel=2)

    alpha = float(result.params["alpha[1]"])
    # arch constrains alpha + gamma >= 0 (a drop never lowers variance), but its optimizer
    # only meets that to ~1e-8. A fit on the bound (GLD: no extra reaction to drops) can
    # come back slightly past it, which the core rejects, so snap it onto the bound.
    gamma = max(float(result.params["gamma[1]"]), -alpha)

    return {
        "omega": float(result.params["omega"]) / ARCH_SCALE**2,
        "alpha": alpha,
        "gamma": gamma,
        "beta": float(result.params["beta[1]"]),
        # Starting point for the recursion, stored so predict() needs only the params.
        "initial_var": float(np.mean(returns**2)),
    }
