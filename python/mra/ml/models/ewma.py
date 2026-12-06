"""EWMA (RiskMetrics) variance: the baseline every other model must beat."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mra.ml.data import Panel
from mra.ml.models.base import Params
from mra.ml.splits import Fold


@dataclass(frozen=True)
class Ewma:
    decay: float = 0.94
    name: str = "ewma"

    def fit(self, panel: Panel, fold: Fold, horizon: int) -> Params:
        return {"decay": self.decay}  # nothing to estimate: the decay is fixed by convention

    def predict(self, panel: Panel, params: Params, horizon: int) -> np.ndarray:
        """var[t] = decay * var[t-1] + (1 - decay) * r_t^2, seeded at zero like the core's
        ewma covariance. Early rows read low until the seed washes out (about 75 days at
        0.94), well inside the walk-forward warm-up.

        The forecast is flat in the horizon: EWMA has no long-run level to revert to, so
        after a spike its 21-day forecast is as high as its 1-day forecast.
        """
        decay = params["decay"]
        squared = panel.returns**2
        variance = np.empty_like(squared)
        current = np.zeros(squared.shape[1])
        for t in range(len(squared)):
            current = decay * current + (1.0 - decay) * squared[t]
            variance[t] = current
        return variance