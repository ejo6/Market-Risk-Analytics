"""EWMA (RiskMetrics) variance: the baseline every other model must beat."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from mra.ml.data import Panel
from mra.ml.models.base import Params, core_forecast
from mra.ml.splits import Fold


@dataclass(frozen=True)
class Ewma:
    decay: float = 0.94
    name: str = "ewma"
    fit_uses_horizon: ClassVar[bool] = False  # nothing is fitted

    def fit(self, panel: Panel, fold: Fold, horizon: int) -> Params:
        return {"decay": self.decay}  # nothing to estimate: the decay is fixed by convention

    def predict(self, panel: Panel, params: Params, horizon: int) -> np.ndarray:
        """var[t] = decay * var[t-1] + (1 - decay) * r_t^2, seeded at zero, computed by the
        core's "ewma" vol_forecast. Flat in the horizon: EWMA has no long-run level to
        revert to, so the horizon is not passed on.
        """
        return core_forecast(panel, "ewma", [params] * len(panel.symbols))