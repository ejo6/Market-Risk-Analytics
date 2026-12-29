"""The contract every volatility forecaster in the harness follows."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar, Protocol

import numpy as np

from mra import _core
from mra.ml.data import Panel
from mra.ml.splits import Fold

# Fitted parameters, JSON-serializable. This is what lands in params.json and what the C++
# core will read at serving time, so it holds plain numbers only.
Params = dict[str, Any]


class VolModel(Protocol):
    name: str
    # False if fit() returns the same params for every horizon, so one fit can serve them all.
    fit_uses_horizon: ClassVar[bool]

    def fit(self, panel: Panel, fold: Fold, horizon: int) -> Params:
        """Estimate parameters from data observable at the fold's refit time only:
        fold.history for return-based models, fold.labeled(horizon) for target-based ones.
        """
        ...

    def predict(self, panel: Panel, params: Params, horizon: int) -> np.ndarray:
        """(T, N) forecasts: row t is the average daily variance over t+1 .. t+horizon,
        forecast at the close of day t using rows up to and including t.

        The whole path comes back, not only the last row. The harness slices the test
        rows out of it, and Filtered Historical Simulation (FHS) VaR will need the history.
        """
        ...

def fit_horizons(model: VolModel, panel: Panel, fold: Fold, horizons: Sequence[int]) -> dict[int, Params]:
    """Fitted params per horizon, fitting only once when the fit doesn't use the horizon.
    GARCH fits take most of a training run, so this is where the time goes.
    """
    if model.fit_uses_horizon:
        return {h: model.fit(panel, fold, h) for h in horizons}
    params = model.fit(panel, fold, horizons[0])
    return {h: params for h in horizons}


def core_forecast(panel: Panel, model: str, params_per_asset: list[Params]) -> np.ndarray:
    """Run a core vol_forecast model on every asset column, with one params dict per
    asset. Returns (T, N), the shape VolModel.predict promises.

    This is the serving path: the same C++ code the API will run, fed the same params.
    """
    columns = [
        _core.vol_forecast(panel.returns[:, i], panel.rv[:, i], model, **params)
        for i, params in enumerate(params_per_asset)
    ]
    return np.column_stack(columns)