"""Log-HAR-RV with a leverage term, pooled across assets:

    log y[t] = b0 + b_1d log rv_1d[t] + b_5d log rv_5d[t] + b_22d log rv_22d[t] + b_neg min(r_t, 0)

where y[t] is the average daily variance over t+1 .. t+h. One regression per horizon.
- Logs: crash days don't dominate the fit, and forecasts can't go negative.
- Pooled: one set of coefficients for all assets. Far more data per coefficient than a
  fit per asset, and the lagged rv terms already carry each asset's own level.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mra.ml.data import Panel
from mra.ml.features import HAR_FEATURES, har_features
from mra.ml.models.base import Params
from mra.ml.splits import Fold
from mra.ml.targets import forward_mean


@dataclass(frozen=True)
class Har:
    name: str = "har"

    def fit(self, panel: Panel, fold: Fold, horizon: int) -> Params:
        rows = fold.labeled(horizon)  # only targets fully observed at refit time
        features = har_features(panel.rv, panel.returns)[rows]
        log_target = np.log(forward_mean(panel.rv, horizon))[rows]

        # Pool: every (date, asset) cell becomes one regression row.
        x = features.reshape(-1, len(HAR_FEATURES))
        y = log_target.reshape(-1)
        usable = np.isfinite(x).all(axis=1) & np.isfinite(y)  # drops the 22-day warm-up
        design = np.column_stack([np.ones(usable.sum()), x[usable]])

        coefficients, *_ = np.linalg.lstsq(design, y[usable], rcond=None)
        residuals = y[usable] - design @ coefficients

        params: Params = {"intercept": float(coefficients[0])}
        params.update({f"b_{name}": float(c) for name, c in zip(HAR_FEATURES, coefficients[1:])})
        params["resid_var"] = float(residuals.var())
        return params

    def predict(self, panel: Panel, params: Params, horizon: int) -> np.ndarray:
        features = har_features(panel.rv, panel.returns)
        slopes = np.array([params[f"b_{name}"] for name in HAR_FEATURES])
        log_forecast = params["intercept"] + features @ slopes
        # exp(E[log y]) is the median of y, which is below its mean. Adding half the
        # residual variance (log-normal correction) turns it back into a mean forecast.
        return np.exp(log_forecast + params["resid_var"] / 2)