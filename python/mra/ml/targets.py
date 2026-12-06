"""What the forecaster is graded against"""

from __future__ import annotations

import numpy as np


def forward_mean(x: np.ndarray, horizon: int) -> np.ndarray:
    """y[t] = mean(x[t+1 : t+1+horizon]) along axis 0.

    Row t is "known at the close of day t", so its target is the average over the NEXT
    `horizon` days. The last `horizon` rows are NaN: their window runs past the data.
    Applied to daily variance, this is the average daily variance to forecast; take the
    square root only at the end, because variances add over time and vols don't.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    cumulative = np.cumsum(x, axis=0)
    out = np.full(x.shape, np.nan)
    # sum of x[t+1 .. t+h] = cumulative[t+h] - cumulative[t]
    out[:-horizon] = (cumulative[horizon:] - cumulative[:-horizon]) / horizon
    return out