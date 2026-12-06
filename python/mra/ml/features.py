"""HAR features, prototyped in numpy.

Step 3 moves these into the C++ core (cpp/src/features.cpp) so training and serving
share one implementation. This file then becomes the parity reference in the tests.
"""

from __future__ import annotations

import numpy as np

# Daily, weekly and monthly memory: the three trading horizons HAR is built on.
HAR_LAGS = (1, 5, 22)
HAR_FEATURES = ("log_rv_1d", "log_rv_5d", "log_rv_22d", "neg_return")


def trailing_mean(x: np.ndarray, window: int) -> np.ndarray:
    """m[t] = mean(x[t-window+1 : t+1]) along axis 0, the window ending at (and including) t.
    The first window-1 rows are NaN: not enough history yet.
    """
    padded = np.concatenate([np.zeros((1, *x.shape[1:])), x])
    cumulative = np.cumsum(padded, axis=0)  # cumulative[k] = sum of x[:k]
    out = np.full(x.shape, np.nan)
    out[window - 1:] = (cumulative[window:] - cumulative[:-window]) / window
    return out


def har_features(rv: np.ndarray, returns: np.ndarray) -> np.ndarray:
    """(T, N) panels -> (T, N, K) features, columns in HAR_FEATURES order.

    - log mean rv over 1, 5 and 22 days: how persistent volatility is
    - min(r_t, 0): the leverage effect, vol rises more after drops than after rallies
    """
    columns = [np.log(trailing_mean(rv, lag)) for lag in HAR_LAGS]
    columns.append(np.minimum(returns, 0.0))
    return np.stack(columns, axis=-1)