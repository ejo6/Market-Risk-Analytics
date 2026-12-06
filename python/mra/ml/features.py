"""HAR features for the ML harness, computed by the C++ core.

Training and serving share this one implementation (cpp/src/features.cpp). This
module only reshapes: the core works on one asset at a time, the harness on panels.
"""

from __future__ import annotations

import numpy as np

from mra import _core

# Column order of _core.har_features (kHarFeatureCount in cpp/include/mra/features.hpp).
# The names double as HAR's parameter names: b_<feature>.
HAR_FEATURES = ("log_rv_1d", "log_rv_5d", "log_rv_22d", "neg_return")


def har_features(returns: np.ndarray, rv: np.ndarray) -> np.ndarray:
    """(T, N) panels -> (T, N, K) features, one core call per asset.

    Rows without 22 days of history are NaN in the rv columns.
    """
    per_asset = [_core.har_features(returns[:, i], rv[:, i]) for i in range(returns.shape[1])]
    return np.stack(per_asset, axis=1)