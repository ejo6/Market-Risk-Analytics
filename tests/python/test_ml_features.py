import numpy as np
import pytest

from mra import _core
from mra.ml.features import HAR_FEATURES, har_features
from mra.ml.targets import forward_mean


def test_forward_mean_averages_the_next_h_rows():
    x = np.arange(6.0)
    y = forward_mean(x, 2)
    assert y[0] == pytest.approx((1 + 2) / 2)  # rows 1 and 2, never row 0 itself
    assert y[3] == pytest.approx((4 + 5) / 2)
    assert np.isnan(y[4:]).all()                # window runs past the data


def test_panel_features_are_the_core_features_per_asset():
    rng = np.random.default_rng(0)
    returns = rng.normal(0, 0.01, size=(40, 3))
    rv = rng.uniform(1e-5, 1e-4, size=(40, 3))
    f = har_features(returns, rv)
    assert f.shape == (40, 3, len(HAR_FEATURES))
    np.testing.assert_array_equal(f[:, 1], _core.har_features(returns[:, 1], rv[:, 1]))