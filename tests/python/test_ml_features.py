import numpy as np
import pytest

from mra.ml.features import HAR_FEATURES, har_features, trailing_mean
from mra.ml.targets import forward_mean


def test_forward_mean_averages_the_next_h_rows():
    x = np.arange(6.0)
    y = forward_mean(x, 2)
    assert y[0] == pytest.approx((1 + 2) / 2)  # rows 1 and 2, never row 0 itself
    assert y[3] == pytest.approx((4 + 5) / 2)
    assert np.isnan(y[4:]).all()                # window runs past the data


def test_trailing_mean_includes_today_and_works_on_panels():
    x = np.column_stack([np.arange(6.0), 10 * np.arange(6.0)])
    m = trailing_mean(x, 3)
    assert np.isnan(m[:2]).all()
    np.testing.assert_allclose(m[2], [1.0, 10.0])   # mean of rows 0, 1, 2
    np.testing.assert_allclose(m[5], [4.0, 40.0])


def test_har_features_shape_and_columns():
    rng = np.random.default_rng(0)
    rv = rng.uniform(1e-5, 1e-4, size=(40, 3))
    returns = rng.normal(0, 0.01, size=(40, 3))
    f = har_features(rv, returns)
    assert f.shape == (40, 3, len(HAR_FEATURES))
    np.testing.assert_allclose(f[:, :, 0], np.log(rv))                       # 1-day lag is rv itself
    np.testing.assert_allclose(f[30, :, 2], np.log(rv[9:31].mean(axis=0)))   # 22-day window
    assert (f[:, :, 3] <= 0).all()