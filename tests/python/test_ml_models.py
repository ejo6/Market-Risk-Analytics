import numpy as np
import pytest

from mra.ml.data import Panel
from mra.ml.features import HAR_FEATURES
from mra.ml.models import build_model
from mra.ml.models.ewma import Ewma
from mra.ml.models.garch import GjrGarch, mean_variance_over_horizon, next_day_variance
from mra.ml.models.har import Har
from mra.ml.splits import Fold


def simulate_gjr(n, omega=2e-6, alpha=0.03, gamma=0.1, beta=0.9, seed=0):
    """Returns and true next-day variances from a GJR-GARCH with normal shocks."""
    rng = np.random.default_rng(seed)
    phi = alpha + beta + gamma / 2
    variance = omega / (1 - phi)
    returns = np.empty(n)
    for t in range(n):
        returns[t] = np.sqrt(variance) * rng.standard_normal()
        variance = omega + (alpha + gamma * (returns[t] < 0)) * returns[t] ** 2 + beta * variance
    return returns


def panel_from(returns, rv=None):
    returns = returns.reshape(len(returns), -1)
    rv = returns**2 if rv is None else rv.reshape(returns.shape)
    dates = np.arange(len(returns)).astype("datetime64[D]")
    return Panel(dates, tuple(f"S{i}" for i in range(returns.shape[1])), returns, np.maximum(rv, 1e-10))


def test_ewma_matches_its_recursion():
    returns = np.array([0.01, -0.02, 0.005])
    variance = Ewma(decay=0.9).predict(panel_from(returns), {"decay": 0.9}, horizon=1)[:, 0]
    expected_t1 = 0.9 * (0.1 * 0.01**2) + 0.1 * 0.02**2
    assert variance[1] == pytest.approx(expected_t1)


def test_garch_without_omega_and_unit_persistence_is_ewma():
    returns = np.random.default_rng(1).normal(0, 0.01, 300)
    ewma = Ewma(decay=0.94).predict(panel_from(returns), {"decay": 0.94}, horizon=1)[:, 0]
    as_garch = {"omega": 0.0, "alpha": 0.06, "gamma": 0.0, "beta": 0.94, "initial_var": 0.0}
    np.testing.assert_allclose(next_day_variance(returns, as_garch), ewma)


def test_garch_reacts_more_to_drops():
    p = {"omega": 1e-6, "alpha": 0.03, "gamma": 0.1, "beta": 0.9, "initial_var": 1e-4}
    after_drop = next_day_variance(np.array([-0.03]), p)[0]
    after_rally = next_day_variance(np.array([0.03]), p)[0]
    assert after_drop > after_rally


def test_long_horizon_forecast_reverts_toward_the_long_run_level():
    p = {"omega": 2e-6, "alpha": 0.03, "gamma": 0.1, "beta": 0.9}
    long_run = p["omega"] / (1 - 0.98)
    spike = np.array([10 * long_run])
    one_day = mean_variance_over_horizon(spike, p, 1)[0]
    month = mean_variance_over_horizon(spike, p, 21)[0]
    assert long_run < month < one_day


def test_garch_fit_recovers_simulated_parameters():
    pytest.importorskip("arch")
    returns = simulate_gjr(8000)
    params = GjrGarch(dist="normal").fit(panel_from(returns), Fold(8000, 8000), horizon=1)["S0"]
    assert params["alpha"] + params["beta"] + params["gamma"] / 2 == pytest.approx(0.98, abs=0.02)
    assert params["gamma"] > params["alpha"]


def test_har_recovers_coefficients_from_its_own_model():
    rng = np.random.default_rng(5)
    n, assets = 3000, 3
    # Build rv from a log-HAR process so the regression has known true coefficients.
    log_rv = np.full((n, assets), np.log(1e-4))
    returns = rng.normal(0, 0.01, (n, assets))
    for t in range(22, n):
        log_rv[t] = (-1.0 + 0.4 * log_rv[t - 1] + 0.3 * log_rv[t - 5:t].mean(0)
                     + 0.2 * log_rv[t - 22:t].mean(0) + rng.normal(0, 0.3, assets))
    panel = panel_from(returns, np.exp(log_rv))
    params = Har().fit(panel, Fold(n, n), horizon=1)
    assert set(params) == {"intercept", "resid_var", *(f"b_{f}" for f in HAR_FEATURES)}
    assert params["b_log_rv_1d"] > params["b_log_rv_22d"] > 0
    forecast = Har().predict(panel, params, horizon=1)
    assert np.isnan(forecast[:21]).all() and np.isfinite(forecast[21:]).all()


def test_unknown_model_or_option_fails_loudly():
    with pytest.raises(ValueError, match="unknown model"):
        build_model("lstm", {})
    with pytest.raises(TypeError):
        build_model("ewma", {"decy": 0.97})