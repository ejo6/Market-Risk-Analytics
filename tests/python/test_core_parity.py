"""Numerical parity: the C++ core must agree with numpy/scipy/sklearn.

Tests for stubs are marked `stub`: xfail while the C++ raises NotImplementedError,
and strict, so once you implement one the test XPASSes and the run fails until
you delete the marker. That deletion is your "done" signal.
"""

import numpy as np
import pytest

from mra import _core

stub = pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="C++ stub")


@pytest.fixture(scope="module")
def returns() -> np.ndarray:
    """750 days x 5 assets of fat-tailed (Student-t, df=4), correlated returns."""
    rng = np.random.default_rng(7)
    loadings = rng.normal(size=(5, 5)) * 0.004
    shocks = rng.standard_t(df=4, size=(750, 5))
    return shocks @ loadings.T + 0.0003


@pytest.fixture(scope="module")
def series(returns) -> np.ndarray:
    """An equal-weight portfolio's daily returns."""
    return returns @ np.full(returns.shape[1], 1 / returns.shape[1])


# -- Registry --


def test_list_models():
    names = [m["name"] for m in _core.list_models("covariance")]
    assert names == ["sample", "ewma", "ledoit_wolf"]
    ewma = next(m for m in _core.list_models("covariance") if m["name"] == "ewma")
    assert ewma["defaults"] == {"decay": 0.94}
    assert ewma["status"] == "ready"


def test_bad_inputs_raise_value_error(returns):
    with pytest.raises(ValueError, match="unknown model"):
        _core.covariance(returns, "nope")
    with pytest.raises(ValueError, match="no parameter 'decy'"):
        _core.covariance(returns, "ewma", decy=0.97)
    with pytest.raises(ValueError, match="unknown model family"):
        _core.list_models("nope")


# -- Covariance --


def test_sample_covariance_matches_numpy(returns):
    np.testing.assert_allclose(
        _core.covariance(returns, "sample"), np.cov(returns, rowvar=False), rtol=1e-12
    )


def test_memory_layout_does_not_matter(returns):
    c_order = np.ascontiguousarray(returns)
    f_order = np.asfortranarray(returns)
    np.testing.assert_array_equal(_core.covariance(c_order), _core.covariance(f_order))


def ewma_reference(r: np.ndarray, lam: float) -> np.ndarray:
    # Seed S_0 = 0, no demeaning (RiskMetrics). If you choose another seed in
    # C++, change it here too: this function IS the spec.
    s = np.zeros((r.shape[1], r.shape[1]))
    for row in r:
        s = lam * s + (1 - lam) * np.outer(row, row)
    return s



def test_ewma_matches_reference(returns):
    np.testing.assert_allclose(
        _core.covariance(returns, "ewma", decay=0.97),
        ewma_reference(returns, 0.97),
        rtol=1e-10,
    )


def test_ledoit_wolf_matches_sklearn(returns):
    sklearn_cov = pytest.importorskip("sklearn.covariance")
    expected = sklearn_cov.LedoitWolf().fit(returns).covariance_
    np.testing.assert_allclose(_core.covariance(returns, "ledoit_wolf"), expected, rtol=1e-10)


# -- Tail Risk --

@pytest.mark.parametrize("confidence", [0.95, 0.99, 0.999])
def test_historical_matches_numpy(series, confidence):
    q = np.quantile(series, 1 - confidence)  # numpy default: linear interpolation
    t = _core.tail_risk(series, "historical", confidence=confidence)
    assert t.var == pytest.approx(-q, rel=1e-12)
    assert t.es == pytest.approx(-series[series <= q].mean(), rel=1e-12)


@pytest.mark.parametrize("confidence", [0.95, 0.99])
def test_parametric_normal_matches_scipy(series, confidence):
    norm = pytest.importorskip("scipy.stats").norm
    mu, sigma = series.mean(), series.std(ddof=1)
    z = norm.ppf(1 - confidence)
    t = _core.tail_risk(series, "parametric_normal", confidence=confidence)
    assert t.var == pytest.approx(-(mu + sigma * z), rel=1e-8)
    assert t.es == pytest.approx(-(mu - sigma * norm.pdf(z) / (1 - confidence)), rel=1e-8)


# -- Portfolio --

def test_portfolio_volatility(returns):
    cov = np.cov(returns, rowvar=False)
    w = np.array([0.4, 0.3, 0.2, 0.2, -0.1])
    assert _core.portfolio_volatility(w, cov) == pytest.approx(np.sqrt(w @ cov @ w), rel=1e-12)


def test_risk_contributions(returns):
    cov = np.cov(returns, rowvar=False)
    w = np.array([0.4, 0.3, 0.2, 0.2, -0.1])
    sigma = np.sqrt(w @ cov @ w)
    np.testing.assert_allclose(_core.risk_contributions(w, cov), w * (cov @ w) / sigma, rtol=1e-12)


def test_correlation_matches_numpy(returns):
    np.testing.assert_allclose(
        _core.correlation(np.cov(returns, rowvar=False)), np.corrcoef(returns, rowvar=False), rtol=1e-12
    )


def test_vol_scaled_covariance_matches_numpy(returns):
    corr = np.corrcoef(returns, rowvar=False)
    sigma = np.linspace(0.005, 0.02, returns.shape[1])
    np.testing.assert_allclose(
        _core.vol_scaled_covariance(sigma, corr), np.outer(sigma, sigma) * corr, rtol=1e-12
    )

# -- Drawdown --


def test_drawdown_matches_numpy(series):
    wealth = np.cumprod(1 + series)
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    dd = 1 - wealth / peak
    d = _core.drawdown_stats(series)
    assert d.max_drawdown == pytest.approx(dd.max(), rel=1e-12)
    assert d.trough == int(dd.argmax())



# -- Volatility forecasting --
# These numpy functions were the step 2 harness. They are now the spec the core
# must match: change one and need change the other


def trailing_mean_reference(x: np.ndarray, window: int) -> np.ndarray:
    cumulative = np.cumsum(np.concatenate([[0.0], x]))
    out = np.full(x.shape, np.nan)
    out[window - 1:] = (cumulative[window:] - cumulative[:-window]) / window
    return out


def har_features_reference(returns: np.ndarray, rv: np.ndarray) -> np.ndarray:
    columns = [np.log(trailing_mean_reference(rv, lag)) for lag in (1, 5, 22)]
    return np.column_stack([*columns, np.minimum(returns, 0.0)])


def ewma_vol_reference(r: np.ndarray, decay: float) -> np.ndarray:
    out, variance = np.empty_like(r), 0.0
    for t, x in enumerate(r):
        variance = decay * variance + (1 - decay) * x * x
        out[t] = variance
    return out


def gjr_garch_reference(r: np.ndarray, p: dict, horizon: int) -> np.ndarray:
    next_day, variance = np.empty_like(r), p["initial_var"]
    for t, x in enumerate(r):
        variance = p["omega"] + (p["alpha"] + p["gamma"] * (x < 0)) * x * x + p["beta"] * variance
        next_day[t] = variance
    phi = p["alpha"] + p["beta"] + p["gamma"] / 2
    if horizon == 1 or phi >= 1:
        return next_day
    long_run = p["omega"] / (1 - phi)
    return long_run + (1 - phi**horizon) / (horizon * (1 - phi)) * (next_day - long_run)


GJR_PARAMS = {"omega": 2e-6, "alpha": 0.03, "gamma": 0.1, "beta": 0.9, "initial_var": 1e-4}
HAR_PARAMS = {"intercept": -0.9, "b_log_rv_1d": 0.35, "b_log_rv_5d": 0.3,
              "b_log_rv_22d": 0.25, "b_neg_return": -8.0, "resid_var": 0.4}
HAR_SLOPES = ("b_log_rv_1d", "b_log_rv_5d", "b_log_rv_22d", "b_neg_return")


@pytest.fixture(scope="module")
def asset(returns) -> tuple[np.ndarray, np.ndarray]:
    """One asset's returns and a noisy, strictly positive variance proxy."""
    r = returns[:, 0].copy()
    rv = r**2 * np.random.default_rng(11).uniform(0.5, 1.5, r.size) + 1e-8
    return r, rv


def test_har_features_match_reference(asset):
    r, rv = asset
    np.testing.assert_allclose(_core.har_features(r, rv), har_features_reference(r, rv), rtol=1e-9)


def test_ewma_vol_matches_reference(asset):
    r, rv = asset
    np.testing.assert_allclose(
        _core.vol_forecast(r, rv, "ewma", decay=0.97), ewma_vol_reference(r, 0.97), rtol=1e-12
    )


@pytest.mark.parametrize("horizon", [1, 5, 21])
def test_gjr_garch_matches_reference(asset, horizon):
    r, rv = asset
    np.testing.assert_allclose(
        _core.vol_forecast(r, rv, "gjr_garch", horizon=horizon, **GJR_PARAMS),
        gjr_garch_reference(r, GJR_PARAMS, horizon),
        rtol=1e-12,
    )


def test_har_forecast_matches_reference(asset):
    r, rv = asset
    slopes = np.array([HAR_PARAMS[k] for k in HAR_SLOPES])
    log_forecast = HAR_PARAMS["intercept"] + har_features_reference(r, rv) @ slopes
    expected = np.exp(log_forecast + HAR_PARAMS["resid_var"] / 2)
    np.testing.assert_allclose(_core.vol_forecast(r, rv, "har", **HAR_PARAMS), expected, rtol=1e-9)


def test_gjr_garch_matches_arch(asset):
    """Same parameters and starting variance as arch: the variance paths must agree.

    arch's sigma2[t] is the variance OF day t; the core's entry t is the variance for
    day t+1, so the core is arch shifted by one row.
    """
    arch = pytest.importorskip("arch")
    r, rv = asset
    scale = 100.0  # arch wants percent returns
    fit = arch.arch_model(r * scale, mean="Zero", vol="GARCH", p=1, o=1, q=1).fit(disp="off")
    arch_var = np.asarray(fit.conditional_volatility) ** 2 / scale**2

    params = {
        "omega": fit.params["omega"] / scale**2,
        "alpha": fit.params["alpha[1]"],
        "gamma": fit.params["gamma[1]"],
        "beta": fit.params["beta[1]"],
        "initial_var": arch_var[0],  # arch's backcast, so both start from the same variance
    }
    core = _core.vol_forecast(r, rv, "gjr_garch", **params)
    np.testing.assert_allclose(core[:-1], arch_var[1:], rtol=1e-8)


def test_vol_forecast_registry():
    models = {m["name"]: m for m in _core.list_models("vol_forecast")}
    assert list(models) == ["ewma", "gjr_garch", "har"]
    assert np.isnan(models["gjr_garch"]["defaults"]["omega"])  # NaN = comes from a fit
    assert models["gjr_garch"]["defaults"]["horizon"] == 1.0


def test_vol_forecast_rejects_missing_fit_and_bad_input(asset):
    r, rv = asset
    without_gamma = {k: v for k, v in GJR_PARAMS.items() if k != "gamma"}
    with pytest.raises(ValueError, match="fitted 'gamma'"):
        _core.vol_forecast(r, rv, "gjr_garch", **without_gamma)
    with pytest.raises(ValueError, match="same length"):
        _core.vol_forecast(r, rv[:10], "ewma")
    with pytest.raises(ValueError, match="strictly positive"):
        _core.har_features(r, np.zeros_like(rv))