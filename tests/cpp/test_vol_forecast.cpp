// Behaviour every volatility forecaster must show. Exact values are checked
// against numpy and arch in tests/python/test_core_parity.py.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include "mra/features.hpp"
#include "mra/models/registry.hpp"

using namespace mra;
using Catch::Approx;

namespace {

const Registry<VolForecastModel>& vol() { return default_registry().vol_forecast; }

// A plausible fitted GJR-GARCH: persistence phi = 0.03 + 0.9 + 0.1 / 2 = 0.98.
Params gjr(double horizon = 1.0) {
    return {{"omega", 2e-6}, {"alpha", 0.03}, {"gamma", 0.1},
            {"beta", 0.9},   {"initial_var", 1e-4}, {"horizon", horizon}};
}

Vector returns_series(Index n = 300) {
    Vector r(n);
    for (Index t = 0; t < n; ++t) {
        r[t] = 0.01 * std::sin(0.37 * static_cast<double>(t)) + 0.004 * std::cos(1.3 * static_cast<double>(t));
    }
    return r;
}

Vector rv_of(const Vector& r) { return (r.array().square() + 1e-8).matrix(); }

}  // namespace

TEST_CASE("vol_forecast models are registered", "[vol_forecast]") {
    const auto models = vol().list();
    REQUIRE(models.size() == 3);
    CHECK(models[0].name == "ewma");
    CHECK(models[1].name == "gjr_garch");
    CHECK(models[2].name == "har");
}

TEST_CASE("fitted parameters must be passed explicitly", "[vol_forecast]") {
    Params missing_gamma = gjr();
    missing_gamma.erase("gamma");  // falls back to the NaN default
    CHECK_THROWS_AS(vol().create("gjr_garch", missing_gamma), std::invalid_argument);
    CHECK_THROWS_AS(vol().create("har"), std::invalid_argument);
    CHECK_NOTHROW(vol().create("ewma"));  // nothing fitted: decay has a real default
}

TEST_CASE("bad parameters fail loudly", "[vol_forecast]") {
    CHECK_THROWS_AS(vol().create("ewma", {{"decay", 1.0}}), std::invalid_argument);
    CHECK_THROWS_AS(vol().create("gjr_garch", gjr(0.0)), std::invalid_argument);
    CHECK_THROWS_AS(vol().create("gjr_garch", gjr(2.5)), std::invalid_argument);
    Params negative = gjr();
    negative["omega"] = -1e-6;
    CHECK_THROWS_AS(vol().create("gjr_garch", negative), std::invalid_argument);
    Params drops_dampen = gjr();
    drops_dampen["gamma"] = -0.05;  // alpha + gamma = -0.02: drops would lower variance
    CHECK_THROWS_AS(vol().create("gjr_garch", drops_dampen), std::invalid_argument);
}

TEST_CASE("gjr_garch accepts a fit on the alpha + gamma >= 0 bound", "[vol_forecast]") {
    // GLD's real fit: no extra reaction to drops, gamma = -alpha (after
    // fit_gjr_garch snaps the optimizer's slack onto the bound).
    Params on_bound = gjr();
    on_bound["alpha"] = 0.0639;
    on_bound["gamma"] = -0.0639;
    CHECK_NOTHROW(vol().create("gjr_garch", on_bound));
}

TEST_CASE("one forecast per row, and inputs must line up", "[vol_forecast]") {
    const Vector r = returns_series();
    for (const auto& name : {"ewma", "gjr_garch"}) {
        const Params p = std::string(name) == "ewma" ? Params{} : gjr();
        auto model = vol().create(name, p);
        CHECK(model->forecast(r, rv_of(r)).size() == r.size());
        CHECK_THROWS_AS(model->forecast(r, rv_of(r).head(10)), std::invalid_argument);
    }
}

TEST_CASE("ewma follows its recursion from a zero seed", "[vol_forecast]") {
    Vector r(3);
    r << 0.01, -0.02, 0.005;
    const Vector v = vol().create("ewma", {{"decay", 0.9}})->forecast(r, rv_of(r));

    CHECK(v[0] == Approx(0.1 * 0.01 * 0.01));
    CHECK(v[1] == Approx(0.9 * v[0] + 0.1 * 0.02 * 0.02));
}

TEST_CASE("ewma matches the diagonal of the ewma covariance", "[vol_forecast]") {
    const Vector r = returns_series();
    const Vector v = vol().create("ewma", {{"decay", 0.94}})->forecast(r, rv_of(r));
    const Matrix s = default_registry().covariance.create("ewma", {{"decay", 0.94}})->estimate(r);
    CHECK(v[r.size() - 1] == Approx(s(0, 0)).epsilon(1e-12));
}

TEST_CASE("gjr_garch with omega = 0 and alpha + beta = 1 is ewma", "[vol_forecast]") {
    const Vector r = returns_series();
    const Params as_ewma{{"omega", 0.0}, {"alpha", 0.06}, {"gamma", 0.0},
                         {"beta", 0.94}, {"initial_var", 0.0}, {"horizon", 1.0}};
    const Vector garch = vol().create("gjr_garch", as_ewma)->forecast(r, rv_of(r));
    const Vector ewma = vol().create("ewma", {{"decay", 0.94}})->forecast(r, rv_of(r));
    CHECK(garch.isApprox(ewma, 1e-12));
}

TEST_CASE("gjr_garch reacts more to a drop than to a rally", "[vol_forecast]") {
    Vector drop(1), rally(1);
    drop << -0.03;
    rally << 0.03;
    auto model = vol().create("gjr_garch", gjr());
    CHECK(model->forecast(drop, rv_of(drop))[0] > model->forecast(rally, rv_of(rally))[0]);
}

TEST_CASE("gjr_garch long horizons revert toward the long-run level", "[vol_forecast]") {
    const double long_run = 2e-6 / (1.0 - 0.98);
    Vector crash(1);
    crash << -0.08;  // pushes next-day variance far above the long-run level

    const double one_day = vol().create("gjr_garch", gjr(1))->forecast(crash, rv_of(crash))[0];
    const double month = vol().create("gjr_garch", gjr(21))->forecast(crash, rv_of(crash))[0];
    CHECK(long_run < month);
    CHECK(month < one_day);
}

TEST_CASE("gjr_garch without a long-run level forecasts flat", "[vol_forecast]") {
    Params unit_root = gjr();
    unit_root["beta"] = 0.95;  // phi = 0.03 + 0.95 + 0.05 = 1.03
    const Vector r = returns_series();
    unit_root["horizon"] = 1;
    const Vector day = vol().create("gjr_garch", unit_root)->forecast(r, rv_of(r));
    unit_root["horizon"] = 21;
    const Vector month = vol().create("gjr_garch", unit_root)->forecast(r, rv_of(r));
    CHECK(day.isApprox(month));
}

TEST_CASE("har with only the 1-day slope forecasts today's rv", "[vol_forecast]") {
    const Params persistence{{"intercept", 0.0},   {"b_log_rv_1d", 1.0}, {"b_log_rv_5d", 0.0},
                             {"b_log_rv_22d", 0.0}, {"b_neg_return", 0.0}, {"resid_var", 0.0}};
    const Vector r = returns_series();
    const Vector rv = rv_of(r);
    const Vector f = vol().create("har", persistence)->forecast(r, rv);

    const Index warm_up = kHarLags.back() - 1;
    for (Index t = 0; t < warm_up; ++t) CHECK(std::isnan(f[t]));
    CHECK(f.tail(r.size() - warm_up).isApprox(rv.tail(r.size() - warm_up), 1e-12));
}

TEST_CASE("har log-normal correction scales the forecast by exp(resid_var / 2)", "[vol_forecast]") {
    Params p{{"intercept", 0.0},   {"b_log_rv_1d", 1.0}, {"b_log_rv_5d", 0.0},
             {"b_log_rv_22d", 0.0}, {"b_neg_return", 0.0}, {"resid_var", 0.0}};
    const Vector r = returns_series();
    const double plain = vol().create("har", p)->forecast(r, rv_of(r))[100];
    p["resid_var"] = 0.5;
    const double corrected = vol().create("har", p)->forecast(r, rv_of(r))[100];
    CHECK(corrected == Approx(plain * std::exp(0.25)));
}