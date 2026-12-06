// HAR features: warm-up, window alignment and input checks. Exact values are
// checked against the numpy reference in tests/python/test_core_parity.py.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>

#include "mra/features.hpp"

using namespace mra;
using Catch::Approx;

namespace {

// 40 days of positive, varying rv and mixed-sign returns.
Vector rv_series() {
    Vector rv(40);
    for (Index t = 0; t < rv.size(); ++t) rv[t] = 1e-4 * (1.5 + std::sin(0.3 * static_cast<double>(t)));
    return rv;
}

Vector return_series() {
    Vector r(40);
    for (Index t = 0; t < r.size(); ++t) r[t] = 0.01 * std::cos(0.7 * static_cast<double>(t));
    return r;
}

}  // namespace

TEST_CASE("trailing_mean ends its window at and including t", "[features]") {
    Vector x(6);
    x << 0, 1, 2, 3, 4, 5;
    const Vector m = trailing_mean(x, 3);

    CHECK(std::isnan(m[0]));
    CHECK(std::isnan(m[1]));
    CHECK(m[2] == Approx(1.0));  // mean of 0, 1, 2
    CHECK(m[5] == Approx(4.0));  // mean of 3, 4, 5
}

TEST_CASE("har_features columns", "[features]") {
    const Vector rv = rv_series();
    const Vector r = return_series();
    const Matrix f = har_features(r, rv);

    REQUIRE(f.rows() == 40);
    REQUIRE(f.cols() == kHarFeatureCount);

    // 1-day lag is log rv itself
    CHECK(f(0, 0) == Approx(std::log(rv[0])));
    // 22-day window at t = 30 covers rows 9 .. 30
    CHECK(f(30, 2) == Approx(std::log(rv.segment(9, 22).mean())));
    // leverage term is the negative part of the return
    for (Index t = 0; t < r.size(); ++t) CHECK(f(t, 3) == Approx(std::min(r[t], 0.0)));
}

TEST_CASE("har_features warm-up rows are NaN, the rest finite", "[features]") {
    const Matrix f = har_features(return_series(), rv_series());
    const Index warm_up = kHarLags.back() - 1;  // 21 rows before the first full 22-day window

    for (Index t = 0; t < warm_up; ++t) CHECK(std::isnan(f(t, 2)));
    CHECK(f.bottomRows(f.rows() - warm_up).allFinite());
}

TEST_CASE("har_features rejects bad input", "[features]") {
    Vector rv = rv_series();
    CHECK_THROWS_AS(har_features(return_series().head(10), rv), std::invalid_argument);

    rv[5] = 0.0;  // log(0)
    CHECK_THROWS_AS(har_features(return_series(), rv), std::invalid_argument);

    rv[5] = std::nan("");
    CHECK_THROWS_AS(har_features(return_series(), rv), std::invalid_argument);
}