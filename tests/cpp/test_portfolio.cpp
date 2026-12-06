#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "mra/drawdown.hpp"
#include "mra/portfolio.hpp"

using namespace mra;
using Catch::Approx;

namespace {

// Two assets: 20% and 10% daily vol (absurd, but round), correlation 0.5.
Matrix cov2() {
    Matrix s(2, 2);
    s << 0.04, 0.01,
         0.01, 0.01;
    return s;
}

}  // namespace

TEST_CASE("portfolio volatility by hand", "[portfolio]") {
    Vector w(2);
    w << 0.5, 0.5;
    // w'Sw = .25*.04 + 2*.25*.01 + .25*.01 = .0175
    CHECK(portfolio_volatility(w, cov2()) == Approx(std::sqrt(0.0175)));
}

TEST_CASE("portfolio volatility rejects mismatched shapes", "[portfolio]") {
    Vector w(3);
    w << 1, 0, 0;
    CHECK_THROWS_AS(portfolio_volatility(w, cov2()), std::invalid_argument);
}

TEST_CASE("all-zero weights", "[portfolio]") {
    Vector w(2);
    w << 0.0, 0.0;
    const Vector rc = risk_contributions(w, cov2());
    CHECK(rc.isZero());
}

TEST_CASE("risk contributions sum to portfolio volatility", "[portfolio]") {
    Vector w(2);
    w << 0.5, 0.5;
    const Vector rc = risk_contributions(w, cov2());
    CHECK(rc.sum() == Approx(portfolio_volatility(w, cov2())));    // The riskier asset contributes more at equal weight
    CHECK(rc(0) > rc(1));
}

TEST_CASE("drawdown of a simple path", "[drawdown]") {
    // 1.0 -> 1.1 -> 0.88 -> 0.968 -> 1.1616
    Vector r(4);
    r << 0.10, -0.20, 0.10, 0.20;
    const DrawdownStats d = drawdown_stats(r);
    CHECK(d.max_drawdown == Approx(0.20));
    CHECK(d.peak == 0);
    CHECK(d.trough == 1);
}

TEST_CASE("drawdown of a series that only rises", "[drawdown]") {
    Vector r = Vector::Constant(10, 0.01);
    CHECK(drawdown_stats(r).max_drawdown == 0.0);
}


TEST_CASE("correlation of a known covariance", "[portfolio]") {
    // cov2: vols 0.2 and 0.1, covariance 0.01 -> correlation 0.01 / (0.2 * 0.1) = 0.5
    const Matrix r = correlation(cov2());
    CHECK(r(0, 0) == 1.0);
    CHECK(r(1, 1) == 1.0);
    CHECK(r(0, 1) == Approx(0.5));
    CHECK(r(1, 0) == Approx(0.5));
}

TEST_CASE("vol_scaled_covariance rebuilds the covariance it came from", "[portfolio]") {
    const Matrix s = cov2();
    const Vector sigma = s.diagonal().array().sqrt();
    CHECK(vol_scaled_covariance(sigma, correlation(s)).isApprox(s, 1e-14));
}

TEST_CASE("vol_scaled_covariance rescales volatility, keeps correlation", "[portfolio]") {
    Vector stressed(2);
    stressed << 0.4, 0.1;  // first asset's vol doubles
    const Matrix s = vol_scaled_covariance(stressed, correlation(cov2()));
    CHECK(s(0, 0) == Approx(0.16));
    CHECK(s(0, 1) == Approx(0.5 * 0.4 * 0.1));
    CHECK(correlation(s).isApprox(correlation(cov2())));
}

TEST_CASE("correlation and vol_scaled_covariance reject bad input", "[portfolio]") {
    Matrix flat = cov2();
    flat(1, 1) = 0.0;  // a constant series
    CHECK_THROWS_AS(correlation(flat), std::invalid_argument);

    Vector three(3);
    three << 0.1, 0.1, 0.1;
    CHECK_THROWS_AS(vol_scaled_covariance(three, correlation(cov2())), std::invalid_argument);

    Vector negative(2);
    negative << -0.1, 0.1;
    CHECK_THROWS_AS(vol_scaled_covariance(negative, correlation(cov2())), std::invalid_argument);
}
