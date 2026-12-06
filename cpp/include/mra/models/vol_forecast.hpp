#pragma once

// Volatility forecasters (family "vol_forecast"). Interface and output
// convention: VolForecastModel in model.hpp.
//
// Fitting happens in Python (mra.ml); these classes only run fitted parameters
// forward. Parameters that come from a fit have NaN as their registry default,
// so forgetting one fails loudly instead of silently using a made-up value.
//
// Parity targets: the numpy references in tests/python/test_core_parity.py,
// and arch's conditional_volatility for GJR-GARCH.

#include "mra/models/model.hpp"

namespace mra {

// "ewma": RiskMetrics variance, the baseline.
//   var[t] = decay * var[t-1] + (1 - decay) * r_t^2,   var[-1] = 0
// Same recursion and seed as the "ewma" covariance: the forecast at row t is
// the diagonal of covariance("ewma") over rows 0 .. t.
// Flat in the horizon: EWMA has no long-run level to revert to, so it has no
// horizon parameter. Ignores rv.
// Params: decay (default 0.94).
class EwmaVolForecast final : public VolForecastModel {
public:
    explicit EwmaVolForecast(const Params& p);
    [[nodiscard]] Vector forecast(const VectorRef& returns, const VectorRef& rv) const override;

private:
    double decay_;
};

// "gjr_garch": GJR-GARCH(1,1), mean-reverting with a bigger response to drops.
//   var[t+1] = omega + (alpha + gamma * 1[r_t < 0]) * r_t^2 + beta * var[t]
//   starting from var[0] = initial_var
// h-day average, with phi = alpha + beta + gamma / 2 and long_run = omega / (1 - phi):
//   long_run + (var[t+1] - long_run) * (1 - phi^h) / (h (1 - phi))
// If phi >= 1 the fit has no long-run level, and the forecast stays flat.
// Ignores rv.
// Params (fitted, per asset): omega, alpha, gamma, beta, initial_var.
// Params (choice): horizon in trading days (default 1).
class GjrGarchVolForecast final : public VolForecastModel {
public:
    explicit GjrGarchVolForecast(const Params& p);
    [[nodiscard]] Vector forecast(const VectorRef& returns, const VectorRef& rv) const override;

private:
    double omega_, alpha_, gamma_, beta_, initial_var_;
    Index horizon_;
};

// "har": log-HAR-RV with a leverage term, on the features in mra/features.hpp.
//   log y[t] = intercept + b_log_rv_1d x0 + b_log_rv_5d x1 + b_log_rv_22d x2 + b_neg_return x3
//   forecast = exp(log y[t] + resid_var / 2)       (log-normal mean correction)
// The coefficients were fitted for one horizon, so there is no horizon parameter.
// Rows before the 22-day warm-up are NaN.
// Params (fitted, pooled across assets): intercept, b_log_rv_1d, b_log_rv_5d,
// b_log_rv_22d, b_neg_return, resid_var.
class HarVolForecast final : public VolForecastModel {
public:
    explicit HarVolForecast(const Params& p);
    [[nodiscard]] Vector forecast(const VectorRef& returns, const VectorRef& rv) const override;

private:
    double intercept_;
    Vector slopes_;  // one per har_features column
    double resid_var_;
};

}  // namespace mra