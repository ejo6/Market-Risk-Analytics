#include "mra/models/vol_forecast.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

#include "mra/features.hpp"
#include "mra/models/registry.hpp"

namespace mra {

namespace {

// A parameter that must come from a fit. Its registry default is NaN, so a
// missing value is caught here instead of running with a placeholder.
double fitted(const Params& p, std::string_view model, std::string_view key) {
    const double value = param(p, key);
    if (std::isnan(value)) {
        throw std::invalid_argument(std::string(model) + " needs a fitted '" + std::string(key) +
                                    "' parameter");
    }
    return value;
}

Index horizon_param(const Params& p) {
    const double h = param(p, "horizon");
    if (!(h >= 1.0) || h != std::floor(h)) {
        throw std::invalid_argument("horizon must be a whole number of days >= 1");
    }
    return static_cast<Index>(h);
}

void require_aligned(const VectorRef& returns, const VectorRef& rv) {
    if (returns.size() != rv.size()) {
        throw std::invalid_argument("returns and rv must have the same length, got " +
                                    std::to_string(returns.size()) + " and " +
                                    std::to_string(rv.size()));
    }
}

}  // namespace

// --- EWMA ---

EwmaVolForecast::EwmaVolForecast(const Params& p) : decay_(param(p, "decay")) {
    if (!(decay_ > 0.0 && decay_ < 1.0)) throw std::invalid_argument("decay must be in (0, 1)");
}

Vector EwmaVolForecast::forecast(const VectorRef& returns, const VectorRef& rv) const {
    require_aligned(returns, rv);

    Vector out(returns.size());
    double variance = 0.0;  // RiskMetrics seed, as in the ewma covariance
    for (Index t = 0; t < returns.size(); ++t) {
        variance = decay_ * variance + (1.0 - decay_) * returns[t] * returns[t];
        out[t] = variance;
    }
    return out;
}

// --- GJR_GARCH ---  

GjrGarchVolForecast::GjrGarchVolForecast(const Params& p)
    : omega_(fitted(p, "gjr_garch", "omega")),
      alpha_(fitted(p, "gjr_garch", "alpha")),
      gamma_(fitted(p, "gjr_garch", "gamma")),
      beta_(fitted(p, "gjr_garch", "beta")),
      initial_var_(fitted(p, "gjr_garch", "initial_var")),
      horizon_(horizon_param(p)) {
    // Keep variance non-negative for any return. arch fits within these bounds,
    // up to optimizer slack that fit_gjr_garch (Python) snaps back onto them.
    if (omega_ < 0.0 || alpha_ < 0.0 || beta_ < 0.0 || alpha_ + gamma_ < 0.0 || initial_var_ < 0.0) {
        throw std::invalid_argument(
            "gjr_garch needs omega, alpha, beta, initial_var >= 0 and alpha + gamma >= 0");
    }
}

Vector GjrGarchVolForecast::forecast(const VectorRef& returns, const VectorRef& rv) const {
    require_aligned(returns, rv);

    // Step 1: next-day variance at every row, out[t] = var[t+1].
    Vector next_day(returns.size());
    double variance = initial_var_;
    for (Index t = 0; t < returns.size(); ++t) {
        const double r = returns[t];
        const double shock_weight = alpha_ + (r < 0.0 ? gamma_ : 0.0);
        variance = omega_ + shock_weight * r * r + beta_ * variance;
        next_day[t] = variance;
    }

    // Step 2: average the k-step forecasts, k = 1 .. h. Each decays toward the
    // long-run level at rate phi, so the average is a geometric sum.
    const double phi = alpha_ + beta_ + gamma_ / 2.0;
    if (horizon_ == 1 || phi >= 1.0) return next_day;

    const auto h = static_cast<double>(horizon_);
    const double long_run = omega_ / (1.0 - phi);
    const double weight_on_next_day = (1.0 - std::pow(phi, h)) / (h * (1.0 - phi));
    return (long_run + weight_on_next_day * (next_day.array() - long_run)).matrix();
}

// --- HAR --- 

HarVolForecast::HarVolForecast(const Params& p)
    : intercept_(fitted(p, "har", "intercept")),
      slopes_(kHarFeatureCount),
      resid_var_(fitted(p, "har", "resid_var")) {
    slopes_ << fitted(p, "har", "b_log_rv_1d"), fitted(p, "har", "b_log_rv_5d"),
        fitted(p, "har", "b_log_rv_22d"), fitted(p, "har", "b_neg_return");
    if (resid_var_ < 0.0) throw std::invalid_argument("har resid_var must be >= 0");
}

Vector HarVolForecast::forecast(const VectorRef& returns, const VectorRef& rv) const {
    require_aligned(returns, rv);

    const Matrix features = har_features(returns, rv);
    const Vector log_forecast = (features * slopes_).array() + intercept_;
    // exp(E[log y]) is the median of y, below its mean; + resid_var / 2 corrects
    // that. NaN warm-up rows stay NaN.
    return (log_forecast.array() + resid_var_ / 2.0).exp().matrix();
}

}  // namespace mra