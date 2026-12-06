#include "mra/features.hpp"

#include <limits>
#include <stdexcept>
#include <string>

namespace mra {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

}  // namespace

Vector trailing_mean(const VectorRef& x, Index window) {
    if (window < 1) throw std::invalid_argument("window must be at least 1");

    Vector out = Vector::Constant(x.size(), kNaN);
    // Each window is summed directly rather than with a running sum: windows are
    // at most 22 long, and a running sum drifts over thousands of rows.
    for (Index t = window - 1; t < x.size(); ++t) {
        out[t] = x.segment(t - window + 1, window).mean();
    }
    return out;
}

Matrix har_features(const VectorRef& returns, const VectorRef& rv) {
    if (returns.size() != rv.size()) {
        throw std::invalid_argument("returns and rv must have the same length, got " +
                                    std::to_string(returns.size()) + " and " +
                                    std::to_string(rv.size()));
    }
    if (!(rv.array() > 0.0).all()) {  // also catches NaN: NaN > 0 is false
        throw std::invalid_argument("rv must be strictly positive (features take its log)");
    }

    Matrix features(rv.size(), kHarFeatureCount);
    for (std::size_t i = 0; i < kHarLags.size(); ++i) {
        features.col(static_cast<Index>(i)) = trailing_mean(rv, kHarLags[i]).array().log();
    }
    features.col(kHarFeatureCount - 1) = returns.cwiseMin(0.0);
    return features;
}

}  // namespace mra