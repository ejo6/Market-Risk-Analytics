#pragma once

// Features for learned volatility models, computed once here so training
// (Python, through pybind11) and serving (C++) use the same code
//
// Warm up rows that don't have enough history are NaN. That is the one place
// the core emits NaN: callers drop those rows, they are never inputs

#include <array>

#include "mra/types.hpp"

namespace mra {

// Daily, weekly and monthly memory: the three trading horizons HAR is built on.
inline constexpr std::array<Index, 3> kHarLags{1, 5, 22};

// Columns of har_features, in order:
//   0  log_rv_1d    log mean rv over the last 1 day
//   1  log_rv_5d    ... last 5 days
//   2  log_rv_22d   ... last 22 days
//   3  neg_return   min(r_t, 0), the leverage effect
// mra.ml.features.HAR_FEATURES names them on the Python side; keep the two in step.
inline constexpr Index kHarFeatureCount = static_cast<Index>(kHarLags.size()) + 1;

// m[t] = mean(x[t - window + 1 .. t]), the window ending at and including t.
// The first window - 1 entries are NaN.
[[nodiscard]] Vector trailing_mean(const VectorRef& x, Index window);

// T x kHarFeatureCount feature matrix for one asset. returns and rv are aligned
// T-vectors (rv: daily variance proxy, strictly positive). Row t uses data up
// to and including t; rows before the longest lag are NaN in the rv columns.
[[nodiscard]] Matrix har_features(const VectorRef& returns, const VectorRef& rv);

}  // namespace mra