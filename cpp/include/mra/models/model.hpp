#pragma once

// Model interfaces, one per family. A family is defined by its inputs and
// outputs, not by how it works: a classical EWMA estimator and an ONNX model
// trained in Python can both be CovarianceModels.
//
// Models are immutable once built: all configuration comes in through Params
// at construction, and estimate() is const. That makes one instance safe to
// share across threads (Monte Carlo, backtest sweeps) without locks.

#include "mra/types.hpp"

namespace mra {

// Estimates the N x N covariance matrix of daily returns.
class CovarianceModel {
public:
    virtual ~CovarianceModel() = default;

    // returns: T x N panel (see types.hpp). Result is N x N, symmetric, and
    // positive semi-definite.
    [[nodiscard]] virtual Matrix estimate(const MatrixRef& returns) const = 0;
};

struct TailRisk {
    double var;  // Value at Risk, positive loss fraction
    double es;   // Expected Shortfall (CVaR), positive loss fraction, es >= var
};

// Estimates one-day VaR and ES of a single return series, usually the
// portfolio return series w' r_t. Confidence comes from the "confidence" param.
class TailRiskModel {
public:
    virtual ~TailRiskModel() = default;

    [[nodiscard]] virtual TailRisk estimate(const VectorRef& returns) const = 0;
};

// Forecasts the variance of ONE asset over the next days, at every row
//
// returns: T simple daily returns. rv: T daily variance proxies (the lake's
// rv_daily), strictly positive. Both oldest first and aligned by row.
// Result: T-vector; entry t is the AVERAGE DAILY VARIANCE over days t+1 .. t+h,
// forecast at the close of day t from rows 0 .. t. Variance, not volatility:
// take the square root (and annualize) at the end, as with every other output.
//
// The whole path comes back, not just the last entry: walk-forward evaluation
// scores every row, and Filtered Historical Simulation needs the history to
// standardize past returns. Today's forecast is the last entry.
//
// The horizon h is part of the model, not an argument: GJR-GARCH takes it as a
// parameter, and HAR's fitted coefficients already belong to one horizon.
class VolForecastModel {
public:
    virtual ~VolForecastModel() = default;

    [[nodiscard]] virtual Vector forecast(const VectorRef& returns, const VectorRef& rv) const = 0;
};

}  // namespace mra
