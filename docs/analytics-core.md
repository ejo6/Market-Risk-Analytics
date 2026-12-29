# Analytics Core

The C++ library `mra_core` (`cpp/`) does the numerics: covariance, tail risk, portfolio risk, and drawdown. It is exposed to Python as `mra._core` through pybind11 (`bindings/module.cpp`).

## Boundary

```
DuckDB returns view -> Python (numpy T x N + symbol list) -> pybind11 -> mra_core (Eigen only)
```

The core has **no I/O**: Mainly done because I don't want to work with any C++ API libraries that could just be python. No DuckDB, no Parquet, no ticker symbols. It takes matrices and returns matrices, which keeps it fast to compile, easy to test, and identical whether Python, a CLI, or the API calls it. 

## Conventions

Every function and model follows these (see `cpp/include/mra/types.hpp`):

- A returns panel is **T x N**: rows are dates (oldest first), columns are assets.
- Returns are **simple daily total returns** from the lake's returns view.
- **No NaNs**: align symbols and drop gaps before calling the core. For assets with unequal histories, see [Assets with short histories](#assets-with-short-histories).
- Risk figures (VaR, ES, drawdown) are **positive loss fractions**: `var = 0.023` is a 2.3% loss.
- Everything is **daily**; annualizing is the caller's choice.

## Model registry

Families with several interchangeable implementations get a registry (`cpp/include/mra/models/registry.hpp`). Each entry has a name, description, default parameters, and a source (`builtin` now, `onnx` later once models are trained).

| Family | Interface | Models |
|---|---|---|
| `covariance` | `CovarianceModel::estimate(T x N) -> N x N` | `sample`, `ewma`, `ledoit_wolf` |
| `tail_risk` | `TailRiskModel::estimate(T) -> {var, es}` | `historical`, `parametric_normal`|

Metrics with one correct definition are plain functions, not registered: `portfolio_volatility`, `risk_contributions`, `drawdown_stats`.

```python
from mra import _core
_core.list_models("covariance")
_core.covariance(returns, "ewma", decay=0.97)   # unknown params raise ValueError
_core.tail_risk(portfolio_returns, "historical", confidence=0.99)
```

Design choices:

- **Explicit registration** in `register_builtin_models()`. Static self-registering objects get dropped by the linker from a static library.
- **Immutable models**: configured at construction, `estimate()` is `const`, so one instance can be shared across threads.
- **Unknown parameters are errors**, so a typo never silently runs with the default.

## Models

**Covariance** (`T x N` returns -> `N x N` matrix)

- **`sample`**: equal weight on every day, divides by $T - 1$. Matches `np.cov`. The baseline.
- **`ewma`** (`decay`, default 0.94): RiskMetrics. Recent days weigh more, $S_t = λ S_{t-1} + (1 - λ)(r_t - \mu)(r_t' - \mu)$, so it reacts to volatility regimes. Seeded at zero and not demeaned; about 75 days hold 99% of the weight at 0.94.
- **`ledoit_wolf`**: blends the sample covariance with a target `μ I` (average variance, zero correlation). The blend weight is picked from the data: more noise means more shrinkage. Use it when `T` is small relative to `N` or the matrix feeds an optimizer. Matches sklearn, which divides by `T`.

**Tail risk** (daily return series -> `{var, es}`)

- **`historical`** (`confidence`, default 0.99): the empirical quantile of past returns (VaR) and the mean of the returns beyond it (ES). It makes no distribution assumption, but the tail holds only a few points, so it's noisy.
- **`parametric_normal`** (`confidence`, default 0.99): assumes returns are normal with the sample mean and std, so VaR and ES come from closed-form formulas. Stable, but thin-tailed: on fat-tailed data it understates 99%+ risk compared with `historical`.

**Plain functions**

- **`portfolio_volatility(w, S)`**: $σ_p = \sqrt{(w' S w)}$.
- **`risk_contributions(w, S)`**: Euler split of $σ_p$ across assets, $RC_i = w_i (S w)_i / σ_p$. Sums to $σ_p$; negative for hedges; a zero vector when $σ_p = 0$.
- **`drawdown_stats(r)`**: worst peak-to-trough fall of compounded wealth, the peak and trough indices, and the longest stretch below a previous peak. One pass.
- **`normal_pdf` / `normal_cdf` / `inverse_normal_cdf`** (`mra/normal.hpp`, C++ only): standard normal helpers. The inverse uses Acklam plus one Halley step, accurate to about 1e-15.

## Assets with short histories

A portfolio that holds a recent IPO has no returns for it before the listing. Keeping only the dates every asset shares would shorten the whole panel to the IPO's life, and the 2008 and 2020 losses of every other asset would disappear from the report. `python/mra/history.py` keeps the full length instead:

```python
from mra.history import fill_history, load_history

history = load_history(conn, ["SPY", "TLT", "NEWCO"])  # T x N, NaN before NEWCO's first return
returns = fill_history(history)                        # T x N, no NaNs, ready for the core
history.observed                                       # T x N, False where the return is an estimate
```

| Missing return | What happens |
|---|---|
| Before the symbol's first one | Date kept, return estimated by `fill_history` |
| After it (a data gap) | Date dropped for every symbol and counted in `dates_dropped` |

**The estimate** is a regression on a proxy that has the full history (`SPY` by default):

$$r_t = \beta \cdot r^\text{proxy}_t + e_t$$

- $\beta$ is fitted by least squares on the dates the symbol did trade. At least 60 are required. (note this excludes portfolios with recent IPOs from analysis)
- $e_t$ is drawn at random from that regression's residuals. Without it the symbol's own risk would vanish. The seed is fixed per symbol, so results repeat.
- The intercept is left out, so a hot first year doesn't become decades of drift.
- Real returns are never changed. The proxy must be in `load_history`'s symbols too: give it weight 0 if it isn't held. `mra-ingest` always ingests `SPY`, so it's in the lake.

**Effect on covariance.** Core is unchanged and still gets a dense matrix, so the result is always positive semi-definite. Estimating each pair on its own overlapping dates doesn't guarantee that. `sample` and `ledoit_wolf` gain the most from the longer panel. `ewma` barely changes, since 99% of its weight is on the last 75 days or so. Before the listing, the new asset is related to the others only through the proxy.mra-train train

**Results** Ten ETFs from 2005 at equal weights, hiding all but the last 250 returns of one at a time:

| | Annual vol (`sample`) | 99% VaR | 99% ES | Max drawdown |
|---|---|---|---|---|
| True history | 12.9% | 2.31% | 3.40% | 36.4% |
| Shared dates only | 10.0% | 1.68% | 2.04% | 8.7% |
| Filled, XLE hidden | 10.5% | 1.77% | 2.63% | 30.3% |
| Filled, XLF hidden | 11.7% | 2.03% | 3.04% | 31.6% |
| Filled, QQQ hidden | 13.7% | 2.43% | 3.68% | 39.5% |

Limits:

- Filled returns are estimates, so reports should say which assets have them and for how long.
- With only 60 real returns, ES and drawdown still improved, but volatility and VaR did not for XLE and XLF.
- $\beta$ is assumed constant, and two filled assets share no risk beyond the proxy.
- Don't train on filled returns: the random residuals have no volatility clustering. `load_panel` still uses shared dates only, and the volatility forecasts still cover only the symbols they were trained on.

## Adding a model

1. Declare the class in the family's header (`cpp/include/mra/models/`), with its formula, parameters, and **parity target**.
2. Implement it in `cpp/src/models/`.
3. Register it in `cpp/src/models/registry.cpp` with its defaults.
4. Add a parity test in `tests/python/test_core_parity.py` against numpy/scipy/sklearn, and make it pass the family's invariant tests in `tests/cpp/`.
