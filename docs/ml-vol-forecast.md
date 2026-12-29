# ML: Volatility Forecasting

The first learned model in MRA forecasts each asset's **daily variance** over the next 1, 5 and 21 trading days. The rest of the risk stack runs on it: a forward-looking covariance for portfolio volatility and risk contributions, and later VaR/ES scaling and limits.

## Why volatility

Returns are of course close to unpredictable; volatility is not. It clusters (calm follows calm, stress follows stress), mean-reverts to a long-run level, and rises more after drops than after rallies. A forecaster that captures those three facts gives better risk numbers than a trailing window, which is always one regime late.

The business question is: **how big are tomorrow's, next week's and next month's moves likely to be?** Under-forecasting is the expensive error (limits too loose going into stress), so the scoring is built to punish it.

## Pipeline

![Vol-for-diagram](diagrams/MRA-Volatility-Forecast-HLO.drawio.png)
### By stage

| Stage | Module | What it does |
|---|---|---|
| Config | `configs/vol_forecast.toml`, `mra/ml/config.py` | Symbols, horizons, walk-forward settings, gate threshold, competing models |
| Snapshot | `mra/snapshot.py` | Pins the exact bars used (`as_of` + content hash), so any model version can be rebuilt |
| Panel | `mra/ml/data.py` | T x N returns and realized variance, floored at 1e-8 |
| Target | `mra/ml/targets.py` | `forward_mean(rv, h)`: average daily variance over t+1..t+h |
| Folds | `mra/ml/splits.py` | Expanding window with a purge of h rows; `Fold.final` for the production refit |
| Models | `mra/ml/models/` | `fit` in Python, `predict` through the C++ core; `fit_horizons` avoids repeated fits |
| Scoring | `mra/ml/metrics.py`, `mra/ml/evaluate.py` | QLIKE, stress QLIKE, Mincer-Zarnowitz, Diebold-Mariano |
| Registry | `mra/ml/registry.py` | Immutable versions as plain JSON; `champions.json` says what is live |
| Gate | `mra/ml/gate.py` | Decides per horizon whether a challenger replaces the champion |
| Training | `mra/ml/train.py` | Evaluate, refit, register, gate |
| Serving | `mra/ml/forecast.py` | Champion forecasts plus the portfolio line |
| CLI | `mra/ml/cli.py` | `mra-train evaluate \| train \| forecast` |

### Full call tree

```
main()                                         cli.py
├─ Snapshot.create → load_panel                returns, rv (5516 × 10)
└─ format_forecast                             prints 11.8%
   └─ latest_forecast                          forecast.py
      ├─ registry.champions                    which model is live
      ├─ _core.covariance → _core.correlation  R (10 × 10), once
      └─ for each horizon 1, 5, 21:
         ├─ registry.card, build_model, registry.params
         ├─ Har.predict → core_forecast
         │  └─ _core.vol_forecast (× 10 assets)
         │     └─ HarVolForecast::forecast → har_features
         ├─ _core.vol_scaled_covariance        Σ = D R D
         └─ _core.portfolio_volatility         √(wᵀΣw)
```

## Data

- **Sample Universe**: SPY, QQQ, IWM, EFA, TLT, IEF, LQD, GLD, XLF, XLE from 2005-01-03. Equities, international, bonds, gold and sectors give the pooled model different volatility regimes to learn from.
- **Realized variance proxy** (`rv_daily` view): Garman-Klass on the daily OHLC bar plus the squared overnight gap (split adjusted). It uses the full day's range, so it's far less noisy than squared close-to-close returns. Where a bar is flagged bad, the squared return fills in.
- **Snapshots**: every command snapshots the lake as of now (or reuses `--snapshot <id>`). The snapshot id and hash go into each model card, so a version always points at the exact data it was trained on.

## Models

All three share the contract: (`VolModel`: `fit(panel, fold, h) -> params`, `predict(panel, params, h) -> T x N`). Fitting happens in Python; prediction runs in the C++ core's `vol_forecast` registry family, so training and serving share one implementation, and the future C++ API needs no Python.

| Model | Idea | Fit |
|---|---|---|
| `ewma` (baseline) | RiskMetrics, decay 0.94. Reacts to regimes but has no long-run level, so the forecast is flat across horizons | Nothing to estimate |
| `gjr_garch` | GARCH(1,1) with an extra response to negative returns; mean-reverts to a long-run variance | Per asset, max likelihood with Student-t errors (`arch`) |
| `har` | Log-HAR-RV: regress log future variance on log rv over the last 1, 5 and 22 days plus a leverage term | Pooled least squares across assets, one regression per horizon |

HAR's features (`log_rv_1d`, `log_rv_5d`, `log_rv_22d`, `neg_return`) are computed by the core (`cpp/src/features.cpp`) for both training and serving, so the two can't drift apart.

## Evaluation

Walk-forward: 3 years of warm-up (out-of-sample starts early 2008, so the GFC is in the test set), quarterly refits, expanding window. Each fold purges the last h rows before its refit point, because their targets would overlap the test period.

**One GARCH fit per fold.** GARCH is fitted on returns, and the horizon only enters when it forecasts, so 1, 5 and 21 days share the same parameters. Each model declares this with `fit_uses_horizon` (`False` for `ewma` and `gjr_garch`, `True` for `har`), and `fit_horizons` in `mra/ml/models/base.py` fits once and reuses the result. The scores are identical, and `evaluate` on the 10-symbol universe went from 33 s to 12 s. A new model must set the flag; if its fit reads `horizon` at all, it must be `True`.

- **QLIKE** $\frac{y}{f} - \ln(\frac{y}{f}) - 1$: the primary loss. It ranks forecasts correctly even with a noisy proxy for true variance, and under-forecasting costs more than over-forecasting by the same factor.
- **Stress QLIKE**: the same loss on each asset's top 10% of realized-variance days.
- **Mincer-Zarnowitz**: regress realized on forecast; slope near 1 means the forecast is calibrated, R² is how much variation it explains.
- **Diebold-Mariano**: is the loss difference against the baseline real or noise? Newey-West variance with lag h-1, since overlapping targets autocorrelate.

Every model is scored on the same dates at each horizon.

### Results (`mra-train evaluate`, 2026-12-06)

```
  h  model           qlike   stress  mz slope   mz r2   vs base       p
-----------------------------------------------------------------------
  1  ewma           0.4434   1.4463     0.946   0.630  baseline
  1  gjr_garch      0.4102   1.2264     1.002   0.653   -0.0332   0.000
  1  har            0.3923   1.1497     0.993   0.664   -0.0510   0.000
  5  ewma           0.2835   1.2926     0.918   0.754  baseline
  5  gjr_garch      0.2489   1.0670     0.975   0.772   -0.0346   0.000
  5  har            0.2252   0.8664     0.987   0.783   -0.0583   0.000
 21  ewma           0.3690   2.2825     0.872   0.748  baseline
 21  gjr_garch      0.2990   1.7866     0.945   0.761   -0.0700   0.026
 21  har            0.2695   1.4445     0.971   0.767   -0.0995   0.016
```

- **HAR wins at every horizon**, overall and on stress days, and the gap is significant. Its edge grows with the horizon: at 21 days it cuts EWMA's loss by about 27% and its stress loss by about 37%.
- **GJR-GARCH is a clear second.** Mean reversion is what EWMA lacks; the asymmetric response to drops helps on stress days.
- **EWMA is over-reactive at long horizons** (MZ slope 0.87 at 21d; below 1 means its highs are too high and its lows too low). It can't mean-revert, so it carries today's level a full month forward: too low after calm stretches, too high after spikes.
- 21-day p-values are larger because overlapping monthly targets leave fewer independent observations.

## Registry and promotion gate

`mra-train train` runs the evaluation above, then refits every model on all the data (`Fold.final`) and registers each as a new version, winners and losers alike.

```
$MRA_DATA_DIR/models/vol_forecast/
    champions.json                  live version per horizon, and why
    <model>/<version>/params.json    fitted parameters per horizon (what serving runs)
    <model>/<version>/metrics.json   out-of-sample scores from this run
    <model>/<version>/card.json      snapshot, symbols, train window, config text, git commit, core version
```

- **Versions are immutable** and named by UTC training time (`20261206T195727Z`). Everything is plain JSON, so the C++ API can serve it directly.
- **The gate picks a model recipe, not a version.** It compares models only within the current run (same snapshot, same folds), never against metrics stored from older data. The winning recipe's new version goes live.
- **A challenger replaces the champion only if all three hold:**
  1. lower out-of-sample QLIKE,
  2. Diebold-Mariano p below `[gate] max_p_value` (0.05),
  3. no worse QLIKE on stress days.

  Ties and doubt keep the incumbent: swapping models makes risk numbers jump, so the challenger carries the burden of proof. Before any champion exists, the baseline (first configured model) is the incumbent.

First run on real data: HAR promoted over EWMA at 1, 5 and 21 days (p = 0.000, 0.000, 0.016). A second run kept HAR everywhere, refit on the new data.

## From asset forecasts to a portfolio forecast

New core functions in `cpp/src/portfolio.cpp`:

- `correlation(cov)`: $R = D^{-1} \Sigma D^{-1}$, diagonal exactly 1.
- `vol_scaled_covariance(sigma, corr)`: $ = D R D$ with $D = \text{diag}(\sigma)$.

Serving forecasts each asset's σ with its champion, takes correlations from the existing EWMA covariance (decay 0.94, roughly the last 75 days), and recombines them. `portfolio_volatility` and `risk_contributions` then work unchanged on the forecast covariance. Correlations move more slowly than volatilities, so this spends the forecasting effort where it pays.

### Output (`mra-train forecast`, 2026-12-06)

```
snapshot f3dca526a96f2dd8: 10 symbols, 5516 dates (2005-01-03 to 2026-12-04)

forecast after the close of 2026-12-04, annualized vol = sqrt(252 x daily variance)
symbol             1d       5d      21d
---------------------------------------
EFA             13.8%    14.7%    16.0%
GLD             26.4%    27.1%    28.4%
IEF              6.5%     6.9%     7.5%
IWM             18.8%    19.7%    21.1%
LQD              5.9%     6.2%     6.8%
QQQ             35.6%    35.7%    35.3%
SPY             21.6%    22.4%    23.2%
TLT             11.1%    11.4%    12.2%
XLE             22.6%    23.2%    24.5%
XLF             20.6%    21.0%    21.9%
---------------------------------------
portfolio       11.8%    12.1%    12.6%

  1d  har/20261206T195727Z
  5d  har/20261206T195727Z
 21d  har/20261206T195727Z
```

Reading it:

- Each cell is the **average daily variance over the next h days, annualized**, not the total move over h days (for that, take the daily figure $x\ \sqrt{h}$).
- **Most assets slope up**: for all ten, the past week was calmer than the past month, and HAR leans more on the monthly average at longer horizons. The pooled coefficients also tilt forecasts up slightly with horizon, even when all three averages are equal. This doesn't mean volatility is below its long-run level: SPY and GLD are above their sample averages (about 19% and 18%) and still slope up.
- **QQQ is the exception, slightly down at 21d**: it fell 2.6% that day, and the leverage term lifts the 1-day forecast much more than the 21-day one. Without that term QQQ would slope up too (30.0% to 32.9%).
- **GLD at 26–28% is elevated** for gold (usually around 15%).
- **Bonds behave as expected**: IEF and LQD around 6–7%, TLT around 11% (longer duration, more volatility).
- **Portfolio 11.8% vs about 18% average asset volatility**: diversification from bonds and gold, which are weakly or negatively correlated with equities.

Caveats:

- One correlation matrix is used for every horizon.
- Correlations tend toward 1 in a crisis, so the portfolio line understates stress risk. That's the stress/VaR layers' job.
- Equal weights are a placeholder; pass `weights=` to `latest_forecast`.

## Usage

```bash
pip install -e ".[dev,ml]"       # rebuild after core changes
mra-train evaluate               # walk-forward report only
mra-train train                  # evaluate, register, gate (~13 s)
mra-train forecast               # forecasts from the live champions
```

Add `--snapshot <id>` to reuse a snapshot and `--config <path>` for another config.

## Next up

- **LightGBM** (deferred): a gradient-boosted challenger on the HAR features plus cross-asset and calendar features, exported to ONNX. The gate decides whether it earns a place.
- **C++ API serving** from `champions.json` and `params.json`.
- **Forecast-driven VaR/ES**: scale tail risk by forecast volatility.
- **Monitoring**: track live QLIKE and calibration against realized variance and alert on drift.
