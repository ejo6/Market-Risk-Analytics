"""Walk-forward evaluation: fit every model on every fold, score the out-of-sample forecasts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from mra.ml.config import VolForecastConfig
from mra.ml.data import Panel
from mra.ml.metrics import (
    DieboldMariano,
    MincerZarnowitz,
    diebold_mariano,
    mincer_zarnowitz,
    qlike_loss,
)
from mra.ml.models import VolModel, build_model, fit_horizons
from mra.ml.splits import Fold, walk_forward
from mra.ml.targets import forward_mean


@dataclass(frozen=True)
class Score:
    model: str
    horizon: int
    n_rows: int                          # dates scored, identical for every model at this horizon
    qlike: float                         # mean over all scored (date, asset) cells
    qlike_stress: float                  # same, only cells in each asset's high-variance tail
    calibration: MincerZarnowitz
    vs_baseline: DieboldMariano | None   # None for the baseline itself


@dataclass(frozen=True)
class HorizonResult:
    """Every model's out-of-sample record at one horizon, scored on the same dates."""

    horizon: int
    scores: list[Score]                  # config order: the first is the baseline
    daily_loss: dict[str, np.ndarray]    # model -> QLIKE averaged across assets, one per scored date

    def score(self, model: str) -> Score:
        return next(s for s in self.scores if s.model == model)

    def compare(self, model: str, against: str) -> DieboldMariano:
        """Diebold-Mariano test of `model` against `against`. A negative mean loss
        difference with a small p-value means `model` is genuinely better.
        """
        return diebold_mariano(self.daily_loss[model], self.daily_loss[against], self.horizon)


def out_of_sample_forecasts(
    model: VolModel, panel: Panel, folds: list[Fold], horizons: Sequence[int]
) -> dict[int, np.ndarray]:
    """Per horizon, (T, N) forecasts where each fold's rows come from parameters fitted
    before that fold began. NaN outside the test rows.
    """
    forecasts = {h: np.full(panel.returns.shape, np.nan) for h in horizons}
    for fold in folds:
        for h, params in fit_horizons(model, panel, fold, horizons).items():
            forecasts[h][fold.test] = model.predict(panel, params, h)[fold.test]
    return forecasts


def evaluate(config: VolForecastConfig, panel: Panel) -> list[HorizonResult]:
    models = [build_model(spec.name, spec.options) for spec in config.models]
    folds = walk_forward(panel.n_rows, config.min_train_days, config.refit_every_days)

    by_model = {m.name: out_of_sample_forecasts(m, panel, folds, config.horizons) for m in models}

    results = []
    for horizon in config.horizons:
        actual = forward_mean(panel.rv, horizon)
        forecasts = {name: by_horizon[horizon] for name, by_horizon in by_model.items()}
        results.append(score_horizon(actual, forecasts, horizon, config.stress_quantile))
    return results



def score_horizon(
    actual: np.ndarray,
    forecasts: dict[str, np.ndarray],
    horizon: int,
    stress_quantile: float,
) -> HorizonResult:
    """Score every model on the same rows. The first model in `forecasts` is the baseline."""
    # Only dates where the target and every model's forecast exist, so no model is
    # judged on an easier set of days than another.
    rows = np.isfinite(actual).all(axis=1)
    for forecast in forecasts.values():
        rows &= np.isfinite(forecast).all(axis=1)
    if not rows.any():
        raise ValueError(f"no rows to score at horizon {horizon}; is min_train_days too large?")

    target = actual[rows]
    # Per-asset threshold: a pooled one would flag only the most volatile assets as "stressed".
    stress = target >= np.quantile(target, stress_quantile, axis=0)

    losses = {name: qlike_loss(target, forecast[rows]) for name, forecast in forecasts.items()}
    daily_loss = {name: loss.mean(axis=1) for name, loss in losses.items()}
    baseline = next(iter(losses))


    scores = []
    for name, loss in losses.items():
        comparison = None
        if name != baseline:
            comparison = diebold_mariano(daily_loss[name], daily_loss[baseline], horizon)
        scores.append(Score(
            model=name,
            horizon=horizon,
            n_rows=int(rows.sum()),
            qlike=float(loss.mean()),
            qlike_stress=float(loss[stress].mean()),
            calibration=mincer_zarnowitz(target, forecasts[name][rows]),
            vs_baseline=comparison,
        ))
    return HorizonResult(horizon=horizon, scores=scores, daily_loss=daily_loss)


def format_report(results: list[HorizonResult]) -> str:
    header = f"{'h':>3}  {'model':<12}{'qlike':>9}{'stress':>9}{'mz slope':>10}{'mz r2':>8}{'vs base':>10}{'p':>8}"
    lines = [header, "-" * len(header)]
    for s in (score for result in results for score in result.scores):
        vs = s.vs_baseline
        diff = f"{vs.mean_loss_difference:+.4f}" if vs else "baseline"
        p = f"{vs.p_value:.3f}" if vs else ""
        lines.append(
            f"{s.horizon:>3}  {s.model:<12}{s.qlike:>9.4f}{s.qlike_stress:>9.4f}"
            f"{s.calibration.slope:>10.3f}{s.calibration.r_squared:>8.3f}{diff:>10}{p:>8}"
        )
    lines.append("qlike: lower is better. vs base < 0 with p < 0.05: significantly better than the baseline.")
    return "\n".join(lines)