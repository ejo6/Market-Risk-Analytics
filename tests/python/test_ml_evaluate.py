from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mra.ml.config import ModelSpec, load_config
from mra.ml.data import Panel
from mra.ml.evaluate import evaluate, format_report, out_of_sample_forecasts
from mra.ml.models.ewma import Ewma
from mra.ml.splits import walk_forward

REPO_CONFIG = Path(__file__).parents[2] / "configs" / "vol_forecast.toml"


def synthetic_panel(n=1500, assets=2, seed=0):
    """Returns with volatility that switches between calm and stressed regimes."""
    rng = np.random.default_rng(seed)
    regime_vol = np.where((np.arange(n) // 200) % 2 == 0, 0.008, 0.025)
    returns = rng.standard_normal((n, assets)) * regime_vol[:, None]
    rv = returns**2 * rng.uniform(0.5, 1.5, (n, assets)) + 1e-8
    dates = np.arange(n).astype("datetime64[D]")
    return Panel(dates, tuple(f"S{i}" for i in range(assets)), returns, rv)


def test_repo_config_loads():
    config = load_config(REPO_CONFIG)
    assert config.models[0].name == "ewma"


def test_forecasts_exist_only_out_of_sample():
    panel = synthetic_panel()
    folds = walk_forward(panel.n_rows, min_train=500, step=100)
    forecasts = out_of_sample_forecasts(Ewma(), panel, folds, horizons=(5,))[5]
    assert np.isnan(forecasts[:500]).all()
    assert np.isfinite(forecasts[500:]).all()


def test_evaluate_scores_every_model_and_horizon_against_the_baseline():
    config = replace(
        load_config(REPO_CONFIG),
        horizons=(1, 5),
        min_train_days=500,
        refit_every_days=250,
        models=(ModelSpec("ewma", {"decay": 0.94}), ModelSpec("har")),
    )
    results = evaluate(config, synthetic_panel())
    scores = [s for result in results for s in result.scores]
    assert [(s.horizon, s.model) for s in scores] == [(1, "ewma"), (1, "har"), (5, "ewma"), (5, "har")]
    assert scores[0].vs_baseline is None and scores[1].vs_baseline is not None
    assert len({s.n_rows for s in results[1].scores}) == 1  # same rows for every model
    assert results[1].daily_loss["har"].size == results[1].scores[0].n_rows
    assert results[1].compare("har", "ewma") == results[1].score("har").vs_baseline
    assert "baseline" in format_report(results)


def test_bad_config_is_rejected():
    config = load_config(REPO_CONFIG)
    with pytest.raises(ValueError, match="longest horizon"):
        replace(config, min_train_days=10)