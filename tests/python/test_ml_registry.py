from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from mra.ml.config import ModelSpec, load_config
from mra.ml.data import Panel
from mra.ml.forecast import latest_forecast
from mra.ml.registry import Champion, ModelRegistry, VersionRef
from mra.ml.train import train
from mra.paths import DataPaths
from mra.snapshot import Snapshot

REPO_CONFIG = Path(__file__).parents[2] / "configs" / "vol_forecast.toml"
FIRST_RUN = datetime(2026, 12, 1, 18, 0, tzinfo=UTC)
SECOND_RUN = datetime(2026, 12, 8, 18, 0, tzinfo=UTC)


def synthetic_panel(n=1200, assets=3, seed=0):
    """Returns whose volatility switches between calm and stressed regimes."""
    rng = np.random.default_rng(seed)
    regime_vol = np.where((np.arange(n) // 200) % 2 == 0, 0.008, 0.025)
    returns = rng.standard_normal((n, assets)) * regime_vol[:, None]
    rv = returns**2 * rng.uniform(0.5, 1.5, (n, assets)) + 1e-8
    dates = np.arange(n).astype("datetime64[D]")
    return Panel(dates, tuple(f"S{i}" for i in range(assets)), returns, rv)


@pytest.fixture
def registry(tmp_path) -> ModelRegistry:
    return ModelRegistry(DataPaths(tmp_path))


@pytest.fixture
def config():
    # ewma and har only: fast, and no dependency on arch
    return replace(
        load_config(REPO_CONFIG),
        horizons=(1, 5),
        min_train_days=500,
        refit_every_days=200,
        models=(ModelSpec("ewma", {"decay": 0.94}), ModelSpec("har")),
    )


def snapshot_of(panel: Panel) -> Snapshot:
    return Snapshot(id="test", as_of=FIRST_RUN, symbols=panel.symbols, content_hash="0" * 64)


# ---- storage ----


def test_version_round_trips(registry):
    ref = VersionRef("har", "20261201T180000Z")
    registry.save_version(ref, {1: {"intercept": -1.0}}, {1: {"qlike": 0.4}}, {"model": "har"})
    assert registry.params(ref, 1) == {"intercept": -1.0}
    assert registry.card(ref) == {"model": "har"}
    with pytest.raises(KeyError, match="horizon 5"):
        registry.params(ref, 5)


def test_versions_are_immutable(registry):
    ref = VersionRef("har", "20261201T180000Z")
    registry.save_version(ref, {}, {}, {})
    with pytest.raises(FileExistsError):
        registry.save_version(ref, {}, {}, {})


def test_champions_round_trip(registry):
    assert registry.champions() == {}
    live = {21: Champion(VersionRef("har", "20261201T180000Z"), "beat ewma", FIRST_RUN.isoformat())}
    registry.set_champions(live)
    assert registry.champions() == live


# ---- training ----


def test_first_run_registers_every_model_and_picks_champions(registry, config):
    panel = synthetic_panel()
    run = train(config, "config text", panel, snapshot_of(panel), registry, now=FIRST_RUN)

    assert run.version == "20261201T180000Z"
    for spec in config.models:  # every model is registered, winners and losers
        card = registry.card(VersionRef(spec.name, run.version))
        assert card["snapshot"]["id"] == "test"
        assert card["symbols"] == list(panel.symbols)
        assert card["config"] == "config text"

    champions = registry.champions()
    assert set(champions) == set(config.horizons)
    for d in run.decisions:
        assert d.incumbent == "ewma"  # no champion yet: the baseline holds every horizon
        assert champions[d.horizon].ref == VersionRef(d.winner, run.version)


def test_second_run_defends_the_first_runs_champions(registry, config):
    panel = synthetic_panel()
    first = train(config, "", panel, snapshot_of(panel), registry, now=FIRST_RUN)
    second = train(config, "", panel, snapshot_of(panel), registry, now=SECOND_RUN)

    for before, after in zip(first.decisions, second.decisions):
        assert after.incumbent == before.winner
    # the live version is always the newest one, whichever model won
    assert all(c.ref.version == second.version for c in registry.champions().values())


# ---- serving ----


def test_forecast_serves_the_champions(registry, config):
    panel = synthetic_panel()
    train(config, "", panel, snapshot_of(panel), registry, now=FIRST_RUN)
    forecast = latest_forecast(registry, panel)

    assert forecast.horizons == (1, 5)
    assert forecast.variance.shape == (2, 3)
    assert (forecast.variance > 0).all()
    # diversification: the portfolio is no riskier than its riskiest asset
    assert (forecast.portfolio_variance <= forecast.variance.max(axis=1)).all()


def test_forecast_refuses_other_symbols(registry, config):
    panel = synthetic_panel()
    train(config, "", panel, snapshot_of(panel), registry, now=FIRST_RUN)
    renamed = replace(panel, symbols=("A", "B", "C"))
    with pytest.raises(ValueError, match="retrain"):
        latest_forecast(registry, renamed)


def test_forecast_before_any_training(registry):
    with pytest.raises(LookupError, match="mra-train train"):
        latest_forecast(registry, synthetic_panel())