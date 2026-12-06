import numpy as np
import pytest

from mra.ml.evaluate import HorizonResult, Score
from mra.ml.gate import decide
from mra.ml.metrics import MincerZarnowitz

CALIBRATED = MincerZarnowitz(intercept=0.0, slope=1.0, r_squared=0.5)


def result(daily_loss: dict[str, np.ndarray], stress: dict[str, float], horizon: int = 1) -> HorizonResult:
    """A HorizonResult with chosen per-date losses and stress scores."""
    scores = [
        Score(model=name, horizon=horizon, n_rows=loss.size, qlike=float(loss.mean()),
              qlike_stress=stress[name], calibration=CALIBRATED, vs_baseline=None)
        for name, loss in daily_loss.items()
    ]
    return HorizonResult(horizon=horizon, scores=scores, daily_loss=daily_loss)


@pytest.fixture
def base_loss() -> np.ndarray:
    return np.random.default_rng(0).gamma(2.0, 0.2, 2000)


def test_clear_winner_is_promoted(base_loss):
    r = result({"ewma": base_loss, "har": base_loss * 0.8}, {"ewma": 1.5, "har": 1.1})
    d = decide(r, incumbent="ewma", max_p_value=0.05)
    assert d.promoted and d.winner == "har"
    assert "beats ewma" in d.reason


def test_worse_challenger_is_not_promoted(base_loss):
    r = result({"har": base_loss, "ewma": base_loss * 1.2}, {"har": 1.1, "ewma": 1.5})
    d = decide(r, incumbent="har", max_p_value=0.05)
    assert not d.promoted and d.winner == "har"
    assert "higher QLIKE" in d.reason


def test_a_win_inside_the_noise_is_not_enough(base_loss):
    noise = np.random.default_rng(1).normal(0, 0.2, base_loss.size)
    r = result({"ewma": base_loss, "har": base_loss - 0.001 + noise}, {"ewma": 1.5, "har": 1.1})
    d = decide(r, incumbent="ewma", max_p_value=0.05)
    assert not d.promoted
    assert "not significantly" in d.reason


def test_a_challenger_worse_on_stress_days_is_not_promoted(base_loss):
    r = result({"ewma": base_loss, "har": base_loss * 0.8}, {"ewma": 1.5, "har": 1.9})
    d = decide(r, incumbent="ewma", max_p_value=0.05)
    assert not d.promoted
    assert "stress" in d.reason


def test_best_challenger_is_the_one_tested(base_loss):
    r = result(
        {"ewma": base_loss, "gjr_garch": base_loss * 0.9, "har": base_loss * 0.8},
        {"ewma": 1.5, "gjr_garch": 1.2, "har": 1.1},
    )
    assert decide(r, incumbent="ewma", max_p_value=0.05).challenger == "har"


def test_champion_missing_from_config_is_an_error(base_loss):
    r = result({"ewma": base_loss, "har": base_loss}, {"ewma": 1.0, "har": 1.0})
    with pytest.raises(ValueError, match="gjr_garch"):
        decide(r, incumbent="gjr_garch", max_p_value=0.05)


def test_no_challengers_keeps_the_incumbent(base_loss):
    d = decide(result({"ewma": base_loss}, {"ewma": 1.0}), incumbent="ewma", max_p_value=0.05)
    assert not d.promoted and d.challenger == ""