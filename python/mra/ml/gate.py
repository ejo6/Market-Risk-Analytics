"""The promotion gate: does a challenger replace the champion at one horizon?

Decided only from a single run's out-of-sample record, where every model was refitted
through the same walk-forward on the same snapshot. A champion's stored metrics come
from an older dataset, so they are never compared with new ones.

What the gate picks is a model (a config recipe like "har"), not a version. Whichever
model wins, its version from the current run goes live: same recipe, more data.
"""

from __future__ import annotations

from dataclasses import dataclass

from mra.ml.evaluate import HorizonResult


@dataclass(frozen=True)
class Decision:
    horizon: int
    incumbent: str      # model that held the horizon before this run
    challenger: str     # best other model by out-of-sample QLIKE ("" if there was none)
    winner: str         # model that holds the horizon after this run
    reason: str

    @property
    def promoted(self) -> bool:
        return self.winner != self.incumbent


def decide(result: HorizonResult, incumbent: str, max_p_value: float) -> Decision:
    """Promote the best challenger only if it clears all three bars:

    1. lower out-of-sample QLIKE than the incumbent,
    2. a Diebold-Mariano p-value below `max_p_value`: the gap is not noise,
    3. no worse QLIKE on stress days: never trade crash performance for calm-day gains.

    Ties and doubt go to the incumbent. Swapping models has a cost (explaining why the
    risk numbers moved), so the challenger carries the burden of proof.
    """
    names = [s.model for s in result.scores]
    if incumbent not in names:
        raise ValueError(
            f"champion model '{incumbent}' is not in the config's [[models]]; keep it there so "
            "challengers are compared with it on the same data"
        )

    challengers = [s for s in result.scores if s.model != incumbent]
    if not challengers:
        return Decision(result.horizon, incumbent, "", incumbent, "no challengers configured")

    best = min(challengers, key=lambda s: s.qlike)
    held = result.score(incumbent)

    def keep(reason: str) -> Decision:
        return Decision(result.horizon, incumbent, best.model, incumbent, reason)

    if best.qlike >= held.qlike:
        return keep(f"best challenger {best.model} has higher QLIKE ({best.qlike:.4f} vs {held.qlike:.4f})")

    test = result.compare(best.model, incumbent)
    if test.p_value >= max_p_value:
        return keep(f"{best.model} is better by {-test.mean_loss_difference:.4f} QLIKE, "
                    f"but not significantly (p = {test.p_value:.3f})")
    if best.qlike_stress > held.qlike_stress:
        return keep(f"{best.model} is better overall but worse on stress days "
                    f"({best.qlike_stress:.4f} vs {held.qlike_stress:.4f})")

    return Decision(
        result.horizon, incumbent, best.model, best.model,
        f"{best.model} beats {incumbent} by {-test.mean_loss_difference:.4f} QLIKE "
        f"(p = {test.p_value:.3f}) and on stress days ({best.qlike_stress:.4f} vs {held.qlike_stress:.4f})",
    )