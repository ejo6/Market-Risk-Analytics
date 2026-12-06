"""Expanding-window walk forward folds that never let a model see the future.

Timeline for one fold (rows are trading days, row t = "known at the close of day t"):

    0 ........................ start-h-1 | start-h ... start-1 | start ......... stop-1
    |<-------- labeled(h) ------------>|<---- purged ------>|<----- test ---------->|
    |<------------------- history ------------------------->|

The model is refit once, at the close of day start-1, then forecasts every test row
without refitting. Each test forecast still uses its own row's data, as it would in production.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Fold:
    start: int  # first test row
    stop: int   # one past the last test row

    @property
    def history(self) -> slice:
        """Every row observed at refit time. Use for models fitted on raw returns (GARCH)."""
        return slice(0, self.start)

    @property
    def test(self) -> slice:
        return slice(self.start, self.stop)

    @classmethod
    def final(cls, n_rows: int) -> Fold:
        """The production refit: every row is history and nothing is left to test.
        Fitting on this fold gives the parameters a registered model version serves.
        """
        return cls(start=n_rows, stop=n_rows)

    def labeled(self, horizon: int) -> slice:
        """Rows whose h-day target was fully observed at refit time. Use for models fitted
        on targets (HAR, LightGBM).

        Row t's target averages rows t+1 .. t+h, so it is known only when t + h <= start - 1.
        Dropping those last h rows is the purge: without it the 21-day model is trained on
        targets that overlap the test period, and it looks better than it is.
        """
        return slice(0, max(0, self.start - horizon))


def walk_forward(n_rows: int, min_train: int, step: int) -> list[Fold]:
    """Folds starting after `min_train` rows of history, refitting every `step` rows.
    The last fold is shorter when the rows don't divide evenly.
    """
    if min_train >= n_rows:
        raise ValueError(f"min_train ({min_train}) leaves no rows to test out of {n_rows}")
    return [Fold(start, min(start + step, n_rows)) for start in range(min_train, n_rows, step)]