"""Return histories for portfolios whose assets started trading at different times.

mra.ml.data.load_panel keeps only dates where every symbol has a bar, so one recent IPO
cuts decades off every other asset. Risk reports use this module instead:

    history = load_history(conn, ["SPY", "TLT", "NEWCO"])   # NaN before NEWCO listed
    returns = fill_history(history)                         # dense T x N, ready for the core

Filled returns are estimates, not data. history.observed says which cells are real. Don't
train models on filled rows: the random residuals carry no volatility clustering.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime

import duckdb
import numpy as np

DEFAULT_PROXIES = ("SPY",)
MIN_OVERLAP = 60  # fewest real returns (about 3 months) to estimate a beta from

RETURN_ROWS = """
select date, symbol, ret
from returns_daily(as_of := $as_of)
where symbol in (select unnest($symbols))
  and ($start is null or date >= $start)
order by date, symbol
"""


@dataclass(frozen=True)
class History:
    dates: np.ndarray         # (T,) datetime64[D]
    symbols: tuple[str, ...]  # (N,) sorted, matches the columns
    returns: np.ndarray       # (T, N) simple daily total returns; NaN only before a symbol's first one
    dates_dropped: int        # dates removed because an already listed symbol had no bar

    @property
    def observed(self) -> np.ndarray:
        """(T, N) True where the return is real, False where fill_history estimates it."""
        return np.isfinite(self.returns)


def load_history(
    conn: duckdb.DuckDBPyConnection,
    symbols: Sequence[str],
    as_of: datetime | None = None,
    start: date | None = None,
) -> History:
    """Returns for every date since the oldest symbol's first one (or `start`).

    A symbol that hasn't listed yet is NaN on that date. A symbol missing a bar after its
    first one is a data gap, and that date is dropped for everyone, as in load_panel.
    `conn` must have the lake views registered (mra.views.register_views).
    """
    symbols = tuple(sorted(set(symbols)))
    params = {"as_of": as_of, "symbols": list(symbols), "start": start}
    rows = conn.execute(RETURN_ROWS, params).fetchnumpy()

    dates, row = np.unique(np.asarray(rows["date"], dtype="datetime64[D]"), return_inverse=True)
    column = np.searchsorted(symbols, np.asarray(rows["symbol"], dtype=str))
    returns = np.full((len(dates), len(symbols)), np.nan)
    returns[row, column] = np.asarray(rows["ret"], dtype=float)

    seen = np.isfinite(returns)
    missing = [s for s, any_seen in zip(symbols, seen.any(axis=0)) if not any_seen]
    if missing:
        raise ValueError(f"no returns for {missing}; run mra-ingest first")

    listed = np.logical_or.accumulate(seen, axis=0)  # True from each symbol's first return on
    keep = (seen | ~listed).all(axis=1)
    return History(dates[keep], symbols, returns[keep], int((~keep).sum()))


def fill_history(
    history: History,
    proxies: Sequence[str] = DEFAULT_PROXIES,
    min_overlap: int = MIN_OVERLAP,
    seed: int = 0,
) -> np.ndarray:
    """(T, N) returns with no NaNs. Real returns are never changed; before a symbol's first
    one, its return is estimated from the proxies:

        r[t] = beta . proxy[t] + e

    beta comes from least squares over the dates the symbol did trade, and e is drawn with
    replacement from that regression's residuals. Without e, the symbol's own risk would
    vanish and its volatility would come out too low.

    The proxies must be in the history (give them weight 0 if they aren't held) and cover
    all of it. The same seed always gives the same result.
    """
    filled = history.returns.copy()
    observed = history.observed
    if observed.all():
        return filled

    unloaded = sorted(set(proxies) - set(history.symbols))
    if not proxies or unloaded:
        raise ValueError(f"filling needs proxies that are in the history; missing {unloaded}")
    columns = [history.symbols.index(p) for p in proxies]
    proxy_known = observed[:, columns].all(axis=1)
    if not proxy_known.all():
        raise ValueError(f"proxies {list(proxies)} don't cover the whole history; "
                         f"use start={history.dates[proxy_known.argmax()]} or later")
    x = history.returns[:, columns]

    for j, symbol in enumerate(history.symbols):
        seen = observed[:, j]
        if seen.all():
            continue
        if seen.sum() < min_overlap:
            raise ValueError(f"{symbol} has only {seen.sum()} returns; "
                             f"estimating its history needs {min_overlap}")
        # Demeaning both sides fits an intercept, which is then left out on purpose:
        # a hot first year after an IPO must not become decades of drift.
        x_seen = x[seen] - x[seen].mean(axis=0)
        y_seen = filled[seen, j] - filled[seen, j].mean()
        beta, *_ = np.linalg.lstsq(x_seen, y_seen, rcond=None)
        residuals = y_seen - x_seen @ beta

        # Seeded per symbol, so adding another asset doesn't change this one's history.
        rng = np.random.default_rng([seed, zlib.crc32(symbol.encode())])
        filled[~seen, j] = x[~seen] @ beta + rng.choice(residuals, size=int((~seen).sum()))
    return filled
