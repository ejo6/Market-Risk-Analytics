"""Load a point-in-time panel of returns and realized variance for one snapshot.

Follow core's conventions: T x N arrays, rows are dates oldest first, columns are the 
snapshot's symbols in sorted order, and no NaNs.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import date, datetime

import duckdb
import numpy as np

from mra.snapshot import Snapshot

# Lowest daily variance allowed, about a 0.01% move. Range-based proxies hit exactly 0 on
# days where the price never moved (halts, stale quotes), and log(0) breaks log-HAR and QLIKE.
RV_FLOOR = 1e-8

# Where rv_daily flagged a bad bar (rv is NULL), fall back to the squared return: noisier,
# but it only needs the closes.
PANEL_ROWS = """
select r.date, r.symbol, r.ret,
       greatest(coalesce(v.rv, r.ret * r.ret), $rv_floor) as rv,
       count(*) over (partition by r.date) as symbols_on_date
from returns_daily(as_of := $as_of) r
join rv_daily(as_of := $as_of) v using (symbol, date)
where r.symbol in (select unnest($symbols))
  and ($start is null or r.date >= $start)
order by r.date, r.symbol
"""


@dataclass(frozen=True)
class Panel:
    dates: np.ndarray            # (T,) datetime64[D]
    symbols: tuple[str, ...]     # (N,) sorted, matches the columns
    returns: np.ndarray          # (T, N) simple daily total returns
    rv: np.ndarray               # (T, N) daily variance proxy, floored at RV_FLOOR

    @property
    def n_rows(self) -> int:
        return len(self.dates)


def load_panel(conn: duckdb.DuckDBPyConnection, snapshot: Snapshot, start: date | None = None) -> Panel:
    """The panel a snapshot pins. Training uses this, so a model points at its exact data."""
    return read_panel(conn, snapshot.symbols, snapshot.as_of, start)


def read_panel(
    conn: duckdb.DuckDBPyConnection,
    symbols: tuple[str, ...],
    as_of: datetime | None = None,
    start: date | None = None,
) -> Panel:
    """Read the symbols as of an ingest time (None = latest), keeping only dates where every
    symbol has a bar. `conn` must have the lake views registered.
    """
    symbols = tuple(sorted(set(symbols)))
    n_symbols = len(symbols)
    params = {"as_of": as_of, "symbols": list(symbols),
              "start": start, "rv_floor": RV_FLOOR}
    rows = conn.execute(PANEL_ROWS, params).fetchnumpy()

    complete = rows["symbols_on_date"] == n_symbols
    _warn_if_dates_dropped(rows["date"], complete)

    # Rows are sorted by (date, symbol) and every kept date has all N symbols,
    # so each block of N consecutive rows is one date.
    def as_matrix(column: str) -> np.ndarray:
        return np.asarray(rows[column][complete], dtype=float).reshape(-1, n_symbols)

    return Panel(
        dates=np.asarray(rows["date"][complete][::n_symbols], dtype="datetime64[D]"),
        symbols=symbols,
        returns=as_matrix("ret"),
        rv=as_matrix("rv"),
    )


def _warn_if_dates_dropped(dates: np.ndarray, complete: np.ndarray) -> None:
    dropped = np.unique(dates[~complete]).size
    total = np.unique(dates).size
    if total and dropped / total > 0.01:
        warnings.warn(
            f"{dropped} of {total} dates dropped because a symbol had no bar; "
            "check for gaps or a symbol that starts later than `start`",
            stacklevel=3,
        )