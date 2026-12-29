"""What price data the lake holds. Connections need the views (mra.views.register_views)."""

from __future__ import annotations

from datetime import date
from typing import Any

import duckdb

COVERAGE = """
select symbol, min(date) as first, max(date) as last, count(*) as days
from bars_asof()
group by symbol
order by symbol
"""

BARS = """
select b.date, b.open, b.high, b.low, b.close, b.volume, r.ret
from bars_asof() b
left join returns_daily() r using (symbol, date)
where b.symbol = $symbol
  and ($start is null or b.date >= $start)
  and ($end is null or b.date <= $end)
order by b.date
"""


def coverage(conn: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    """Each symbol's first and last bar, and how many it has."""
    return _dicts(conn.execute(COVERAGE))


def daily_bars(
    conn: duckdb.DuckDBPyConnection, symbol: str, start: date | None = None, end: date | None = None
) -> list[dict[str, Any]]:
    """Raw (unadjusted) bars with the adjusted total return, None on the symbol's first bar."""
    return _dicts(conn.execute(BARS, {"symbol": symbol, "start": start, "end": end}))


def trading_days_since(conn: duckdb.DuckDBPyConnection, symbol: str, start: date) -> int:
    [(days,)] = conn.execute("select count(*) from bars_asof() where symbol = $symbol and date >= $start",
                             {"symbol": symbol, "start": start}).fetchall()
    return days


def _dicts(result: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    names = [column[0] for column in result.description]
    return [dict(zip(names, row)) for row in result.fetchall()]
