from datetime import UTC, date, datetime
from math import log

import duckdb
import pyarrow as pa
import pytest

from mra.ingest.lake import Lake
from mra.ingest.normalize import normalize
from mra.paths import DataPaths
from mra.views import register_views

T1 = datetime(2024, 1, 10, tzinfo=UTC)
GK_CO_WEIGHT = 2 * log(2) - 1


def write_bars(lake, bars):
    """bars: (day, open, high, low, close, div_cash, split_factor) for SPY in Jan 2024."""
    day, o, h, l, c, div, split = zip(*bars)
    t = pa.table({
        "symbol": ["SPY"] * len(bars),
        "date": [date(2024, 1, d) for d in day],
        "open": o, "high": h, "low": l, "close": c,
        "volume": pa.array([1000] * len(bars), pa.int64()),
        "div_cash": div, "split_factor": split,
    })
    lake.write_lake("bars_daily", normalize(lake.conn, t, "tiingo", T1), "r1")


@pytest.fixture
def lake(tmp_path):
    return Lake(DataPaths(tmp_path), duckdb.connect())


def rv_rows(lake):
    register_views(lake.conn, lake.paths)
    rows = lake.conn.execute("select date, rv, bad_range from rv_daily() order by date").fetchall()
    return {d.day: (rv, bad) for d, rv, bad in rows}


def test_garman_klass_plus_overnight(lake):
    write_bars(lake, [(2, 100, 100, 100, 100, 0.0, 1.0), (3, 101, 103, 99, 102, 0.0, 1.0)])
    expected = log(101 / 100) ** 2 + 0.5 * log(103 / 99) ** 2 - GK_CO_WEIGHT * log(102 / 101) ** 2
    rv, bad = rv_rows(lake)[3]
    assert rv == pytest.approx(expected)
    assert not bad


def test_first_bar_has_no_rv(lake):
    write_bars(lake, [(2, 100, 100, 100, 100, 0.0, 1.0), (3, 101, 103, 99, 102, 0.0, 1.0)])
    assert 2 not in rv_rows(lake)


def test_overnight_gap_is_split_adjusted(lake):
    # 2:1 split: the raw open halves overnight, but the holder lost nothing
    write_bars(lake, [(2, 200, 200, 200, 200, 0.0, 1.0), (3, 101, 101, 101, 101, 0.0, 2.0)])
    rv, _ = rv_rows(lake)[3]
    assert rv == pytest.approx(log(2 * 101 / 200) ** 2)   # ~1e-4, not ln(0.505)^2 ~ 0.47


def test_inconsistent_bar_is_flagged_not_computed(lake):
    # close above high: the bar is wrong, so its range is meaningless
    write_bars(lake, [(2, 100, 100, 100, 100, 0.0, 1.0), (3, 100, 100, 99, 101, 0.0, 1.0)])
    rv, bad = rv_rows(lake)[3]
    assert rv is None
    assert bad