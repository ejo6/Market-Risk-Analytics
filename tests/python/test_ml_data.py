from datetime import UTC, date, datetime

import duckdb
import numpy as np
import pyarrow as pa
import pytest

from mra.ingest.lake import Lake
from mra.ingest.normalize import normalize
from mra.ml.data import RV_FLOOR, load_panel
from mra.paths import DataPaths
from mra.snapshot import Snapshot
from mra.views import register_views

T1 = datetime(2024, 1, 10, tzinfo=UTC)
T2 = datetime(2024, 1, 20, tzinfo=UTC)


def write_bars(lake, symbol, bars, ingested_at=T1):
    """bars: (day, open, high, low, close) in Jan 2024, no dividends or splits."""
    day, o, h, l, c = zip(*bars)
    t = pa.table({
        "symbol": [symbol] * len(bars),
        "date": [date(2024, 1, d) for d in day],
        "open": o, "high": h, "low": l, "close": c,
        "volume": pa.array([1000] * len(bars), pa.int64()),
        "div_cash": [0.0] * len(bars), "split_factor": [1.0] * len(bars),
    })
    new = lake.only_changed("bars_daily", normalize(lake.conn, t, "tiingo", ingested_at), symbol)
    lake.write_lake("bars_daily", new, f"{symbol}-{ingested_at:%d}")


@pytest.fixture
def lake(tmp_path):
    lake = Lake(DataPaths(tmp_path), duckdb.connect())
    write_bars(lake, "SPY", [(2, 100, 100, 100, 100), (3, 100, 102, 99, 101), (4, 101, 101, 101, 101)])
    write_bars(lake, "TLT", [(2, 50, 50, 50, 50), (3, 50, 51, 49, 50), (4, 50, 50, 50, 50)])
    register_views(lake.conn, lake.paths)
    return lake


def test_snapshot_round_trips_and_is_content_addressed(lake):
    snap = Snapshot.create(lake.conn, lake.paths, ["TLT", "SPY"])
    assert snap.symbols == ("SPY", "TLT")
    assert Snapshot.load(lake.paths, snap.id) == snap
    assert Snapshot.create(lake.conn, lake.paths, ["SPY", "TLT"]).id == snap.id  # same data, same id


def test_snapshot_is_pinned_to_its_as_of_time(lake):
    before = Snapshot.create(lake.conn, lake.paths, ["SPY", "TLT"], as_of=T1)
    write_bars(lake, "SPY", [(4, 101, 101, 101, 105)], ingested_at=T2)  # vendor correction
    assert before.verify(lake.conn)  # as_of=T1 can't see the T2 correction
    after = Snapshot.create(lake.conn, lake.paths, ["SPY", "TLT"])
    assert after.id != before.id


def test_verify_fails_when_the_lake_is_rewritten(lake):
    snap = Snapshot.create(lake.conn, lake.paths, ["SPY", "TLT"])
    for f in lake.paths.lake_table("bars_daily").rglob("*.parquet"):
        f.unlink()  # never do this to a real lake
    write_bars(lake, "SPY", [(2, 100, 100, 100, 100), (3, 100, 102, 99, 999)])
    write_bars(lake, "TLT", [(2, 50, 50, 50, 50), (3, 50, 51, 49, 50)])
    assert not snap.verify(lake.conn)


def test_snapshot_refuses_missing_symbols(lake):
    with pytest.raises(ValueError, match="QQQ"):
        Snapshot.create(lake.conn, lake.paths, ["SPY", "QQQ"])


def test_panel_is_aligned_by_date_and_symbol(lake):
    panel = load_panel(lake.conn, Snapshot.create(lake.conn, lake.paths, ["SPY", "TLT"]))
    assert panel.symbols == ("SPY", "TLT")
    assert panel.returns.shape == panel.rv.shape == (2, 2)  # first bar has no return
    assert panel.dates.tolist() == [date(2024, 1, 3), date(2024, 1, 4)]
    assert panel.returns[0, 0] == pytest.approx(0.01)
    assert (panel.rv >= RV_FLOOR).all()


def test_dates_missing_a_symbol_are_dropped(lake):
    write_bars(lake, "SPY", [(5, 101, 101, 101, 102)], ingested_at=T2)  # TLT has no Jan 5 bar
    snap = Snapshot.create(lake.conn, lake.paths, ["SPY", "TLT"])
    with pytest.warns(UserWarning, match="dates dropped"):
        panel = load_panel(lake.conn, snap)
    assert panel.dates[-1] == np.datetime64("2024-01-04")