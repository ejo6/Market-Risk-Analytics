from datetime import UTC, date, datetime

import duckdb
import numpy as np
import pyarrow as pa
import pytest

from mra import _core
from mra.history import History, fill_history, load_history
from mra.ingest.lake import Lake
from mra.ingest.normalize import normalize
from mra.paths import DataPaths
from mra.views import register_views


def write_closes(lake, symbol, closes):
    """closes: {day in Jan 2024: close}, flat bars with no dividends or splits."""
    n, price = len(closes), [float(c) for c in closes.values()]
    t = pa.table({
        "symbol": [symbol] * n,
        "date": [date(2024, 1, d) for d in closes],
        "open": price, "high": price, "low": price, "close": price,
        "volume": pa.array([1000] * n, pa.int64()),
        "div_cash": [0.0] * n, "split_factor": [1.0] * n,
    })
    bars = normalize(lake.conn, t, "tiingo", datetime(2024, 1, 20, tzinfo=UTC))
    lake.write_lake("bars_daily", bars, symbol)


@pytest.fixture
def lake(tmp_path):
    lake = Lake(DataPaths(tmp_path), duckdb.connect())
    write_closes(lake, "SPY", {2: 100, 3: 101, 4: 102, 5: 103, 8: 104})
    write_closes(lake, "NEW", {4: 10, 5: 11, 8: 12})  # listed on Jan 4
    write_closes(lake, "GAP", {2: 50, 3: 51, 5: 52, 8: 53})  # no bar on Jan 4
    register_views(lake.conn, lake.paths)
    return lake


def synthetic(n=4000, listed=1000, seed=0):
    """SPY and NEW = 1.5 SPY + noise, with NEW known only for the last `listed` rows.
    Returns the history and the true returns.
    """
    rng = np.random.default_rng(seed)
    spy = rng.normal(0, 0.01, n)
    truth = np.column_stack([1.5 * spy + rng.normal(0, 0.02, n), spy])
    returns = truth.copy()
    returns[:-listed, 0] = np.nan
    return History(np.arange(n).astype("datetime64[D]"), ("NEW", "SPY"), returns, 0), truth


def test_dates_before_a_listing_are_kept(lake):
    history = load_history(lake.conn, ["SPY", "NEW"])
    assert history.symbols == ("NEW", "SPY")
    assert history.returns.shape == (4, 2) and history.dates_dropped == 0
    assert history.observed[:, 0].tolist() == [False, False, True, True]
    assert history.observed[:, 1].all()
    assert history.returns[2, 0] == pytest.approx(0.1)


def test_a_gap_after_listing_drops_the_date(lake):
    history = load_history(lake.conn, ["SPY", "GAP"])
    assert history.dates_dropped == 1
    assert np.datetime64("2024-01-04") not in history.dates
    assert history.observed.all()


def test_start_and_unknown_symbols(lake):
    assert load_history(lake.conn, ["SPY"], start=date(2024, 1, 5)).dates[0] == np.datetime64("2024-01-05")
    with pytest.raises(ValueError, match="NOPE"):
        load_history(lake.conn, ["SPY", "NOPE"])


def test_fill_is_dense_repeatable_and_keeps_real_returns():
    history, _ = synthetic()
    filled = fill_history(history)
    assert np.isfinite(filled).all()
    np.testing.assert_array_equal(filled[history.observed], history.returns[history.observed])
    np.testing.assert_array_equal(filled, fill_history(history))
    assert np.isnan(history.returns).any()  # the input is not modified


def test_fill_recovers_the_true_covariance():
    history, truth = synthetic()
    cov = _core.covariance(fill_history(history), "sample")
    np.testing.assert_allclose(cov, np.cov(truth, rowvar=False), rtol=0.1)
    assert np.linalg.eigvalsh(cov).min() > 0


def test_a_hot_first_year_does_not_become_drift():
    history, _ = synthetic()
    history.returns[history.observed[:, 0], 0] += 0.01  # +1% a day since listing
    before_listing = fill_history(history)[~history.observed[:, 0], 0]
    assert abs(before_listing.mean()) < 0.002


def test_adding_an_asset_does_not_change_another_assets_history():
    history, _ = synthetic()
    other = np.where(np.arange(4000) < 2000, np.nan, history.returns[:, 1])
    wider = History(history.dates, ("ABC", *history.symbols),
                    np.column_stack([other, history.returns]), 0)
    np.testing.assert_array_equal(fill_history(wider)[:, 1:], fill_history(history))


def test_fill_refuses_what_it_cannot_estimate():
    history, _ = synthetic(listed=59)
    with pytest.raises(ValueError, match="NEW has only 59"):
        fill_history(history)
    with pytest.raises(ValueError, match="QQQ"):
        fill_history(history, proxies=["QQQ"])
    with pytest.raises(ValueError, match="don't cover"):
        fill_history(history, proxies=["NEW"])


def test_complete_history_needs_no_proxy():
    returns = np.zeros((5, 1))
    history = History(np.arange(5).astype("datetime64[D]"), ("TLT",), returns, 0)
    np.testing.assert_array_equal(fill_history(history), returns)
