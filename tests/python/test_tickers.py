"""Tiingo's public ticker list: filtering, caching and search. No network."""

import io
import os
import time
import zipfile
from datetime import date

import pytest

from mra.ingest.tickers import load_tickers, parse, search
from mra.paths import DataPaths

HEADER = "ticker,exchange,assetType,priceCurrency,startDate,endDate"
ROWS = """SPY,NYSE,ETF,USD,1993-01-29,2026-12-28
SP,NASDAQ,Stock,USD,2012-06-01,2026-12-28
SPG,NYSE,Stock,USD,1993-12-14,2026-12-28
GONE,NYSE,Stock,USD,1990-01-02,2010-05-05
REUSE,NYSE,Stock,USD,2020-01-02,2026-12-28
REUSE,NASDAQ,Stock,USD,1990-01-02,2001-05-05
FUND,NMFQS,Mutual Fund,USD,1990-01-02,2026-12-28
000001,SHE,Stock,CNY,2007-01-04,2026-12-29
NEVER,NYSE,Stock,USD,,"""


def archive(rows=ROWS):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("supported_tickers.csv", f"{HEADER}\n{rows}\n")
    return buffer.getvalue()


def broken():
    raise OSError("offline")


def test_keeps_only_live_us_stocks_and_etfs():
    tickers = {t.symbol: t for t in parse(archive())}
    assert sorted(tickers) == ["REUSE", "SP", "SPG", "SPY"]
    assert tickers["REUSE"].first == date(2020, 1, 2)
    assert tickers["SPY"].kind == "ETF"


def test_exact_match_comes_first():
    assert [t.symbol for t in search(parse(archive()), "sp", 2)] == ["SP", "SPG"]


def test_downloads_once_then_uses_the_file(tmp_path):
    paths = DataPaths(tmp_path)
    first = load_tickers(paths, archive)
    assert load_tickers(paths, broken) == first


def test_keeps_the_old_file_when_a_refresh_fails(tmp_path):
    paths = DataPaths(tmp_path)
    first = load_tickers(paths, archive)
    month_ago = time.time() - 30 * 86400
    os.utime(paths.raw / "tiingo" / "supported_tickers.zip", (month_ago, month_ago))
    assert load_tickers(paths, broken) == first
    assert load_tickers(paths, lambda: b"not a zip") == first


def test_raises_when_there_is_nothing_to_fall_back_on(tmp_path):
    with pytest.raises(OSError):
        load_tickers(DataPaths(tmp_path), broken)
