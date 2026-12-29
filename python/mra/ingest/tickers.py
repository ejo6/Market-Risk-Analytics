"""Which tickers can be ingested: Tiingo's public list, cached on disk.

The file needs no API key and doesn't count against the rate limit. It has no company names.
"""

from __future__ import annotations

import csv
import io
import re
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from pathlib import Path

from mra.paths import DataPaths

URL = "https://apimedia.tiingo.com/docs/tiingo/daily/supported_tickers.zip"
MAX_AGE = timedelta(days=7)
STILL_TRADING = timedelta(days=14)  # a last bar older than this, against the newest: delisted
MAX_CSV_BYTES = 100_000_000
EXCHANGES = {"NYSE", "NASDAQ", "NYSE ARCA", "NYSE MKT", "AMEX", "BATS"}  # leaves out OTC
SYMBOL = re.compile(r"[A-Z0-9][A-Z0-9.\-]{0,15}")


@dataclass(frozen=True)
class Ticker:
    symbol: str
    kind: str      # "Stock" or "ETF"
    exchange: str
    first: date


def download() -> bytes:
    import httpx  # only needed here

    response = httpx.get(URL, timeout=30)
    response.raise_for_status()
    return response.content


def load_tickers(paths: DataPaths, fetch: Callable[[], bytes] = download) -> tuple[Ticker, ...]:
    """US stocks and ETFs that still trade, sorted by symbol. Refreshed weekly; if a refresh
    fails, the older file is used. Raises only when there is no file at all.
    """
    file = paths.raw / "tiingo" / "supported_tickers.zip"
    age = datetime.now(UTC) - datetime.fromtimestamp(file.stat().st_mtime, UTC) if file.exists() else None
    if age is None or age > MAX_AGE:
        try:
            content = fetch()
            parse(content)  # don't replace a good file with a broken one
            file.parent.mkdir(parents=True, exist_ok=True)
            tmp = file.with_suffix(".zip.tmp")
            tmp.write_bytes(content)
            tmp.replace(file)
        except Exception:
            if age is None:
                raise
    return _parse_file(file, file.stat().st_mtime_ns)


@lru_cache(maxsize=1)
def _parse_file(file: Path, _modified: int) -> tuple[Ticker, ...]:
    return parse(file.read_bytes())


def parse(content: bytes) -> tuple[Ticker, ...]:
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        info = archive.getinfo("supported_tickers.csv")
        if info.file_size > MAX_CSV_BYTES:
            raise ValueError(f"ticker list is unexpectedly large ({info.file_size} bytes)")
        rows = list(csv.DictReader(io.StringIO(archive.read(info).decode("utf-8"))))

    rows = [r for r in rows
            if r["assetType"] in ("Stock", "ETF") and r["priceCurrency"] == "USD"
            and r["exchange"] in EXCHANGES and r["startDate"] and r["endDate"]
            and SYMBOL.fullmatch(r["ticker"])]
    if not rows:
        return ()
    cutoff = (date.fromisoformat(max(r["endDate"] for r in rows)) - STILL_TRADING).isoformat()
    # A reused ticker is listed once per company; the live one has the latest start.
    live = {r["ticker"]: r for r in sorted(rows, key=lambda r: r["startDate"]) if r["endDate"] >= cutoff}
    return tuple(Ticker(s, r["assetType"], r["exchange"], date.fromisoformat(r["startDate"]))
                 for s, r in sorted(live.items()))


def search(tickers: tuple[Ticker, ...], prefix: str, limit: int) -> list[Ticker]:
    """Symbols starting with `prefix`, shortest first, so an exact match leads."""
    matches = [t for t in tickers if t.symbol.startswith(prefix.upper())]
    return sorted(matches, key=lambda t: (len(t.symbol), t.symbol))[:limit]
