from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import duckdb

from mra.history import DEFAULT_PROXIES
from mra.ingest.lake import Lake
from mra.ingest.normalize import normalize
from mra.ingest.providers.base import ProviderError
from mra.ingest.ratelimit import BudgetExhausted
from mra.ingest.validate import validate_bars

# re-fetch the last week to catch vendor corrections
# common in Tiingo
OVERLAP = timedelta(days=7)

def with_proxies(symbols):
    """Add the backfill proxies (SPY) if they aren't listed. They go first, so they are
    fetched before the rate budget can run out.

    Every run needs them, not just the first: load_history drops dates where a listed
    symbol has no bar, so a stale SPY would cut the newest dates off every portfolio.
    """
    return [p for p in DEFAULT_PROXIES if p not in symbols] + list(symbols)


NEW_YORK = ZoneInfo("America/New_York")
BARS_READY = time(17, 30)  # when Tiingo has the day's bar for most US listings

def newest_bar_date(now):
    """The latest date a daily bar could exist for. Ignores holidays, which only costs a
    needless fetch."""
    local = now.astimezone(NEW_YORK)
    day = local.date() if local.time() >= BARS_READY else local.date() - timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day


def refresh_daily(symbols, provider, paths, meta, now=None):
    """ingest_daily for the symbols that could have a newer bar, so re-running an analysis
    doesn't use up the rate limit. Returns None if they are all up to date.
    """
    newest = newest_bar_date(now or datetime.now(UTC)).isoformat()
    stale = [s for s in with_proxies(symbols)
             if (meta.watermark(provider.name, "daily", s) or "") < newest]
    return ingest_daily(stale, provider, paths, meta) if stale else None


def ingest_daily(symbols, provider, paths, meta):
    symbols = with_proxies(symbols)
    now = datetime.now(UTC)
    run_ts = started = now.strftime("%Y%m%dT%H%M%SZ")
    nth = 1
    while meta.run(run_ts):  # a second run in the same second
        nth += 1
        run_ts = f"{started}-{nth}"
    meta.start_run(run_ts, provider.name, "daily")
    con = duckdb.connect()
    lake = Lake(paths, con)   # share one connection with validate/normalize
    ok = failed = 0
    status = None

    for sym in symbols:
        try:
            wm = meta.watermark(provider.name, "daily", sym)   # ISO date text from SQLite, or None
            start = date.fromisoformat(wm) - OVERLAP if wm else None

            # 1
            res = provider.fetch_daily(sym, start)            
            # 2      
            lake.land_raw(provider.name, "daily", run_ts, res)
            # 3
            table = provider.parse_daily(res)
            if table.num_rows == 0:
                ok += 1; continue

            # 4
            errors, warnings = validate_bars(con, table)
            for w in warnings: meta.record_issue(run_ts, sym, "warn", w)
            if errors:
                for e in errors: meta.record_issue(run_ts, sym, "error", e)
                failed += 1; continue

            # 5
            bars = normalize(con, table, provider.name, now)
            # 6
            lake.write_lake("bars_daily", lake.only_changed("bars_daily", bars, sym), run_ts)

            last = max(table.column("date").to_pylist())
            # 7: ALWAYS LAST
            meta.advance_watermark(provider.name, "daily", sym, last, run_ts)
            ok += 1
        except BudgetExhausted:
            meta.record_issue(run_ts, sym, "info", "rate budget exhausted; resuming next run")
            status = "rate_limited"  # symbols from here on were never tried
            break
        except ProviderError as e:
            meta.record_issue(run_ts, sym, "error", str(e))
            failed += 1
        except Exception as e:
            meta.record_issue(run_ts, sym, "error", repr(e))
            failed += 1

    meta.finish_run(run_ts, status or ("partial" if failed else "ok"), ok, failed)
    return run_ts