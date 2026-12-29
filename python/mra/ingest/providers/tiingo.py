import json
from datetime import date
import httpx
import pyarrow as pa
from mra.ingest.providers.base import FetchResult, ProviderError
from mra.ingest.ratelimit import SlidingWindowLimiter
from mra.ingest.ratelimit import BudgetExhausted

class RateLimited(BudgetExhausted): ...

class TiingoError(ProviderError, httpx.HTTPStatusError):
    def __init__(self, message: str, res: httpx.Response):
        httpx.HTTPStatusError.__init__(self, message, request=res.request, response=res)

KEY_REJECTED = "Tiingo rejected the API key"

def check_key(api_key: str, client: httpx.Client | None = None) -> None:
    """Raise ProviderError if Tiingo doesn't accept the key, or can't be reached."""
    client = client or httpx.Client(timeout=15)
    try:
        res = client.get("https://api.tiingo.com/api/test", headers={"Authorization": f"Token {api_key}"})
    except httpx.HTTPError as e:
        raise ProviderError("couldn't reach Tiingo to check the key") from e
    if res.status_code in (401, 403):
        raise TiingoError(KEY_REJECTED, res)
    if res.is_error:
        raise TiingoError(f"Tiingo couldn't check the key (HTTP {res.status_code})", res)

# Note: don't need to explicity inherit from PriceProvider
class TiingoProvider:
    name = "tiingo"
    BASE = "https://api.tiingo.com/tiingo/daily"
    # Without startDate Tiingo returns only the latest bar, so a first fetch must ask from before any listing
    # Tiingo then starts at the first bar it has
    EARLIEST = date(1900, 1, 1)

    def __init__(self, api_key: str, limiter: SlidingWindowLimiter, client: httpx.Client | None = None):
        self.limiter = limiter
        self.client = client or httpx.Client(timeout=30, headers={"Authorization": f"Token {api_key}"})

    def fetch_daily(self, symbol: str, start: date | None) -> FetchResult:
        # Might want to switch to .csv later
        params = {"format": "json", "startDate": (start or self.EARLIEST).isoformat()}
        self.limiter.acquire()
        try:
            res = self.client.get(f"{self.BASE}/{symbol}/prices", params=params)
        except httpx.TransportError as e:
            raise ProviderError("couldn't reach Tiingo") from e

        if res.status_code == 429:
            raise RateLimited(symbol)
        if res.status_code in (401, 403):
            raise TiingoError(KEY_REJECTED, res)
        if res.status_code == 404:
            raise TiingoError(f"Tiingo has no prices for {symbol}", res)
        res.raise_for_status()
        return FetchResult(symbol, res.content, "json")

    def parse_daily(self, res: FetchResult) -> pa.Table:
        rows = json.loads(res.payload)
        col = lambda k: [r[k] for r in rows]

        return pa.table({
            "symbol":[res.symbol] * len(rows),
            "date": [date.fromisoformat(r["date"][:10]) for r in rows],
            "open": col("open"),
            "high": col("high"),
            "low": col("low"),
            "close": col("close"),
            "volume": pa.array(col("volume"), pa.int64()),
            "div_cash": col("divCash"),
            "split_factor": col("splitFactor"),
        })

        
