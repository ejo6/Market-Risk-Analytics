"""Price providers, and how to build one from the environment."""

import os

from mra.ingest.providers.base import PriceProvider
from mra.ingest.ratelimit import SlidingWindowLimiter

# (max_calls, window_seconds) per plan. The limiter only counts calls made through one
# provider, so separate processes can exceed these; Tiingo's 429 then stops the run.
TIINGO_TIERS = {
    "free": [(50, 3600), (1000, 86400)],
    "power": [(10_000, 3600), (100_000, 86400)],
    "commercial": [(20_000, 3600), (150_000, 86400)],
}


def tiingo_from_env(tier: str = "free", max_wait: float = 120) -> PriceProvider:
    """max_wait: longest to sleep for a rate-limit slot before stopping, in seconds."""
    from mra.ingest.providers.tiingo import TiingoProvider   # only import httpx when used

    key = os.environ.get("TIINGO_KEY")
    if not key:
        raise ValueError("TIINGO_KEY is not set (add it to .env or export it)")
    if tier not in TIINGO_TIERS:
        raise ValueError(f"unknown Tiingo tier '{tier}'; have {sorted(TIINGO_TIERS)}")
    return TiingoProvider(key, SlidingWindowLimiter(TIINGO_TIERS[tier], max_wait=max_wait))
