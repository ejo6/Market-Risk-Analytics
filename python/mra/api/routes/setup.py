"""First-run setup: the provider API key. It can be set here but never read back."""

import re

from fastapi import APIRouter, HTTPException

from mra.api.deps import ServicesDep
from mra.api.schemas import ApiKey, Setup
from mra.ingest.providers.base import ProviderError

router = APIRouter(prefix="/setup", tags=["setup"])

KEY_SHAPE = re.compile(r"[A-Za-z0-9_\-]{8,128}")  # also keeps line breaks out of .env


@router.get("")
def get_setup(services: ServicesDep) -> Setup:
    return Setup(api_key_set=services.has_api_key)


@router.put("/api-key")
def set_api_key(body: ApiKey, services: ServicesDep) -> Setup:
    """Checks the key with Tiingo, then saves it to .env."""
    key = body.key.get_secret_value().strip()
    if not KEY_SHAPE.fullmatch(key):
        raise HTTPException(422, "that doesn't look like a Tiingo API key")
    try:
        services.set_api_key(key)
    except ProviderError as e:
        raise HTTPException(422, str(e)) from e
    return Setup(api_key_set=True)
