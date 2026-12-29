"""What route handlers ask for: settings, a lake connection, the provider, the job runner."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Annotated

import duckdb
from fastapi import Depends, HTTPException, Request

from mra.api.jobs import JobRunner
from mra.env import save_env
from mra.ingest.providers.base import PriceProvider
from mra.ml.registry import ModelRegistry
from mra.paths import DataPaths
from mra.views import connect_lake


API_KEY = "TIINGO_KEY"


@dataclass
class Services:
    """Everything the app holds for its lifetime."""

    paths: DataPaths
    train_config: Path
    build_provider: Callable[[], PriceProvider]
    jobs: JobRunner
    check_key: Callable[[str], None]  # raises ProviderError if the provider rejects the key
    env_file: Path

    @cached_property
    def provider(self) -> PriceProvider:
        """Built on first use, then kept, so every ingest job counts against one rate limit."""
        return self.build_provider()

    @property
    def has_api_key(self) -> bool:
        return bool(os.environ.get(API_KEY))

    def set_api_key(self, key: str) -> None:
        self.check_key(key)
        save_env(self.env_file, API_KEY, key)
        self.__dict__.pop("provider", None)  # the next job builds one with the new key


def get_services(request: Request) -> Services:
    return request.app.state.services


ServicesDep = Annotated[Services, Depends(get_services)]


def get_lake(services: ServicesDep) -> Iterator[duckdb.DuckDBPyConnection]:
    """A connection per request: DuckDB connections can't be shared between threads."""
    try:
        conn = connect_lake(services.paths)
    except FileNotFoundError:
        raise HTTPException(409, "the lake is empty; ingest some symbols first") from None
    with conn:
        yield conn


def get_provider(services: ServicesDep) -> PriceProvider:
    try:
        return services.provider
    except ValueError as e:  # no API key, or an unknown tier: the server's setup, not the request
        raise HTTPException(409, str(e)) from e


def get_registry(services: ServicesDep) -> ModelRegistry:
    return ModelRegistry(services.paths)


LakeDep = Annotated[duckdb.DuckDBPyConnection, Depends(get_lake)]
ProviderDep = Annotated[PriceProvider, Depends(get_provider)]
RegistryDep = Annotated[ModelRegistry, Depends(get_registry)]


@contextmanager
def rejects_bad_input() -> Iterator[None]:
    """Domain code raises ValueError for input it can't use: an unknown symbol, a bad
    parameter. Wrap only calls that take the caller's input, so our own bugs stay 500s.
    """
    try:
        yield
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
