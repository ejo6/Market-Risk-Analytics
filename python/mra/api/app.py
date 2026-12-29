"""Builds the FastAPI app. `mra-api` serves it on localhost; interactive docs are at /docs.

There is no login, so don't expose it beyond this machine.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from mra import _core
from mra.api.deps import Services
from mra.api.jobs import JobRunner, JobRunning
from mra.api.routes import jobs, market, risk, volatility
from mra.env import load_dotenv
from mra.ingest.providers import tiingo_from_env
from mra.ingest.providers.base import PriceProvider
from mra.ml.cli import DEFAULT_CONFIG
from mra.paths import DataPaths


def create_app(
    paths: DataPaths | None = None,
    train_config: Path | str = DEFAULT_CONFIG,
    build_provider: Callable[[], PriceProvider] | None = None,
) -> FastAPI:
    services = Services(
        paths=(paths or DataPaths.from_env()).ensure(),
        train_config=Path(train_config),
        build_provider=build_provider or (lambda: tiingo_from_env(os.environ.get("TIINGO_TIER", "free"))),
        jobs=JobRunner(),
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        services.jobs.close()

    app = FastAPI(title="Market Risk Analytics", version=_core.version(), lifespan=lifespan)
    app.state.services = services
    for module in (market, risk, volatility, jobs):
        app.include_router(module.router, prefix="/api/v1")

    @app.exception_handler(JobRunning)
    def job_running(_: Request, error: JobRunning) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=409)

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(prog="mra-api", description="Serve the analytics API on localhost.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    load_dotenv(Path(".env"))
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
