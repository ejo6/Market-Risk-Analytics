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
from fastapi.staticfiles import StaticFiles

from mra import _core
from mra.api.deps import Services
from mra.api.jobs import JobRunner, JobRunning
from mra.api.routes import analysis, jobs, market, risk, setup, volatility
from mra.env import ENV_FILE, load_dotenv
from mra.ingest.providers import tiingo_from_env
from mra.ingest.providers.base import PriceProvider
from mra.ingest.providers.tiingo import check_key as check_tiingo_key
from mra.ml.cli import DEFAULT_CONFIG
from mra.paths import DataPaths

UI_DIST = Path("ui/dist")  # built by `npm run build` in ui/


def create_app(
    paths: DataPaths | None = None,
    train_config: Path | str = DEFAULT_CONFIG,
    build_provider: Callable[[], PriceProvider] | None = None,
    check_key: Callable[[str], None] = check_tiingo_key,
    env_file: Path = ENV_FILE,
    ui_dist: Path = UI_DIST,
) -> FastAPI:
    services = Services(
        paths=(paths or DataPaths.from_env()).ensure(),
        train_config=Path(train_config),
        build_provider=build_provider or (lambda: tiingo_from_env(os.environ.get("TIINGO_TIER", "free"))),
        jobs=JobRunner(),
        check_key=check_key,
        env_file=env_file,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        services.jobs.close()

    app = FastAPI(title="Market Risk Analytics", version=_core.version(), lifespan=lifespan)
    app.state.services = services
    for module in (setup, market, analysis, risk, volatility, jobs):
        app.include_router(module.router, prefix="/api/v1")

    @app.exception_handler(JobRunning)
    def job_running(_: Request, error: JobRunning) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=409)

    if ui_dist.is_dir():
        app.mount("/", StaticFiles(directory=ui_dist, html=True))  # last, so it never hides a route
    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(prog="mra-api", description="Serve the analytics API on localhost.")
    parser.add_argument("--host", default="127.0.0.1", help="there is no login: only change this inside a container")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    load_dotenv(ENV_FILE)
    if not UI_DIST.is_dir():
        print("The web page isn't built, so only the API is served. Run: cd ui && npm install && npm run build")
    uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
