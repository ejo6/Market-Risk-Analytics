"""Start ingest and training in the background, then poll for the result."""

from typing import Any

from fastapi import APIRouter, HTTPException

from mra.analysis import refresh, with_holdings
from mra.api.deps import LakeDep, ProviderDep, Services, ServicesDep, get_provider
from mra.api.schemas import IngestRequest, JobInfo, TrainRequest
from mra.ingest.meta import Meta
from mra.ingest.providers.base import PriceProvider
from mra.ingest.run import ingest_daily
from mra.ml.config import load_config
from mra.ml.data import load_panel
from mra.ml.registry import ModelRegistry
from mra.ml.train import train
from mra.paths import DataPaths
from mra.snapshot import Snapshot
from mra.views import connect_lake

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.post("/ingest", status_code=202)
def start_ingest(body: IngestRequest, provider: ProviderDep, services: ServicesDep) -> JobInfo:
    symbols = list(dict.fromkeys(body.symbols))
    return services.jobs.submit("ingest", lambda: _ingest(symbols, provider, services.paths))


@router.post("/train", status_code=202)
def start_training(body: TrainRequest, services: ServicesDep, _: LakeDep) -> JobInfo:
    """With `holdings`, trains on them as well as the configured symbols, fetching prices first.
    The gate then picks new champions, which replace the live ones."""
    if body.snapshot_id and body.holdings:
        raise HTTPException(422, "a snapshot already fixes the symbols; leave out holdings")
    provider = get_provider(services) if body.holdings else None
    return services.jobs.submit("train", lambda: _train(services, body.snapshot_id, body.holdings, provider))


@router.get("")
def list_jobs(services: ServicesDep) -> list[JobInfo]:
    """Newest first. Only jobs since the server started."""
    return services.jobs.list()


@router.get("/{job_id}")
def get_job(job_id: str, services: ServicesDep) -> JobInfo:
    job = services.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, f"no job {job_id}")
    return job


def _ingest(symbols: list[str], provider: PriceProvider, paths: DataPaths) -> dict[str, Any]:
    with Meta(paths.meta_db) as meta:
        run_id = ingest_daily(symbols, provider, paths, meta)
        issues = [dict(zip(("symbol", "severity", "message"), row)) for row in meta.issues(run_id)]
        return {"run": meta.run(run_id), "issues": issues}


def _train(
    services: Services, snapshot_id: str | None, holdings: list[str], provider: PriceProvider | None
) -> dict[str, Any]:
    config = load_config(services.train_config)
    if provider:
        config = with_holdings(config, holdings)
        refresh(services.paths, provider, config.symbols)
    with connect_lake(services.paths) as conn:
        snapshot = Snapshot.resolve(conn, services.paths, config.symbols, snapshot_id)
        panel = load_panel(conn, snapshot, config.start)
    run = train(config, services.train_config.read_text(), panel, snapshot, ModelRegistry(services.paths))
    return {
        "version": run.version,
        "snapshot_id": snapshot.id,
        "champions": [
            {"horizon_days": d.horizon, "model": d.winner, "promoted": d.promoted, "reason": d.reason}
            for d in run.decisions
        ],
    }
