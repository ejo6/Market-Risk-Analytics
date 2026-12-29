"""Start ingest and training in the background, then poll for the result."""

from typing import Any

from fastapi import APIRouter, HTTPException

from mra.api.deps import LakeDep, Services, ServicesDep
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
def start_ingest(body: IngestRequest, services: ServicesDep) -> JobInfo:
    try:
        provider = services.provider
    except ValueError as e:  # no API key, or an unknown tier: the server's setup, not the request
        raise HTTPException(409, str(e)) from e
    symbols = list(dict.fromkeys(body.symbols))
    return services.jobs.submit("ingest", lambda: _ingest(symbols, provider, services.paths))


@router.post("/train", status_code=202)
def start_training(body: TrainRequest, services: ServicesDep, _: LakeDep) -> JobInfo:
    return services.jobs.submit("train", lambda: _train(services, body.snapshot_id))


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


def _train(services: Services, snapshot_id: str | None) -> dict[str, Any]:
    config = load_config(services.train_config)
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
