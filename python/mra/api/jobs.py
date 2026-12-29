"""Background jobs, one at a time: ingest and training both write to the data directory,
and ingest runs share one rate limit.

Jobs live in memory, so the list is lost on restart. What they produce isn't: ingest runs
are in meta.sqlite and trained models are in the registry.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

log = logging.getLogger(__name__)


class JobRunning(Exception):
    """Another job hasn't finished yet."""


@dataclass
class Job:
    kind: str
    id: str = field(default_factory=lambda: uuid4().hex[:12])
    status: str = "running"
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime | None = None
    result: dict[str, Any] | None = None
    error: str | None = None


class JobRunner:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mra-job")

    def submit(self, kind: str, work: Callable[[], dict[str, Any]]) -> Job:
        with self._lock:
            running = next((j for j in self._jobs.values() if j.status == "running"), None)
            if running:
                raise JobRunning(f"{running.kind} job {running.id} is still running")
            job = Job(kind)
            self._jobs[job.id] = job
            self._worker.submit(self._run, job, work)
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        """Newest first."""
        with self._lock:
            return list(self._jobs.values())[::-1]

    def close(self) -> None:
        """Waits for the running job, so shutdown never cuts a write short."""
        self._worker.shutdown()

    @staticmethod
    def _run(job: Job, work: Callable[[], dict[str, Any]]) -> None:
        # status goes last: once it changes, everything else is readable.
        try:
            job.result = work()
            status = "succeeded"
        except Exception as e:
            log.exception("%s job %s failed", job.kind, job.id)
            job.error = f"{type(e).__name__}: {e}"
            status = "failed"
        job.finished_at = datetime.now(UTC)
        job.status = status
