"""SQLite-backed job queue: claim the next queued job transactionally.

The queue lives on the backend ``runs`` table (SQLite, WAL mode). A run is
claimable while its status is ``CREATED`` or ``QUEUED``; claiming flips it to
``CLAIMED`` and stamps the worker id and heartbeat in the same transaction, so a
run is claimed by exactly one worker. No Redis, no Celery.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import case, select, update
from sqlalchemy.exc import OperationalError

from backend.app.db.models import Dataset, Run
from backend.app.db.session import get_session

CLAIMABLE_STATUSES = ("CREATED", "QUEUED")
ACTIVE_STATUSES = ("CLAIMED", "TRAINING")
CANCELLING_STATUS = "CANCELLING"
# Statuses a live worker may still own (heartbeat/release are guarded by them).
OWNED_STATUSES = ACTIVE_STATUSES + (CANCELLING_STATUS,)
TERMINAL_STATUSES = ("COMPLETED", "FAILED", "CANCELLED", "PENDING_GPU_VALIDATION")

RETRY_ATTEMPTS = 5
RETRY_BASE_DELAY = 0.2


def _retry(operation, attempts: int = RETRY_ATTEMPTS, base_delay: float = RETRY_BASE_DELAY):
    """Retry a SQLite write on transient ``database is locked`` errors."""
    for attempt in range(attempts):
        try:
            return operation()
        except OperationalError:
            if attempt == attempts - 1:
                raise
            time.sleep(base_delay * (2**attempt))


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _run_to_dict(run: Run) -> dict[str, Any]:
    return {
        "id": run.id,
        "project_id": run.project_id,
        "dataset_id": run.dataset_id,
        "method": run.method,
        "status": run.status,
        "config_json": run.config_json,
        "job_spec_path": run.job_spec_path,
        "result_manifest_path": run.result_manifest_path,
        "output_path": run.output_path,
        "log_path": run.log_path,
        "progress_json": run.progress_json,
        "error_json": run.error_json,
        "worker_id": run.worker_id,
        "heartbeat_at": _iso(run.heartbeat_at),
        "created_at": _iso(run.created_at),
        "started_at": _iso(run.started_at),
        "finished_at": _iso(run.finished_at),
    }


class JobQueue:
    """SQLite-persisted queue of reconstruction runs backed by the ``runs`` table."""

    def __init__(self, worker_id: str | None = None) -> None:
        self.worker_id = worker_id or f"worker-{_now().timestamp()}"

    def _session(self):
        return get_session()

    def enqueue(
        self,
        run_id: str,
        project_id: str,
        dataset_id: str,
        method: str,
        output_dir: str,
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Insert a new CREATED run and reserve its filesystem paths.

        The caller (backend or a test) owns job creation; the worker only claims.
        ``dataset_path`` and ``device_policy`` live in ``config`` and are rendered
        into the job spec when the worker dispatches the engine.
        """
        import json
        from pathlib import Path

        output = Path(output_dir)
        session = self._session()
        try:
            run = Run(
                id=run_id,
                project_id=project_id,
                dataset_id=dataset_id,
                method=method,
                status="CREATED",
                config_json=json.dumps(config or {}),
                job_spec_path=str(output / "job.json"),
                result_manifest_path=str(output / "result_manifest.json"),
                output_path=str(output),
                log_path=str(output / "logs" / "run.log"),
            )
            session.add(run)
            session.commit()
            return _run_to_dict(run)
        finally:
            session.close()

    def claim_next(self) -> dict[str, Any] | None:
        """Atomically claim the oldest claimable run for this worker.

        A single conditional UPDATE inside a transaction flips the run from
        ``CREATED``/``QUEUED`` to ``CLAIMED``; SQLite serializes writers so two
        workers can never claim the same run. Returns ``None`` when idle.
        """
        return _retry(self._claim_next_once)

    def _claim_next_once(self) -> dict[str, Any] | None:
        session = self._session()
        try:
            now = _now()
            # One atomic UPDATE: the status guard is repeated inside the UPDATE
            # itself, so even if two workers picked the same oldest id, only the
            # first can flip it out of CREATED/QUEUED. SQLite serializes writers.
            oldest_id = (
                select(Run.id)
                .where(Run.status.in_(CLAIMABLE_STATUSES))
                .order_by(Run.created_at.asc())
                .limit(1)
                .scalar_subquery()
            )
            result = session.execute(
                update(Run)
                .where(Run.id == oldest_id)
                .where(Run.status.in_(CLAIMABLE_STATUSES))
                .values(
                    status="CLAIMED",
                    worker_id=self.worker_id,
                    heartbeat_at=now,
                    started_at=now,
                )
                .returning(Run.id)
            )
            claimed_id = result.scalar()
            if claimed_id is None:
                session.rollback()
                return None
            run = session.get(Run, claimed_id)
            session.commit()
            return _run_to_dict(run)
        finally:
            session.close()

    def heartbeat(self, job_id: str, progress: dict[str, Any] | None = None) -> bool:
        """Refresh the heartbeat for a run this worker still owns.

        Returns False (and writes nothing) when another worker has taken the
        lease over or the run already reached a terminal state.
        """
        return _retry(lambda: self._heartbeat_once(job_id, progress))

    def _heartbeat_once(self, job_id: str, progress: dict[str, Any] | None) -> bool:
        session = self._session()
        try:
            values: dict[str, Any] = {"heartbeat_at": _now()}
            if progress is not None:
                values["progress_json"] = json.dumps(progress)
            result = session.execute(
                update(Run)
                .where(Run.id == job_id)
                .where(Run.worker_id == self.worker_id)
                .where(Run.status.in_(OWNED_STATUSES))
                .values(**values)
            )
            session.commit()
            return bool(result.rowcount)
        finally:
            session.close()

    def release(self, job_id: str, status: str, **fields: Any) -> bool:
        """Mark a claimed run as training, queued again, or finished.

        ``worker_id`` and ``heartbeat_at`` are cleared only when the run leaves
        this worker (terminal state or re-queued), so a run being trained keeps
        its owner and heartbeat visible.
        Returns False when this worker no longer owns the run (its lease was
        recovered by another worker), so a stale worker cannot clobber it.
        """
        return _retry(lambda: self._release_once(job_id, status, **fields))

    def _release_once(self, job_id: str, status: str, **fields: Any) -> bool:
        session = self._session()
        try:
            values: dict[str, Any] = {"status": status}
            if status in TERMINAL_STATUSES or status == "QUEUED":
                values["worker_id"] = None
                values["heartbeat_at"] = None
            if status == "QUEUED":
                values["started_at"] = None
            if status in TERMINAL_STATUSES:
                values["finished_at"] = _now()
            values.update(fields)
            result = session.execute(
                update(Run)
                .where(Run.id == job_id)
                .where(Run.worker_id == self.worker_id)
                .where(Run.status.in_(OWNED_STATUSES))
                .values(**values)
            )
            session.commit()
            return bool(result.rowcount)
        finally:
            session.close()

    def dataset_path(self, dataset_id: str) -> str | None:
        """Return the dataset's storage path, used when the run config omits it."""
        session = self._session()
        try:
            dataset = session.get(Dataset, dataset_id)
            return dataset.storage_path if dataset is not None else None
        finally:
            session.close()

    def get_run(self, job_id: str) -> dict[str, Any] | None:
        session = self._session()
        try:
            run = session.get(Run, job_id)
            return _run_to_dict(run) if run is not None else None
        finally:
            session.close()

    def recover_stale(self, stale_seconds: float = 300.0) -> list[dict[str, Any]]:
        """Recover runs whose worker died (heartbeat expired or missing).

        ``CLAIMED``/``TRAINING`` runs are reset to ``QUEUED`` so another worker
        can claim them. ``CANCELLING`` runs have nobody left to terminate the
        engine, so they finish as ``CANCELLED`` instead of dead-ending.
        """
        session = self._session()
        try:
            cutoff = _now() - timedelta(seconds=stale_seconds)
            now = _now()
            ids = (
                session.execute(
                    update(Run)
                    .where(Run.status.in_(ACTIVE_STATUSES + (CANCELLING_STATUS,)))
                    .where((Run.heartbeat_at.is_(None)) | (Run.heartbeat_at < cutoff))
                    .values(
                        status=case((Run.status == CANCELLING_STATUS, "CANCELLED"), else_="QUEUED"),
                        worker_id=None,
                        heartbeat_at=None,
                        started_at=None,
                        finished_at=case((Run.status == CANCELLING_STATUS, now), else_=None),
                    )
                    .returning(Run.id)
                )
                .scalars()
                .all()
            )
            session.commit()
            return [self.get_run(job_id) for job_id in ids]
        finally:
            session.close()

    def finalize_cancelling(self) -> list[dict[str, Any]]:
        """Finish cancels for runs no worker owns (e.g. a QUEUED run cancelled).

        A run being executed is owned by its worker, which sees ``CANCELLING``
        and terminates the engine; an unowned run has nothing to terminate, so
        it moves straight to ``CANCELLED``.
        """
        return _retry(self._finalize_cancelling_once)

    def _finalize_cancelling_once(self) -> list[dict[str, Any]]:
        session = self._session()
        try:
            ids = (
                session.execute(
                    update(Run)
                    .where(Run.status == CANCELLING_STATUS)
                    .where(Run.worker_id.is_(None))
                    .values(status="CANCELLED", heartbeat_at=None, finished_at=_now())
                    .returning(Run.id)
                )
                .scalars()
                .all()
            )
            session.commit()
            return [self.get_run(job_id) for job_id in ids]
        finally:
            session.close()
