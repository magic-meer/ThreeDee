"""Job queue: claim the next queued job transactionally."""

from __future__ import annotations

from typing import Any


class JobQueue:
    """In-memory job queue stub. Real implementation uses SQLite transactions."""

    def __init__(self) -> None:
        self.jobs: list[dict[str, Any]] = []

    def enqueue(self, job: dict[str, Any]) -> None:
        self.jobs.append({**job, "status": "QUEUED"})

    def claim_next(self) -> dict[str, Any] | None:
        for idx, job in enumerate(self.jobs):
            if job.get("status") == "QUEUED":
                self.jobs[idx]["status"] = "CLAIMED"
                return self.jobs[idx]
        return None

    def heartbeat(self, job_id: str) -> None:
        pass

    def release(self, job_id: str, status: str) -> None:
        for job in self.jobs:
            if job.get("id") == job_id:
                job["status"] = status
