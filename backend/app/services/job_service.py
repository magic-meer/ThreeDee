"""Job service for run lifecycle management."""

from __future__ import annotations

from typing import Any


class JobService:
    def __init__(self) -> None:
        self.runs: dict[str, dict[str, Any]] = {}

    def create_run(self, run_data: dict[str, Any]) -> dict[str, Any]:
        run_id = run_data.get("id") or str(len(self.runs) + 1)
        self.runs[run_id] = {
            "id": run_id,
            "status": "CREATED",
            **run_data,
        }
        return self.runs[run_id]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        return self.runs.get(run_id)

    def list_runs(self) -> list[dict[str, Any]]:
        return list(self.runs.values())

    def cancel_run(self, run_id: str) -> dict[str, Any] | None:
        if run_id in self.runs:
            self.runs[run_id]["status"] = "CANCELLING"
            return self.runs[run_id]
        return None
