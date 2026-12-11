"""Reconstruction service."""

from __future__ import annotations

from typing import Any


class ReconstructionService:
    async def create_run(
        self,
        project_id: str,
        dataset_id: str,
        method: str,
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create and queue a reconstruction run."""
        return {
            "run_id": str(len(str(config or {}))),
            "project_id": project_id,
            "dataset_id": dataset_id,
            "method": method,
            "status": "CREATED",
            "config": config or {},
        }
