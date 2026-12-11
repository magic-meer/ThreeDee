"""Reconstruction run endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

router = APIRouter(tags=["runs"])

_RUNS: dict[str, dict] = {}


@router.post("/projects/{project_id}/runs")
async def create_run(project_id: str, run: dict) -> dict:
    """Create and queue a reconstruction run."""
    run_id = run.get("id") or str(len(_RUNS) + 1)
    _RUNS[run_id] = {
        "id": run_id,
        "project_id": project_id,
        "dataset_id": run.get("dataset_id"),
        "method": run.get("method", "nerfacto"),
        "status": "CREATED",
        "config": run.get("config", {}),
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    return _RUNS[run_id]


@router.get("/runs")
async def list_runs(project_id: str | None = None) -> dict[str, list[dict]]:
    """List runs, optionally filtered by project."""
    runs = list(_RUNS.values())
    if project_id:
        runs = [r for r in runs if r["project_id"] == project_id]
    return {"runs": runs}


@router.get("/runs/{run_id}")
async def get_run(run_id: str) -> dict:
    """Get run details and current state."""
    if run_id not in _RUNS:
        raise HTTPException(status_code=404, detail="Run not found")
    return _RUNS[run_id]


@router.post("/runs/{run_id}/cancel")
async def cancel_run(run_id: str) -> dict:
    """Request cancellation."""
    if run_id not in _RUNS:
        raise HTTPException(status_code=404, detail="Run not found")
    _RUNS[run_id]["status"] = "CANCELLING"
    return {"run_id": run_id, "status": "CANCELLING"}


@router.post("/runs/{run_id}/retry")
async def retry_run(run_id: str) -> dict:
    """Create a new attempt from saved config."""
    if run_id not in _RUNS:
        raise HTTPException(status_code=404, detail="Run not found")
    original = _RUNS[run_id]
    new_id = str(len(_RUNS) + 1)
    _RUNS[new_id] = {
        "id": new_id,
        "project_id": original["project_id"],
        "dataset_id": original["dataset_id"],
        "method": original["method"],
        "status": "CREATED",
        "config": original.get("config", {}),
        "created_at": "2026-01-01T00:00:00+00:00",
        "retry_of": run_id,
    }
    return _RUNS[new_id]


@router.get("/runs/{run_id}/logs")
async def get_run_logs(run_id: str) -> dict:
    """Read bounded log output."""
    if run_id not in _RUNS:
        raise HTTPException(status_code=404, detail="Run not found")
    return {"run_id": run_id, "logs": []}


@router.get("/runs/{run_id}/artifacts")
async def list_artifacts(run_id: str) -> dict:
    """List output artifacts."""
    if run_id not in _RUNS:
        raise HTTPException(status_code=404, detail="Run not found")
    return {"run_id": run_id, "artifacts": []}


@router.get("/runs/{run_id}/metrics")
async def get_run_metrics(run_id: str) -> dict:
    """Get evaluation and performance metrics."""
    if run_id not in _RUNS:
        raise HTTPException(status_code=404, detail="Run not found")
    return {"run_id": run_id, "metrics": {}}
