"""Comparison endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

router = APIRouter(tags=["comparisons"])

_COMPARISONS: dict[str, dict] = {}


@router.post("/comparisons")
async def create_comparison(comparison: dict) -> dict:
    """Create a comparison between compatible runs."""
    comparison_id = comparison.get("id") or str(len(_COMPARISONS) + 1)
    _COMPARISONS[comparison_id] = {
        "id": comparison_id,
        "title": comparison.get("title", "Untitled Comparison"),
        "project_id": comparison.get("project_id"),
        "run_ids": comparison.get("run_ids", []),
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    return _COMPARISONS[comparison_id]


@router.get("/comparisons/{comparison_id}")
async def get_comparison(comparison_id: str) -> dict:
    """Get comparison data and report."""
    if comparison_id not in _COMPARISONS:
        raise HTTPException(status_code=404, detail="Comparison not found")
    return _COMPARISONS[comparison_id]
