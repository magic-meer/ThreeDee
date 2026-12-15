"""Comparison endpoints backed by SQLAlchemy."""

from __future__ import annotations

import json
import uuid

from fastapi import APIRouter, HTTPException

from backend.app.api.serialization import iso_utc
from backend.app.db.session import get_session
from backend.app.db.models import Comparison, Project

router = APIRouter(tags=["comparisons"])


def _comparison_to_dict(comparison: Comparison) -> dict:
    return {
        "id": comparison.id,
        "title": comparison.title,
        "project_id": comparison.project_id,
        "run_ids": json.loads(comparison.run_ids_json) if comparison.run_ids_json else [],
        "created_at": iso_utc(comparison.created_at),
    }


@router.post("/comparisons")
async def create_comparison(comparison: dict) -> dict:
    """Create a comparison between compatible runs."""
    project_id = comparison.get("project_id")
    if not project_id:
        raise HTTPException(status_code=422, detail="project_id is required")
    comparison_id = comparison.get("id") or str(uuid.uuid4())
    session = get_session()
    try:
        if session.get(Project, project_id) is None:
            raise HTTPException(status_code=404, detail="Project not found")
        if session.get(Comparison, comparison_id):
            raise HTTPException(status_code=409, detail="Comparison already exists")
        record = Comparison(
            id=comparison_id,
            title=comparison.get("title", "Untitled Comparison"),
            project_id=project_id,
            run_ids_json=json.dumps(comparison.get("run_ids", [])),
        )
        session.add(record)
        session.commit()
        session.refresh(record)
        return _comparison_to_dict(record)
    finally:
        session.close()


@router.get("/comparisons/{comparison_id}")
async def get_comparison(comparison_id: str) -> dict:
    """Get comparison data and report."""
    session = get_session()
    try:
        comparison = session.get(Comparison, comparison_id)
        if comparison is None:
            raise HTTPException(status_code=404, detail="Comparison not found")
        return _comparison_to_dict(comparison)
    finally:
        session.close()
