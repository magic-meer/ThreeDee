"""Project CRUD endpoints backed by SQLAlchemy."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException

from backend.app.db.session import get_session
from backend.app.db.models import Project

router = APIRouter(tags=["projects"])


def _project_to_dict(project: Project) -> dict:
    return {
        "id": project.id,
        "name": project.name,
        "description": project.description,
        "created_at": project.created_at.isoformat() if project.created_at else None,
        "updated_at": project.updated_at.isoformat() if project.updated_at else None,
    }


@router.get("/projects")
async def list_projects() -> dict[str, list[dict]]:
    """List projects."""
    session = get_session()
    try:
        projects = session.query(Project).all()
        return {"projects": [_project_to_dict(p) for p in projects]}
    finally:
        session.close()


@router.post("/projects")
async def create_project(project: dict) -> dict:
    """Create a project."""
    name = project.get("name")
    if not isinstance(name, str) or not name.strip():
        raise HTTPException(status_code=422, detail="name is required")
    project_id = project.get("id") or str(uuid.uuid4())
    session = get_session()
    try:
        if session.get(Project, project_id):
            raise HTTPException(status_code=409, detail="Project already exists")
        record = Project(
            id=project_id,
            name=name,
            description=project.get("description", ""),
        )
        session.add(record)
        session.commit()
        session.refresh(record)
        return _project_to_dict(record)
    finally:
        session.close()


@router.get("/projects/{project_id}")
async def get_project(project_id: str) -> dict:
    """Get project details."""
    session = get_session()
    try:
        project = session.get(Project, project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="Project not found")
        return _project_to_dict(project)
    finally:
        session.close()


@router.patch("/projects/{project_id}")
async def update_project(project_id: str, patch: dict) -> dict:
    """Update project name/description."""
    session = get_session()
    try:
        project = session.get(Project, project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="Project not found")
        if "name" in patch and (not isinstance(patch["name"], str) or not patch["name"].strip()):
            raise HTTPException(status_code=422, detail="name must be a non-empty string")
        for key, value in patch.items():
            if key in ("name", "description"):
                setattr(project, key, value)
        session.commit()
        session.refresh(project)
        return _project_to_dict(project)
    finally:
        session.close()


@router.delete("/projects/{project_id}")
async def delete_project(project_id: str) -> dict:
    """Delete a project (cascades to its datasets, runs, comparisons)."""
    session = get_session()
    try:
        project = session.get(Project, project_id)
        if project is None:
            raise HTTPException(status_code=404, detail="Project not found")
        session.delete(project)
        session.commit()
        return {"status": "deleted"}
    finally:
        session.close()
