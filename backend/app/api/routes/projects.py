"""Project CRUD endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

router = APIRouter(tags=["projects"])

_PROJECTS: dict[str, dict] = {}


@router.get("/projects")
async def list_projects() -> dict[str, list[dict]]:
    """List projects."""
    return {"projects": list(_PROJECTS.values())}


@router.post("/projects")
async def create_project(project: dict) -> dict:
    """Create a project."""
    project_id = project.get("id") or str(len(_PROJECTS) + 1)
    if project_id in _PROJECTS:
        raise HTTPException(status_code=409, detail="Project already exists")
    _PROJECTS[project_id] = {
        "id": project_id,
        "name": project.get("name", "Untitled Project"),
        "description": project.get("description", ""),
        "created_at": "2026-01-01T00:00:00+00:00",
        "updated_at": "2026-01-01T00:00:00+00:00",
    }
    return _PROJECTS[project_id]


@router.get("/projects/{project_id}")
async def get_project(project_id: str) -> dict:
    """Get project details."""
    if project_id not in _PROJECTS:
        raise HTTPException(status_code=404, detail="Project not found")
    return _PROJECTS[project_id]


@router.patch("/projects/{project_id}")
async def update_project(project_id: str, patch: dict) -> dict:
    """Update project name/description."""
    if project_id not in _PROJECTS:
        raise HTTPException(status_code=404, detail="Project not found")
    _PROJECTS[project_id].update({k: v for k, v in patch.items() if k in ("name", "description")})
    return _PROJECTS[project_id]


@router.delete("/projects/{project_id}")
async def delete_project(project_id: str) -> dict:
    """Delete a project."""
    if project_id not in _PROJECTS:
        raise HTTPException(status_code=404, detail="Project not found")
    del _PROJECTS[project_id]
    return {"status": "deleted"}
