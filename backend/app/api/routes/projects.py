"""Project CRUD endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Response, status

from backend.app.api.deps import SessionDep
from backend.app.api.schemas.projects import ProjectCreate, ProjectRead, ProjectUpdate
from backend.app.db import Project
from backend.app.services import projects as project_service

router = APIRouter(prefix="/projects", tags=["projects"])


@router.get("", response_model=list[ProjectRead], summary="List projects")
def list_projects(session: SessionDep) -> list[Project]:
    return list(project_service.list_projects(session))


@router.post(
    "",
    response_model=ProjectRead,
    status_code=status.HTTP_201_CREATED,
    summary="Create a project",
)
def create_project(payload: ProjectCreate, session: SessionDep) -> Project:
    return project_service.create_project(
        session, name=payload.name, description=payload.description
    )


@router.get("/{project_id}", response_model=ProjectRead, summary="Get a project")
def get_project(project_id: str, session: SessionDep) -> Project:
    return project_service.get_project(session, project_id)


@router.patch("/{project_id}", response_model=ProjectRead, summary="Update a project")
def update_project(
    project_id: str, payload: ProjectUpdate, session: SessionDep
) -> Project:
    changes = payload.model_dump(exclude_unset=True)
    return project_service.update_project(session, project_id, changes)


@router.delete(
    "/{project_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete project metadata",
)
def delete_project(project_id: str, session: SessionDep) -> Response:
    project_service.delete_project(session, project_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
