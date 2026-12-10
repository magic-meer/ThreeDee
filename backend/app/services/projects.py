"""Project metadata operations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.db import Project


class ProjectNotFoundError(LookupError):
    """Raised when a project id does not exist."""

    def __init__(self, project_id: str) -> None:
        super().__init__(f"Project {project_id!r} was not found")
        self.project_id = project_id


def list_projects(session: Session) -> Sequence[Project]:
    """Return projects newest first with a stable id tiebreaker."""
    statement = select(Project).order_by(Project.created_at.desc(), Project.id)
    return session.scalars(statement).all()


def get_project(session: Session, project_id: str) -> Project:
    """Return one project or raise `ProjectNotFoundError`."""
    project = session.get(Project, project_id)
    if project is None:
        raise ProjectNotFoundError(project_id)
    return project


def create_project(
    session: Session, *, name: str, description: str | None = None
) -> Project:
    """Insert a project and return it with server-generated defaults applied."""
    project = Project(id=str(uuid4()), name=name, description=description)
    session.add(project)
    session.flush()
    session.refresh(project)
    return project


def update_project(
    session: Session, project_id: str, changes: Mapping[str, object]
) -> Project:
    """Apply validated partial changes to an existing project."""
    project = get_project(session, project_id)
    if "name" in changes:
        project.name = cast(str, changes["name"])
    if "description" in changes:
        project.description = cast(str | None, changes["description"])
    session.flush()
    session.refresh(project)
    return project


def delete_project(session: Session, project_id: str) -> None:
    """Delete project metadata; foreign-key cascades remove dependent rows."""
    project = get_project(session, project_id)
    session.delete(project)
    session.flush()
