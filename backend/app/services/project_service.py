"""Project service."""

from __future__ import annotations

from typing import Any

from backend.app.db.session import get_session
from backend.app.db.models import Project


class ProjectService:
    def list_projects(self) -> list[dict[str, Any]]:
        session = get_session()
        try:
            projects = session.query(Project).all()
            return [
                {"id": p.id, "name": p.name, "description": p.description}
                for p in projects
            ]
        finally:
            session.close()

    def create_project(self, name: str, description: str = "") -> dict[str, Any]:
        session = get_session()
        try:
            project = Project(name=name, description=description)
            session.add(project)
            session.commit()
            session.refresh(project)
            return {"id": project.id, "name": project.name, "description": project.description}
        finally:
            session.close()

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        session = get_session()
        try:
            project = session.get(Project, project_id)
            if project is None:
                return None
            return {"id": project.id, "name": project.name, "description": project.description}
        finally:
            session.close()
