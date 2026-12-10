"""Tests for project CRUD endpoints."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.db import Base, Dataset, session_scope
from backend.app.main import create_app


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    app = create_app(
        Settings(database_url=f"sqlite:///{(tmp_path / 'projects.db').as_posix()}")
    )
    with TestClient(app) as test_client:
        Base.metadata.create_all(app.state.db_engine)
        yield test_client


def create_project(
    client: TestClient, name: str = "Room scan", description: str | None = "Living room"
) -> dict[str, object]:
    response = client.post(
        "/api/v1/projects", json={"name": name, "description": description}
    )
    assert response.status_code == 201
    return response.json()


def test_create_and_list_projects(client: TestClient) -> None:
    first = create_project(client, "Room scan", "Living room")
    second = create_project(client, "Garden", None)

    assert first["id"] != second["id"]
    assert datetime.fromisoformat(first["created_at"]) <= datetime.fromisoformat(
        first["updated_at"]
    )

    response = client.get("/api/v1/projects")
    assert response.status_code == 200
    body = response.json()
    assert {project["id"] for project in body} == {first["id"], second["id"]}
    timestamps = [datetime.fromisoformat(project["created_at"]) for project in body]
    assert timestamps == sorted(timestamps, reverse=True)


def test_create_normalizes_whitespace(client: TestClient) -> None:
    response = client.post(
        "/api/v1/projects",
        json={"name": "  Room scan  ", "description": "  Living room  "},
    )

    assert response.status_code == 201
    assert response.json()["name"] == "Room scan"
    assert response.json()["description"] == "Living room"


def test_create_rejects_blank_name(client: TestClient) -> None:
    response = client.post("/api/v1/projects", json={"name": "   "})

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert "name" in error["details"][0]["location"]


def test_get_unknown_project_returns_envelope(client: TestClient) -> None:
    response = client.get("/api/v1/projects/missing-project")

    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "not_found"
    assert error["message"] == "Project not found."
    assert error["details"] == [{"project_id": "missing-project"}]


def test_update_project_fields(client: TestClient) -> None:
    project = create_project(client, "Room scan", "Living room")

    response = client.patch(
        f"/api/v1/projects/{project['id']}", json={"name": "Renovated room"}
    )
    assert response.status_code == 200
    updated = response.json()
    assert updated["name"] == "Renovated room"
    assert updated["description"] == "Living room"

    response = client.patch(
        f"/api/v1/projects/{project['id']}", json={"description": None}
    )
    assert response.status_code == 200
    assert response.json()["description"] is None
    assert response.json()["name"] == "Renovated room"


def test_update_rejects_empty_or_null_fields(client: TestClient) -> None:
    project = create_project(client)

    empty = client.patch(f"/api/v1/projects/{project['id']}", json={})
    null_name = client.patch(
        f"/api/v1/projects/{project['id']}", json={"name": None}
    )
    blank_name = client.patch(
        f"/api/v1/projects/{project['id']}", json={"name": "   "}
    )

    assert empty.status_code == 422
    assert null_name.status_code == 422
    assert blank_name.status_code == 422
    assert empty.json()["error"]["code"] == "validation_error"


def test_update_unknown_project_returns_404(client: TestClient) -> None:
    response = client.patch("/api/v1/projects/missing", json={"name": "Nope"})

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_delete_project_cascades_to_datasets(client: TestClient) -> None:
    project = create_project(client)

    with session_scope(client.app.state.db_session_factory) as session:
        session.add(
            Dataset(
                id="dataset-1",
                project_id=project["id"],
                name="clip",
                source_type="video",
                storage_path="uploads/dataset-1",
                status="uploaded",
            )
        )

    response = client.delete(f"/api/v1/projects/{project['id']}")
    assert response.status_code == 204
    assert response.content == b""
    assert client.get(f"/api/v1/projects/{project['id']}").status_code == 404

    with session_scope(client.app.state.db_session_factory) as session:
        assert session.get(Dataset, "dataset-1") is None


def test_delete_unknown_project_returns_404(client: TestClient) -> None:
    response = client.delete("/api/v1/projects/missing")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"
