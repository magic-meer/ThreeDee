"""Tests for listing a project's datasets."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from backend.app.db.models import Dataset, Project
from backend.app.db.session import get_session, init_db
from backend.app.main import app


@pytest.fixture
def db(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path / 'datasets_test.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    init_db(url)
    return url


@pytest.fixture
def client(db):
    test_client = TestClient(app)
    yield test_client
    test_client.close()


def _seed() -> None:
    session = get_session()
    try:
        session.add(Project(id="proj-1", name="Project"))
        session.add(Project(id="proj-2", name="Other project"))
        session.add(
            Dataset(
                id="ds-old",
                project_id="proj-1",
                name="Old dataset",
                source_type="images",
                created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
            )
        )
        session.add(
            Dataset(
                id="ds-new",
                project_id="proj-1",
                name="New dataset",
                source_type="images",
                created_at=datetime(2024, 6, 1, tzinfo=timezone.utc),
            )
        )
        session.add(
            Dataset(
                id="ds-other",
                project_id="proj-2",
                name="Other dataset",
                source_type="images",
                created_at=datetime(2024, 3, 1, tzinfo=timezone.utc),
            )
        )
        session.commit()
    finally:
        session.close()


def test_list_project_datasets_newest_first_and_scoped(client):
    _seed()

    response = client.get("/api/v1/projects/proj-1/datasets")
    assert response.status_code == 200
    datasets = response.json()["datasets"]
    assert [dataset["id"] for dataset in datasets] == ["ds-new", "ds-old"]


def test_list_project_datasets_empty(client):
    _seed()

    response = client.get("/api/v1/projects/proj-2/datasets")
    assert response.status_code == 200
    assert [dataset["id"] for dataset in response.json()["datasets"]] == ["ds-other"]

    session = get_session()
    try:
        session.add(Project(id="proj-3", name="Empty project"))
        session.commit()
    finally:
        session.close()

    response = client.get("/api/v1/projects/proj-3/datasets")
    assert response.status_code == 200
    assert response.json() == {"datasets": []}


def test_list_project_datasets_unknown_project_404(client):
    response = client.get("/api/v1/projects/nope/datasets")
    assert response.status_code == 404


def test_list_project_datasets_item_shape_matches_detail(client):
    _seed()

    listed = client.get("/api/v1/projects/proj-1/datasets").json()["datasets"][0]
    detail = client.get(f"/api/v1/datasets/{listed['id']}").json()
    assert listed == detail
