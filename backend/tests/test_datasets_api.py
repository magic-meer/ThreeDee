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
def storage(tmp_path, monkeypatch):
    root = tmp_path / "datasets"
    root.mkdir()
    monkeypatch.setenv("DATASETS_ROOT", str(root))
    return root


@pytest.fixture
def client(db, storage):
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


def _seed_storage_dataset(
    dataset_id: str,
    *,
    storage_path: str | None = None,
    source_type: str = "images",
    status: str = "uploaded",
) -> None:
    session = get_session()
    try:
        session.add(Project(id="proj-storage", name="Storage project"))
        session.add(
            Dataset(
                id=dataset_id,
                project_id="proj-storage",
                name=dataset_id,
                source_type=source_type,
                storage_path=storage_path,
                status=status,
            )
        )
        session.commit()
    finally:
        session.close()


def _read_dataset(client, dataset_id: str) -> dict:
    listed = client.get("/api/v1/projects/proj-storage/datasets").json()["datasets"]
    detail = client.get(f"/api/v1/datasets/{dataset_id}").json()
    assert listed == [detail]
    return detail


def test_effective_status_ready_counts_usable_files(client, storage):
    directory = storage / "ds-ready"
    directory.mkdir()
    (directory / "a.png").write_bytes(b"png")
    (directory / "b.mp4").write_bytes(b"mp4")
    (directory / "notes.txt").write_text("not usable", encoding="utf-8")
    _seed_storage_dataset("ds-ready", storage_path=str(directory))

    detail = _read_dataset(client, "ds-ready")
    assert detail["storage_present"] is True
    assert detail["stored_file_count"] == 2
    assert detail["effective_status"] == "ready"
    # The stored value is kept for compatibility and never rewritten by a read.
    assert detail["status"] == "uploaded"


def test_effective_status_empty_when_no_usable_files(client, storage):
    directory = storage / "ds-empty"
    directory.mkdir()
    (directory / "notes.txt").write_text("not usable", encoding="utf-8")
    _seed_storage_dataset("ds-empty", storage_path=str(directory))

    detail = _read_dataset(client, "ds-empty")
    assert detail["storage_present"] is True
    assert detail["stored_file_count"] == 0
    assert detail["effective_status"] == "empty"


def test_effective_status_missing_when_storage_is_gone(client, storage):
    _seed_storage_dataset("ds-gone", storage_path=str(storage / "gone"))

    detail = _read_dataset(client, "ds-gone")
    assert detail["storage_present"] is False
    assert detail["stored_file_count"] == 0
    assert detail["effective_status"] == "missing"
    assert detail["status"] == "uploaded"


def test_effective_status_external_import_without_storage(client):
    _seed_storage_dataset("ds-ext", source_type="external_import", status="external")

    detail = _read_dataset(client, "ds-ext")
    assert detail["storage_present"] is False
    assert detail["stored_file_count"] == 0
    assert detail["effective_status"] == "external_import"


def test_storage_outside_datasets_root_is_never_walked(client, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "a.png").write_bytes(b"png")
    _seed_storage_dataset("ds-outside", storage_path=str(outside))

    detail = _read_dataset(client, "ds-outside")
    assert detail["storage_present"] is False
    assert detail["stored_file_count"] == 0
    assert detail["effective_status"] == "missing"
