"""Tests for dataset creation, upload, validation, and manifest endpoints."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.main import create_app
from backend.app.services.datasets import DatasetError

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEElEQVR4nGP8zwAC"
    "TGCSAQANHQEDgslx/wAAAABJRU5ErkJggg=="
)
MP4_BYTES = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    settings = Settings(
        storage_root=tmp_path / "storage",
        database_url=f"sqlite:///{(tmp_path / 'datasets.db').as_posix()}",
        max_upload_mb=1,
    )
    app = create_app(settings)
    with TestClient(app) as test_client:
        from backend.app.db import Base

        Base.metadata.create_all(app.state.db_engine)
        yield test_client


def create_project(client: TestClient, name: str = "Room scan") -> dict[str, object]:
    response = client.post("/api/v1/projects", json={"name": name})
    assert response.status_code == 201
    return response.json()


def create_dataset(
    client: TestClient,
    project_id: object,
    *,
    name: str = "Room images",
    source_type: str = "images",
) -> dict[str, object]:
    response = client.post(
        f"/api/v1/projects/{project_id}/datasets",
        json={"name": name, "source_type": source_type},
    )
    assert response.status_code == 201, response.text
    return response.json()


def upload(
    client: TestClient,
    dataset_id: object,
    files: list[tuple[str, bytes]],
) -> object:
    return client.post(
        f"/api/v1/datasets/{dataset_id}/files",
        files=[("files", (name, data, "application/octet-stream")) for name, data in files],
    )


def dataset_dir(client: TestClient, dataset_id: object) -> Path:
    settings = client.app.state.settings
    return settings.storage_root / "uploads" / str(dataset_id) / "original"


def test_create_and_read_dataset(client: TestClient) -> None:
    project = create_project(client)
    dataset = create_dataset(client, project["id"])

    assert dataset["project_id"] == project["id"]
    assert dataset["status"] == "created"
    assert dataset["source_type"] == "images"
    assert dataset_dir(client, dataset["id"]).is_dir()

    response = client.get(f"/api/v1/datasets/{dataset['id']}")
    assert response.status_code == 200
    assert response.json()["id"] == dataset["id"]


def test_create_dataset_for_missing_project_returns_404(client: TestClient) -> None:
    response = client.post(
        "/api/v1/projects/missing/datasets",
        json={"name": "Room", "source_type": "images"},
    )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_create_prepared_dataset_is_rejected(client: TestClient) -> None:
    project = create_project(client)

    response = client.post(
        f"/api/v1/projects/{project['id']}/datasets",
        json={"name": "Prepared", "source_type": "prepared_dataset"},
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "unsupported_source_type"


def test_upload_images_updates_metadata(client: TestClient) -> None:
    dataset = create_dataset(client, create_project(client)["id"])

    response = upload(client, dataset["id"], [("first.png", PNG_BYTES), ("second.png", PNG_BYTES)])

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["files"] == ["first.png", "second.png"]
    assert body["dataset"]["status"] == "uploaded"
    assert body["dataset"]["image_count"] == 2
    assert (dataset_dir(client, dataset["id"]) / "first.png").read_bytes() == PNG_BYTES


def test_upload_rejects_path_separators(client: TestClient) -> None:
    dataset = create_dataset(client, create_project(client)["id"])

    response = upload(client, dataset["id"], [("../escape.png", PNG_BYTES)])

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_filename"
    assert not (dataset_dir(client, dataset["id"]).parent / "escape.png").exists()


def test_upload_rejects_content_mismatch(client: TestClient) -> None:
    dataset = create_dataset(client, create_project(client)["id"])

    response = upload(client, dataset["id"], [("wrong.jpg", PNG_BYTES)])

    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_media_type"
    assert list(dataset_dir(client, dataset["id"]).iterdir()) == []


def test_upload_rejects_duplicate_and_oversized_files(client: TestClient) -> None:
    dataset = create_dataset(client, create_project(client)["id"])
    assert upload(client, dataset["id"], [("first.png", PNG_BYTES)]).status_code == 200

    duplicate = upload(client, dataset["id"], [("first.png", PNG_BYTES)])
    oversized = upload(client, dataset["id"], [("large.png", PNG_BYTES + b"\x00" * (1024 * 1024))])

    assert duplicate.status_code == 409
    assert duplicate.json()["error"]["code"] == "duplicate_file"
    assert oversized.status_code == 413
    assert oversized.json()["error"]["code"] == "payload_too_large"
    assert [path.name for path in dataset_dir(client, dataset["id"]).iterdir()] == [
        "first.png"
    ]


def test_upload_rejects_request_body_over_server_limit(client: TestClient) -> None:
    dataset = create_dataset(client, create_project(client)["id"])

    response = upload(
        client,
        dataset["id"],
        [("large.png", PNG_BYTES + b"\x00" * (3 * 1024 * 1024))],
    )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"
    assert list(dataset_dir(client, dataset["id"]).iterdir()) == []


def test_upload_enforces_image_count_limit(client: TestClient) -> None:
    client.app.state.settings.max_images_per_dataset = 2
    dataset = create_dataset(client, create_project(client)["id"])

    response = upload(
        client,
        dataset["id"],
        [("one.png", PNG_BYTES), ("two.png", PNG_BYTES), ("three.png", PNG_BYTES)],
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "too_many_images"


def test_validate_images_persists_sanitized_report(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = create_dataset(client, create_project(client)["id"])
    assert upload(client, dataset["id"], [("first.png", PNG_BYTES)]).status_code == 200
    called: list[Path] = []

    def fake_validate(path: Path, settings: Settings) -> dict[str, object]:
        called.append(path)
        return {
            "valid": True,
            "source_type": "images",
            "image_count": 1,
            "uniform_width": 1,
            "uniform_height": 1,
            "has_poses": False,
            "errors": [],
            "warnings": [],
        }

    monkeypatch.setattr(
        "backend.app.api.routes.datasets.validate_dataset_with_engine", fake_validate
    )

    response = client.post(f"/api/v1/datasets/{dataset['id']}/validate")

    assert response.status_code == 200, response.text
    assert response.json()["valid"] is True
    assert called == [dataset_dir(client, dataset["id"])]
    stored = client.get(f"/api/v1/datasets/{dataset['id']}").json()
    assert stored["status"] == "ready"
    assert stored["image_count"] == 1
    assert stored["width"] == 1
    assert stored["height"] == 1
    assert stored["validation_report"]["valid"] is True


def test_validate_marks_invalid_report(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = create_dataset(client, create_project(client)["id"])
    assert upload(client, dataset["id"], [("first.png", PNG_BYTES)]).status_code == 200

    monkeypatch.setattr(
        "backend.app.api.routes.datasets.validate_dataset_with_engine",
        lambda path, settings: {
            "valid": False,
            "source_type": "images",
            "image_count": 0,
            "errors": ["No supported image files found"],
            "warnings": [],
            "has_poses": False,
        },
    )

    response = client.post(f"/api/v1/datasets/{dataset['id']}/validate")

    assert response.status_code == 200
    assert response.json()["valid"] is False
    assert client.get(f"/api/v1/datasets/{dataset['id']}").json()["status"] == "invalid"


def test_validate_requires_upload_and_supports_only_images(client: TestClient) -> None:
    project = create_project(client)
    images = create_dataset(client, project["id"])
    video = create_dataset(client, project["id"], name="Clip", source_type="video")
    assert upload(client, video["id"], [("clip.mp4", MP4_BYTES)]).status_code == 200

    empty = client.post(f"/api/v1/datasets/{images['id']}/validate")
    deferred = client.post(f"/api/v1/datasets/{video['id']}/validate")

    assert empty.status_code == 409
    assert deferred.status_code == 409
    assert deferred.json()["error"]["code"] == "validation_deferred"


def test_validate_engine_failure_keeps_uploaded_state(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = create_dataset(client, create_project(client)["id"])
    assert upload(client, dataset["id"], [("first.png", PNG_BYTES)]).status_code == 200

    def fail(path: Path, settings: Settings) -> dict[str, object]:
        raise DatasetError(
            "Engine unavailable.", status_code=503, code="engine_unavailable"
        )

    monkeypatch.setattr("backend.app.api.routes.datasets.validate_dataset_with_engine", fail)

    response = client.post(f"/api/v1/datasets/{dataset['id']}/validate")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "engine_unavailable"
    assert client.get(f"/api/v1/datasets/{dataset['id']}").json()["status"] == "uploaded"


def test_manifest_requires_prepared_file_and_makes_paths_portable(client: TestClient) -> None:
    dataset = create_dataset(client, create_project(client)["id"])
    assert upload(client, dataset["id"], [("first.png", PNG_BYTES)]).status_code == 200

    missing = client.get(f"/api/v1/datasets/{dataset['id']}/manifest")
    assert missing.status_code == 409
    assert missing.json()["error"]["code"] == "manifest_not_ready"

    settings = client.app.state.settings
    prepared = settings.storage_root / "datasets" / str(dataset["id"])
    prepared.mkdir(parents=True)
    (prepared / "dataset_manifest.json").write_text(
        json.dumps(
            {
                "dataset_path": str(prepared.resolve()),
                "transforms_path": str((prepared / "transforms.json").resolve()),
                "images": [{"relative_path": "images/frame_0001.png"}],
            }
        ),
        encoding="utf-8",
    )

    response = client.get(f"/api/v1/datasets/{dataset['id']}/manifest")

    assert response.status_code == 200
    body = response.json()
    assert body["dataset_path"] == f"datasets/{dataset['id']}"
    assert body["transforms_path"] == f"datasets/{dataset['id']}/transforms.json"
    assert body["images"][0]["relative_path"] == "images/frame_0001.png"


def test_unknown_dataset_returns_404(client: TestClient) -> None:
    response = client.get("/api/v1/datasets/missing")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"
    assert response.json()["error"]["details"] == [{"dataset_id": "missing"}]
