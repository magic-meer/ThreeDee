"""Tests for run status, logs, artifacts, metrics, and the WebSocket stream."""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.api import websocket as websocket_module
from backend.app.db.models import Artifact, Dataset, Metric, Project, Run
from backend.app.db.session import get_session, init_db
from backend.app.main import app
from backend.app.services.upload_service import dataset_dir


@pytest.fixture
def storage(tmp_path, monkeypatch):
    root = tmp_path / "storage"
    root.mkdir()
    monkeypatch.setenv("STORAGE_ROOT", str(root))
    monkeypatch.setenv("DATASETS_ROOT", str(root / "datasets"))
    return root


@pytest.fixture
def db(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path / 'runs_test.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    init_db(url)
    return url


@pytest.fixture
def client(db, storage):
    test_client = TestClient(app)
    yield test_client
    test_client.close()


def _seed_run(
    *,
    run_id: str = "run-1",
    status: str = "TRAINING",
    heartbeat_at: datetime | None = None,
    log_path: str | None = None,
    output_path: str | None = None,
    manifest_path: str | None = None,
    progress: dict | None = None,
    error: dict | None = None,
    created_at: datetime | None = None,
    dataset_storage: bool = True,
    dataset_source_type: str = "images",
) -> None:
    session = get_session()
    try:
        if session.get(Project, "proj-1") is None:
            session.add(Project(id="proj-1", name="Project"))
            directory = dataset_dir("ds-1")
            if dataset_storage:
                directory.mkdir(parents=True, exist_ok=True)
                (directory / "frame.png").write_bytes(b"png")
            session.add(
                Dataset(
                    id="ds-1",
                    project_id="proj-1",
                    name="Dataset",
                    source_type=dataset_source_type,
                    storage_path=str(directory) if dataset_storage else None,
                )
            )
        session.add(
            Run(
                id=run_id,
                project_id="proj-1",
                dataset_id="ds-1",
                method="mock",
                status=status,
                config_json="{}",
                log_path=log_path,
                output_path=output_path,
                result_manifest_path=manifest_path,
                progress_json=json.dumps(progress) if progress is not None else None,
                error_json=json.dumps(error) if error is not None else None,
                worker_id="worker-1" if heartbeat_at is not None else None,
                heartbeat_at=heartbeat_at,
                created_at=created_at,
            )
        )
        session.commit()
    finally:
        session.close()


def _write_log(storage, lines: int = 10):
    path = storage / "runs" / "run-1" / "logs" / "run.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(f"line {i}" for i in range(1, lines + 1)) + "\n", encoding="utf-8")
    return path


def _write_manifest(storage, manifest: dict):
    output = storage / "runs" / "run-1"
    output.mkdir(parents=True, exist_ok=True)
    path = output / "result_manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return output, path


@pytest.mark.parametrize("suffix", ["logs", "artifacts", "metrics"])
def test_unknown_run_404(client, suffix):
    assert client.get(f"/api/v1/runs/nope/{suffix}").status_code == 404


def test_logs_tail_returns_last_lines(client, storage):
    _seed_run(log_path=str(_write_log(storage, lines=10)))

    response = client.get("/api/v1/runs/run-1/logs", params={"tail": 3})
    assert response.status_code == 200
    body = response.json()
    assert body["logs"] == ["line 8", "line 9", "line 10"]
    assert body["truncated"] is True

    full = client.get("/api/v1/runs/run-1/logs").json()
    assert len(full["logs"]) == 10
    assert full["truncated"] is False


def test_logs_tail_is_byte_bounded(client, storage, monkeypatch):
    from backend.app.api.routes import runs as runs_module

    monkeypatch.setattr(runs_module, "MAX_TAIL_BYTES", 128)
    path = storage / "runs" / "run-1" / "logs" / "run.log"
    path.parent.mkdir(parents=True)
    path.write_text("x" * 4096 + "\nlast line\n", encoding="utf-8")
    _seed_run(log_path=str(path))

    body = client.get("/api/v1/runs/run-1/logs", params={"tail": 5}).json()
    assert body["logs"] == ["last line"]
    assert body["truncated"] is True


def test_logs_missing_file_404(client, storage):
    _seed_run(log_path=str(storage / "runs" / "run-1" / "logs" / "run.log"))
    response = client.get("/api/v1/runs/run-1/logs")
    assert response.status_code == 404
    assert "Log file" in response.json()["detail"]


def test_logs_without_log_path_404(client):
    _seed_run()
    assert client.get("/api/v1/runs/run-1/logs").status_code == 404


def test_logs_reject_path_outside_storage(client, storage):
    secret = storage.parent / "secret.log"
    secret.write_text("do not serve", encoding="utf-8")
    _seed_run(log_path=str(storage / ".." / "secret.log"))

    response = client.get("/api/v1/runs/run-1/logs")
    assert response.status_code == 400
    assert "STORAGE_ROOT" in response.json()["detail"]
    assert "do not serve" not in response.text


def test_logs_reject_relative_traversal(client):
    _seed_run(log_path="../../etc/passwd")
    assert client.get("/api/v1/runs/run-1/logs").status_code == 400


def test_artifacts_reports_real_files_and_missing(client, storage):
    output = storage / "runs" / "run-1"
    existing = output / "renders" / "frame.png"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"png-bytes")
    manifest = {
        "schema_version": "1.0",
        "job_id": "run-1",
        "method": "mock",
        "status": "completed",
        "artifacts": [
            {"kind": "render", "relative_path": "renders/frame.png"},
            {"kind": "checkpoint", "relative_path": "checkpoints/model.ckpt"},
        ],
    }
    manifest_path = output / "result_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    _seed_run(output_path=str(output), manifest_path=str(manifest_path), status="COMPLETED")

    session = get_session()
    try:
        session.add(
            Artifact(run_id="run-1", kind="render", relative_path="renders/frame.png")
        )
        session.commit()
    finally:
        session.close()

    body = client.get("/api/v1/runs/run-1/artifacts").json()
    by_path = {item["relative_path"]: item for item in body["artifacts"]}
    assert set(by_path) == {"renders/frame.png", "checkpoints/model.ckpt"}
    assert by_path["renders/frame.png"]["size_bytes"] == len(b"png-bytes")
    assert by_path["renders/frame.png"]["cached"] is True
    assert by_path["renders/frame.png"]["fetchable"] is False
    assert by_path["checkpoints/model.ckpt"]["cached"] is False
    assert by_path["checkpoints/model.ckpt"]["size_bytes"] is None
    assert by_path["checkpoints/model.ckpt"]["fetchable"] is False
    assert body["missing"] == []
    assert any("model.ckpt" in warning for warning in body["warnings"])


def test_artifacts_without_manifest_returns_empty_with_warning(client, storage):
    _seed_run()
    body = client.get("/api/v1/runs/run-1/artifacts").json()
    assert body["artifacts"] == []
    assert body["missing"] == []
    assert any("No result manifest" in warning for warning in body["warnings"])


def test_metrics_unmeasured_without_manifest(client):
    _seed_run()
    body = client.get("/api/v1/runs/run-1/metrics").json()
    assert body["measured"] is False
    assert body["metrics"] == {}


def test_metric_without_value_stays_unmeasured(client):
    _seed_run()
    session = get_session()
    try:
        session.add(Metric(run_id="run-1", name="psnr", value=None, unit="dB"))
        session.commit()
    finally:
        session.close()

    body = client.get("/api/v1/runs/run-1/metrics").json()
    assert body["measured"] is False
    assert body["metrics"]["psnr"]["value"] is None


def test_metrics_from_manifest_and_table(client, storage):
    output, manifest_path = _write_manifest(
        storage,
        {
            "schema_version": "1.0",
            "job_id": "run-1",
            "method": "mock",
            "status": "completed",
            "metrics": {
                "psnr": {"name": "psnr", "value": 24.5, "unit": "dB", "split": "eval"}
            },
        },
    )
    _seed_run(output_path=str(output), manifest_path=str(manifest_path), status="COMPLETED")

    session = get_session()
    try:
        session.add(Metric(run_id="run-1", name="peak_ram_bytes", value=1234.0, unit="bytes"))
        session.commit()
    finally:
        session.close()

    body = client.get("/api/v1/runs/run-1/metrics").json()
    assert body["measured"] is True
    assert body["metrics"]["psnr"]["value"] == 24.5
    assert body["metrics"]["psnr"]["source"] == "manifest"
    assert body["metrics"]["peak_ram_bytes"]["value"] == 1234.0


def test_run_detail_worker_alive(client):
    _seed_run(status="TRAINING", heartbeat_at=datetime.now(timezone.utc))
    body = client.get("/api/v1/runs/run-1").json()
    assert body["worker_alive"] is True
    assert body["heartbeat_age_seconds"] is not None


def test_run_detail_worker_dead_when_heartbeat_stale(client):
    _seed_run(
        status="TRAINING",
        heartbeat_at=datetime.now(timezone.utc) - timedelta(minutes=10),
    )
    body = client.get("/api/v1/runs/run-1").json()
    assert body["worker_alive"] is False
    assert body["heartbeat_age_seconds"] >= 600


def test_run_detail_terminal_run_not_alive(client):
    _seed_run(status="COMPLETED", heartbeat_at=datetime.now(timezone.utc))
    assert client.get("/api/v1/runs/run-1").json()["worker_alive"] is False


def test_run_detail_includes_progress_error_and_timestamps(client):
    _seed_run(
        status="FAILED",
        heartbeat_at=datetime.now(timezone.utc) - timedelta(minutes=10),
        progress={"stage": "training", "elapsed_seconds": 3.5},
        error={"code": "ENGINE_EXIT", "message": "engine exited with code 1"},
    )
    body = client.get("/api/v1/runs/run-1").json()
    assert body["progress"] == {"stage": "training", "elapsed_seconds": 3.5}
    assert body["error"]["code"] == "ENGINE_EXIT"
    assert body["created_at"] is not None


def test_list_runs_newest_first(client):
    _seed_run(run_id="run-old", created_at=datetime(2024, 1, 1, tzinfo=timezone.utc))
    _seed_run(run_id="run-new", created_at=datetime(2024, 6, 1, tzinfo=timezone.utc))

    runs = client.get("/api/v1/runs").json()["runs"]
    assert [run["id"] for run in runs] == ["run-new", "run-old"]

    filtered = client.get("/api/v1/runs", params={"project_id": "proj-1"}).json()["runs"]
    assert [run["id"] for run in filtered] == ["run-new", "run-old"]


def test_api_timestamps_are_utc_iso8601(client):
    _seed_run(status="COMPLETED", heartbeat_at=datetime.now(timezone.utc))

    detail = client.get("/api/v1/runs/run-1").json()
    assert detail["created_at"].endswith("+00:00")
    assert detail["heartbeat_at"].endswith("+00:00")

    listed = client.get("/api/v1/runs").json()["runs"]
    assert listed[0]["created_at"].endswith("+00:00")

    comparison = client.post(
        "/api/v1/comparisons", json={"project_id": "proj-1", "title": "Compare"}
    ).json()
    assert comparison["created_at"].endswith("+00:00")


def test_websocket_snapshot_then_status_and_progress_events(client, monkeypatch):
    monkeypatch.setattr(websocket_module, "WS_POLL_SECONDS", 0.05)
    _seed_run(
        status="TRAINING",
        heartbeat_at=datetime.now(timezone.utc),
        progress={"stage": "training"},
    )

    with client.websocket_connect("/api/v1/ws/runs/run-1") as ws:
        snapshot = ws.receive_json()
        assert snapshot["type"] == "snapshot"
        assert snapshot["run"]["status"] == "TRAINING"
        assert snapshot["run"]["progress"] == {"stage": "training"}

        session = get_session()
        try:
            session.get(Run, "run-1").status = "COMPLETED"
            session.commit()
        finally:
            session.close()

        update = ws.receive_json()
        assert update["type"] == "update"
        assert update["event"] == "status_changed"
        assert update["run"]["status"] == "COMPLETED"

        session = get_session()
        try:
            session.get(Run, "run-1").progress_json = json.dumps({"stage": "evaluating"})
            session.commit()
        finally:
            session.close()

        progress = ws.receive_json()
        assert progress["event"] == "progress"
        assert progress["run"]["progress"] == {"stage": "evaluating"}


def test_websocket_unknown_run_is_rejected(client):
    with client.websocket_connect("/api/v1/ws/runs/nope") as ws:
        message = ws.receive_json()
    assert message["type"] == "error"
    assert message["error"] == "Run not found"


def _seed_artifact_run(storage, artifacts: list[dict], files: dict[str, bytes] | None = None):
    output = storage / "runs" / "run-1"
    for relative, data in (files or {}).items():
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "result_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "job_id": "run-1",
                "method": "mock",
                "status": "completed",
                "artifacts": artifacts,
            }
        ),
        encoding="utf-8",
    )
    _seed_run(output_path=str(output), manifest_path=str(manifest_path), status="COMPLETED")
    return output


def test_artifact_download_returns_bytes(client, storage):
    _seed_artifact_run(
        storage,
        [{"kind": "render", "relative_path": "renders/frame.png", "mime_type": "image/png"}],
        {"renders/frame.png": b"png-bytes"},
    )

    response = client.get("/api/v1/runs/run-1/artifacts/renders/frame.png")
    assert response.status_code == 200
    assert response.content == b"png-bytes"
    assert response.headers["content-type"] == "image/png"
    assert "frame.png" in response.headers["content-disposition"]


def test_artifact_download_media_type_from_kind(client, storage):
    _seed_artifact_run(
        storage,
        [
            {"kind": "config", "relative_path": "config.json"},
            {"kind": "checkpoint", "relative_path": "checkpoints/model.ckpt"},
        ],
        {"config.json": b"{}", "checkpoints/model.ckpt": b"ckpt"},
    )

    config = client.get("/api/v1/runs/run-1/artifacts/config.json")
    assert config.headers["content-type"].startswith("application/json")

    checkpoint = client.get("/api/v1/runs/run-1/artifacts/checkpoints/model.ckpt")
    assert checkpoint.status_code == 200
    assert checkpoint.headers["content-type"] == "application/octet-stream"


def test_artifact_download_unknown_artifact_or_run_404(client, storage):
    _seed_artifact_run(
        storage,
        [{"kind": "render", "relative_path": "renders/frame.png"}],
        {"renders/frame.png": b"png-bytes"},
    )

    assert client.get("/api/v1/runs/run-1/artifacts/renders/other.png").status_code == 404
    assert client.get("/api/v1/runs/nope/artifacts/renders/frame.png").status_code == 404


def test_artifact_download_rejects_traversal(client, storage):
    secret = storage.parent / "secret.txt"
    secret.write_text("do not serve", encoding="utf-8")
    _seed_artifact_run(storage, [{"kind": "other", "relative_path": "../secret.txt"}])

    response = client.get("/api/v1/runs/run-1/artifacts/%2E%2E%2Fsecret.txt")
    assert response.status_code == 400
    assert "do not serve" not in response.text


def test_artifact_download_rejects_symlink_escape(client, storage):
    outside = storage.parent / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("do not serve", encoding="utf-8")
    output = storage / "runs" / "run-1"
    output.mkdir(parents=True)
    (output / "link").symlink_to(outside)

    _seed_artifact_run(
        storage,
        [{"kind": "other", "relative_path": "link/secret.txt"}],
    )

    response = client.get("/api/v1/runs/run-1/artifacts/link/secret.txt")
    assert response.status_code == 400
    assert "do not serve" not in response.text


def test_artifact_name_validation_rejects_absolute_and_nul():
    from fastapi import HTTPException

    from backend.app.api.routes.runs import _validate_artifact_name

    for bad in ("/etc/passwd", "../outside", "renders/../../outside", "bad\x00name", ""):
        with pytest.raises(HTTPException) as excinfo:
            _validate_artifact_name(bad)
        assert excinfo.value.status_code == 400
    _validate_artifact_name("renders/frame.png")


@pytest.mark.parametrize(
    "status", ["COMPLETED", "FAILED", "CANCELLED", "PENDING_GPU_VALIDATION"]
)
def test_cancel_terminal_run_conflicts_and_keeps_status(client, status):
    _seed_run(status=status)

    response = client.post("/api/v1/runs/run-1/cancel")
    assert response.status_code == 409
    assert client.get("/api/v1/runs/run-1").json()["status"] == status


def test_cancel_active_run_requests_cancellation(client):
    _seed_run(status="TRAINING")

    response = client.post("/api/v1/runs/run-1/cancel")
    assert response.status_code == 200
    assert response.json()["status"] == "CANCELLING"
    assert client.get("/api/v1/runs/run-1").json()["status"] == "CANCELLING"


@pytest.mark.parametrize(
    ("column", "key"),
    [("config_json", "config"), ("progress_json", "progress"), ("error_json", "error")],
)
def test_corrupt_json_columns_degrade_instead_of_500(client, column, key):
    _seed_run()
    session = get_session()
    try:
        setattr(session.get(Run, "run-1"), column, "{not json")
        session.commit()
    finally:
        session.close()

    assert client.get("/api/v1/runs").status_code == 200
    detail = client.get("/api/v1/runs/run-1")
    assert detail.status_code == 200
    assert detail.json()[key] == "{not json"


def test_malformed_manifest_shapes_do_not_500(client, storage):
    output, manifest_path = _write_manifest(
        storage,
        {
            "artifacts": 42,
            "evaluation_report": ["not", "an", "object"],
            "metrics": ["not", "a", "dict"],
        },
    )
    _seed_run(output_path=str(output), manifest_path=str(manifest_path), status="COMPLETED")

    artifacts = client.get("/api/v1/runs/run-1/artifacts")
    assert artifacts.status_code == 200
    assert artifacts.json()["artifacts"] == []
    assert any("not a list" in warning for warning in artifacts.json()["warnings"])

    metrics = client.get("/api/v1/runs/run-1/metrics")
    assert metrics.status_code == 200
    assert metrics.json()["measured"] is False


def test_oversized_manifest_degrades_with_warning(client, storage, monkeypatch):
    from backend.app.api.routes import runs as runs_module

    monkeypatch.setattr(runs_module, "MAX_MANIFEST_BYTES", 64)
    output, manifest_path = _write_manifest(
        storage,
        {
            "artifacts": [{"relative_path": "renders/frame.png"}],
            "metrics": {"psnr": {"name": "psnr", "value": 1.0}},
        },
    )
    _seed_run(output_path=str(output), manifest_path=str(manifest_path), status="COMPLETED")

    artifacts = client.get("/api/v1/runs/run-1/artifacts")
    assert artifacts.status_code == 200
    assert artifacts.json()["artifacts"] == []
    assert any("exceeds" in warning for warning in artifacts.json()["warnings"])

    metrics = client.get("/api/v1/runs/run-1/metrics")
    assert metrics.status_code == 200
    assert metrics.json()["measured"] is False
    assert any("exceeds" in warning for warning in metrics.json()["warnings"])


@pytest.mark.parametrize("value", ["24.5", "not-a-number", True])
def test_non_numeric_metric_is_not_measured(client, storage, value):
    output, manifest_path = _write_manifest(
        storage, {"metrics": {"psnr": {"name": "psnr", "value": value}}}
    )
    _seed_run(output_path=str(output), manifest_path=str(manifest_path), status="COMPLETED")

    body = client.get("/api/v1/runs/run-1/metrics").json()
    assert body["measured"] is False


@pytest.mark.parametrize("bad_id", [{"a": 1}, ["x"], "", "../escape", 7])
def test_create_run_rejects_invalid_id(client, bad_id):
    _seed_run()

    response = client.post(
        "/api/v1/projects/proj-1/runs", json={"dataset_id": "ds-1", "id": bad_id}
    )
    assert response.status_code == 422


def test_create_run_accepts_safe_custom_id(client):
    _seed_run()

    response = client.post(
        "/api/v1/projects/proj-1/runs", json={"dataset_id": "ds-1", "id": "run-2"}
    )
    assert response.status_code == 200
    assert response.json()["id"] == "run-2"


def test_create_run_rejects_external_import_dataset(client):
    _seed_run(dataset_storage=False, dataset_source_type="external_import")

    response = client.post(
        "/api/v1/projects/proj-1/runs", json={"dataset_id": "ds-1", "method": "nerfacto"}
    )
    assert response.status_code == 422
    assert "external_import" in response.json()["detail"]


def test_create_run_rejects_deleted_dataset_files(client):
    _seed_run()
    shutil.rmtree(dataset_dir("ds-1"))

    response = client.post(
        "/api/v1/projects/proj-1/runs", json={"dataset_id": "ds-1", "method": "nerfacto"}
    )
    assert response.status_code == 422
    assert "missing" in response.json()["detail"]


def test_create_run_rejects_empty_dataset_directory(client):
    _seed_run(dataset_storage=False)
    directory = dataset_dir("ds-1")
    directory.mkdir(parents=True)
    (directory / "notes.txt").write_text("not usable", encoding="utf-8")
    session = get_session()
    try:
        session.get(Dataset, "ds-1").storage_path = str(directory)
        session.commit()
    finally:
        session.close()

    response = client.post(
        "/api/v1/projects/proj-1/runs", json={"dataset_id": "ds-1", "method": "nerfacto"}
    )
    assert response.status_code == 422
    assert "empty" in response.json()["detail"]


def test_create_run_rejects_unknown_method(client):
    _seed_run()

    response = client.post(
        "/api/v1/projects/proj-1/runs",
        json={"dataset_id": "ds-1", "method": "does-not-exist"},
    )
    assert response.status_code == 422
    assert "method" in response.json()["detail"]


def test_websocket_error_only_change_event(client, monkeypatch):
    monkeypatch.setattr(websocket_module, "WS_POLL_SECONDS", 0.05)
    _seed_run(status="FAILED", heartbeat_at=datetime.now(timezone.utc))

    with client.websocket_connect("/api/v1/ws/runs/run-1") as ws:
        assert ws.receive_json()["type"] == "snapshot"

        session = get_session()
        try:
            session.get(Run, "run-1").error_json = json.dumps({"code": "ENGINE_EXIT"})
            session.commit()
        finally:
            session.close()

        update = ws.receive_json()
        assert update["event"] == "error"
        assert update["run"]["error"] == {"code": "ENGINE_EXIT"}


def test_worker_alive_boundary_excludes_exactly_sixty_seconds(client, monkeypatch):
    from backend.app.api.routes import runs as runs_module

    fixed = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed

    monkeypatch.setattr(runs_module, "datetime", FixedDatetime)
    _seed_run(status="TRAINING", heartbeat_at=fixed - timedelta(seconds=60))

    body = client.get("/api/v1/runs/run-1").json()
    assert body["heartbeat_age_seconds"] == 60.0
    assert body["worker_alive"] is False

    _seed_run(
        run_id="run-2", status="TRAINING", heartbeat_at=fixed - timedelta(seconds=59)
    )
    body = client.get("/api/v1/runs/run-2").json()
    assert body["heartbeat_age_seconds"] == 59.0
    assert body["worker_alive"] is True


def test_artifacts_directory_reports_not_a_file(client, storage):
    output = storage / "runs" / "run-1"
    (output / "renders").mkdir(parents=True)
    manifest_path = output / "result_manifest.json"
    manifest_path.write_text(
        json.dumps({"artifacts": [{"kind": "render", "relative_path": "renders"}]}),
        encoding="utf-8",
    )
    _seed_run(output_path=str(output), manifest_path=str(manifest_path), status="COMPLETED")

    body = client.get("/api/v1/runs/run-1/artifacts").json()
    assert body["missing"] == [{"relative_path": "renders", "reason": "not_a_file"}]


class FakeKaggleClient:
    """Stand-in for the Kaggle SDK client: records calls and writes fake output."""

    calls: list[dict] = []
    error: Exception | None = None
    files: dict[str, bytes] = {}
    status_calls: list[str] = []
    kernel_status: dict = {"status": "COMPLETE", "failure": None}
    status_error: Exception | None = None

    @classmethod
    def reset(cls) -> None:
        cls.calls = []
        cls.error = None
        cls.files = {}
        cls.status_calls = []
        cls.kernel_status = {"status": "COMPLETE", "failure": None}
        cls.status_error = None

    def __init__(self, api=None) -> None:
        pass

    def get_kernel_status(self, kernel_ref):
        type(self).status_calls.append(kernel_ref)
        if type(self).status_error is not None:
            raise type(self).status_error
        return dict(type(self).kernel_status)

    def download_kernel_output(self, kernel_ref, dest_dir, file_pattern=None):
        type(self).calls.append(
            {"kernel_ref": kernel_ref, "dest_dir": str(dest_dir), "file_pattern": file_pattern}
        )
        if type(self).error is not None:
            raise type(self).error
        target = Path(dest_dir)
        for relative, data in type(self).files.items():
            if file_pattern and not re.search(file_pattern, relative):
                continue
            path = target / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return sorted(str(path) for path in target.rglob("*") if path.is_file())


@pytest.fixture
def fake_kaggle(monkeypatch):
    from backend.app.api.routes import runs as runs_module

    FakeKaggleClient.reset()
    monkeypatch.setattr(runs_module, "KaggleClient", FakeKaggleClient)
    yield FakeKaggleClient
    FakeKaggleClient.reset()


def _seed_remote_run(
    storage,
    *,
    kernel: str | None = "alice/threedee-remote-run-1",
    relative: str = "exports/scene.ply",
    status: str = "COMPLETED",
    error: dict | None = None,
):
    output = storage / "runs" / "run-1"
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "result_manifest.json"
    manifest_path.write_text(
        json.dumps({"artifacts": [{"kind": "render", "relative_path": relative}]}),
        encoding="utf-8",
    )
    progress = {"stage": "importing"}
    if kernel:
        progress["kernel"] = kernel
    _seed_run(
        output_path=str(output),
        manifest_path=str(manifest_path),
        status=status,
        progress=progress,
        error=error,
    )
    return output


def test_artifacts_report_cached_and_fetchable(client, storage):
    output = storage / "runs" / "run-1"
    cached = output / "exports" / "cached.ply"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"ply")
    manifest_path = output / "result_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "artifacts": [
                    {"kind": "render", "relative_path": "exports/cached.ply"},
                    {"kind": "render", "relative_path": "exports/remote.ply"},
                ]
            }
        ),
        encoding="utf-8",
    )
    _seed_run(
        output_path=str(output),
        manifest_path=str(manifest_path),
        status="COMPLETED",
        progress={"kernel": "alice/kernel"},
    )

    by_path = {
        item["relative_path"]: item
        for item in client.get("/api/v1/runs/run-1/artifacts").json()["artifacts"]
    }
    assert by_path["exports/cached.ply"]["cached"] is True
    assert by_path["exports/cached.ply"]["fetchable"] is False
    assert by_path["exports/remote.ply"]["cached"] is False
    assert by_path["exports/remote.ply"]["fetchable"] is True


def test_remote_artifact_without_kernel_is_not_fetchable(client, storage):
    _seed_remote_run(storage, kernel=None)

    artifact = client.get("/api/v1/runs/run-1/artifacts").json()["artifacts"][0]
    assert artifact["cached"] is False
    assert artifact["fetchable"] is False


def test_fetch_artifact_downloads_from_kernel(client, storage, fake_kaggle):
    output = _seed_remote_run(storage)
    # Other kernel output exists remotely: the fetch must pull only the PLY.
    fake_kaggle.files = {
        "exports/scene.ply": b"ply-bytes",
        "exports/scene.ply.tmp": b"partial",
        "result_manifest.json": b"{}",
    }

    response = client.post("/api/v1/runs/run-1/artifacts/exports/scene.ply/fetch")

    assert response.status_code == 200
    assert response.json() == {
        "status": "cached",
        "relative_path": "exports/scene.ply",
        "size_bytes": len(b"ply-bytes"),
    }
    assert (output / "exports" / "scene.ply").read_bytes() == b"ply-bytes"
    assert not (output / "exports" / "scene.ply.tmp").exists()
    # The local manifest was not overwritten by the remote one.
    assert json.loads((output / "result_manifest.json").read_text())["artifacts"][0][
        "relative_path"
    ] == "exports/scene.ply"
    assert fake_kaggle.calls == [
        {
            "kernel_ref": "alice/threedee-remote-run-1",
            "dest_dir": str(output),
            "file_pattern": r"exports/scene\.ply$",
        }
    ]
    listed = client.get("/api/v1/runs/run-1/artifacts").json()["artifacts"][0]
    assert listed["cached"] is True


def test_fetch_artifact_already_cached_skips_kaggle(client, storage, fake_kaggle):
    output = _seed_remote_run(storage)
    (output / "exports").mkdir(parents=True)
    (output / "exports" / "scene.ply").write_bytes(b"local")

    response = client.post("/api/v1/runs/run-1/artifacts/exports/scene.ply/fetch")

    assert response.status_code == 200
    assert response.json()["size_bytes"] == len(b"local")
    assert fake_kaggle.calls == []


def test_fetch_artifact_without_kernel_conflicts(client, storage, fake_kaggle):
    _seed_remote_run(storage, kernel=None)

    response = client.post("/api/v1/runs/run-1/artifacts/exports/scene.ply/fetch")

    assert response.status_code == 409
    assert "kernel" in response.json()["detail"]
    assert fake_kaggle.calls == []


def test_fetch_artifact_kaggle_failure_is_bad_gateway(client, storage, fake_kaggle):
    _seed_remote_run(storage)
    fake_kaggle.error = RuntimeError("kaggle is down")

    response = client.post("/api/v1/runs/run-1/artifacts/exports/scene.ply/fetch")

    assert response.status_code == 502
    assert "Kaggle fetch failed" in response.json()["detail"]
    assert "kaggle is down" in response.json()["detail"]


def test_fetch_unknown_artifact_404(client, storage, fake_kaggle):
    _seed_remote_run(storage)

    response = client.post("/api/v1/runs/run-1/artifacts/exports/other.ply/fetch")

    assert response.status_code == 404
    assert fake_kaggle.calls == []


def test_fetch_artifact_rejects_traversal(client, storage, fake_kaggle):
    secret = storage.parent / "secret.txt"
    secret.write_text("do not serve", encoding="utf-8")
    _seed_remote_run(storage)

    response = client.post("/api/v1/runs/run-1/artifacts/%2E%2E%2Fsecret.txt/fetch")

    assert response.status_code == 400
    assert "do not serve" not in response.text
    assert fake_kaggle.calls == []


@pytest.fixture
def kaggle_env(monkeypatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "alice")
    monkeypatch.setenv("KAGGLE_API_TOKEN", "secret")


def _reconcile_manifest(**overrides) -> dict:
    manifest = {
        "schema_version": "1.0",
        "job_id": "run-1",
        "method": "nerfacto",
        "status": "completed",
        "metrics": {
            "psnr": {"name": "psnr", "value": 21.4, "unit": "dB", "split": "eval"},
            "ssim": {"name": "ssim", "value": None, "unit": "score", "split": "eval"},
        },
        "artifacts": [
            {"kind": "gaussian_ply", "relative_path": "splat.ply"},
            {"kind": "render", "relative_path": "renders/frame.png"},
        ],
    }
    manifest.update(overrides)
    return manifest


def _rows():
    session = get_session()
    try:
        metrics = {
            row.name: row.value
            for row in session.query(Metric).filter(Metric.run_id == "run-1").all()
        }
        artifacts = [
            row.relative_path
            for row in session.query(Artifact).filter(Artifact.run_id == "run-1").all()
        ]
    finally:
        session.close()
    return metrics, artifacts


def test_reconcile_unknown_run_404(client):
    assert client.post("/api/v1/runs/nope/reconcile").status_code == 404


def test_reconcile_without_kernel_conflicts(client, storage, fake_kaggle, kaggle_env):
    _seed_remote_run(storage, kernel=None, status="FAILED")

    response = client.post("/api/v1/runs/run-1/reconcile")

    assert response.status_code == 409
    assert "kernel" in response.json()["detail"]
    assert fake_kaggle.status_calls == []


def test_reconcile_unconfigured_kaggle_conflicts(
    client, storage, fake_kaggle, monkeypatch
):
    for name in ("KAGGLE_USERNAME", "KAGGLE_API_TOKEN", "KAGGLE_KEY"):
        monkeypatch.delenv(name, raising=False)
    _seed_remote_run(storage, status="FAILED")

    response = client.post("/api/v1/runs/run-1/reconcile")

    assert response.status_code == 409
    assert "not configured" in response.json()["detail"]
    assert fake_kaggle.status_calls == []


def test_reconcile_kaggle_client_error_is_bad_gateway(
    client, storage, fake_kaggle, kaggle_env
):
    _seed_remote_run(storage, status="FAILED")
    fake_kaggle.status_error = RuntimeError("kaggle is down")

    response = client.post("/api/v1/runs/run-1/reconcile")

    assert response.status_code == 502
    assert "Kaggle status check failed" in response.json()["detail"]
    assert "kaggle is down" in response.json()["detail"]


def test_reconcile_running_keeps_run_status(client, storage, fake_kaggle, kaggle_env):
    _seed_remote_run(storage, status="FAILED", error={"code": "NETWORK"})
    fake_kaggle.kernel_status = {"status": "RUNNING", "failure": None}

    response = client.post("/api/v1/runs/run-1/reconcile")

    assert response.status_code == 200
    body = response.json()
    assert body["kernel_status"] == "RUNNING"
    assert body["run_status"] == "FAILED"
    assert "still running" in body["message"]
    detail = client.get("/api/v1/runs/run-1").json()
    assert detail["status"] == "FAILED"
    assert detail["progress"]["kernel_status"] == "RUNNING"
    assert detail["progress"]["stage"] == "kernel_running"
    # Nothing was downloaded or imported while the kernel is still running.
    assert fake_kaggle.calls == []


def test_reconcile_kernel_error_records_error_without_metrics(
    client, storage, fake_kaggle, kaggle_env
):
    _seed_remote_run(storage, status="FAILED")
    fake_kaggle.kernel_status = {"status": "ERROR", "failure": "CUDA out of memory"}

    response = client.post("/api/v1/runs/run-1/reconcile")

    assert response.status_code == 200
    body = response.json()
    assert body["kernel_status"] == "ERROR"
    assert "CUDA out of memory" in body["message"]
    detail = client.get("/api/v1/runs/run-1").json()
    assert detail["status"] == "FAILED"
    assert detail["error"] == {"code": "KAGGLE_KERNEL_ERROR", "message": "CUDA out of memory"}
    assert _rows() == ({}, [])
    assert fake_kaggle.calls == []


def test_reconcile_imports_metadata_and_keeps_heavy_artifacts_remote(
    client, storage, fake_kaggle, kaggle_env
):
    from backend.app.services.kaggle_executor import KERNEL_OUTPUT_METADATA_PATTERN

    _seed_remote_run(
        storage, status="FAILED", error={"code": "NETWORK", "message": "network outage"}
    )
    fake_kaggle.files = {
        "result_manifest.json": json.dumps(_reconcile_manifest()).encode("utf-8"),
        "splat.ply": b"ply-bytes",
        "renders/frame.png": b"png",
    }

    response = client.post("/api/v1/runs/run-1/reconcile")

    assert response.status_code == 200
    body = response.json()
    assert body["kernel_status"] == "COMPLETE"
    assert body["run_status"] == "COMPLETED"
    # The heavy artifacts were not downloaded, so no Artifact row was imported.
    assert body["artifacts_imported"] == 0
    assert [metric["name"] for metric in body["metrics"]] == ["psnr"]
    assert "psnr 21.4 dB" in body["message"]
    assert fake_kaggle.status_calls == ["alice/threedee-remote-run-1"]
    assert fake_kaggle.calls[0]["file_pattern"] == KERNEL_OUTPUT_METADATA_PATTERN
    detail = client.get("/api/v1/runs/run-1").json()
    assert detail["status"] == "COMPLETED"
    assert detail["error"] is None
    assert detail["progress"]["kernel_status"] == "COMPLETE"
    assert detail["progress"]["kernel"] == "alice/threedee-remote-run-1"
    metrics, artifacts = _rows()
    assert metrics == {"psnr": 21.4}
    assert artifacts == []

    # The UI lists the heavy artifacts as remote but fetchable.
    listed = {
        item["relative_path"]: item
        for item in client.get("/api/v1/runs/run-1/artifacts").json()["artifacts"]
    }
    assert listed["splat.ply"]["cached"] is False
    assert listed["splat.ply"]["fetchable"] is True
    assert listed["renders/frame.png"]["fetchable"] is True

    # Fetching pulls exactly that one file.
    fetched = client.post("/api/v1/runs/run-1/artifacts/splat.ply/fetch")
    assert fetched.status_code == 200
    assert fake_kaggle.calls[-1]["file_pattern"] == r"splat\.ply$"
    output = storage / "runs" / "run-1"
    assert (output / "splat.ply").read_bytes() == b"ply-bytes"
    assert not (output / "renders" / "frame.png").exists()

    again = client.post("/api/v1/runs/run-1/reconcile")

    assert again.status_code == 200
    assert again.json()["run_status"] == "COMPLETED"
    # No second Kaggle call and no duplicated rows.
    assert fake_kaggle.status_calls == ["alice/threedee-remote-run-1"]
    assert _rows() == ({"psnr": 21.4}, artifacts)


def test_reconcile_download_all_artifacts_env_uses_full_pattern(
    client, storage, fake_kaggle, kaggle_env, monkeypatch
):
    from backend.app.services.kaggle_executor import KERNEL_OUTPUT_PATTERN

    monkeypatch.setenv("KAGGLE_DOWNLOAD_ALL_ARTIFACTS", "true")
    _seed_remote_run(storage, status="FAILED")
    fake_kaggle.files = {
        "result_manifest.json": json.dumps(_reconcile_manifest()).encode("utf-8"),
        "splat.ply": b"ply-bytes",
        "renders/frame.png": b"png",
    }

    response = client.post("/api/v1/runs/run-1/reconcile")

    assert response.status_code == 200
    # The full pattern still excludes renders/frame.png; the PLY is imported.
    assert response.json()["artifacts_imported"] == 1
    assert fake_kaggle.calls[0]["file_pattern"] == KERNEL_OUTPUT_PATTERN
    assert _rows()[1] == ["splat.ply"]


def test_reconcile_falls_back_to_summary_json(client, storage, fake_kaggle, kaggle_env):
    output = storage / "runs" / "run-1"
    output.mkdir(parents=True)
    _seed_run(
        output_path=str(output),
        status="FAILED",
        progress={"kernel": "alice/threedee-remote-run-1"},
    )
    fake_kaggle.files = {
        "summary.json": json.dumps(
            {"status": "completed", "metrics": {"psnr": 18.2, "lpips": None}}
        ).encode("utf-8")
    }

    response = client.post("/api/v1/runs/run-1/reconcile")

    assert response.status_code == 200
    assert response.json()["run_status"] == "COMPLETED"
    metrics, artifacts = _rows()
    # A null metric stays unmeasured: only psnr becomes a row.
    assert metrics == {"psnr": 18.2}
    assert artifacts == []
