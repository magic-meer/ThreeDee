"""Tests for importing externally produced run bundles (e.g. from Kaggle)."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from backend.app.db.models import Artifact, Dataset, Metric, Project, Run
from backend.app.db.session import get_session, init_db
from backend.app.main import app

PLY_BYTES = (
    b"ply\nformat ascii 1.0\nelement vertex 1\n"
    b"property float x\nproperty float y\nproperty float z\n"
    b"end_header\n0 0 0\n"
)


@pytest.fixture
def storage(tmp_path, monkeypatch):
    root = tmp_path / "storage"
    root.mkdir()
    monkeypatch.setenv("STORAGE_ROOT", str(root))
    return root


@pytest.fixture
def db(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path / 'import_test.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    init_db(url)
    return url


@pytest.fixture
def client(db, storage):
    test_client = TestClient(app)
    yield test_client
    test_client.close()


def _seed_project(project_id: str = "proj-1") -> None:
    session = get_session()
    try:
        session.add(Project(id=project_id, name="Project"))
        session.commit()
    finally:
        session.close()


def _manifest(**overrides) -> dict:
    manifest = {
        "schema_version": "1.0",
        "job_id": "kaggle-job-1",
        "method": "nerfacto",
        "status": "completed",
        "started_at": "2026-01-02T03:04:05Z",
        "finished_at": "2026-01-02T03:10:00Z",
        "training_summary": {"duration_seconds": 206.7, "final_loss": 0.12},
        "metrics": {
            "psnr": {"name": "psnr", "value": 19.32, "unit": "dB", "split": "eval"},
            "ssim": {"name": "ssim", "value": 0.636},
            "lpips": {"name": "lpips", "value": None},
        },
        "artifacts": [
            {
                "kind": "gaussian_ply",
                "relative_path": "splat.ply",
                "mime_type": "application/octet-stream",
            }
        ],
    }
    manifest.update(overrides)
    return manifest


def _write_bundle(storage, name="kaggle-run", manifest=None, files=None):
    bundle = storage / "imports" / name
    bundle.mkdir(parents=True)
    if manifest is not None:
        (bundle / "result_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for relative, content in (files or {}).items():
        path = bundle / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return bundle


def _import(client, source_dir="kaggle-run", **extra):
    return client.post(
        "/api/v1/projects/proj-1/runs/import",
        json={"source_dir": source_dir, **extra},
    )


def test_import_happy_path_copies_bundle_and_records_real_data(client, storage):
    _seed_project()
    bundle = _write_bundle(
        storage,
        manifest=_manifest(),
        files={"splat.ply": PLY_BYTES, "logs/run.log": b"step 1\nstep 2\n"},
    )

    response = _import(client, title="Kaggle nerfacto")
    assert response.status_code == 200, response.text
    run = response.json()
    assert run["status"] == "COMPLETED"
    assert run["method"] == "nerfacto"
    assert run["config"]["external"] is True
    assert run["config"]["title"] == "Kaggle nerfacto"
    assert run["config"]["imported_from"] == str(bundle.resolve())
    assert run["config"]["training_summary"]["final_loss"] == 0.12
    # Imported runs have no local progress or error; both stay null-safe.
    assert run["progress"] == {}
    assert run["error"] is None
    assert run["started_at"].startswith("2026-01-02T03:04:05")

    output = storage / "runs" / run["id"]
    assert (output / "splat.ply").read_bytes() == PLY_BYTES
    assert (output / "result_manifest.json").is_file()
    assert (output / "logs" / "run.log").read_bytes() == b"step 1\nstep 2\n"

    logs = client.get(f"/api/v1/runs/{run['id']}/logs").json()
    assert logs["logs"] == ["step 1", "step 2"]

    metrics = client.get(f"/api/v1/runs/{run['id']}/metrics").json()
    assert metrics["measured"] is True
    assert metrics["metrics"]["psnr"]["value"] == 19.32
    assert metrics["metrics"]["ssim"]["value"] == 0.636
    # The null metric survives only as a manifest record, never as a Metric row.
    assert metrics["metrics"]["lpips"]["value"] is None

    artifacts = client.get(f"/api/v1/runs/{run['id']}/artifacts").json()
    assert artifacts["missing"] == []
    assert artifacts["artifacts"] == [
        {
            "kind": "gaussian_ply",
            "relative_path": "splat.ply",
            "mime_type": "application/octet-stream",
            "size_bytes": len(PLY_BYTES),
            "source": "manifest",
            "cached": True,
            "fetchable": False,
        }
    ]

    session = get_session()
    try:
        metric_rows = {
            row.name: row.value
            for row in session.query(Metric).filter(Metric.run_id == run["id"]).all()
        }
        artifact_rows = {
            row.relative_path: row.size_bytes
            for row in session.query(Artifact).filter(Artifact.run_id == run["id"]).all()
        }
        stored = session.get(Run, run["id"])
        dataset = session.get(Dataset, stored.dataset_id)
    finally:
        session.close()
    assert metric_rows == {"psnr": 19.32, "ssim": 0.636}
    assert artifact_rows == {"splat.ply": len(PLY_BYTES)}
    assert dataset.source_type == "external_import"
    assert dataset.name == "External imports"


def test_import_invalid_json_422(client, storage):
    _seed_project()
    bundle = storage / "imports" / "broken"
    bundle.mkdir(parents=True)
    (bundle / "result_manifest.json").write_text("{not json", encoding="utf-8")

    response = _import(client, source_dir="broken")
    assert response.status_code == 422
    assert "not valid JSON" in response.json()["detail"]


@pytest.mark.parametrize(
    "manifest",
    [
        {"method": "nerfacto"},  # no status
        {"method": "nerfacto", "status": "exploded"},  # unknown status
        {"status": "completed"},  # no method anywhere
        {"method": "nerfacto", "status": "completed", "metrics": []},  # bad metrics shape
        {"method": "nerfacto", "status": "completed", "artifacts": {}},  # bad artifacts shape
    ],
)
def test_import_invalid_manifest_422(client, storage, manifest):
    _seed_project()
    _write_bundle(storage, manifest=manifest)

    response = _import(client)
    assert response.status_code == 422, response.text


def test_import_missing_manifest_422(client, storage):
    _seed_project()
    (storage / "imports" / "empty").mkdir(parents=True)

    response = _import(client, source_dir="empty")
    assert response.status_code == 422


def test_import_missing_source_dir_422(client, storage):
    _seed_project()

    response = client.post("/api/v1/projects/proj-1/runs/import", json={})
    assert response.status_code == 422


def test_import_path_outside_imports_400(client, storage, tmp_path):
    _seed_project()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "result_manifest.json").write_text(
        json.dumps(_manifest()), encoding="utf-8"
    )

    assert _import(client, source_dir=str(outside)).status_code == 400
    assert _import(client, source_dir="../outside").status_code == 400


def test_import_symlink_escape_400(client, storage, tmp_path):
    _seed_project()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "result_manifest.json").write_text(
        json.dumps(_manifest()), encoding="utf-8"
    )
    imports = storage / "imports"
    imports.mkdir(parents=True, exist_ok=True)
    (imports / "escape").symlink_to(outside, target_is_directory=True)

    response = _import(client, source_dir="escape")
    assert response.status_code == 400


def test_import_unknown_project_404(client, storage):
    _write_bundle(storage, manifest=_manifest())

    response = client.post(
        "/api/v1/projects/nope/runs/import", json={"source_dir": "kaggle-run"}
    )
    assert response.status_code == 404
    assert not (storage / "runs").exists()


def test_import_duplicate_bundle_409(client, storage):
    _seed_project()
    _write_bundle(storage, manifest=_manifest(), files={"splat.ply": PLY_BYTES})

    first = _import(client)
    assert first.status_code == 200
    second = _import(client)
    assert second.status_code == 409
    assert first.json()["id"] in second.json()["detail"]


def test_import_duplicate_detected_by_manifest_hash_across_dirs(client, storage):
    _seed_project()
    _write_bundle(storage, name="copy-a", manifest=_manifest(), files={"splat.ply": PLY_BYTES})
    _write_bundle(storage, name="copy-b", manifest=_manifest(), files={"splat.ply": PLY_BYTES})

    assert _import(client, source_dir="copy-a").status_code == 200
    assert _import(client, source_dir="copy-b").status_code == 409


def test_import_null_metric_is_not_invented(client, storage):
    _seed_project()
    _write_bundle(
        storage,
        manifest=_manifest(metrics={"lpips": {"name": "lpips", "value": None}}),
    )

    response = _import(client)
    assert response.status_code == 200
    run = response.json()
    assert any("lpips" in warning for warning in run["config"]["import_warnings"])

    session = get_session()
    try:
        assert session.query(Metric).filter(Metric.run_id == run["id"]).count() == 0
    finally:
        session.close()
    body = client.get(f"/api/v1/runs/{run['id']}/metrics").json()
    # The manifest still reports the null metric, but it is never marked measured.
    assert body["measured"] is False
    assert body["metrics"]["lpips"]["value"] is None


def test_import_non_finite_metric_is_not_stored(client, storage):
    _seed_project()
    _write_bundle(
        storage,
        manifest=_manifest(metrics={"loss": {"name": "loss", "value": float("nan")}}),
    )

    response = _import(client)
    assert response.status_code == 200
    session = get_session()
    try:
        assert session.query(Metric).filter(Metric.run_id == response.json()["id"]).count() == 0
    finally:
        session.close()


def test_import_huge_integer_metric_is_not_stored(client, storage):
    _seed_project()
    _write_bundle(
        storage,
        manifest=_manifest(metrics={"loss": {"name": "loss", "value": 10**400}}),
    )

    response = _import(client)
    assert response.status_code == 200, response.text
    run = response.json()
    assert any("loss" in warning and "finite" in warning for warning in run["config"]["import_warnings"])
    session = get_session()
    try:
        assert session.query(Metric).filter(Metric.run_id == run["id"]).count() == 0
    finally:
        session.close()


def test_import_non_finite_training_summary_is_not_stored(client, storage):
    _seed_project()
    _write_bundle(
        storage, manifest=_manifest(training_summary={"final_loss": float("nan")})
    )

    response = _import(client)
    assert response.status_code == 200
    assert "NaN" not in response.text
    run = response.json()
    assert "training_summary" not in run["config"]
    assert any("training_summary" in warning for warning in run["config"]["import_warnings"])


def test_import_missing_artifact_file_is_reported_not_registered(client, storage):
    _seed_project()
    _write_bundle(storage, manifest=_manifest())  # splat.ply is not on disk

    response = _import(client)
    assert response.status_code == 200
    run = response.json()

    session = get_session()
    try:
        assert session.query(Artifact).filter(Artifact.run_id == run["id"]).count() == 0
    finally:
        session.close()
    body = client.get(f"/api/v1/runs/{run['id']}/artifacts").json()
    assert body["missing"] == []
    assert body["artifacts"] == [
        {
            "kind": "gaussian_ply",
            "relative_path": "splat.ply",
            "mime_type": "application/octet-stream",
            "size_bytes": None,
            "source": "manifest",
            "cached": False,
            "fetchable": False,
        }
    ]


def test_import_size_cap_aborts_and_cleans_up(client, storage, monkeypatch):
    from backend.app.api.routes import runs as runs_module

    _seed_project()
    _write_bundle(storage, manifest=_manifest(), files={"splat.ply": b"x" * 64})
    monkeypatch.setattr(runs_module, "_max_import_bytes", lambda: 16)

    response = _import(client)
    assert response.status_code == 413
    session = get_session()
    try:
        assert session.query(Run).count() == 0
    finally:
        session.close()
    assert list((storage / "runs").iterdir()) == []


def test_import_pending_gpu_validation_status(client, storage):
    _seed_project()
    _write_bundle(storage, manifest=_manifest(status="PENDING_GPU_VALIDATION"))

    response = _import(client)
    assert response.status_code == 200
    assert response.json()["status"] == "PENDING_GPU_VALIDATION"


def test_imported_run_cannot_be_retried_locally(client, storage):
    _seed_project()
    _write_bundle(storage, manifest=_manifest(status="failed"))

    run = _import(client).json()
    assert run["status"] == "FAILED"
    response = client.post(f"/api/v1/runs/{run['id']}/retry")
    assert response.status_code == 409
