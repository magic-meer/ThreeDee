"""Kaggle execution path in the worker, driven by a fake Kaggle client."""

from __future__ import annotations

import json
import re
import uuid
import zipfile
from http.client import IncompleteRead
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.db.models import Artifact, Dataset, Metric, Project, Run
from backend.app.db.session import get_session, init_db
from backend.app.main import app
from backend.app.services.kaggle_executor import (
    KERNEL_OUTPUT_METADATA_PATTERN,
    KERNEL_OUTPUT_PATTERN,
    KaggleTimeoutError,
)
from worker.executor import JobExecutor
from worker.kaggle_runner import (
    KaggleRunError,
    build_bundle,
    dataset_slug,
    kaggle_config,
    run_slug,
)
from worker.main import Worker
from worker.queue import JobQueue

PLY_BYTES = (
    b"ply\nformat ascii 1.0\nelement vertex 1\n"
    b"property float x\nproperty float y\nproperty float z\n"
    b"end_header\n0 0 0\n"
)


@pytest.fixture
def db_url(tmp_path):
    url = f"sqlite:///{tmp_path / 'kaggle_worker_test.db'}"
    init_db(url)
    return url


@pytest.fixture(autouse=True)
def datasets_root_env(tmp_path, monkeypatch):
    # The Kaggle dataset cache lives under DATASETS_ROOT; keep it out of the repo.
    monkeypatch.setenv("DATASETS_ROOT", str(tmp_path / "datasets"))


@pytest.fixture
def kaggle_env(monkeypatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "alice")
    monkeypatch.setenv("KAGGLE_KEY", "secret")
    monkeypatch.setenv("KAGGLE_EXECUTION_ENABLED", "true")
    monkeypatch.setenv("KAGGLE_POLL_SECONDS", "0")


def _manifest(**overrides) -> dict:
    manifest = {
        "schema_version": "1.0",
        "job_id": "kaggle-job-1",
        "method": "nerfacto",
        "status": "completed",
        "started_at": "2026-01-02T03:04:05Z",
        "finished_at": "2026-01-02T03:10:00Z",
        "training_summary": {"duration_seconds": 12.5},
        "metrics": {
            "psnr": {"name": "psnr", "value": 19.32, "unit": "dB", "split": "eval"},
            "ssim": {"name": "ssim", "value": None},
        },
        "artifacts": [
            {"kind": "gaussian_ply", "relative_path": "splat.ply", "mime_type": "application/octet-stream"}
        ],
    }
    manifest.update(overrides)
    return manifest


class FakeKaggleClient:
    """Duck-typed stand-in for backend KaggleClient; records every call."""

    def __init__(self, statuses=("COMPLETE",), failure=None, output_files=None, on_status=None, dataset_statuses=("ready",)):
        self.statuses = list(statuses)
        self.failure = failure
        self.output_files = dict(output_files or {})
        self.on_status = on_status
        self.dataset_statuses = list(dataset_statuses)
        self.dataset_status_calls: list[str] = []
        self.dataset_status_error: Exception | None = None
        self.datasets: list[tuple[str, Path]] = []
        self.kernels: list[Path] = []
        self.kernel_metadatas: list[dict] = []
        self.status_calls: list[str] = []
        self.bundle_members: list[str] = []
        self.bundle_config: dict | None = None
        self.bundle_images: list[str] = []
        self.kernel_metadata: dict | None = None
        self.download_dir: Path | None = None
        self.download_forces: list[bool] = []
        self.download_patterns: list[str | None] = []

    def ensure_dataset(self, slug: str, files_dir) -> str:
        folder = Path(files_dir)
        self.datasets.append((slug, folder))
        # The upload folder is plain files only: one archive, no folder tree.
        assert sorted(p.name for p in folder.iterdir()) == ["bundle.zip"]
        with zipfile.ZipFile(folder / "bundle.zip") as archive:
            self.bundle_members = archive.namelist()
            self.bundle_config = json.loads(archive.read("config.json"))
            self.bundle_images = sorted(
                name for name in self.bundle_members if name.startswith("images/")
            )
        return f"alice/{slug}"

    def dataset_status(self, dataset_ref: str) -> str:
        self.dataset_status_calls.append(dataset_ref)
        if self.dataset_status_error is not None:
            raise self.dataset_status_error
        index = len(self.dataset_status_calls) - 1
        return self.dataset_statuses[min(index, len(self.dataset_statuses) - 1)]

    def push_kernel(self, kernel_dir) -> str:
        folder = Path(kernel_dir)
        self.kernels.append(folder)
        self.kernel_metadata = json.loads((folder / "kernel-metadata.json").read_text(encoding="utf-8"))
        self.kernel_metadatas.append(self.kernel_metadata)
        assert (folder / "driver.py").is_file()
        return self.kernel_metadata["id"]

    def get_kernel_status(self, kernel_ref: str) -> dict:
        index = len(self.status_calls)
        status = self.statuses[min(index, len(self.statuses) - 1)]
        self.status_calls.append(status)
        if self.on_status is not None:
            self.on_status(index)
        return {"status": status, "failure": self.failure if status == "ERROR" else None}

    def download_kernel_output(
        self, kernel_ref: str, dest_dir, file_pattern: str | None = None, force: bool = True
    ):
        self.download_forces.append(force)
        self.download_patterns.append(file_pattern)
        target = Path(dest_dir)
        target.mkdir(parents=True, exist_ok=True)
        self.download_dir = target
        for relative, content in self.output_files.items():
            if file_pattern and not re.search(file_pattern, relative):
                continue
            path = target / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
        return sorted(str(p) for p in target.rglob("*") if p.is_file())


class RecordingQueue(JobQueue):
    """JobQueue that records every progress payload the worker writes."""

    def __init__(self, worker_id: str | None = None) -> None:
        super().__init__(worker_id)
        self.progress: list[dict] = []

    def heartbeat(self, job_id: str, progress: dict | None = None) -> bool:
        if progress is not None:
            self.progress.append(progress)
        return super().heartbeat(job_id, progress)

    def stages(self) -> list[str]:
        return [str(item["stage"]) for item in self.progress if item.get("stage")]


def _seed_dataset(storage_path: Path) -> tuple[str, str]:
    session = get_session()
    try:
        project_id = f"proj-{uuid.uuid4().hex[:8]}"
        dataset_id = f"ds-{uuid.uuid4().hex[:8]}"
        session.add(Project(id=project_id, name="Project"))
        session.add(
            Dataset(
                id=dataset_id,
                project_id=project_id,
                name="Captures",
                source_type="images",
                storage_path=str(storage_path),
            )
        )
        session.commit()
        return project_id, dataset_id
    finally:
        session.close()


def _enqueue(
    queue: JobQueue,
    tmp_path: Path,
    dataset_dir: Path,
    config: dict,
    method="nerfacto",
    dataset: tuple[str, str] | None = None,
) -> dict:
    project_id, dataset_id = dataset or _seed_dataset(dataset_dir)
    run_id = f"run-{uuid.uuid4().hex[:8]}"
    return queue.enqueue(
        run_id=run_id,
        project_id=project_id,
        dataset_id=dataset_id,
        method=method,
        output_dir=str(tmp_path / run_id),
        config={"dataset_path": str(dataset_dir), **config},
    )


def _capture_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "capture"
    directory.mkdir()
    (directory / "frame_0001.jpg").write_bytes(b"jpeg-1")
    (directory / "frame_0002.png").write_bytes(b"png-2")
    (directory / "manifest.json").write_text("{}", encoding="utf-8")
    return directory


def _set_status(run_id: str, status: str) -> None:
    session = get_session()
    try:
        session.query(Run).filter(Run.id == run_id).update({"status": status})
        session.commit()
    finally:
        session.close()


def test_kaggle_run_completes_end_to_end(db_url, kaggle_env, tmp_path, monkeypatch):
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path))
    dataset_dir = _capture_dir(tmp_path)
    queue = JobQueue("worker-kaggle")
    run = _enqueue(
        queue,
        tmp_path,
        dataset_dir,
        {"execution_target": "kaggle", "iterations": 100, "stride": 2, "max_side": 800, "smoke_stride": 4},
    )
    fake = FakeKaggleClient(
        statuses=["RUNNING", "COMPLETE"],
        output_files={
            "result_manifest.json": json.dumps(_manifest()),
            "splat.ply": PLY_BYTES,
            "logs/train.log": "step 1\n",
        },
    )
    worker = Worker(queue, JobExecutor(), poll_interval=0.01, kaggle_client=fake)

    assert worker.run_once() is True

    stored = queue.get_run(run["id"])
    assert stored["status"] == "COMPLETED", stored.get("error_json")
    assert stored["worker_id"] is None
    assert stored["finished_at"] is not None

    # The uploaded dataset is one archive: capture images plus the driver config.
    assert fake.bundle_images == ["images/frame_0001.jpg", "images/frame_0002.png"]
    assert fake.bundle_config == {
        "method": "nerfacto",
        "iterations": 100,
        "stride": 2,
        "max_side": 800,
        "smoke_stride": 4,
    }
    # Kernel metadata points at that dataset and requests GPU + internet.
    dataset_slug = fake.datasets[0][0]
    assert fake.kernel_metadata["dataset_sources"] == [f"alice/{dataset_slug}"]
    assert fake.kernel_metadata["id"] == f"alice/{run_slug('threedee-remote', run['id'])}"
    assert fake.kernel_metadata["enable_gpu"] is True
    assert fake.kernel_metadata["enable_internet"] is True
    # Polled RUNNING then COMPLETE.
    assert fake.status_calls == ["RUNNING", "COMPLETE"]

    # Only the small metadata is downloaded; the heavy PLY stays on Kaggle.
    assert fake.download_patterns == [KERNEL_OUTPUT_METADATA_PATTERN]
    output_dir = Path(stored["output_path"])
    assert not (output_dir / "splat.ply").exists()
    assert (output_dir / "logs" / "train.log").read_text(encoding="utf-8") == "step 1\n"
    manifest = json.loads(Path(stored["result_manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert [item["relative_path"] for item in manifest["artifacts"]] == ["splat.ply"]

    session = get_session()
    try:
        metrics = {row.name: row.value for row in session.query(Metric).filter(Metric.run_id == run["id"]).all()}
        artifacts = {
            row.relative_path: row.size_bytes
            for row in session.query(Artifact).filter(Artifact.run_id == run["id"]).all()
        }
    finally:
        session.close()
    # Only measured metrics become rows; the null ssim stays in the manifest.
    assert metrics == {"psnr": 19.32}
    # Nothing heavy was on disk, so no Artifact row: the manifest lists it instead.
    assert artifacts == {}

    # The kernel ref survives completion (the final progress report keeps it),
    # so the UI lists the PLY as cached: false, fetchable: true.
    progress = json.loads(stored["progress_json"])
    assert progress["kernel"] == fake.kernel_metadata["id"]
    assert progress["metrics"]["psnr"]["value"] == 19.32
    # No context manager: the app's startup init_db() must not replace the
    # test database wired by the db_url fixture.
    client = TestClient(app)
    try:
        listed = client.get(f"/api/v1/runs/{run['id']}/artifacts").json()["artifacts"]
    finally:
        client.close()
    assert len(listed) == 1
    assert listed[0]["relative_path"] == "splat.ply"
    assert listed[0]["cached"] is False
    assert listed[0]["fetchable"] is True


def test_kaggle_download_all_artifacts_env_restores_full_pattern(
    db_url, kaggle_env, tmp_path, monkeypatch
):
    monkeypatch.setenv("KAGGLE_DOWNLOAD_ALL_ARTIFACTS", "true")
    queue = JobQueue("worker-kaggle")
    run = _enqueue(queue, tmp_path, _capture_dir(tmp_path), {"execution_target": "kaggle"})
    fake = FakeKaggleClient(
        statuses=["COMPLETE"],
        output_files={
            "result_manifest.json": json.dumps(_manifest()),
            "splat.ply": PLY_BYTES,
        },
    )
    worker = Worker(queue, JobExecutor(), poll_interval=0.01, kaggle_client=fake)

    assert worker.run_once() is True

    assert fake.download_patterns == [KERNEL_OUTPUT_PATTERN]
    stored = queue.get_run(run["id"])
    assert stored["status"] == "COMPLETED", stored.get("error_json")
    # Opted in: the PLY comes down with the rest of the output.
    assert (Path(stored["output_path"]) / "splat.ply").read_bytes() == PLY_BYTES


def test_kaggle_progress_reports_real_stages_in_order(db_url, kaggle_env, tmp_path):
    queue = RecordingQueue("worker-kaggle")
    _enqueue(queue, tmp_path, _capture_dir(tmp_path), {"execution_target": "kaggle"})
    fake = FakeKaggleClient(
        statuses=["QUEUED", "RUNNING", "COMPLETE"],
        output_files={"result_manifest.json": json.dumps(_manifest())},
    )
    worker = Worker(queue, JobExecutor(), poll_interval=0.01, kaggle_client=fake)

    assert worker.run_once() is True

    assert queue.stages() == [
        "uploading_bundle",
        "uploading_dataset",
        "pushing_kernel",
        "kernel_queued",
        "kernel_running",
        "downloading",
        "importing",
        "completed",
    ]
    by_stage = {item["stage"]: item for item in queue.progress}
    assert by_stage["kernel_queued"]["kernel_status"] == "QUEUED"
    assert by_stage["kernel_running"]["kernel_status"] == "RUNNING"
    assert by_stage["downloading"]["kernel"].startswith("alice/")
    # No invented percentage anywhere.
    assert all("percent" not in item for item in queue.progress)


def test_kaggle_error_is_recorded_honestly(db_url, kaggle_env, tmp_path):
    queue = RecordingQueue("worker-kaggle")
    run = _enqueue(queue, tmp_path, _capture_dir(tmp_path), {"execution_target": "kaggle"})
    fake = FakeKaggleClient(statuses=["RUNNING", "ERROR"], failure="CUDA out of memory")
    worker = Worker(queue, JobExecutor(), poll_interval=0.01, kaggle_client=fake)

    assert worker.run_once() is True

    stored = queue.get_run(run["id"])
    assert stored["status"] == "FAILED"
    error = json.loads(stored["error_json"])
    assert error["code"] == "KAGGLE_KERNEL_ERROR"
    assert "CUDA out of memory" in error["message"]
    assert fake.status_calls == ["RUNNING", "ERROR"]
    # The run failed while the kernel was running; no later stage is claimed.
    assert queue.stages()[-1] == "kernel_running"
    assert json.loads(stored["progress_json"])["stage"] == "kernel_running"


def test_kaggle_low_registration_failure_is_mapped_from_summary(db_url, kaggle_env, tmp_path):
    queue = JobQueue("worker-kaggle")
    run = _enqueue(queue, tmp_path, _capture_dir(tmp_path), {"execution_target": "kaggle"})
    message = (
        "ValueError: COLMAP registration insufficient: registered 3/15 images "
        "(ratio=0.200); required ratio=0.500."
    )
    hint = (
        "Increase video_fps (e.g. 15-30), use stride 1, capture slower/more overlap, "
        "or upload more sharp images."
    )
    summary = {
        "status": "failed",
        "failure": {
            "code": "LOW_REGISTRATION",
            "message": message,
            "hint": hint,
            "details": {},
        },
    }
    # No result_manifest.json: only the driver's summary survives the kernel death.
    fake = FakeKaggleClient(
        statuses=["ERROR"],
        output_files={"summary.json": json.dumps(summary)},
        failure="Kernel died",
    )
    worker = Worker(queue, JobExecutor(), poll_interval=0.01, kaggle_client=fake)

    assert worker.run_once() is True

    stored = queue.get_run(run["id"])
    assert stored["status"] == "FAILED"
    error = json.loads(stored["error_json"])
    assert error["code"] == "LOW_REGISTRATION"
    assert error["message"] == message
    assert error["details"]["hint"] == hint


def test_kaggle_other_driver_failure_keeps_the_kernel_error_code(db_url, kaggle_env, tmp_path):
    queue = JobQueue("worker-kaggle")
    run = _enqueue(queue, tmp_path, _capture_dir(tmp_path), {"execution_target": "kaggle"})
    summary = {
        "status": "failed",
        "failure": {"code": "REMOTE_DRIVER_FAILED", "message": "RuntimeError: GPU preflight failed"},
    }
    fake = FakeKaggleClient(
        statuses=["ERROR"],
        output_files={"summary.json": json.dumps(summary)},
        failure="Kernel died",
    )
    worker = Worker(queue, JobExecutor(), poll_interval=0.01, kaggle_client=fake)

    assert worker.run_once() is True

    error = json.loads(queue.get_run(run["id"])["error_json"])
    assert error["code"] == "KAGGLE_KERNEL_ERROR"
    assert error["message"] == "RuntimeError: GPU preflight failed"


def test_kaggle_summary_failure_wins_over_a_failed_manifest(db_url, kaggle_env, tmp_path):
    queue = JobQueue("worker-kaggle")
    run = _enqueue(queue, tmp_path, _capture_dir(tmp_path), {"execution_target": "kaggle"})
    summary = {
        "status": "failed",
        "failure": {"code": "LOW_REGISTRATION", "message": "registered 3/15 images"},
    }
    manifest = _manifest(
        status="failed",
        failure={"code": "REMOTE_DRIVER_FAILED", "message": "generic driver failure"},
    )
    fake = FakeKaggleClient(
        statuses=["ERROR"],
        output_files={
            "summary.json": json.dumps(summary),
            "result_manifest.json": json.dumps(manifest),
        },
        failure="Kernel died",
    )
    worker = Worker(queue, JobExecutor(), poll_interval=0.01, kaggle_client=fake)

    assert worker.run_once() is True

    error = json.loads(queue.get_run(run["id"])["error_json"])
    assert error["code"] == "LOW_REGISTRATION"
    assert error["message"] == "registered 3/15 images"


def test_kaggle_cancelling_run_stops_polling(db_url, kaggle_env, tmp_path):
    queue = JobQueue("worker-kaggle")
    run = _enqueue(queue, tmp_path, _capture_dir(tmp_path), {"execution_target": "kaggle"})
    fake = FakeKaggleClient(
        statuses=["RUNNING"],
        on_status=lambda index: _set_status(run["id"], "CANCELLING") if index == 0 else None,
    )
    worker = Worker(queue, JobExecutor(), poll_interval=0.01, kaggle_client=fake)

    assert worker.run_once() is True

    stored = queue.get_run(run["id"])
    assert stored["status"] == "CANCELLED"
    # The first status response triggered the cancel; no second poll happened.
    assert fake.status_calls == ["RUNNING"]
    assert json.loads(stored["error_json"])["code"] == "CANCELLED"


def test_kaggle_unconfigured_fails_fast(db_url, kaggle_env, tmp_path, monkeypatch):
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    queue = JobQueue("worker-kaggle")
    run = _enqueue(queue, tmp_path, _capture_dir(tmp_path), {"execution_target": "kaggle"})
    fake = FakeKaggleClient(statuses=["COMPLETE"])
    worker = Worker(queue, JobExecutor(), poll_interval=0.01, kaggle_client=fake)

    assert worker.run_once() is True

    stored = queue.get_run(run["id"])
    assert stored["status"] == "FAILED"
    error = json.loads(stored["error_json"])
    assert error["code"] == "KAGGLE_NOT_CONFIGURED"
    assert "KAGGLE_USERNAME" in error["message"]
    # Nothing was uploaded or polled.
    assert fake.datasets == []
    assert fake.status_calls == []


def test_kaggle_execution_disabled_fails_fast(db_url, kaggle_env, tmp_path, monkeypatch):
    monkeypatch.setenv("KAGGLE_EXECUTION_ENABLED", "false")
    queue = JobQueue("worker-kaggle")
    run = _enqueue(queue, tmp_path, _capture_dir(tmp_path), {"execution_target": "kaggle"})
    fake = FakeKaggleClient(statuses=["COMPLETE"])
    worker = Worker(queue, JobExecutor(), poll_interval=0.01, kaggle_client=fake)

    assert worker.run_once() is True

    stored = queue.get_run(run["id"])
    assert stored["status"] == "FAILED"
    assert json.loads(stored["error_json"])["code"] == "KAGGLE_EXECUTION_DISABLED"
    assert fake.datasets == []
    assert fake.status_calls == []


class FakeExecutor:
    """Records the engine command and writes a completed manifest."""

    def __init__(self) -> None:
        self.commands: list[list[str]] = []

    def run_engine(self, engine_cmd, log_path=None, cancel_check=None) -> dict:
        self.commands.append(engine_cmd)
        job_spec = json.loads(Path(engine_cmd[-1]).read_text(encoding="utf-8"))
        output_dir = Path(job_spec["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "result_manifest.json").write_text(
            json.dumps({"status": "completed", "metrics": {}, "training_summary": {}, "artifacts": []}),
            encoding="utf-8",
        )
        return {"returncode": 0, "stdout": "ok", "stderr": "", "cancelled": False}


def test_local_run_still_uses_engine_cli(db_url, tmp_path):
    queue = JobQueue("worker-local")
    run = _enqueue(queue, tmp_path, _capture_dir(tmp_path), {})
    executor = FakeExecutor()
    kaggle_fake = FakeKaggleClient()
    worker = Worker(queue, executor, poll_interval=0.01, kaggle_client=kaggle_fake)

    assert worker.run_once() is True

    stored = queue.get_run(run["id"])
    assert stored["status"] == "COMPLETED"
    assert len(executor.commands) == 1
    assert executor.commands[0][-2:] == ["--job", stored["job_spec_path"]]
    assert kaggle_fake.datasets == []


def test_local_run_reports_training_then_evaluating_then_completed(db_url, tmp_path):
    queue = RecordingQueue("worker-local")
    run = _enqueue(queue, tmp_path, _capture_dir(tmp_path), {})
    worker = Worker(queue, FakeExecutor(), poll_interval=0.01, kaggle_client=FakeKaggleClient())

    assert worker.run_once() is True

    # The engine is opaque while it runs; only real boundaries are reported.
    assert queue.stages() == ["training", "evaluating", "completed"]
    stored = queue.get_run(run["id"])
    assert stored["status"] == "COMPLETED"
    assert json.loads(stored["progress_json"])["stage"] == "completed"


def test_build_bundle_is_one_deterministic_archive(tmp_path):
    capture = _capture_dir(tmp_path)
    bundle_dir = tmp_path / "bundle"
    count = build_bundle(capture, {"method": "nerfacto", "iterations": 100}, bundle_dir)

    assert count == 2
    assert sorted(p.name for p in bundle_dir.iterdir()) == ["bundle.zip"]
    with zipfile.ZipFile(bundle_dir / "bundle.zip") as archive:
        assert archive.namelist() == [
            "config.json",
            "images/frame_0001.jpg",
            "images/frame_0002.png",
        ]
        assert json.loads(archive.read("config.json")) == {"method": "nerfacto", "iterations": 100}

    second = tmp_path / "bundle-again"
    build_bundle(capture, {"method": "nerfacto", "iterations": 100}, second)
    assert (second / "bundle.zip").read_bytes() == (bundle_dir / "bundle.zip").read_bytes()


def test_kaggle_config_passes_video_frame_options_only_when_set():
    run = {"method": "nerfacto"}

    plain = kaggle_config(run, {})
    assert "video_fps" not in plain and "video_max_frames" not in plain

    configured = kaggle_config(run, {"video_fps": 4, "video_max_frames": 600})
    assert configured["video_fps"] == 4
    assert configured["video_max_frames"] == 600

    with pytest.raises(KaggleRunError, match="video_fps must be a positive integer"):
        kaggle_config(run, {"video_fps": 0})


def test_video_bundle_config_carries_frame_options(tmp_path):
    capture = tmp_path / "video-capture"
    capture.mkdir()
    (capture / "clip.mp4").write_bytes(b"video")
    bundle_dir = tmp_path / "bundle"

    build_bundle(
        capture,
        {"method": "nerfacto", "iterations": 100, "video_fps": 4, "video_max_frames": 600},
        bundle_dir,
    )

    with zipfile.ZipFile(bundle_dir / "bundle.zip") as archive:
        assert archive.namelist() == ["config.json", "video/clip.mp4"]
        assert json.loads(archive.read("config.json")) == {
            "method": "nerfacto",
            "iterations": 100,
            "video_fps": 4,
            "video_max_frames": 600,
            "source_type": "video",
        }


def test_run_slug_is_kaggle_safe_and_unique():
    first = run_slug("threedee-remote", "run-" + "a" * 100)
    second = run_slug("threedee-remote", "run-" + "a" * 99 + "b")
    assert first != second
    assert len(first) <= 50 and len(second) <= 50
    assert re.fullmatch(r"[a-z0-9][a-z0-9-]*", first)


def test_kaggle_waits_for_dataset_ready_before_pushing(db_url, kaggle_env, tmp_path, monkeypatch):
    monkeypatch.setattr("worker.main.DATASET_READY_POLL_SECONDS", 0.0)
    queue = JobQueue("worker-kaggle")
    run = _enqueue(queue, tmp_path, _capture_dir(tmp_path), {"execution_target": "kaggle"})
    fake = FakeKaggleClient(
        statuses=["COMPLETE"],
        dataset_statuses=["processing", "ready"],
        output_files={"result_manifest.json": json.dumps(_manifest())},
    )
    worker = Worker(queue, JobExecutor(), poll_interval=0.01, kaggle_client=fake)

    assert worker.run_once() is True

    stored = queue.get_run(run["id"])
    assert stored["status"] == "COMPLETED", stored.get("error_json")
    expected_ref = "alice/" + dataset_slug(run["dataset_id"])
    assert fake.dataset_status_calls == [expected_ref, expected_ref]
    assert fake.kernels  # pushed only after the dataset was ready


def _cache_path(tmp_path: Path, dataset_id: str) -> Path:
    return tmp_path / "datasets" / dataset_id / "kaggle_dataset.json"


def _read_cache(tmp_path: Path, dataset_id: str) -> dict:
    return json.loads(_cache_path(tmp_path, dataset_id).read_text(encoding="utf-8"))


def test_dataset_uploaded_once_and_reused_by_later_runs(db_url, kaggle_env, tmp_path):
    capture = _capture_dir(tmp_path)
    dataset = _seed_dataset(capture)
    queue = JobQueue("worker-kaggle")
    for _ in range(2):
        _enqueue(queue, tmp_path, capture, {"execution_target": "kaggle"}, dataset=dataset)
    fake = FakeKaggleClient(
        statuses=["COMPLETE"], output_files={"result_manifest.json": json.dumps(_manifest())}
    )
    worker = Worker(queue, JobExecutor(), poll_interval=0.01, kaggle_client=fake)

    assert worker.run_once() is True
    assert worker.run_once() is True

    slug = dataset_slug(dataset[1])
    # One upload for the app dataset; both kernels mount the same remote ref.
    assert [item[0] for item in fake.datasets] == [slug]
    assert [meta["dataset_sources"] for meta in fake.kernel_metadatas] == [
        [f"alice/{slug}"],
        [f"alice/{slug}"],
    ]
    # Only the run that uploaded waits for the dataset to be ready.
    assert fake.dataset_status_calls == [f"alice/{slug}"]
    cache = _read_cache(tmp_path, dataset[1])
    assert cache["ref"] == f"alice/{slug}"
    assert re.fullmatch(r"[0-9a-f]{64}", cache["sha256"])
    assert cache["updated_at"]


def test_changed_dataset_content_uploads_a_new_version(db_url, kaggle_env, tmp_path):
    capture = _capture_dir(tmp_path)
    dataset = _seed_dataset(capture)
    queue = JobQueue("worker-kaggle")
    _enqueue(queue, tmp_path, capture, {"execution_target": "kaggle"}, dataset=dataset)
    fake = FakeKaggleClient(
        statuses=["COMPLETE"], output_files={"result_manifest.json": json.dumps(_manifest())}
    )
    worker = Worker(queue, JobExecutor(), poll_interval=0.01, kaggle_client=fake)

    assert worker.run_once() is True
    first_sha = _read_cache(tmp_path, dataset[1])["sha256"]

    (capture / "frame_0003.jpg").write_bytes(b"jpeg-3")
    _enqueue(queue, tmp_path, capture, {"execution_target": "kaggle"}, dataset=dataset)
    assert worker.run_once() is True

    # Same slug, a new version: the bundle content changed.
    assert [item[0] for item in fake.datasets] == [dataset_slug(dataset[1])] * 2
    assert _read_cache(tmp_path, dataset[1])["sha256"] != first_sha


def test_corrupt_dataset_cache_uploads_again(db_url, kaggle_env, tmp_path):
    capture = _capture_dir(tmp_path)
    dataset = _seed_dataset(capture)
    queue = JobQueue("worker-kaggle")
    _enqueue(queue, tmp_path, capture, {"execution_target": "kaggle"}, dataset=dataset)
    fake = FakeKaggleClient(
        statuses=["COMPLETE"], output_files={"result_manifest.json": json.dumps(_manifest())}
    )
    worker = Worker(queue, JobExecutor(), poll_interval=0.01, kaggle_client=fake)

    assert worker.run_once() is True
    _cache_path(tmp_path, dataset[1]).write_text("{not json", encoding="utf-8")

    _enqueue(queue, tmp_path, capture, {"execution_target": "kaggle"}, dataset=dataset)
    assert worker.run_once() is True

    assert len(fake.datasets) == 2
    assert _read_cache(tmp_path, dataset[1])["ref"] == f"alice/{dataset_slug(dataset[1])}"


class FlakyKaggleClient(FakeKaggleClient):
    """Fake client whose dataset upload raises ``error`` for the first ``failures`` calls."""

    def __init__(self, failures: int, error: Exception, **kwargs):
        super().__init__(**kwargs)
        self.failures = failures
        self.error = error
        self.ensure_calls = 0

    def ensure_dataset(self, slug: str, files_dir) -> str:
        self.ensure_calls += 1
        if self.ensure_calls <= self.failures:
            raise self.error
        return super().ensure_dataset(slug, files_dir)


def test_transient_kaggle_error_classification():
    requests = pytest.importorskip("requests")
    from worker.main import _transient_kaggle_error

    response = requests.Response()
    response.status_code = 503
    assert _transient_kaggle_error(requests.exceptions.ConnectionError("dns")) == "connection error"
    assert _transient_kaggle_error(requests.exceptions.Timeout()) == "timeout"
    assert _transient_kaggle_error(requests.exceptions.HTTPError(response=response)) == "HTTP 503"
    response.status_code = 429
    assert _transient_kaggle_error(requests.exceptions.HTTPError(response=response)) == "HTTP 429"
    # Non-transient: a client error is a real failure, not a network blip.
    response.status_code = 404
    assert _transient_kaggle_error(requests.exceptions.HTTPError(response=response)) is None
    assert _transient_kaggle_error(ValueError("bad config")) is None


def test_kaggle_timeout_is_classified_transient():
    from worker.main import _transient_kaggle_error

    # KaggleTimeoutError subclasses TimeoutError; no requests needed to classify it.
    assert _transient_kaggle_error(KaggleTimeoutError("kernels_status exceeded the 120s timeout")) == "timeout"


def test_kaggle_timeout_requeues_instead_of_failing(db_url, kaggle_env, tmp_path):
    queue = JobQueue("worker-kaggle")
    run = _enqueue(queue, tmp_path, _capture_dir(tmp_path), {"execution_target": "kaggle"})
    fake = FlakyKaggleClient(
        1, KaggleTimeoutError("dataset_create_version exceeded the 1800s timeout")
    )
    worker = Worker(queue, JobExecutor(), poll_interval=0.01, kaggle_client=fake)

    # Re-queued like any network blip: the hung call is bounded, not fatal.
    assert worker.run_once() is False

    stored = queue.get_run(run["id"])
    assert stored["status"] == "QUEUED"
    assert stored["worker_id"] is None
    error = json.loads(stored["error_json"])
    assert error["code"] == "KAGGLE_NETWORK_RETRY"
    assert error["retryable"] is True
    assert "timeout" in error["message"]
    assert json.loads(stored["progress_json"])["kaggle_attempt"] == 1
    assert fake.ensure_calls == 1


def test_kaggle_network_error_requeues_instead_of_failing(db_url, kaggle_env, tmp_path):
    requests = pytest.importorskip("requests")
    queue = JobQueue("worker-kaggle")
    run = _enqueue(queue, tmp_path, _capture_dir(tmp_path), {"execution_target": "kaggle"})
    fake = FlakyKaggleClient(
        1, requests.exceptions.ConnectionError("Failed to resolve 'api.kaggle.com'")
    )
    worker = Worker(queue, JobExecutor(), poll_interval=0.01, kaggle_client=fake)

    # Re-queued, not processed to completion: run_forever's poll interval is the backoff.
    assert worker.run_once() is False

    stored = queue.get_run(run["id"])
    assert stored["status"] == "QUEUED"
    assert stored["worker_id"] is None
    error = json.loads(stored["error_json"])
    assert error["code"] == "KAGGLE_NETWORK_RETRY"
    assert error["retryable"] is True
    assert "api.kaggle.com" in error["message"]
    assert json.loads(stored["progress_json"])["kaggle_attempt"] == 1
    assert fake.ensure_calls == 1


def test_kaggle_retry_succeeds_and_clears_the_stale_error(db_url, kaggle_env, tmp_path):
    requests = pytest.importorskip("requests")
    queue = JobQueue("worker-kaggle")
    run = _enqueue(queue, tmp_path, _capture_dir(tmp_path), {"execution_target": "kaggle"})
    fake = FlakyKaggleClient(
        1,
        requests.exceptions.ConnectionError("temporary DNS failure"),
        output_files={"result_manifest.json": json.dumps(_manifest())},
    )
    worker = Worker(queue, JobExecutor(), poll_interval=0.01, kaggle_client=fake)

    assert worker.run_once() is False
    assert worker.run_once() is True

    stored = queue.get_run(run["id"])
    assert stored["status"] == "COMPLETED", stored.get("error_json")
    # The retry error from the first attempt must not survive the successful one.
    assert stored["error_json"] is None
    assert fake.ensure_calls == 2


def test_kaggle_network_error_fails_after_max_attempts(db_url, kaggle_env, tmp_path):
    requests = pytest.importorskip("requests")
    queue = JobQueue("worker-kaggle")
    run = _enqueue(queue, tmp_path, _capture_dir(tmp_path), {"execution_target": "kaggle"})
    fake = FlakyKaggleClient(99, requests.exceptions.ConnectionError("no network"))
    worker = Worker(queue, JobExecutor(), poll_interval=0.01, kaggle_client=fake)

    assert worker.run_once() is False
    assert json.loads(queue.get_run(run["id"])["progress_json"])["kaggle_attempt"] == 1
    assert worker.run_once() is False
    assert json.loads(queue.get_run(run["id"])["progress_json"])["kaggle_attempt"] == 2
    # Third consecutive failure exhausts KAGGLE_MAX_ATTEMPTS (default 3).
    assert worker.run_once() is True

    stored = queue.get_run(run["id"])
    assert stored["status"] == "FAILED"
    error = json.loads(stored["error_json"])
    assert error["code"] == "WORKER_ERROR"
    assert "no network" in error["traceback"]
    assert fake.ensure_calls == 3


def test_kaggle_max_attempts_env_caps_retries(db_url, kaggle_env, tmp_path, monkeypatch):
    requests = pytest.importorskip("requests")
    monkeypatch.setenv("KAGGLE_MAX_ATTEMPTS", "1")
    queue = JobQueue("worker-kaggle")
    run = _enqueue(queue, tmp_path, _capture_dir(tmp_path), {"execution_target": "kaggle"})
    fake = FlakyKaggleClient(99, requests.exceptions.ConnectionError("no network"))
    worker = Worker(queue, JobExecutor(), poll_interval=0.01, kaggle_client=fake)

    assert worker.run_once() is True

    assert queue.get_run(run["id"])["status"] == "FAILED"
    assert fake.ensure_calls == 1


class FlakyDownloadKaggleClient(FakeKaggleClient):
    """Fake client whose output download raises ``error`` for the first ``failures`` calls."""

    def __init__(self, failures: int, error: Exception, **kwargs):
        super().__init__(**kwargs)
        self.failures = failures
        self.error = error
        self.download_calls = 0

    def download_kernel_output(
        self, kernel_ref: str, dest_dir, file_pattern: str | None = None, force: bool = True
    ):
        self.download_calls += 1
        if self.download_calls <= self.failures:
            self.download_forces.append(force)
            raise self.error
        return super().download_kernel_output(
            kernel_ref, dest_dir, file_pattern=file_pattern, force=force
        )


def test_broken_download_retries_in_place_and_completes(db_url, kaggle_env, tmp_path, monkeypatch):
    requests = pytest.importorskip("requests")
    monkeypatch.setattr("worker.main.DOWNLOAD_RETRY_BACKOFF_SECONDS", 0)
    queue = JobQueue("worker-kaggle")
    run = _enqueue(queue, tmp_path, _capture_dir(tmp_path), {"execution_target": "kaggle"})
    fake = FlakyDownloadKaggleClient(
        2,
        requests.exceptions.ChunkedEncodingError(
            "Connection broken: IncompleteRead(3372915 bytes read, 6110318 more expected)"
        ),
        statuses=["COMPLETE"],
        output_files={
            "result_manifest.json": json.dumps(_manifest()),
            "splat.ply": PLY_BYTES,
        },
    )
    worker = Worker(queue, JobExecutor(), poll_interval=0.01, kaggle_client=fake)

    assert worker.run_once() is True

    stored = queue.get_run(run["id"])
    assert stored["status"] == "COMPLETED", stored.get("error_json")
    # The kernel was pushed once: the retry only re-fetched the output.
    assert len(fake.kernels) == 1
    assert fake.download_calls == 3
    # First transfer restarts; retries reuse the partial download.
    assert fake.download_forces == [True, False, False]


def test_broken_download_fails_with_a_reconcile_hint(db_url, kaggle_env, tmp_path, monkeypatch):
    requests = pytest.importorskip("requests")
    monkeypatch.setattr("worker.main.DOWNLOAD_RETRY_BACKOFF_SECONDS", 0)
    queue = JobQueue("worker-kaggle")
    run = _enqueue(queue, tmp_path, _capture_dir(tmp_path), {"execution_target": "kaggle"})
    fake = FlakyDownloadKaggleClient(
        99,
        requests.exceptions.ChunkedEncodingError("Connection broken: IncompleteRead(...)"),
        statuses=["COMPLETE"],
    )
    worker = Worker(queue, JobExecutor(), poll_interval=0.01, kaggle_client=fake)

    assert worker.run_once() is True

    stored = queue.get_run(run["id"])
    assert stored["status"] == "FAILED"
    error = json.loads(stored["error_json"])
    assert error["code"] == "KAGGLE_DOWNLOAD_FAILED"
    assert "Connection broken" in error["message"]
    assert "reconcile" in error["details"]["hint"]
    assert fake.download_forces == [True, False, False]
    assert len(fake.kernels) == 1


def test_download_attempts_env_caps_retries(db_url, kaggle_env, tmp_path, monkeypatch):
    requests = pytest.importorskip("requests")
    monkeypatch.setattr("worker.main.DOWNLOAD_RETRY_BACKOFF_SECONDS", 0)
    monkeypatch.setenv("KAGGLE_DOWNLOAD_ATTEMPTS", "2")
    queue = JobQueue("worker-kaggle")
    run = _enqueue(queue, tmp_path, _capture_dir(tmp_path), {"execution_target": "kaggle"})
    fake = FlakyDownloadKaggleClient(
        99, requests.exceptions.ChunkedEncodingError("broken"), statuses=["COMPLETE"]
    )
    worker = Worker(queue, JobExecutor(), poll_interval=0.01, kaggle_client=fake)

    assert worker.run_once() is True

    assert fake.download_forces == [True, False]
    assert json.loads(queue.get_run(run["id"])["error_json"])["code"] == "KAGGLE_DOWNLOAD_FAILED"


def test_transfer_error_classification():
    requests = pytest.importorskip("requests")
    from urllib3.exceptions import ProtocolError

    from worker.main import _transient_transfer_error

    assert _transient_transfer_error(requests.exceptions.ChunkedEncodingError("broken")) == (
        "chunked transfer error"
    )
    assert _transient_transfer_error(requests.exceptions.ContentDecodingError("garbled")) == (
        "chunked transfer error"
    )
    assert _transient_transfer_error(ProtocolError("connection aborted")) == "protocol error"
    assert _transient_transfer_error(IncompleteRead(10, 5)) == "incomplete read"
    assert _transient_transfer_error(ValueError("bad config")) is None


def test_kaggle_non_transient_error_still_fails_immediately(db_url, kaggle_env, tmp_path):
    queue = JobQueue("worker-kaggle")
    run = _enqueue(queue, tmp_path, _capture_dir(tmp_path), {"execution_target": "kaggle"})
    fake = FlakyKaggleClient(99, ValueError("bad config"))
    worker = Worker(queue, JobExecutor(), poll_interval=0.01, kaggle_client=fake)

    assert worker.run_once() is True

    stored = queue.get_run(run["id"])
    assert stored["status"] == "FAILED"
    assert json.loads(stored["error_json"])["code"] == "WORKER_ERROR"
    assert fake.ensure_calls == 1
    assert "kaggle_attempt" not in json.loads(stored["progress_json"])


def test_kaggle_dataset_processing_error_fails_clearly(db_url, kaggle_env, tmp_path, monkeypatch):
    monkeypatch.setattr("worker.main.DATASET_READY_POLL_SECONDS", 0.0)
    queue = JobQueue("worker-kaggle")
    run = _enqueue(queue, tmp_path, _capture_dir(tmp_path), {"execution_target": "kaggle"})
    fake = FakeKaggleClient(statuses=["COMPLETE"], dataset_statuses=["error"])
    worker = Worker(queue, JobExecutor(), poll_interval=0.01, kaggle_client=fake)

    assert worker.run_once() is True

    stored = queue.get_run(run["id"])
    assert stored["status"] == "FAILED"
    assert json.loads(stored["error_json"])["code"] == "KAGGLE_DATASET_ERROR"
    assert fake.kernels == []


def test_kaggle_dataset_status_unavailable_waits_then_pushes(db_url, kaggle_env, tmp_path, monkeypatch):
    monkeypatch.setattr("worker.main.DATASET_READY_POLL_SECONDS", 0.0)
    monkeypatch.setenv("KAGGLE_DATASET_READY_FALLBACK_SECONDS", "0")
    queue = JobQueue("worker-kaggle")
    run = _enqueue(queue, tmp_path, _capture_dir(tmp_path), {"execution_target": "kaggle"})
    fake = FakeKaggleClient(statuses=["COMPLETE"], output_files={"result_manifest.json": json.dumps(_manifest())})
    fake.dataset_status_error = RuntimeError("403 Client Error: Forbidden")
    worker = Worker(queue, JobExecutor(), poll_interval=0.01, kaggle_client=fake)

    assert worker.run_once() is True

    stored = queue.get_run(run["id"])
    assert stored["status"] == "COMPLETED", stored.get("error_json")
    assert fake.kernels  # pushed after the fallback wait
