"""Tests for the SQLite-backed worker queue and job claiming loop."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import insert, update
from sqlalchemy.exc import OperationalError

from backend.app.db.session import DEFAULT_DATABASE_URL, get_session, init_db, resolve_database_url
from backend.app.db.models import Dataset, Project, Run
from worker.executor import JobExecutor
from worker.main import Worker, _run_status
from worker.process_runner import ProcessRunner
from worker.queue import JobQueue


@pytest.fixture
def db_url(tmp_path):
    url = f"sqlite:///{tmp_path / 'worker_test.db'}"
    init_db(url)
    return url


def _seed_project_dataset() -> tuple[str, str]:
    session = get_session()
    try:
        project_id = f"proj-{uuid.uuid4().hex[:8]}"
        dataset_id = f"ds-{uuid.uuid4().hex[:8]}"
        session.execute(insert(Project).values(id=project_id, name="Test Project"))
        session.execute(
            insert(Dataset).values(
                id=dataset_id,
                project_id=project_id,
                name="Test Dataset",
                source_type="images",
                storage_path="/tmp/dummy-dataset",
            )
        )
        session.commit()
        return project_id, dataset_id
    finally:
        session.close()


def _enqueue(queue: JobQueue, tmp_path, method: str = "mock", run_id: str | None = None) -> dict:
    project_id, dataset_id = _seed_project_dataset()
    run_id = run_id or f"run-{uuid.uuid4().hex[:8]}"
    output_dir = str(tmp_path / run_id)
    return queue.enqueue(
        run_id=run_id,
        project_id=project_id,
        dataset_id=dataset_id,
        method=method,
        output_dir=output_dir,
        config={"dataset_path": "/tmp/dummy-dataset", "device_policy": "cpu_development"},
    )


def test_claim_next_returns_none_when_empty(db_url):
    queue = JobQueue()
    assert queue.claim_next() is None


def test_enqueue_and_claim(db_url, tmp_path):
    queue = JobQueue("worker-a")
    run = _enqueue(queue, tmp_path)
    claimed = queue.claim_next()
    assert claimed is not None
    assert claimed["id"] == run["id"]
    assert claimed["status"] == "CLAIMED"
    assert claimed["worker_id"] == "worker-a"
    assert claimed["heartbeat_at"] is not None
    assert claimed["started_at"] is not None


def test_double_claim_prevention(db_url, tmp_path):
    queue_a = JobQueue("worker-a")
    queue_b = JobQueue("worker-b")
    _enqueue(queue_a, tmp_path)
    first = queue_a.claim_next()
    assert first is not None
    # A different worker cannot claim the same run while it is CLAIMED.
    assert queue_b.claim_next() is None


def test_heartbeat_updates_timestamp(db_url, tmp_path):
    queue = JobQueue()
    run = _enqueue(queue, tmp_path)
    claimed = queue.claim_next()
    first_heartbeat = claimed["heartbeat_at"]
    time.sleep(0.01)
    queue.heartbeat(run["id"])
    refreshed = queue.get_run(run["id"])
    assert refreshed is not None
    assert refreshed["heartbeat_at"] is not None
    assert refreshed["heartbeat_at"] != first_heartbeat


def test_release_sets_terminal_status(db_url, tmp_path):
    queue = JobQueue()
    run = _enqueue(queue, tmp_path)
    queue.claim_next()
    queue.release(run["id"], "COMPLETED", result_manifest_path="/tmp/x.json")
    stored = queue.get_run(run["id"])
    assert stored is not None
    assert stored["status"] == "COMPLETED"
    assert stored["worker_id"] is None
    assert stored["heartbeat_at"] is None
    assert stored["finished_at"] is not None


def test_recover_stale_requeues_abandoned_runs(db_url, tmp_path):
    queue = JobQueue()
    run = _enqueue(queue, tmp_path)
    claimed = queue.claim_next()
    assert claimed["status"] == "CLAIMED"

    # Simulate a crash: heartbeat grows stale while still CLAIMED/TRAINING.
    from backend.app.db.session import get_session
    from backend.app.db.models import Run
    from sqlalchemy import update

    session = get_session()
    try:
        session.execute(
            update(Run).where(Run.id == run["id"]).values(heartbeat_at=datetime.now(timezone.utc) - timedelta(hours=1))
        )
        session.commit()
    finally:
        session.close()

    recovered = queue.recover_stale(stale_seconds=60)
    assert len(recovered) == 1
    assert recovered[0]["id"] == run["id"]
    assert recovered[0]["status"] == "QUEUED"
    assert recovered[0]["worker_id"] is None

    # It is claimable again.
    assert queue.claim_next() is not None


def test_recover_stale_leaves_fresh_runs_alone(db_url, tmp_path):
    queue = JobQueue()
    run = _enqueue(queue, tmp_path)
    queue.claim_next()  # CLAIMED with a fresh heartbeat
    recovered = queue.recover_stale(stale_seconds=60)
    assert recovered == []


@pytest.mark.skipif(
    not os.path.exists("./engine/.venv/bin/scene-engine"),
    reason="engine CLI not installed",
)
def test_worker_once_completes_mock_job(db_url, tmp_path):
    os.environ["ENGINE_EXECUTABLE"] = "./engine/.venv/bin/scene-engine"
    os.environ["ENGINE_PROFILE"] = "cpu_development"
    try:
        queue = JobQueue()
        run = _enqueue(queue, tmp_path, method="mock")
        worker = Worker(queue, JobExecutor(), poll_interval=0.5)
        processed = worker.run_once()
        assert processed is True

        stored = queue.get_run(run["id"])
        assert stored is not None
        assert stored["status"] == "COMPLETED", stored.get("error_json")
        assert stored["finished_at"] is not None
        assert stored["result_manifest_path"] is not None

        manifest = json.loads(Path(stored["result_manifest_path"]).read_text(encoding="utf-8"))
        assert manifest["status"] == "completed"
        assert manifest["job_id"] == run["id"]

        # Logs were streamed to the run log path.
        log_path = stored["log_path"]
        assert log_path is not None
        assert os.path.exists(log_path)
        assert os.path.getsize(log_path) > 0
    finally:
        os.environ.pop("ENGINE_EXECUTABLE", None)
        os.environ.pop("ENGINE_PROFILE", None)


@pytest.mark.skipif(
    not os.path.exists("./engine/.venv/bin/scene-engine"),
    reason="engine CLI not installed",
)
def test_cancel_check_detects_cancelling(db_url, tmp_path):
    os.environ["ENGINE_EXECUTABLE"] = "./engine/.venv/bin/scene-engine"
    try:
        queue = JobQueue()
        run = _enqueue(queue, tmp_path, method="mock")
        queue.claim_next()

        worker = Worker(queue, JobExecutor())
        worker._current_run = {"id": run["id"]}

        # Not cancelling yet.
        assert worker._cancel_check() is False

        # Request cancellation via the DB (as the backend API would).
        from backend.app.db.session import get_session
        from backend.app.db.models import Run
        from sqlalchemy import update

        session = get_session()
        try:
            session.execute(update(Run).where(Run.id == run["id"]).values(status="CANCELLING"))
            session.commit()
        finally:
            session.close()

        assert worker._cancel_check() is True
    finally:
        os.environ.pop("ENGINE_EXECUTABLE", None)


# --- Hardening probes (C1, H1-H4, M1/M2/M3/M8) -------------------------------


def _set_status(run_id: str, status: str) -> None:
    session = get_session()
    try:
        session.execute(update(Run).where(Run.id == run_id).values(status=status))
        session.commit()
    finally:
        session.close()


def _age_heartbeat(run_id: str, hours: int = 1) -> None:
    session = get_session()
    try:
        session.execute(
            update(Run)
            .where(Run.id == run_id)
            .values(heartbeat_at=datetime.now(timezone.utc) - timedelta(hours=hours))
        )
        session.commit()
    finally:
        session.close()


def test_c1_api_and_worker_share_one_database_url(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert DEFAULT_DATABASE_URL == "sqlite:///./storage/scene_reconstruction.db"
    assert resolve_database_url() == DEFAULT_DATABASE_URL
    monkeypatch.setenv("DATABASE_URL", "sqlite:///./storage/custom.db")
    assert resolve_database_url() == "sqlite:///./storage/custom.db"


def test_c1_env_example_matches_default():
    env_example = Path(__file__).resolve().parents[2] / ".env.example"
    entries = [
        line.strip()
        for line in env_example.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("DATABASE_URL=")
    ]
    assert entries == [f"DATABASE_URL={DEFAULT_DATABASE_URL}"]


def test_c1_init_db_uses_env_url(tmp_path, monkeypatch):
    db_file = tmp_path / "shared.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file}")
    init_db()  # same no-argument call the worker entry point makes
    from backend.app.db import session as session_module

    assert str(session_module._engine.url) == f"sqlite:///{db_file}"


def test_h1_cancel_check_exception_keeps_engine_running():
    runner = ProcessRunner()
    state = {"raised": False}

    def flaky() -> bool:
        if not state["raised"]:
            state["raised"] = True
            raise RuntimeError("database is locked")
        return False

    result = runner.run(
        [sys.executable, "-c", "import time; time.sleep(0.4); print('engine-done')"],
        cancel_check=flaky,
        poll_interval=0.05,
    )
    assert result["cancelled"] is False
    assert result["returncode"] == 0
    assert "engine-done" in result["stdout"]


def test_h1_cancel_after_cancel_check_exception_is_bounded():
    runner = ProcessRunner()
    state = {"raised": False}

    def flaky() -> bool:
        if not state["raised"]:
            state["raised"] = True
            raise RuntimeError("database is locked")
        return True

    started = time.monotonic()
    result = runner.run(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        cancel_check=flaky,
        poll_interval=0.05,
    )
    elapsed = time.monotonic() - started
    assert result["cancelled"] is True
    assert elapsed < 15


def test_h2_claim_waits_for_competing_writer(db_url, tmp_path):
    queue = JobQueue("worker-lock")
    run = _enqueue(queue, tmp_path)
    db_path = db_url.removeprefix("sqlite:///")
    locked = threading.Event()

    def hold_write_lock() -> None:
        connection = sqlite3.connect(db_path, timeout=5)
        try:
            connection.execute("BEGIN IMMEDIATE")
            locked.set()
            time.sleep(0.5)
            connection.commit()
        finally:
            connection.close()

    holder = threading.Thread(target=hold_write_lock)
    holder.start()
    assert locked.wait(timeout=5)
    started = time.monotonic()
    claimed = queue.claim_next()
    elapsed = time.monotonic() - started
    holder.join()

    assert claimed is not None and claimed["id"] == run["id"]
    assert elapsed >= 0.3  # it waited for the lock instead of raising


def test_h2_worker_loop_survives_operational_error(db_url, monkeypatch):
    worker = Worker(JobQueue("worker-h2"), JobExecutor(), poll_interval=0.01)
    calls = {"count": 0}

    def flaky_run_once() -> bool:
        calls["count"] += 1
        if calls["count"] == 1:
            raise OperationalError("UPDATE runs", {}, Exception("database is locked"))
        worker._stop = True
        return False

    monkeypatch.setattr(worker, "run_once", flaky_run_once)
    worker.run_forever()  # must not raise
    assert calls["count"] == 2


def test_h3_stale_worker_cannot_clobber_new_lease(db_url, tmp_path):
    stale = JobQueue("worker-a")
    run = _enqueue(stale, tmp_path)
    stale.claim_next()
    _age_heartbeat(run["id"])
    assert stale.recover_stale(stale_seconds=60)[0]["status"] == "QUEUED"

    fresh = JobQueue("worker-b")
    claimed = fresh.claim_next()
    assert claimed is not None and claimed["worker_id"] == "worker-b"

    assert stale.heartbeat(run["id"]) is False
    assert stale.release(run["id"], "COMPLETED") is False
    stored = fresh.get_run(run["id"])
    assert stored["status"] == "CLAIMED"
    assert stored["worker_id"] == "worker-b"


def test_h4_cancelling_queued_run_ends_cancelled(db_url, tmp_path):
    queue = JobQueue("worker-h4")
    run = _enqueue(queue, tmp_path)
    _set_status(run["id"], "CANCELLING")  # unowned: nothing is executing it

    finalized = queue.finalize_cancelling()
    assert [item["id"] for item in finalized] == [run["id"]]
    stored = queue.get_run(run["id"])
    assert stored["status"] == "CANCELLED"
    assert stored["finished_at"] is not None


def test_h4_recover_stale_finishes_cancelling_run(db_url, tmp_path):
    queue = JobQueue("worker-h4b")
    run = _enqueue(queue, tmp_path)
    queue.claim_next()
    _set_status(run["id"], "CANCELLING")
    _age_heartbeat(run["id"])

    recovered = queue.recover_stale(stale_seconds=60)
    assert recovered[0]["status"] == "CANCELLED"


def test_h4_owned_cancelling_run_releases_cancelled(db_url, tmp_path):
    queue = JobQueue("worker-h4c")
    run = _enqueue(queue, tmp_path)
    queue.claim_next()
    _set_status(run["id"], "CANCELLING")

    assert queue.release(run["id"], "CANCELLED") is True
    assert queue.get_run(run["id"])["status"] == "CANCELLED"


def test_m1_stale_manifest_does_not_mask_failed_engine():
    assert _run_status({"status": "completed"}, 0, False) == "COMPLETED"
    assert _run_status({"status": "completed"}, 1, False) == "FAILED"
    assert _run_status({"status": "failed"}, 0, False) == "FAILED"


def test_m2_non_object_manifest_fails_cleanly(db_url, tmp_path):
    queue = JobQueue("worker-m2")
    run = _enqueue(queue, tmp_path)
    claimed = queue.claim_next()
    assert claimed is not None
    Path(claimed["result_manifest_path"]).parent.mkdir(parents=True, exist_ok=True)
    Path(claimed["result_manifest_path"]).write_text("[1, 2, 3]", encoding="utf-8")

    worker = Worker(queue, JobExecutor(), poll_interval=0.01)
    worker._complete(claimed, {"returncode": 0, "stdout": "", "stderr": "", "cancelled": False})

    stored = queue.get_run(run["id"])
    assert stored["status"] == "FAILED"
    assert stored["error_json"] is not None


def test_m3_pending_gpu_validation_is_distinct_from_failed(db_url, tmp_path):
    assert _run_status({"status": "PENDING_GPU_VALIDATION"}, 1, False) == "PENDING_GPU_VALIDATION"
    queue = JobQueue("worker-m3")
    run = _enqueue(queue, tmp_path)
    queue.claim_next()
    assert queue.release(run["id"], "PENDING_GPU_VALIDATION") is True

    stored = queue.get_run(run["id"])
    assert stored["status"] == "PENDING_GPU_VALIDATION"
    assert stored["heartbeat_at"] is None
    assert stored["finished_at"] is not None


def test_m8_requeue_clears_started_at(db_url, tmp_path):
    queue = JobQueue("worker-m8")
    run = _enqueue(queue, tmp_path)
    queue.claim_next()
    assert queue.get_run(run["id"])["started_at"] is not None

    queue.release(run["id"], "QUEUED")
    stored = queue.get_run(run["id"])
    assert stored["started_at"] is None
    assert stored["heartbeat_at"] is None
