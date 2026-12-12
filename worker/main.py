"""Worker entry point: polls/claims jobs and dispatches to the engine."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    # Allow ``python worker/main.py`` as well as ``python -m worker.main``.
    sys.path.insert(0, str(ROOT))

from backend.app.db.session import init_db
from worker.executor import JobExecutor
from worker.queue import JobQueue

POLL_INTERVAL = 2.0
HEARTBEAT_INTERVAL = 15.0
STALE_SECONDS = 300.0


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _atomic_write_json(path: str | Path, data: Any) -> None:
    """Write JSON to ``path`` atomically via a temp file + ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, target)


def _manifest_path(output_dir: str) -> str:
    return str(Path(output_dir) / "result_manifest.json")


def _storage_root() -> Path:
    root = Path(os.environ.get("STORAGE_ROOT", "./storage"))
    return root if root.is_absolute() else (ROOT / root)


def _run_paths(run: dict[str, Any]) -> dict[str, str]:
    """Resolve the run's filesystem paths, filling gaps left by the backend.

    The API may create a Run row without paths; the storage layout from the
    spec (``storage/runs/{run_id}/...``) is derived from ``STORAGE_ROOT``.
    """
    output_dir = run.get("output_path") or str(_storage_root() / "runs" / run["id"])
    return {
        "output_path": output_dir,
        "job_spec_path": run.get("job_spec_path") or str(Path(output_dir) / "job.json"),
        "result_manifest_path": run.get("result_manifest_path") or _manifest_path(output_dir),
        "log_path": run.get("log_path") or str(Path(output_dir) / "logs" / "run.log"),
    }


def _read_json(path: str | None) -> Any | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _run_status(manifest: Any | None, returncode: int, cancelled: bool) -> str:
    if cancelled:
        return "CANCELLED"
    if not isinstance(manifest, dict):
        # Missing or malformed manifest: an exit code of zero is not enough.
        return "FAILED"
    status = str(manifest.get("status") or "").lower()
    if status == "cancelled":
        return "CANCELLED"
    if status == "pending_gpu_validation":
        return "PENDING_GPU_VALIDATION"
    if status == "completed":
        # A stale manifest must not mask a failed engine.
        return "COMPLETED" if returncode == 0 else "FAILED"
    return "FAILED"


class Worker:
    def __init__(self, queue: JobQueue, executor: JobExecutor, poll_interval: float = POLL_INTERVAL):
        self.queue = queue
        self.executor = executor
        self.poll_interval = poll_interval
        self._stop = False
        self._current_run: dict[str, Any] | None = None
        self._last_heartbeat = 0.0
        self._started_monotonic = 0.0

    def _signal_stop(self, signum=None, frame=None) -> None:
        self._stop = True

    def _cancel_check(self) -> bool:
        """Polled by the subprocess runner while the engine runs.

        Heartbeats the current run periodically and returns True when the run has
        been cancelled (or the worker itself is stopping), which terminates the
        subprocess.
        """
        if self._current_run is None:
            return bool(self._stop)
        now = time.monotonic()
        if now - self._last_heartbeat >= HEARTBEAT_INTERVAL:
            # Factual progress only: active stage plus elapsed time; the engine
            # does not expose step counts through the CLI yet.
            progress = {
                "stage": "training",
                "elapsed_seconds": round(now - self._started_monotonic, 1),
            }
            self.queue.heartbeat(self._current_run["id"], progress)
            self._last_heartbeat = now
        if self._stop:
            return True
        run = self.queue.get_run(self._current_run["id"])
        if run is None:
            return True
        return run.get("status") == "CANCELLING"

    def _claim(self) -> dict[str, Any] | None:
        run = self.queue.claim_next()
        if run is None:
            return None
        self._current_run = run
        self._last_heartbeat = time.monotonic()
        self._started_monotonic = self._last_heartbeat
        print(f"[worker] claimed run {run['id']} ({run['method']})")
        paths = _run_paths(run)
        run.update(paths)
        # Persist resolved paths and move to TRAINING in one write.
        self.queue.release(run["id"], "TRAINING", **paths)
        return run

    def _dispatch(self, run: dict[str, Any]) -> dict[str, Any]:
        """Write the job spec, launch the engine CLI, stream logs to the run log."""
        output_dir = run["output_path"]
        job_spec_path = run["job_spec_path"]
        log_path = run["log_path"]

        config: dict[str, Any] = {}
        if run.get("config_json"):
            try:
                config = json.loads(run["config_json"])
            except (ValueError, TypeError):
                config = {}

        dataset_path = config.get("dataset_path") or self.queue.dataset_path(run["dataset_id"])
        if not dataset_path:
            raise ValueError(
                f"run {run['id']} has no dataset_path in config and dataset "
                f"{run['dataset_id']} has no storage_path"
            )

        job_spec = {
            "schema_version": "1.0",
            "job_id": run["id"],
            "project_id": run["project_id"],
            "dataset_id": run["dataset_id"],
            "method": run["method"],
            "dataset_path": dataset_path,
            "output_dir": output_dir,
            "config": config,
            "device_policy": config.get("device_policy") or os.environ.get("ENGINE_PROFILE", "cpu_development"),
            "created_at": _iso(_now()),
        }
        _atomic_write_json(job_spec_path, job_spec)

        # Engine invocation is CLI-only; the worker never imports engine modules.
        engine_exe = os.environ.get("ENGINE_EXECUTABLE", "./engine/.venv/bin/scene-engine")
        if not os.path.isabs(engine_exe):
            engine_exe = str((ROOT / engine_exe).resolve())
        engine_cmd = [engine_exe, "run", "--job", str(job_spec_path)]

        return self.executor.run_engine(
            engine_cmd,
            log_path=log_path,
            cancel_check=self._cancel_check,
        )

    def _complete(self, run: dict[str, Any], exec_result: dict[str, Any]) -> None:
        job_id = run["id"]

        if exec_result.get("_worker_error"):
            self.queue.release(
                job_id,
                "FAILED",
                error_json=json.dumps(
                    {
                        "code": "WORKER_ERROR",
                        "message": "worker raised while dispatching",
                        "traceback": exec_result["_worker_error"],
                        "retryable": True,
                    }
                ),
            )
            print(f"[worker] run {job_id} -> FAILED (worker error)")
            return

        output_dir = run["output_path"]
        manifest_path = run.get("result_manifest_path") or _manifest_path(output_dir)
        manifest = _read_json(manifest_path)

        status = _run_status(manifest, exec_result.get("returncode", 1), exec_result.get("cancelled", False))

        fields: dict[str, Any] = {"result_manifest_path": manifest_path}
        if isinstance(manifest, dict):
            fields["progress_json"] = json.dumps(
                {
                    "training_summary": manifest.get("training_summary"),
                    "metrics": manifest.get("metrics"),
                    "artifacts": manifest.get("artifacts"),
                    "warnings": manifest.get("warnings"),
                }
            )
        if exec_result.get("cancelled"):
            fields["error_json"] = json.dumps(
                {"code": "CANCELLED", "message": "Run cancelled by request", "retryable": True}
            )
        elif isinstance(manifest, dict) and manifest.get("failure"):
            fields["error_json"] = json.dumps(manifest["failure"])
        elif status == "PENDING_GPU_VALIDATION":
            fields["error_json"] = json.dumps(
                {
                    "code": "PENDING_GPU_VALIDATION",
                    "message": "GPU validation pending; the engine did not run on this host",
                    "retryable": True,
                }
            )
        elif status == "FAILED":
            tail = "\n".join((exec_result.get("stdout") or "").splitlines()[-40:])
            fields["error_json"] = json.dumps(
                {
                    "code": "ENGINE_EXIT",
                    "message": f"engine exited with code {exec_result.get('returncode')}",
                    "details": {"log_tail": tail} if tail else {},
                    "retryable": False,
                }
            )

        if self.queue.release(job_id, status, **fields):
            print(f"[worker] run {job_id} -> {status}")
        else:
            print(f"[worker] run {job_id} lease lost; {status} not written")

    def run_once(self) -> bool:
        """Claim and process a single job. Returns True if a job was processed."""
        # Finish cancels for unowned runs (e.g. a QUEUED run cancelled by the API).
        for r in self.queue.finalize_cancelling():
            print(f"[worker] run {r['id']} -> CANCELLED (no worker owned it)")
        run = self._claim()
        if run is None:
            return False

        exec_result: dict[str, Any] | None = None
        try:
            exec_result = self._dispatch(run)
        except Exception:
            traceback.print_exc()
            exec_result = {
                "returncode": 1,
                "stdout": "",
                "stderr": "",
                "cancelled": False,
                "_worker_error": traceback.format_exc(),
            }
        finally:
            self._current_run = None

        if exec_result.get("cancelled") and self._stop:
            stored = self.queue.get_run(run["id"])
            if stored is None or stored.get("status") != "CANCELLING":
                # Worker shutdown is not a user cancellation: requeue instead
                # of burning the run.
                self.queue.release(run["id"], "QUEUED")
                print(f"[worker] run {run['id']} re-queued (worker shutting down)")
                return True
        self._complete(run, exec_result)
        return True

    def recover(self) -> None:
        """Re-queue runs abandoned by a crashed worker (heartbeat expired)."""
        for r in self.queue.recover_stale(STALE_SECONDS):
            print(f"[worker] re-queued abandoned run {r['id']}")

    def run_forever(self) -> None:
        signal.signal(signal.SIGTERM, self._signal_stop)
        signal.signal(signal.SIGINT, self._signal_stop)

        # Recover jobs abandoned by a previous worker crash before polling.
        try:
            self.recover()
        except Exception:
            traceback.print_exc()

        while not self._stop:
            try:
                if not self.run_once():
                    time.sleep(self.poll_interval)
            except Exception:
                # A transient DB error must never kill the worker loop.
                traceback.print_exc()
                time.sleep(self.poll_interval)


def main() -> int:
    parser = argparse.ArgumentParser(description="Scene reconstruction worker")
    parser.add_argument("--once", action="store_true", help="Process one job and exit")
    parser.add_argument("--poll-interval", type=float, default=POLL_INTERVAL, help="Seconds between queue polls")
    args = parser.parse_args()

    init_db()

    queue = JobQueue()
    executor = JobExecutor()
    worker = Worker(queue, executor, poll_interval=args.poll_interval)

    print(f"Worker starting (worker={queue.worker_id}, once={args.once})")
    if args.once:
        worker.recover()
        processed = worker.run_once()
        print(f"Worker done (processed={processed})")
        return 0
    worker.run_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
