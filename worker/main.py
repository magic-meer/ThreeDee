"""Worker entry point: polls/claims jobs and dispatches to the engine."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
import tempfile
import threading
import time
import traceback
from datetime import datetime, timezone
from http.client import IncompleteRead
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    # Allow ``python worker/main.py`` as well as ``python -m worker.main``.
    sys.path.insert(0, str(ROOT))

from backend.app.db.session import init_db
from worker.executor import JobExecutor
from worker.kaggle_runner import (
    KaggleRunError,
    build_bundle,
    build_kernel_dir,
    bundle_sha256,
    copy_output_bundle,
    dataset_ready_fallback,
    dataset_ready_timeout,
    dataset_slug,
    kaggle_config,
    persist_run_records,
    poll_seconds,
    read_dataset_cache,
    write_dataset_cache,
    write_failure_manifest,
)
from worker.queue import JobQueue

POLL_INTERVAL = 2.0
HEARTBEAT_INTERVAL = 15.0
STALE_SECONDS = 300.0
RECOVERY_INTERVAL_SECONDS = 120.0
# Kaggle processes an uploaded dataset version asynchronously; the kernel must
# not be pushed until it is mounted.
DATASET_READY_POLL_SECONDS = 10.0
DATASET_FAILED_STATUSES = {"error", "failed"}
# Transient Kaggle/network failures re-queue the run instead of failing it.
KAGGLE_MAX_ATTEMPTS = 3
# A completed kernel's output download is retried in place (same kernel ref):
# a broken transfer must never re-push the kernel and retrain.
KAGGLE_DOWNLOAD_ATTEMPTS = 3
DOWNLOAD_RETRY_BACKOFF_SECONDS = 5.0
KAGGLE_RETRY_CODE = "KAGGLE_NETWORK_RETRY"
LOW_REGISTRATION_CODE = "LOW_REGISTRATION"
KAGGLE_KERNEL_ERROR_CODE = "KAGGLE_KERNEL_ERROR"
TRANSIENT_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})

# tqdm line written by the Kaggle SDK while uploading, e.g.
# "45%|███ | 4.41M/9.37M [08:51<13:50, 6.27kB/s]".
_UPLOAD_PROGRESS_RE = re.compile(
    r"(?P<percent>\d{1,3})%\s*\|[^|]*\|\s*"
    r"(?P<uploaded>[^\s/]+)/(?P<total>[^\s\]]+)\s*"
    r"\[(?P<elapsed>[^<\]]+)<(?P<eta>[^,\]]+),\s*(?P<speed>[^\]]+?)\s*\]"
)
# Upload trouble the SDK reports on stderr: retries, failed uploads, broken connections.
_UPLOAD_RETRY_RE = re.compile(r"retry|retrying|failed|connection", re.IGNORECASE)


class _UploadProgressTee:
    """Forward stderr while the Kaggle SDK uploads, parsing tqdm and retry lines.

    tqdm redraws its bar with ``\\r`` and the SDK prints errors with ``\\n``, so
    both split lines. Only what the SDK actually printed is reported: an
    unparsed line yields no progress fields.
    """

    _MAX_BUFFER = 4096

    def __init__(self, stream: Any, on_progress: Callable[[dict[str, Any]], None]) -> None:
        self._stream = stream
        self._on_progress = on_progress
        self._buffer = ""
        self.retries = 0
        self.last_retry_message: str | None = None

    def write(self, text: str) -> int:
        written = self._stream.write(text)
        self._buffer += text
        lines = re.split(r"[\r\n]", self._buffer)
        # Keep only an unterminated tail, capped so a bar without newlines cannot grow forever.
        self._buffer = lines.pop()[-self._MAX_BUFFER :]
        for line in lines:
            self._handle(line)
        return written

    def _handle(self, line: str) -> None:
        line = line.strip()
        if not line:
            return
        match = _UPLOAD_PROGRESS_RE.search(line)
        if match is not None:
            self._on_progress(
                {
                    "percent": int(match.group("percent")),
                    "uploaded": match.group("uploaded"),
                    "total": match.group("total"),
                    "speed": match.group("speed"),
                    "eta": match.group("eta"),
                }
            )
            return
        if _UPLOAD_RETRY_RE.search(line):
            self.retries += 1
            self.last_retry_message = line[:300]
            self._on_progress({"retry": self.retries, "retry_message": self.last_retry_message})

    def flush(self) -> None:
        self._stream.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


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


def _append_log(path: str | None, message: str) -> None:
    """Append one line to the run log, creating parent directories as needed."""
    if not path:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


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


def _summary_failure(directory: str | Path) -> dict[str, Any] | None:
    """The driver's structured failure from a downloaded summary.json, if any."""
    summary = _read_json(str(Path(directory) / "summary.json"))
    if not isinstance(summary, dict):
        return None
    failure = summary.get("failure")
    if not isinstance(failure, dict):
        return None
    if not isinstance(failure.get("code"), str) or not isinstance(failure.get("message"), str):
        return None
    return failure


def _kaggle_max_attempts() -> int:
    raw = os.environ.get("KAGGLE_MAX_ATTEMPTS", "").strip()
    try:
        value = int(raw) if raw else KAGGLE_MAX_ATTEMPTS
    except ValueError:
        value = KAGGLE_MAX_ATTEMPTS
    return max(1, value)


def _kaggle_download_attempts() -> int:
    raw = os.environ.get("KAGGLE_DOWNLOAD_ATTEMPTS", "").strip()
    try:
        value = int(raw) if raw else KAGGLE_DOWNLOAD_ATTEMPTS
    except ValueError:
        value = KAGGLE_DOWNLOAD_ATTEMPTS
    return max(1, value)


def _progress(run: dict[str, Any]) -> dict[str, Any]:
    try:
        progress = json.loads(run.get("progress_json") or "{}")
    except (TypeError, ValueError):
        return {}
    return progress if isinstance(progress, dict) else {}


def _transient_kaggle_error(exc: BaseException) -> str | None:
    """Describe ``exc`` when it is a retryable Kaggle network failure.

    ``requests`` is imported lazily: the worker still runs without it, it just
    cannot classify any exception as transient.
    """
    if isinstance(exc, TimeoutError):
        # KaggleTimeoutError: our own bound, since the SDK has no timeout.
        return "timeout"
    try:
        import requests
    except ImportError:
        return None
    if isinstance(exc, requests.exceptions.Timeout):
        return "timeout"
    if isinstance(exc, requests.exceptions.ConnectionError):
        return "connection error"
    if isinstance(exc, requests.exceptions.HTTPError):
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in TRANSIENT_HTTP_STATUSES:
            return f"HTTP {status}"
    return None


def _transient_transfer_error(exc: BaseException) -> str | None:
    """Describe ``exc`` when it is a retryable broken transfer.

    A flaky connection mid-download raises these instead of a clean network
    error: the kernel is already done, so only the transfer is worth retrying.
    ``requests``/``urllib3`` are imported lazily like in the classifier above.
    """
    if isinstance(exc, IncompleteRead):
        return "incomplete read"
    try:
        import requests
        from urllib3.exceptions import ProtocolError
    except ImportError:
        return None
    if isinstance(
        exc,
        (requests.exceptions.ChunkedEncodingError, requests.exceptions.ContentDecodingError),
    ):
        return "chunked transfer error"
    if isinstance(exc, ProtocolError):
        return "protocol error"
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
    def __init__(
        self,
        queue: JobQueue,
        executor: JobExecutor,
        poll_interval: float = POLL_INTERVAL,
        kaggle_client: Any | None = None,
    ):
        self.queue = queue
        self.executor = executor
        self.poll_interval = poll_interval
        # Injected in tests; the real KaggleClient is created lazily on demand.
        self.kaggle_client = kaggle_client
        self._stop = False
        self._current_run: dict[str, Any] | None = None
        self._last_heartbeat = 0.0
        self._started_monotonic = 0.0
        self._last_progress: dict[str, Any] | None = None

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
            self._report(self._current_run, "training", self._started_monotonic)
            self._last_heartbeat = now
        if self._stop:
            return True
        run = self.queue.get_run(self._current_run["id"])
        if run is None:
            return True
        return run.get("status") == "CANCELLING"

    def _report(
        self,
        run: dict[str, Any],
        stage: str,
        started: float | None = None,
        **extra: Any,
    ) -> bool:
        """Persist factual progress: stage, elapsed time and known details.

        Never writes a percentage: the engine does not expose step counts.
        Returns False when this worker no longer owns the run.
        """
        # Carry earlier fields forward: the final report must keep the kernel ref
        # (the artifacts listing derives fetchable from it) and last-known facts.
        progress: dict[str, Any] = dict(self._last_progress or {})
        progress["stage"] = stage
        if started is not None:
            progress["elapsed_seconds"] = round(time.monotonic() - started, 1)
        progress.update(extra)
        self._last_progress = progress
        return self.queue.heartbeat(run["id"], progress)

    def _heartbeat_while(
        self,
        run: dict[str, Any],
        stage: str | None,
        func: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Run a blocking step, refreshing the lease at the heartbeat cadence.

        ``stage`` is reported while the step runs; ``None`` refreshes only the
        heartbeat timestamp, keeping the last reported stage untouched.
        """
        outcome: dict[str, Any] = {}

        def call() -> None:
            try:
                outcome["value"] = func(*args, **kwargs)
            except BaseException as exc:  # re-raised on this thread below
                outcome["error"] = exc

        thread = threading.Thread(target=call, daemon=True)
        thread.start()
        started = time.monotonic()
        while thread.is_alive():
            thread.join(timeout=HEARTBEAT_INTERVAL)
            if thread.is_alive():
                if stage is None:
                    self.queue.heartbeat(run["id"])
                else:
                    self._report(run, stage, started)
        if "error" in outcome:
            raise outcome["error"]
        return outcome.get("value")

    def _wait(self, run: dict[str, Any], progress: dict[str, Any], seconds: float) -> bool:
        """Sleep up to ``seconds``, refreshing the lease with the last known progress."""
        deadline = time.monotonic() + seconds
        while (remaining := deadline - time.monotonic()) > 0:
            time.sleep(min(HEARTBEAT_INTERVAL, remaining))
            if deadline - time.monotonic() > 0 and not self.queue.heartbeat(run["id"], progress):
                return False
        return True

    def _claim(self) -> dict[str, Any] | None:
        run = self.queue.claim_next()
        if run is None:
            return None
        self._current_run = run
        self._last_heartbeat = time.monotonic()
        self._started_monotonic = self._last_heartbeat
        self._last_progress = None
        print(f"[worker] claimed run {run['id']} ({run['method']})")
        paths = _run_paths(run)
        run.update(paths)
        # Persist resolved paths and move to TRAINING in one write. A re-queued
        # run starts clean: its previous retry/cancel error no longer applies.
        self.queue.release(run["id"], "TRAINING", error_json=None, **paths)
        return run

    def _dispatch(self, run: dict[str, Any]) -> dict[str, Any]:
        """Route the run to its execution target (local engine CLI or Kaggle)."""
        config = self._run_config(run)
        target = str(config.get("execution_target") or "local").strip().lower()
        if target == "kaggle":
            return self._run_kaggle(run, config)
        if target != "local":
            raise ValueError(f"run {run['id']} has unknown execution_target {target!r}")
        return self._dispatch_local(run, config)

    @staticmethod
    def _run_config(run: dict[str, Any]) -> dict[str, Any]:
        if not run.get("config_json"):
            return {}
        try:
            config = json.loads(run["config_json"])
        except (ValueError, TypeError):
            return {}
        return config if isinstance(config, dict) else {}

    @staticmethod
    def _kaggle_attempt(run: dict[str, Any]) -> int:
        value = _progress(run).get("kaggle_attempt", 0)
        return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0

    def _kaggle_retry_pending(self, run: dict[str, Any]) -> bool:
        return self._kaggle_attempt(run) + 1 < _kaggle_max_attempts()

    def _retry_kaggle_network(self, run: dict[str, Any], exc: BaseException) -> bool:
        """Re-queue a Kaggle run after a transient network failure.

        Returns True when the run was re-queued. The backoff is the worker poll
        interval: run_once returns False so run_forever sleeps before the run is
        claimable again.
        """
        reason = _transient_kaggle_error(exc)
        if reason is None or self._run_config(run).get("execution_target") != "kaggle":
            return False
        attempt = self._kaggle_attempt(run) + 1
        if attempt >= _kaggle_max_attempts():
            # Last attempt: report the underlying failure as before.
            return False
        progress = _progress(run)
        progress.update({"stage": "kaggle_retry", "kaggle_attempt": attempt, "retry_reason": reason})
        self.queue.release(
            run["id"],
            "QUEUED",
            error_json=json.dumps(
                {
                    "code": KAGGLE_RETRY_CODE,
                    "message": str(exc)[:1000] or reason,
                    "retryable": True,
                }
            ),
            progress_json=json.dumps(progress),
        )
        print(
            f"[worker] run {run['id']} re-queued "
            f"(Kaggle {reason}, attempt {attempt}/{_kaggle_max_attempts()})"
        )
        return True

    def _dispatch_local(self, run: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        """Write the job spec, launch the engine CLI, stream logs to the run log."""
        output_dir = run["output_path"]
        job_spec_path = run["job_spec_path"]
        log_path = run["log_path"]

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

        # The engine is opaque until it exits, so report only what is true: the
        # active stage and elapsed time. _cancel_check refreshes them meanwhile.
        self._report(run, "training", self._started_monotonic)
        result = self.executor.run_engine(
            engine_cmd,
            log_path=log_path,
            cancel_check=self._cancel_check,
        )
        if result.get("returncode") == 0 and not result.get("cancelled"):
            # The manifest is read and validated next; that is evaluation
            # reporting, not more training.
            self._report(run, "evaluating", self._started_monotonic)
        return result

    def _run_kaggle(self, run: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        """Execute the run on Kaggle: dataset -> kernel -> poll -> import output."""
        from backend.app.services.kaggle_executor import (
            KaggleClient,
            kaggle_configured,
            kaggle_kernel_slug_prefix,
            kaggle_username,
            kernel_output_pattern,
        )

        output_dir = Path(run["output_path"])
        manifest_path = Path(run.get("result_manifest_path") or _manifest_path(str(output_dir)))
        log_path = run["log_path"]

        def log(message: str) -> None:
            _append_log(log_path, f"[kaggle] {message}")
            print(f"[kaggle] run {run['id']}: {message}")

        def fail(
            code: str, message: str, details: dict[str, Any] | None = None
        ) -> dict[str, Any]:
            write_failure_manifest(
                manifest_path, run=run, code=code, message=message, details=details
            )
            log(f"{code}: {message}")
            return {"returncode": 1, "stdout": message, "stderr": "", "cancelled": False}

        import os

        if os.environ.get("KAGGLE_EXECUTION_ENABLED", "").strip().lower() not in {"1", "true", "yes", "on"}:
            return fail(
                "KAGGLE_EXECUTION_DISABLED",
                "Kaggle execution is disabled; set KAGGLE_EXECUTION_ENABLED=true to dispatch runs remotely",
            )
        configured, missing = kaggle_configured()
        if not configured:
            return fail(
                "KAGGLE_NOT_CONFIGURED",
                f"Kaggle credentials are not configured (missing {', '.join(missing)})",
            )

        dataset_path = config.get("dataset_path") or self.queue.dataset_path(run["dataset_id"])
        if not dataset_path:
            return fail(
                "KAGGLE_DATASET_MISSING",
                f"dataset {run['dataset_id']} has no storage_path and config has no dataset_path",
            )

        try:
            driver_config = kaggle_config(run, config)
        except KaggleRunError as exc:
            return fail(exc.code, str(exc))

        client = self.kaggle_client or KaggleClient()
        interval = poll_seconds()
        started = time.monotonic()

        with tempfile.TemporaryDirectory(prefix="threedee-kaggle-") as tmp:
            tmp_path = Path(tmp)
            bundle_dir = tmp_path / "dataset"
            kernel_dir = tmp_path / "kernel"
            download_dir = tmp_path / "output"
            try:
                self._report(run, "uploading_bundle", started)
                image_count = self._heartbeat_while(
                    run, "uploading_bundle", build_bundle, dataset_path, driver_config, bundle_dir
                )
                log(f"bundle: {image_count} image(s) + config.json from {dataset_path}")
                digest = bundle_sha256(bundle_dir)
                cached = read_dataset_cache(run["dataset_id"])
                if cached is not None and cached["sha256"] == digest:
                    # Same app dataset, same bytes: the remote version is current.
                    dataset_ref = cached["ref"]
                    log(f"dataset unchanged; reusing {dataset_ref}")
                else:
                    self._report(run, "uploading_dataset", started)
                    upload_state: dict[str, Any] = {"stage": "uploading_dataset"}

                    def on_upload_progress(fields: dict[str, Any]) -> None:
                        upload_state.update(fields)
                        upload_state["elapsed_seconds"] = round(time.monotonic() - started, 1)
                        self.queue.heartbeat(run["id"], dict(upload_state))

                    tee = _UploadProgressTee(sys.stderr, on_upload_progress)
                    original_stderr = sys.stderr
                    sys.stderr = tee
                    try:
                        dataset_ref = self._heartbeat_while(
                            run,
                            "uploading_dataset",
                            client.ensure_dataset,
                            dataset_slug(run["dataset_id"]),
                            bundle_dir,
                        )
                    finally:
                        sys.stderr = original_stderr
                    write_dataset_cache(run["dataset_id"], dataset_ref, digest)
                    log(f"dataset uploaded: {dataset_ref}")

                    # Kaggle processes a dataset version asynchronously; the kernel
                    # must not be pushed before it is mounted.
                    ready_deadline = time.monotonic() + dataset_ready_timeout()
                    while True:
                        try:
                            dataset_state = str(client.dataset_status(dataset_ref)).strip().lower() or "unknown"
                        except Exception as exc:  # e.g. 403: the token may not allow the status call
                            fallback = dataset_ready_fallback()
                            log(
                                f"dataset status unavailable ({type(exc).__name__}); "
                                f"waiting {fallback:.0f}s before pushing the kernel"
                            )
                            progress = {
                                "stage": "waiting_dataset_ready",
                                "dataset_status": "unavailable",
                                "detail": str(exc)[:200],
                                "elapsed_seconds": round(time.monotonic() - started, 1),
                            }
                            if not self._wait(run, progress, fallback):
                                return fail("LEASE_LOST", "lease lost while waiting for the dataset to be ready")
                            break
                        if dataset_state == "ready":
                            break
                        if dataset_state in DATASET_FAILED_STATUSES:
                            return fail(
                                "KAGGLE_DATASET_ERROR",
                                f"Kaggle dataset {dataset_ref} processing failed (status {dataset_state!r})",
                            )
                        if time.monotonic() >= ready_deadline:
                            return fail(
                                "KAGGLE_DATASET_NOT_READY",
                                f"Kaggle dataset {dataset_ref} was not ready after "
                                f"{dataset_ready_timeout():.0f}s (status {dataset_state!r})",
                            )
                        progress = {
                            "stage": "waiting_dataset_ready",
                            "dataset_status": dataset_state,
                            "elapsed_seconds": round(time.monotonic() - started, 1),
                        }
                        if not self._wait(run, progress, DATASET_READY_POLL_SECONDS):
                            return fail("LEASE_LOST", "lease lost while waiting for the dataset to be ready")
                    log(f"dataset ready: {dataset_ref}")
                kernel_ref = build_kernel_dir(
                    kernel_dir,
                    username=kaggle_username(),
                    kernel_prefix=kaggle_kernel_slug_prefix(),
                    run_id=run["id"],
                    dataset_ref=dataset_ref,
                )
                self._report(run, "pushing_kernel", started, kernel=kernel_ref)
                kernel_ref = (
                    self._heartbeat_while(run, "pushing_kernel", client.push_kernel, kernel_dir)
                    or kernel_ref
                )
                log(f"kernel pushed: {kernel_ref}")
            except KaggleRunError as exc:
                return fail(exc.code, str(exc))

            status = self._poll_kaggle(run, client, kernel_ref, interval, log)
            if status.get("status") == "CANCELLED":
                log("cancelled while polling; the remote kernel may still be running")
                return {"returncode": 1, "stdout": "", "stderr": "", "cancelled": True}

            kernel_error = status.get("status") == "ERROR"
            if not kernel_error:
                self._report(run, "downloading", started, kernel=kernel_ref)
            # Metadata only by default: the PLY is fetched on demand from the UI.
            output_pattern = kernel_output_pattern()
            attempts = _kaggle_download_attempts()
            files: list[str] = []
            download_error: BaseException | None = None
            for attempt in range(1, attempts + 1):
                if attempt > 1:
                    # Same kernel, same output: only the transfer is retried,
                    # never the push or the training behind it.
                    if kernel_error:
                        self.queue.heartbeat(run["id"])
                    else:
                        self._report(
                            run,
                            "downloading",
                            started,
                            kernel=kernel_ref,
                            download_attempt=attempt,
                        )
                    time.sleep(DOWNLOAD_RETRY_BACKOFF_SECONDS * (attempt - 1))
                try:
                    # On a kernel error the download only salvages the kernel's own
                    # failure manifest: keep the lease warm without claiming a stage.
                    files = self._heartbeat_while(
                        run,
                        None if kernel_error else "downloading",
                        client.download_kernel_output,
                        kernel_ref,
                        download_dir,
                        file_pattern=output_pattern,
                        # Retries reuse what already arrived: the SDK skips files
                        # that are on disk with their full size.
                        force=attempt == 1,
                    )
                    download_error = None
                    break
                except Exception as exc:
                    download_error = exc
                    if _transient_transfer_error(exc) is None:
                        break
                    if attempt < attempts:
                        log(
                            f"download attempt {attempt}/{attempts} failed "
                            f"({type(exc).__name__}); retrying"
                        )
            if download_error is None:
                log(f"downloaded {len(files)} output file(s)")
            else:
                exc = download_error
                if (
                    status.get("status") != "ERROR"
                    and _transient_kaggle_error(exc)
                    and self._kaggle_retry_pending(run)
                ):
                    raise exc  # transient network failure: run_once re-queues the run
                if status.get("status") == "ERROR":
                    return fail(
                        KAGGLE_KERNEL_ERROR_CODE,
                        status.get("failure") or "Kaggle kernel failed",
                        {"kernel": kernel_ref},
                    )
                return fail(
                    "KAGGLE_DOWNLOAD_FAILED",
                    f"could not download kernel output after {attempts} attempt(s): {exc}",
                    {
                        "kernel": kernel_ref,
                        "download_attempts": attempts,
                        "hint": (
                            "The kernel finished on Kaggle; its metadata can be "
                            "re-imported later with Check Kaggle (reconcile), and the "
                            "artifacts you need (e.g. the PLY) can be fetched from the "
                            "run's artifacts list in the UI."
                        ),
                    },
                )

            # The driver records its exact failure in summary.json; prefer it
            # over Kaggle's generic "kernel failed".
            kernel_failure = _summary_failure(download_dir) if kernel_error else None

            def kernel_failure_payload() -> dict[str, Any] | None:
                if kernel_failure is None:
                    return None
                code = (
                    LOW_REGISTRATION_CODE
                    if kernel_failure["code"] == LOW_REGISTRATION_CODE
                    else KAGGLE_KERNEL_ERROR_CODE
                )
                details: dict[str, Any] = {"kernel": kernel_ref}
                hint = kernel_failure.get("hint")
                if isinstance(hint, str) and hint:
                    details["hint"] = hint
                return {"code": code, "message": kernel_failure["message"], "details": details}

            def kernel_error_result() -> dict[str, Any]:
                payload = kernel_failure_payload()
                if payload is None:
                    return fail(
                        KAGGLE_KERNEL_ERROR_CODE,
                        status.get("failure") or "Kaggle kernel failed",
                        {"kernel": kernel_ref},
                    )
                return fail(payload["code"], payload["message"], payload["details"])

            manifest_file = download_dir / "result_manifest.json"
            if not manifest_file.is_file():
                if status.get("status") == "ERROR":
                    return kernel_error_result()
                return fail(
                    "KAGGLE_NO_OUTPUT",
                    "Kaggle kernel finished without result_manifest.json",
                    {"kernel": kernel_ref},
                )
            try:
                manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            except ValueError:
                return fail("KAGGLE_INVALID_OUTPUT", "result_manifest.json is not valid JSON")
            if not isinstance(manifest, dict):
                return fail("KAGGLE_INVALID_OUTPUT", "result_manifest.json is not a JSON object")

            manifest_status = str(manifest.get("status") or "").lower()
            if status.get("status") == "ERROR" and manifest_status != "failed":
                return kernel_error_result()

            self._report(run, "importing", started, kernel=kernel_ref)
            self._heartbeat_while(
                run, "importing", copy_output_bundle, download_dir, output_dir, manifest_path
            )
            warnings = persist_run_records(run["id"], manifest, output_dir)
            for warning in warnings:
                log(f"import warning: {warning}")
            log(f"output imported: manifest status={manifest_status or 'missing'}")
            payload = kernel_failure_payload() if kernel_error else None
            return {
                "returncode": 0 if manifest_status == "completed" else 1,
                "stdout": f"kaggle manifest status={manifest_status or 'missing'}",
                "stderr": "",
                "cancelled": False,
                "error_json": json.dumps(payload) if payload is not None else None,
            }

    def _poll_kaggle(
        self,
        run: dict[str, Any],
        client: Any,
        kernel_ref: str,
        interval: float,
        log: Callable[[str], None],
    ) -> dict[str, Any]:
        """Poll the kernel until it finishes, is cancelled, or the lease is lost."""
        started = time.monotonic()
        while True:
            if self._stop:
                return {"status": "CANCELLED"}
            stored = self.queue.get_run(run["id"])
            if stored is None or stored.get("status") == "CANCELLING":
                return {"status": "CANCELLED"}
            status = client.get_kernel_status(kernel_ref)
            name = str(status.get("status") or "")
            if name in ("COMPLETE", "ERROR", "CANCELLED"):
                # Terminal outcomes are reported through the run status; the
                # last known kernel stage stays in progress.
                return status
            stage = "kernel_queued" if name == "QUEUED" else "kernel_running"
            if not self._report(
                run, stage, started, kernel=kernel_ref, kernel_status=name
            ):
                # Another worker recovered the lease; stop without clobbering it.
                return {"status": "CANCELLED"}
            log(f"kernel {name or 'unknown'}; polling again in {interval:g}s")
            if not self._wait(run, self._last_progress or {}, interval):
                return {"status": "CANCELLED"}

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
        if isinstance(manifest, dict) and status == "COMPLETED":
            # Terminal stage goes out with the final progress so the UI shows
            # Completed instead of the last intermediate stage. Failed runs keep
            # the stage they reached; their outcome comes from the run status.
            self._report(
                run,
                "completed",
                self._started_monotonic,
                training_summary=manifest.get("training_summary"),
                metrics=manifest.get("metrics"),
                artifacts=manifest.get("artifacts"),
                warnings=manifest.get("warnings"),
            )
        if exec_result.get("cancelled"):
            fields["error_json"] = json.dumps(
                {"code": "CANCELLED", "message": "Run cancelled by request", "retryable": True}
            )
        elif exec_result.get("error_json"):
            # A Kaggle kernel error already resolved to the driver's own failure.
            fields["error_json"] = exec_result["error_json"]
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
        except Exception as exc:
            if self._retry_kaggle_network(run, exc):
                # Backoff: run_forever sleeps its poll interval before re-claiming.
                return False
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

        last_recovery = time.monotonic()
        while not self._stop:
            try:
                if time.monotonic() - last_recovery >= RECOVERY_INTERVAL_SECONDS:
                    # A worker killed mid-run leaves its run TRAINING forever;
                    # recovery must repeat, not only happen at startup.
                    self.recover()
                    last_recovery = time.monotonic()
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
