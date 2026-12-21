"""Kaggle remote-execution driver.

Credentials come from the environment only and are never read into this module:
the official ``kaggle`` package authenticates itself from ``KAGGLE_USERNAME``
plus ``KAGGLE_API_TOKEN`` (a KGAT_ access token - the current Kaggle scheme) or
the legacy ``KAGGLE_KEY``. The package is imported lazily so the backend runs
without it.
"""

from __future__ import annotations

import enum
import json
import os
import re
import tempfile
import threading
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable

KAGGLE_USERNAME_ENV = "KAGGLE_USERNAME"
KAGGLE_API_TOKEN_ENV = "KAGGLE_API_TOKEN"
KAGGLE_KEY_ENV = "KAGGLE_KEY"
KAGGLE_EXECUTION_ENABLED_ENV = "KAGGLE_EXECUTION_ENABLED"
KAGGLE_KERNEL_SLUG_PREFIX_ENV = "KAGGLE_KERNEL_SLUG_PREFIX"
DEFAULT_KERNEL_SLUG_PREFIX = "threedee-remote"
DATASET_METADATA_FILE = "dataset-metadata.json"
KERNEL_METADATA_FILE = "kernel-metadata.json"
# Only these kernel output files matter; the rest is the kernel's working dir.
# Metadata is small and needed to import the run, so it is downloaded with the
# kernel result; heavy artifacts (the Gaussian PLY) stay remote until fetched.
KERNEL_OUTPUT_METADATA_PATTERN = r"(summary\.json|result_manifest\.json|eval_metrics\.json|.*\.log)$"
# On-demand fetches may also pull the heavy artifacts.
KERNEL_OUTPUT_PATTERN = r"(summary\.json|result_manifest\.json|eval_metrics\.json|.*\.ply|.*\.log)$"
KAGGLE_DOWNLOAD_ALL_ARTIFACTS_ENV = "KAGGLE_DOWNLOAD_ALL_ARTIFACTS"
# The Kaggle SDK's requests calls have no timeout; these bound them.
KAGGLE_API_TIMEOUT_ENV = "KAGGLE_API_TIMEOUT_SECONDS"
KAGGLE_TRANSFER_TIMEOUT_ENV = "KAGGLE_TRANSFER_TIMEOUT_SECONDS"
DEFAULT_API_TIMEOUT_SECONDS = 120.0
DEFAULT_TRANSFER_TIMEOUT_SECONDS = 1800.0

_SLUG_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_TRUTHY = {"1", "true", "yes", "on"}
# Kaggle reports camelCase, snake_case or enum values depending on the client.
_KERNEL_STATUSES = {
    "QUEUED": "QUEUED",
    "RUNNING": "RUNNING",
    "COMPLETE": "COMPLETE",
    "ERROR": "ERROR",
    "CANCELREQUESTED": "CANCELLED",
    "CANCELACKNOWLEDGED": "CANCELLED",
    "NEWSCRIPT": "QUEUED",
}
_KERNEL_STATUS_BY_VALUE = (
    "QUEUED",
    "RUNNING",
    "COMPLETE",
    "ERROR",
    "CANCEL_REQUESTED",
    "CANCEL_ACKNOWLEDGED",
    "NEW_SCRIPT",
)


class KaggleConfigError(RuntimeError):
    """Kaggle is not configured, or a path/metadata input is invalid."""


class KaggleTimeoutError(TimeoutError):
    """A Kaggle SDK call did not finish within its time budget."""


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def kaggle_username() -> str:
    return _env(KAGGLE_USERNAME_ENV)


def kaggle_kernel_slug_prefix() -> str:
    return _env(KAGGLE_KERNEL_SLUG_PREFIX_ENV) or DEFAULT_KERNEL_SLUG_PREFIX


def kaggle_execution_enabled() -> bool:
    """Opt-in flag; anything that is not a known truthy value stays disabled."""
    return _env(KAGGLE_EXECUTION_ENABLED_ENV).lower() in _TRUTHY


def kaggle_download_all_artifacts() -> bool:
    """Opt-in flag restoring the old behavior: download heavy artifacts too."""
    return _env(KAGGLE_DOWNLOAD_ALL_ARTIFACTS_ENV).lower() in _TRUTHY


def kernel_output_pattern() -> str:
    """Filter for an automatic kernel output download: metadata, or everything."""
    return KERNEL_OUTPUT_PATTERN if kaggle_download_all_artifacts() else KERNEL_OUTPUT_METADATA_PATTERN


def _positive_seconds_env(name: str, default: float) -> float:
    raw = _env(name)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def kaggle_api_timeout() -> float:
    """Bound for quick calls (status, push, auth, quota); seconds."""
    return _positive_seconds_env(KAGGLE_API_TIMEOUT_ENV, DEFAULT_API_TIMEOUT_SECONDS)


def kaggle_transfer_timeout() -> float:
    """Bound for dataset uploads and kernel output downloads; seconds."""
    return _positive_seconds_env(KAGGLE_TRANSFER_TIMEOUT_ENV, DEFAULT_TRANSFER_TIMEOUT_SECONDS)


def kaggle_configured() -> tuple[bool, list[str]]:
    """Return (configured, missing variable names); never returns the token."""
    missing = [KAGGLE_USERNAME_ENV] if not _env(KAGGLE_USERNAME_ENV) else []
    # KGAT_ access tokens must be KAGGLE_API_TOKEN; KAGGLE_KEY is the legacy 32-hex key.
    if not (_env(KAGGLE_API_TOKEN_ENV) or _env(KAGGLE_KEY_ENV)):
        missing.append(KAGGLE_API_TOKEN_ENV)
    return (not missing, missing)


def _kernel_status_name(raw: Any) -> str:
    if isinstance(raw, enum.Enum):
        raw = raw.name
    elif isinstance(raw, int) and not isinstance(raw, bool):
        raw = _KERNEL_STATUS_BY_VALUE[raw] if 0 <= raw < len(_KERNEL_STATUS_BY_VALUE) else str(raw)
    name = str(raw).strip().upper()
    key = re.sub(r"[^A-Z]", "", name)
    return _KERNEL_STATUSES.get(key, name.replace(" ", "_"))


def _write_json_atomic(path: Path, data: dict) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
            handle.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _is_unauthorized(exc: BaseException) -> bool:
    response = getattr(exc, "response", None)
    return getattr(response, "status_code", None) == 401


def _short_error(exc: BaseException) -> str:
    """One-line error that can never carry a credential."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    message = str(exc).strip()
    message = message.splitlines()[0][:160] if message else ""
    for token in (_env(KAGGLE_API_TOKEN_ENV), _env(KAGGLE_KEY_ENV)):
        if token:
            message = message.replace(token, "[redacted]")
    detail = f"{type(exc).__name__} (HTTP {status})" if status else type(exc).__name__
    return f"{detail}: {message}" if message else detail


def _call_with_timeout(func: Callable[..., Any], *args: Any, timeout: float, **kwargs: Any) -> Any:
    """Run ``func`` in a daemon thread and give up after ``timeout`` seconds.

    A blocked thread cannot be interrupted from outside: on timeout it is
    abandoned - daemon, so it never keeps the process alive - and whatever it
    eventually returns is discarded. Callers must not hold a lock across this.
    """
    outcome: dict[str, Any] = {}

    def call() -> None:
        try:
            outcome["value"] = func(*args, **kwargs)
        except BaseException as exc:  # re-raised on the caller's thread
            outcome["error"] = exc

    thread = threading.Thread(target=call, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        name = getattr(func, "__name__", type(func).__name__)
        raise KaggleTimeoutError(f"{name} exceeded the {timeout:g}s timeout")
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")


def _seconds(value: Any) -> int | None:
    """Whole seconds from a timedelta (or a plain number); None when absent."""
    if isinstance(value, timedelta):
        return int(value.total_seconds())
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(value)
    return None


class KaggleClient:
    """Thin wrapper over the official ``KaggleApi`` (no shell, no stored token)."""

    def __init__(self, api: Any | None = None) -> None:
        self._api = api
        self._quota: Any = None
        self._quota_loaded = False

    def _client(self) -> Any:
        if self._api is None:
            try:
                from kaggle.api.kaggle_api_extended import KaggleApi
            except ImportError as exc:
                raise KaggleConfigError(
                    "The kaggle package is not installed; install it to drive Kaggle"
                ) from exc
            api = KaggleApi()
            # Token introspection is a network call too: bound it like the rest.
            _call_with_timeout(api.authenticate, timeout=kaggle_api_timeout())
            self._api = api
        return self._api

    def _quota_response(self) -> Any:
        """The weekly accelerator quota; memoized so verify+quota share one call."""
        if not self._quota_loaded:
            self._quota = _call_with_timeout(
                self._client().quota_view, timeout=kaggle_api_timeout()
            )
            self._quota_loaded = True
        return self._quota

    def verify_credentials(self) -> tuple[bool, str | None]:
        """Cheap authenticated call: (True, None) or (False, short error)."""
        try:
            self._quota_response()
        except Exception as exc:
            return False, _short_error(exc)
        return True, None

    def get_gpu_quota(self) -> dict[str, int | None]:
        """Weekly GPU quota in seconds; fields Kaggle does not report stay None."""
        try:
            gpu = getattr(self._quota_response(), "gpu_quota", None)
        except Exception:
            gpu = None
        used = _seconds(getattr(gpu, "time_used", None))
        allowed = _seconds(getattr(gpu, "total_time_allowed", None))
        remaining = allowed - used if used is not None and allowed is not None else None
        return {
            "used_seconds": used,
            "allowed_seconds": allowed,
            "remaining_seconds": remaining,
        }

    def ensure_dataset(self, slug: str, files_dir: str | Path) -> str:
        """Write dataset metadata and upload the folder; returns owner/slug."""
        folder = Path(files_dir)
        if not folder.is_dir():
            raise KaggleConfigError(f"Dataset folder does not exist: {folder}")
        if not _SLUG_PATTERN.fullmatch(slug):
            raise KaggleConfigError(f"Invalid Kaggle dataset slug: {slug!r}")
        username = kaggle_username()
        if not username:
            raise KaggleConfigError(f"{KAGGLE_USERNAME_ENV} is not set")
        ref = f"{username}/{slug}"
        _write_json_atomic(
            folder / DATASET_METADATA_FILE,
            {
                "title": slug,
                "id": ref,
                "licenses": [{"name": "CC0-1.0"}],
            },
        )
        api = self._client()
        try:
            _call_with_timeout(
                api.dataset_create_version,
                folder=str(folder),
                version_notes="threedee remote",
                timeout=kaggle_transfer_timeout(),
            )
        except Exception as first:
            # First upload: the dataset does not exist on Kaggle yet. If the
            # create also fails, that error surfaces instead of being hidden.
            try:
                _call_with_timeout(
                    api.dataset_create_new,
                    folder=str(folder),
                    public=False,
                    timeout=kaggle_transfer_timeout(),
                )
            except Exception as second:
                if _is_unauthorized(second) or _is_unauthorized(first):
                    raise KaggleConfigError(
                        "Kaggle rejected the credentials (401 Unauthorized) while uploading the "
                        f"dataset. A KGAT_ access token must be in {KAGGLE_API_TOKEN_ENV} (not "
                        f"{KAGGLE_KEY_ENV}, which is only for legacy 32-hex API keys)."
                    ) from second
                raise
        return ref

    def dataset_status(self, dataset_ref: str) -> str:
        """Normalized (lowercase) processing status of a dataset version.

        Kaggle processes an uploaded version asynchronously (``processing``,
        ``ready``, ``error``...); a kernel that mounts it must wait for ``ready``.
        """
        if not isinstance(dataset_ref, str) or not dataset_ref.strip():
            raise KaggleConfigError("A dataset reference is required")
        status = _call_with_timeout(
            self._client().dataset_status, dataset_ref.strip(), timeout=kaggle_api_timeout()
        )
        return str(status or "").strip().lower()

    def push_kernel(self, kernel_dir: str | Path) -> str:
        """Force GPU+internet in kernel-metadata.json and push the kernel."""
        folder = Path(kernel_dir)
        meta_path = folder / KERNEL_METADATA_FILE
        if not meta_path.is_file():
            raise KaggleConfigError(f"Missing {KERNEL_METADATA_FILE} in {folder}")
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise KaggleConfigError(f"{meta_path} is not valid JSON") from exc
        if not isinstance(meta, dict):
            raise KaggleConfigError(f"{meta_path} must be a JSON object")
        kernel_ref = meta.get("id")
        if not isinstance(kernel_ref, str) or not kernel_ref.strip():
            raise KaggleConfigError(f"{meta_path} must contain a kernel id")
        meta["enable_gpu"] = True
        meta["enable_internet"] = True
        _write_json_atomic(meta_path, meta)
        _call_with_timeout(
            self._client().kernels_push, str(folder), timeout=kaggle_api_timeout()
        )
        return kernel_ref.strip()

    def get_kernel_status(self, kernel_ref: str) -> dict[str, str | None]:
        """Normalized status plus Kaggle's failure message, when it has one."""
        if not isinstance(kernel_ref, str) or not kernel_ref.strip():
            raise KaggleConfigError("A kernel reference is required")
        response = _call_with_timeout(
            self._client().kernels_status, kernel_ref, timeout=kaggle_api_timeout()
        )
        failure = getattr(response, "failure_message", None)
        return {
            "status": _kernel_status_name(getattr(response, "status", response)),
            "failure": failure if isinstance(failure, str) and failure else None,
        }

    def download_kernel_output(
        self,
        kernel_ref: str,
        dest_dir: str | Path,
        file_pattern: str | None = None,
        force: bool = True,
    ) -> list[str]:
        """Download a kernel's output files; returns the files now on disk.

        ``force=False`` reuses a partial download: the SDK skips files that are
        already on disk with their full size, so a retry only fetches what is
        missing instead of starting the whole transfer over.
        """
        if not isinstance(kernel_ref, str) or not kernel_ref.strip():
            raise KaggleConfigError("A kernel reference is required")
        target = Path(dest_dir)
        target.mkdir(parents=True, exist_ok=True)
        # Kaggle saves the whole kernel working dir (venv, data) as output; pull
        # only the result files so the download stays small and fast.
        _call_with_timeout(
            self._client().kernels_output,
            kernel_ref,
            str(target),
            file_pattern=file_pattern or KERNEL_OUTPUT_PATTERN,
            force=force,
            quiet=True,
            # The output lists tens of thousands of files; the SDK default of
            # 20 per page makes even the filtered listing take hours.
            page_size=200,
            timeout=kaggle_transfer_timeout(),
        )
        return sorted(str(path) for path in target.rglob("*") if path.is_file())
