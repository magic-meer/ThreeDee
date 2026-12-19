"""Kaggle remote-execution status endpoint."""

from __future__ import annotations

import threading
import time

from fastapi import APIRouter

from backend.app.services.kaggle_executor import (
    KaggleClient,
    kaggle_configured,
    kaggle_execution_enabled,
    kaggle_kernel_slug_prefix,
)

router = APIRouter(tags=["system"])

MIN_GPU_SECONDS = 3600
STATUS_CACHE_TTL_SECONDS = 60.0

# One TTL entry shared by every request: (expires_at, verified, error, quota).
# A failed verification is not cached, so a corrected token is picked up at once.
_status_lock = threading.Lock()
_status_cache: tuple[float, bool, str | None, dict | None] | None = None


def _verified_status() -> tuple[bool, str | None, dict | None]:
    global _status_cache
    with _status_lock:
        now = time.monotonic()
        if _status_cache is not None and _status_cache[0] > now:
            return _status_cache[1:]
        client = KaggleClient()
        verified, error = client.verify_credentials()
        quota = client.get_gpu_quota() if verified else None
        _status_cache = (
            (now + STATUS_CACHE_TTL_SECONDS, verified, error, quota) if verified else None
        )
        return verified, error, quota


@router.get("/system/kaggle")
def kaggle_status() -> dict:
    """Report Kaggle availability and remaining GPU quota; never returns the token."""
    enabled = kaggle_execution_enabled()
    configured, missing = kaggle_configured()
    verified = False
    verification_error = None
    gpu_quota = None
    if configured:
        verified, verification_error, gpu_quota = _verified_status()
    remaining = gpu_quota.get("remaining_seconds") if gpu_quota else None
    return {
        "enabled": enabled,
        "configured": configured,
        "missing": missing,
        "kernel_slug_prefix": kaggle_kernel_slug_prefix(),
        "verified": verified,
        "verification_error": verification_error,
        "gpu_quota": gpu_quota,
        "can_dispatch": (
            enabled
            and configured
            and verified
            and remaining is not None
            and remaining >= MIN_GPU_SECONDS
        ),
        "min_gpu_seconds": MIN_GPU_SECONDS,
    }
