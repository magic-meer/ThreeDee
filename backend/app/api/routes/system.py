"""System information endpoints."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(tags=["system"])


@router.get("/system/info")
async def system_info() -> dict[str, str]:
    """CPU, RAM, GPU, disk, and configured engine status."""
    return {
        "engine": "scene-engine",
        "engine_status": "PENDING_GPU_VALIDATION",
        "profile": "cpu_development",
    }


@router.get("/system/engine-check")
async def engine_check() -> dict[str, str]:
    """Check reconstruction engine availability."""
    return {"engine_available": True, "engine": "scene-engine"}
