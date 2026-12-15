"""Kaggle remote-execution status endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.services.kaggle_executor import (
    kaggle_configured,
    kaggle_execution_enabled,
    kaggle_kernel_slug_prefix,
)

router = APIRouter(tags=["system"])


@router.get("/system/kaggle")
async def kaggle_status() -> dict:
    """Report Kaggle availability; never returns the API token."""
    configured, missing = kaggle_configured()
    return {
        "enabled": kaggle_execution_enabled(),
        "configured": configured,
        "missing": missing,
        "kernel_slug_prefix": kaggle_kernel_slug_prefix(),
    }
