"""Top-level versioned API router."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.api.routes import health

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(health.router)
