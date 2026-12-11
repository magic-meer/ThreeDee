"""Top-level versioned API router."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.api.routes import datasets, health, projects

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(health.router)
api_router.include_router(projects.router)
api_router.include_router(datasets.router)
