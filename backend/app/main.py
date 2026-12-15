"""FastAPI application for the 3D Scene Reconstruction platform."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes import (
    comparisons,
    datasets,
    health,
    kaggle,
    projects,
    runs,
    system,
)
from backend.app.api.websocket import router as websocket_router
from backend.app.db.session import init_db

app = FastAPI(title="Scene Reconstruction API", version="0.1.0")


@app.on_event("startup")
def _startup() -> None:
    """Initialize the database (engine, WAL, foreign keys, tables)."""
    init_db()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix="/api/v1")
app.include_router(system.router, prefix="/api/v1")
app.include_router(kaggle.router, prefix="/api/v1")
app.include_router(projects.router, prefix="/api/v1")
app.include_router(datasets.router, prefix="/api/v1")
app.include_router(runs.router, prefix="/api/v1")
app.include_router(comparisons.router, prefix="/api/v1")
app.include_router(websocket_router, prefix="/api/v1")


@app.get("/")
async def root() -> dict[str, str]:
    return {"service": "scene-reconstruction-api", "version": "0.1.0"}
