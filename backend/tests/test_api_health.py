"""Tests for the versioned health endpoint."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.db import build_engine
from backend.app.main import SERVICE_TITLE, SERVICE_VERSION, create_app


def database_url(tmp_path: Path, name: str = "api.db") -> str:
    return f"sqlite:///{(tmp_path / name).as_posix()}"


def make_app(tmp_path: Path) -> FastAPI:
    return create_app(Settings(database_url=database_url(tmp_path)))


def test_health_reports_api_and_database(tmp_path: Path) -> None:
    with TestClient(make_app(tmp_path)) as client:
        response = client.get("/api/v1/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == SERVICE_TITLE
    assert body["version"] == SERVICE_VERSION
    assert body["checks"] == {"api": "ok", "database": "ok"}


def test_health_returns_503_when_database_is_unreachable(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    with TestClient(app) as client:
        app.state.db_engine.dispose()
        app.state.db_engine = build_engine(database_url=f"sqlite:///{tmp_path.as_posix()}")
        response = client.get("/api/v1/health")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["checks"] == {"api": "ok", "database": "error"}
