"""Tests for the shared JSON error envelope."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.core.paths import UnsafePathError
from backend.app.main import create_app


def make_app(tmp_path: Path) -> FastAPI:
    app = create_app(Settings(database_url=f"sqlite:///{(tmp_path / 'api.db').as_posix()}"))

    @app.get("/api/v1/_test/validate")
    def _validate(value: int) -> dict[str, int]:
        return {"value": value}

    @app.get("/api/v1/_test/conflict")
    def _conflict() -> None:
        raise HTTPException(status_code=409, detail="Project already exists")

    @app.get("/api/v1/_test/unsafe")
    def _unsafe() -> None:
        raise UnsafePathError("Path escapes storage root")

    @app.get("/api/v1/_test/boom")
    def _boom() -> None:
        raise RuntimeError("secret detail")

    return app


def error_body(response: object) -> dict[str, object]:
    payload = response.json()  # type: ignore[attr-defined]
    assert set(payload) == {"error"}
    return payload["error"]


def test_unknown_route_returns_not_found_envelope(tmp_path: Path) -> None:
    with TestClient(make_app(tmp_path)) as client:
        response = client.get("/api/v1/does-not-exist")

    assert response.status_code == 404
    error = error_body(response)
    assert error["code"] == "not_found"
    assert error["message"] == "Not Found"


def test_wrong_method_returns_method_not_allowed_envelope(tmp_path: Path) -> None:
    with TestClient(make_app(tmp_path)) as client:
        response = client.post("/api/v1/health")

    assert response.status_code == 405
    assert response.headers["allow"] == "GET"
    assert error_body(response)["code"] == "method_not_allowed"


def test_validation_error_returns_field_details(tmp_path: Path) -> None:
    with TestClient(make_app(tmp_path)) as client:
        response = client.get("/api/v1/_test/validate", params={"value": "abc"})

    assert response.status_code == 422
    error = error_body(response)
    assert error["code"] == "validation_error"
    assert error["details"][0]["location"] == ["query", "value"]
    assert error["details"][0]["type"] == "int_parsing"


def test_http_exception_detail_is_preserved(tmp_path: Path) -> None:
    with TestClient(make_app(tmp_path)) as client:
        response = client.get("/api/v1/_test/conflict")

    assert response.status_code == 409
    error = error_body(response)
    assert error["code"] == "conflict"
    assert error["message"] == "Project already exists"


def test_unsafe_path_returns_client_error(tmp_path: Path) -> None:
    with TestClient(make_app(tmp_path)) as client:
        response = client.get("/api/v1/_test/unsafe")

    assert response.status_code == 400
    error = error_body(response)
    assert error["code"] == "unsafe_path"
    assert "Path escapes storage root" in error["message"]


def test_unhandled_exception_is_logged_without_leaking_details(tmp_path: Path) -> None:
    with TestClient(make_app(tmp_path), raise_server_exceptions=False) as client:
        response = client.get("/api/v1/_test/boom")

    assert response.status_code == 500
    assert "secret detail" not in response.text
    error = error_body(response)
    assert error["code"] == "internal_error"
    assert error["message"] == "An unexpected error occurred."
