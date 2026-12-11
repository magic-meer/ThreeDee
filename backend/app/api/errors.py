"""Consistent JSON error envelopes for the HTTP API."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.app.core.logging import get_logger
from backend.app.core.paths import UnsafePathError
from backend.app.services.datasets import DatasetError
from backend.app.services.projects import ProjectNotFoundError

logger = get_logger(__name__)

_STATUS_CODES = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    413: "payload_too_large",
    415: "unsupported_media_type",
    422: "validation_error",
    429: "rate_limited",
    500: "internal_error",
    502: "bad_gateway",
    503: "service_unavailable",
    507: "insufficient_storage",
}


class ErrorBody(BaseModel):
    """Machine-readable error payload."""

    code: str
    message: str
    details: list[Any] | None = None


class ErrorEnvelope(BaseModel):
    """Top-level error response returned by every failing endpoint."""

    error: ErrorBody


def error_response(
    status_code: int,
    code: str,
    message: str,
    *,
    details: list[Any] | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    """Build a JSON error response using the shared envelope."""
    envelope = ErrorEnvelope(error=ErrorBody(code=code, message=message, details=details))
    return JSONResponse(status_code=status_code, content=envelope.model_dump(), headers=headers)


def _http_code(status_code: int) -> str:
    return _STATUS_CODES.get(status_code, f"http_{status_code}")


async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Map framework HTTP errors into the shared envelope."""
    if isinstance(exc.detail, str):
        message = exc.detail
        details: list[Any] | None = None
    else:
        message = "Request failed"
        details = list(exc.detail) if isinstance(exc.detail, list) else [exc.detail]
    return error_response(
        exc.status_code,
        _http_code(exc.status_code),
        message,
        details=details,
        headers=exc.headers,
    )


async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return field-level request validation failures."""
    details = [
        {
            "location": list(error.get("loc", ())),
            "message": error.get("msg", ""),
            "type": error.get("type", ""),
        }
        for error in exc.errors()
    ]
    return error_response(422, "validation_error", "Request validation failed.", details=details)


async def unsafe_path_exception_handler(request: Request, exc: UnsafePathError) -> JSONResponse:
    """Return a client error for rejected storage paths."""
    logger.warning("Rejected unsafe path: %s", exc)
    return error_response(400, "unsafe_path", str(exc))


async def project_not_found_handler(
    request: Request, exc: ProjectNotFoundError
) -> JSONResponse:
    """Return 404 when a requested project does not exist."""
    return error_response(
        404,
        "not_found",
        "Project not found.",
        details=[{"project_id": exc.project_id}],
    )


async def dataset_error_handler(request: Request, exc: DatasetError) -> JSONResponse:
    """Map dataset domain failures to their declared status and error code."""
    return error_response(
        exc.status_code,
        exc.code,
        exc.message,
        details=exc.details,
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Log unexpected failures without leaking internals to the client."""
    logger.error("Unhandled API error", exc_info=exc)
    return error_response(500, "internal_error", "An unexpected error occurred.")


def register_exception_handlers(app: FastAPI) -> None:
    """Attach the API's JSON error handlers to `app`."""
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(UnsafePathError, unsafe_path_exception_handler)
    app.add_exception_handler(ProjectNotFoundError, project_not_found_handler)
    app.add_exception_handler(DatasetError, dataset_error_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)
