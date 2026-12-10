"""Health endpoint covering the API process and its metadata store."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Request, Response, status
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from backend.app.core.logging import get_logger

router = APIRouter(tags=["health"])
logger = get_logger(__name__)


class HealthChecks(BaseModel):
    """Individual health probes."""

    api: Literal["ok"] = "ok"
    database: Literal["ok", "error"]


class HealthResponse(BaseModel):
    """Response body for `GET /api/v1/health`."""

    status: Literal["ok", "degraded"]
    service: str
    version: str
    checks: HealthChecks


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": HealthResponse}},
)
def health(request: Request, response: Response) -> HealthResponse:
    """Report API liveness and database reachability."""
    database = "ok"
    engine = getattr(request.app.state, "db_engine", None)
    if engine is None:
        database = "error"
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    else:
        try:
            with engine.connect() as connection:
                connection.execute(text("SELECT 1"))
        except SQLAlchemyError as exc:
            logger.warning("Health database check failed: %s", exc)
            database = "error"
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(
        status="ok" if database == "ok" else "degraded",
        service=request.app.title,
        version=request.app.version,
        checks=HealthChecks(database=database),
    )
