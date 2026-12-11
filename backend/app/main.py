"""FastAPI application factory and ASGI entry point."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from starlette.responses import Response

from backend.app.api import api_router
from backend.app.api.errors import error_response, register_exception_handlers
from backend.app.core.config import Settings, get_settings
from backend.app.core.logging import configure_logging
from backend.app.db import build_engine, make_session_factory

SERVICE_TITLE = "3D Scene Reconstruction API"
SERVICE_VERSION = "0.1.0"
_UPLOAD_OVERHEAD_BYTES = 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Own the database engine for the process lifetime."""
    engine = build_engine(app.state.settings)
    app.state.db_engine = engine
    app.state.db_session_factory = make_session_factory(engine)
    try:
        yield
    finally:
        engine.dispose()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the API application with settings resolved once per process."""
    resolved = settings or get_settings()
    configure_logging(resolved.log_level)
    app = FastAPI(title=SERVICE_TITLE, version=SERVICE_VERSION, lifespan=lifespan)
    app.state.settings = resolved
    max_body_size = resolved.max_upload_mb * 1024 * 1024 + _UPLOAD_OVERHEAD_BYTES

    @app.middleware("http")
    async def enforce_request_body_limit(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                too_large = int(content_length) > max_body_size
            except ValueError:
                too_large = False
            if too_large:
                return error_response(
                    413,
                    "payload_too_large",
                    "Upload exceeds the configured size limit.",
                )
        return await call_next(request)

    app.include_router(api_router)
    register_exception_handlers(app)
    return app


app = create_app()
