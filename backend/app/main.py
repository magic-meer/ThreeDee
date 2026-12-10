"""FastAPI application factory and ASGI entry point."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.app.api import api_router
from backend.app.api.errors import register_exception_handlers
from backend.app.core.config import Settings, get_settings
from backend.app.core.logging import configure_logging
from backend.app.db import build_engine, make_session_factory

SERVICE_TITLE = "3D Scene Reconstruction API"
SERVICE_VERSION = "0.1.0"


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
    app.include_router(api_router)
    register_exception_handlers(app)
    return app


app = create_app()
