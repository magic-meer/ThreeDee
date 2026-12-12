"""SQLAlchemy database session management."""

from __future__ import annotations

import os

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from backend.app.db.models import Base

# The single source of truth for the SQLite file shared by the API and worker.
DEFAULT_DATABASE_URL = "sqlite:///./storage/scene_reconstruction.db"

_engine: Engine | None = None
_SessionLocal: sessionmaker | None = None


def resolve_database_url() -> str:
    """Return the database URL used by every process (API and worker)."""
    return os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)


def init_db(database_url: str | None = None) -> None:
    """Initialize the SQLite engine with WAL mode and foreign keys."""
    global _engine, _SessionLocal
    database_url = database_url or resolve_database_url()
    _engine = create_engine(database_url, connect_args={"check_same_thread": False})

    @event.listens_for(_engine, "connect")
    def _set_sqlite_pragmas(dbapi_connection, connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        # Wait for a competing writer instead of failing with "database is locked".
        cursor.execute("PRAGMA busy_timeout=5000")
        cursor.close()

    _SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(_engine)


def get_session() -> Session:
    """Get a new database session."""
    if _SessionLocal is None:
        init_db()
    return _SessionLocal()
