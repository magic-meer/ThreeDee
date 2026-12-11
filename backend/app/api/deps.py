"""Shared FastAPI dependencies."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from backend.app.db import session_scope


def get_session(request: Request) -> Iterator[Session]:
    """Yield a request-scoped session that commits on success."""
    factory = request.app.state.db_session_factory
    with session_scope(factory) as session:
        yield session


SessionDep = Annotated[Session, Depends(get_session)]
