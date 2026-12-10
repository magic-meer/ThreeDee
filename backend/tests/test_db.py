"""Tests for SQLite pragmas, schema migrations, constraints, and cascades."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import delete, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.core.config import Settings, repo_root
from backend.app.db import (
    Artifact,
    Base,
    Comparison,
    Dataset,
    Metric,
    Project,
    Run,
    build_engine,
    make_session_factory,
    resolve_database_url,
    session_scope,
)

REPO = repo_root()


def database_url(tmp_path: Path) -> str:
    return f"sqlite:///{(tmp_path / 'metadata.db').as_posix()}"


def upgrade_schema(url: str) -> None:
    config = Config(str(REPO / "alembic.ini"))
    config.set_main_option("script_location", str(REPO / "backend" / "migrations"))
    config.set_main_option("sqlalchemy.url", url)
    config.attributes["configure_logger"] = False
    command.upgrade(config, "head")


@pytest.fixture()
def session(tmp_path: Path) -> Session:
    url = database_url(tmp_path)
    upgrade_schema(url)
    engine = build_engine(database_url=url)
    factory = make_session_factory(engine)
    with session_scope(factory) as active:
        yield active
    engine.dispose()


def make_project() -> Project:
    return Project(id="project-1", name="Room scan", description="test project")


def make_dataset(project_id: str = "project-1") -> Dataset:
    return Dataset(
        id="dataset-1",
        project_id=project_id,
        name="clips",
        source_type="video",
        storage_path="uploads/dataset-1/original",
        status="uploaded",
    )


def make_run(project_id: str = "project-1", dataset_id: str = "dataset-1") -> Run:
    return Run(
        id="run-1",
        project_id=project_id,
        dataset_id=dataset_id,
        method="nerfacto",
        status="CREATED",
        config_json={"iterations": 1000},
    )


def seed_graph(session: Session) -> None:
    """Insert project, dataset, and run in dependency order (no ORM relationships)."""
    session.add(make_project())
    session.flush()
    session.add(make_dataset())
    session.flush()
    session.add(make_run())
    session.flush()


def test_sqlite_pragmas_are_enabled(tmp_path: Path) -> None:
    engine = build_engine(database_url=database_url(tmp_path))
    with engine.connect() as connection:
        assert connection.execute(text("PRAGMA foreign_keys")).scalar_one() == 1
        assert connection.execute(text("PRAGMA journal_mode")).scalar_one() == "wal"
        assert connection.execute(text("PRAGMA synchronous")).scalar_one() == 1
        assert connection.execute(text("PRAGMA busy_timeout")).scalar_one() == 30000
    engine.dispose()


def test_relative_sqlite_url_is_anchored_to_repo_root() -> None:
    settings = Settings(_env_file=None, database_url="sqlite:///./storage/test.db")
    resolved = resolve_database_url(settings)
    assert resolved == f"sqlite:///{(REPO / 'storage' / 'test.db').resolve().as_posix()}"


def test_migration_matches_models(tmp_path: Path) -> None:
    url = database_url(tmp_path)
    upgrade_schema(url)
    engine = build_engine(database_url=url)
    with engine.connect() as connection:
        context = MigrationContext.configure(connection)
        differences = compare_metadata(context, Base.metadata)
    engine.dispose()
    assert differences == []


def test_foreign_key_cascade_deletes_children(session: Session) -> None:
    seed_graph(session)
    session.add(
        Artifact(
            id="artifact-1",
            run_id="run-1",
            kind="render",
            relative_path="runs/run-1/renders/0001.png",
        )
    )
    session.add(Metric(id="metric-1", run_id="run-1", name="psnr", value=21.5))
    session.add(
        Comparison(
            id="comparison-1",
            project_id="project-1",
            title="Nerfacto vs Splatfacto",
            run_ids_json=["run-1"],
        )
    )
    session.flush()

    session.execute(delete(Project).where(Project.id == "project-1"))
    session.flush()

    for model in (Dataset, Run, Artifact, Metric, Comparison):
        assert session.execute(select(model)).scalars().all() == []


def test_foreign_keys_reject_orphans(session: Session) -> None:
    session.add(make_project())
    session.flush()
    session.add(make_dataset(project_id="missing-project"))
    with pytest.raises(IntegrityError):
        session.flush()
    session.rollback()


def test_run_status_check_constraint(session: Session) -> None:
    seed_graph(session)
    run = session.get(Run, "run-1")
    assert run is not None
    run.status = "NOT_A_STATE"
    with pytest.raises(IntegrityError):
        session.flush()
    session.rollback()


def test_defaults_and_json_round_trip(session: Session) -> None:
    seed_graph(session)

    stored = session.get(Run, "run-1")
    assert stored is not None
    assert stored.status == "CREATED"
    assert stored.config_json == {"iterations": 1000}
    assert stored.created_at is not None
    assert stored.worker_id is None

    project = session.get(Project, "project-1")
    assert project is not None
    assert project.created_at <= datetime.now(timezone.utc).replace(tzinfo=None)

    metric = Metric(
        id="metric-1",
        run_id="run-1",
        name="psnr",
        value=22.75,
        unit="dB",
        split="val",
        metadata_json={"measured": True},
    )
    session.add(metric)
    session.flush()
    assert session.get(Metric, "metric-1").metadata_json == {"measured": True}
