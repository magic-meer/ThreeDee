"""Typed application settings resolved from environment variables and `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def repo_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Application and worker settings.

    Relative paths are resolved against the repository root, never the process
    working directory, so the API and worker behave the same from any shell.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    storage_root: Path = Path("./storage")
    datasets_root: Path = Path("./datasets")
    engine_dir: Path = Path("./engine")

    database_url: str = "sqlite:///./storage/scene_reconstruction.db"

    engine_python: str | None = None
    engine_executable: str | None = None
    engine_profile: Literal["cpu_development", "local_gpu", "external_engine"] = "cpu_development"
    allow_uv_engine_fallback: bool = True

    api_host: str = "127.0.0.1"
    api_port: int = 8000
    log_level: str = "INFO"

    max_upload_mb: int = 2048
    max_images_per_dataset: int = 500

    @model_validator(mode="after")
    def _resolve_relative_paths(self) -> "Settings":
        base = repo_root()
        for field in ("storage_root", "datasets_root", "engine_dir"):
            value: Path = getattr(self, field).expanduser()
            if not value.is_absolute():
                value = base / value
            setattr(self, field, value.resolve())
        if self.engine_executable:
            executable = Path(self.engine_executable).expanduser()
            if not executable.is_absolute():
                executable = base / executable
            self.engine_executable = str(executable.resolve())
        self.log_level = self.log_level.upper()
        return self

    @property
    def uploads_root(self) -> Path:
        return self.storage_root / "uploads"

    @property
    def runs_root(self) -> Path:
        return self.storage_root / "runs"

    @property
    def exports_root(self) -> Path:
        return self.storage_root / "exports"

    @property
    def logs_root(self) -> Path:
        return self.storage_root / "logs"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached settings instance."""
    return Settings()
