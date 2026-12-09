"""SSH/Docker external-engine runner using non-shell argument lists."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scene_engine.contracts import FailureInfo, JobSpec, ResultManifest, atomic_write_json
from scene_engine.methods.base import PENDING_GPU_VALIDATION


@dataclass(frozen=True)
class ExternalEngineConfig:
    """Configuration for a remote GPU SSH or Docker execution target."""

    mode: str = "ssh"
    host: str | None = None
    user: str | None = None
    port: int | None = None
    remote_workdir: str = "."
    image: str | None = None
    workdir: str = "/workspace"
    command: str = "scene-engine"
    timeout: int = 3600


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _failed(job: JobSpec, message: str, *, pending: bool = False, details: dict[str, Any] | None = None) -> ResultManifest:
    return ResultManifest(
        job_id=job.job_id,
        method=job.method,
        status=PENDING_GPU_VALIDATION if pending else "failed",
        is_mock=False,
        started_at=_now(),
        finished_at=_now(),
        failure=FailureInfo(code=PENDING_GPU_VALIDATION if pending else "EXTERNAL_ENGINE_FAILED", message=message, details=details or {}),
    )


def _env_first(source: dict[str, str], names: list[str]) -> str | None:
    for name in names:
        value = source.get(name)
        if value and value.strip():
            return value.strip()
    return None


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer; got {value!r}")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"{name} must be a positive integer; got {value!r}")
        parsed = int(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped or not stripped.isdigit():
            raise ValueError(f"{name} must be a positive integer; got {value!r}")
        parsed = int(stripped, 10)
    else:
        raise ValueError(f"{name} must be a positive integer; got {value!r}")
    if parsed < 1:
        raise ValueError(f"{name} must be a positive integer; got {value!r}")
    return parsed


def _positive_port(value: str | None, name: str) -> int | None:
    if value is None:
        return None
    return _positive_int(value, name)


def external_engine_config_from_env(environ: dict[str, str] | None = None) -> ExternalEngineConfig | None:
    """Load SSH/Docker external target configuration from SCENE_ENGINE_* environment variables."""
    source = dict(os.environ if environ is None else environ)
    requested_mode = _env_first(source, ["SCENE_ENGINE_EXTERNAL_ENGINE", "SCENE_ENGINE_EXTERNAL_MODE"])
    mode = (requested_mode or "").lower()
    ssh_host = _env_first(source, ["SCENE_ENGINE_SSH_HOST", "SCENE_ENGINE_EXTERNAL_HOST"])
    image = _env_first(source, ["SCENE_ENGINE_DOCKER_IMAGE", "SCENE_ENGINE_EXTERNAL_IMAGE"])

    if mode == "docker" or (not mode and image):
        if not image:
            return None
        return ExternalEngineConfig(
            mode="docker",
            image=image,
            workdir=_env_first(source, ["SCENE_ENGINE_DOCKER_WORKDIR", "SCENE_ENGINE_EXTERNAL_WORKDIR"]) or "/workspace",
            command=_env_first(source, ["SCENE_ENGINE_EXTERNAL_COMMAND", "SCENE_ENGINE_DOCKER_COMMAND"]) or "scene-engine",
            timeout=_positive_port(_env_first(source, ["SCENE_ENGINE_EXTERNAL_TIMEOUT"]), "SCENE_ENGINE_EXTERNAL_TIMEOUT") or 3600,
        )

    if mode == "ssh" or ssh_host:
        if not ssh_host:
            return None
        user = _env_first(source, ["SCENE_ENGINE_SSH_USER", "SCENE_ENGINE_EXTERNAL_USER"])
        if "@" in ssh_host and not user:
            user, ssh_host = ssh_host.split("@", 1)
        return ExternalEngineConfig(
            mode="ssh",
            host=ssh_host,
            user=user,
            port=_positive_port(
                _env_first(source, ["SCENE_ENGINE_SSH_PORT", "SCENE_ENGINE_EXTERNAL_PORT"]),
                "SCENE_ENGINE_SSH_PORT/SCENE_ENGINE_EXTERNAL_PORT",
            ),
            remote_workdir=_env_first(source, ["SCENE_ENGINE_REMOTE_WORKDIR", "SCENE_ENGINE_EXTERNAL_WORKDIR", "SCENE_ENGINE_SSH_WORKDIR"]) or ".",
            command=_env_first(source, ["SCENE_ENGINE_EXTERNAL_COMMAND", "SCENE_ENGINE_SSH_COMMAND"]) or "scene-engine",
            timeout=_positive_port(_env_first(source, ["SCENE_ENGINE_EXTERNAL_TIMEOUT"]), "SCENE_ENGINE_EXTERNAL_TIMEOUT") or 3600,
        )
    return None


def external_engine_config_from_job(job: JobSpec) -> ExternalEngineConfig | None:
    """Load external target configuration embedded in JobSpec.config['external_engine']."""
    raw = (job.config or {}).get("external_engine")
    if not isinstance(raw, dict):
        return None
    mode = str(raw.get("mode", raw.get("backend", "ssh"))).lower()
    if mode == "docker":
        image = raw.get("image") or raw.get("docker_image")
        if not isinstance(image, str) or not image:
            return None
        return ExternalEngineConfig(
            mode="docker",
            image=image,
            command=str(raw.get("command", "scene-engine")),
            timeout=_positive_int(raw["timeout"], "external_engine.timeout") if "timeout" in raw else 3600,
        )
    host = raw.get("host") or raw.get("ssh_host")
    if not isinstance(host, str) or not host:
        return None
    user = raw.get("user") or raw.get("ssh_user")
    return ExternalEngineConfig(
        mode="ssh",
        host=host,
        user=str(user) if user else None,
        port=_positive_int(raw["port"], "external_engine.port") if "port" in raw else None,
        remote_workdir=str(raw.get("remote_workdir", raw.get("workdir", "."))),
        command=str(raw.get("command", "scene-engine")),
        timeout=_positive_int(raw["timeout"], "external_engine.timeout") if "timeout" in raw else 3600,
    )


def _safe_ssh_component(value: str, name: str) -> str:
    if not value or value != value.strip():
        raise ValueError(f"SSH {name} must be non-empty and must not have surrounding whitespace.")
    if value.startswith("-"):
        raise ValueError(f"SSH {name} must not start with '-' (option injection).")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"SSH {name} must not contain whitespace or control characters.")
    return value


def _run(command: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, shell=False, check=False, capture_output=True, text=True, timeout=timeout)


def _executable(name: str, display: str) -> str:
    resolved = shutil.which(name)
    if resolved is None:
        raise RuntimeError(f"{display} is required for external_engine, but {name!r} was not found on PATH.")
    return resolved


def _result_from_stdout(stdout: str) -> ResultManifest | None:
    start = stdout.find("{")
    end = stdout.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return ResultManifest.model_validate(json.loads(stdout[start : end + 1]))
    except (json.JSONDecodeError, ValueError):
        return None


def _run_ssh(job: JobSpec, config: ExternalEngineConfig) -> ResultManifest:
    if not config.host:
        return _failed(job, "SSH external_engine selected but host is not configured.", pending=True)
    ssh = _executable("ssh", "SSH external_engine")
    host = _safe_ssh_component(config.host, "host")
    user = _safe_ssh_component(config.user, "user") if config.user else None
    target = f"{user}@{host}" if user else host
    remote_argv = [config.command, "run", "--method", job.method, "--data", job.dataset_path, "--output", job.output_dir, "--json"]
    remote_command = shlex.join(remote_argv)
    if config.remote_workdir and config.remote_workdir != ".":
        remote_command = f"cd {shlex.quote(config.remote_workdir)} && {remote_command}"
    command = [ssh]
    if config.port:
        command.extend(["-p", str(config.port)])
    command.extend(["--", target, remote_command])
    try:
        result = _run(command, config.timeout)
    except FileNotFoundError:
        return _failed(job, "SSH executable disappeared; install OpenSSH client.")
    except subprocess.TimeoutExpired:
        return _failed(job, f"External SSH engine timed out after {config.timeout} seconds.")
    except OSError as exc:
        return _failed(job, f"External SSH engine could not run: {exc}")
    parsed = _result_from_stdout(result.stdout or "")
    if parsed is not None:
        return parsed
    message = (result.stderr or result.stdout or "").strip() or f"SSH external engine exited {result.returncode}."
    return _failed(job, message, pending=PENDING_GPU_VALIDATION in message, details={"returncode": result.returncode})


def _run_docker(job: JobSpec, config: ExternalEngineConfig) -> ResultManifest:
    if not config.image:
        return _failed(job, "Docker external_engine selected but image is not configured.", pending=True)
    docker = _executable("docker", "Docker external_engine")
    dataset_path = Path(job.dataset_path).expanduser().resolve()
    output_dir = Path(job.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if not dataset_path.is_dir():
        return _failed(job, f"Dataset directory not found for Docker external_engine: {dataset_path}")

    remote_job = job.model_copy(update={"dataset_path": "/dataset", "output_dir": "/output", "device_policy": "local_gpu"})
    job_file = output_dir / ".external_job.json"
    atomic_write_json(job_file, remote_job)
    command = [
        docker,
        "run",
        "--rm",
        "--gpus",
        "all",
        "-v",
        f"{dataset_path}:/dataset:ro",
        "-v",
        f"{output_dir}:/output",
        config.image,
        config.command,
        "run",
        "--job",
        "/output/.external_job.json",
        "--json",
    ]
    try:
        result = _run(command, config.timeout)
        result_path = output_dir / "result_manifest.json"
        if result.returncode == 0:
            if result_path.is_file():
                return ResultManifest.model_validate_json(result_path.read_text(encoding="utf-8"))
            parsed = _result_from_stdout(result.stdout or "")
            if parsed is not None:
                return parsed
        message = (result.stderr or result.stdout or "").strip() or f"Docker external engine exited {result.returncode}."
        return _failed(job, message, pending=PENDING_GPU_VALIDATION in message, details={"returncode": result.returncode})
    except FileNotFoundError:
        return _failed(job, "Docker executable disappeared; install Docker and ensure it is on PATH.")
    except subprocess.TimeoutExpired:
        return _failed(job, f"External Docker engine timed out after {config.timeout} seconds.")
    except (OSError, ValueError) as exc:
        return _failed(job, f"External Docker engine failed: {exc}")
    finally:
        job_file.unlink(missing_ok=True)


def run_external_job(job: JobSpec, config: ExternalEngineConfig) -> ResultManifest:
    """Run a full reconstruction job on configured SSH/Docker GPU target; never simulate output."""
    mode = config.mode.lower().replace("-", "_")
    if mode == "docker":
        return _run_docker(job, config)
    if mode == "ssh":
        return _run_ssh(job, config)
    return _failed(job, f"Unsupported external_engine mode={config.mode!r}; expected 'ssh' or 'docker'.")
