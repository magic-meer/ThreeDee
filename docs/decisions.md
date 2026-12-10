# Architecture Decisions Log

## Decision 001: Isolated Python 3.11.16 Environment for `engine/`

- **Date:** 2026-12-09
- **Status:** Accepted
- **Context:** The host machine runs Python 3.14.10 on NixOS, whereas Nerfstudio, PyTorch CUDA builds, `gsplat`, and related 3D vision packages require Python `<3.12` (3.11.x) and often conflict with general-purpose web/API packages.
- **Decision:** Pin `engine/.python-version` to `3.11.16` and configure `engine/pyproject.toml` with `requires-python = ">=3.11,<3.12"`. Manage `engine/.venv` strictly independently via `uv sync --project engine`.
- **Consequences:** All reconstruction code, Tiny NeRF, and Nerfstudio adapters run inside Python 3.11.16 without being blocked by host Python 3.14 or API dependency upgrades.

## Decision 002: Separate Root `pyproject.toml` for Application and Worker

- **Date:** 2026-12-09
- **Status:** Accepted
- **Context:** The FastAPI backend and background worker manage HTTP requests, SQLite metadata, and job orchestration, while `engine/` performs preprocessing, camera pose handling, and model execution.
- **Decision:** Keep a separate root `pyproject.toml` for application/worker dependencies (`fastapi`, `uvicorn`, `sqlalchemy`, `alembic`, `pydantic-settings`, `websockets`) and enforce by test that `engine/src/scene_engine` never imports `backend`, `worker`, `apps`, `fastapi`, `sqlalchemy`, or `sqlite3`. Communication across the boundary happens via CLI subprocesses (`shell=False`) and versioned JSON contracts.
- **Consequences:** Web dependencies can evolve independently, engine CLI remains runnable standalone, and training failures cannot crash the API server.

## Decision 003: `cpu_development` Profile and `external_engine` GPU Guard

- **Date:** 2026-12-09
- **Status:** Accepted
- **Context:** The primary development machine uses an AMD Ryzen 5 7430U with AMD Barcelo integrated graphics and has no NVIDIA CUDA GPU. Full Nerfacto and Splatfacto training is impractical on CPU-only hardware.
- **Decision:** `scene_engine.hardware.inspect_environment()` probes NVIDIA GPUs (`nvidia-smi` via `shell=False`) and PyTorch CUDA availability. It sets `recommended_profile = "local_gpu"` and `gpu_validation_status = "ready"` **only** when both an NVIDIA GPU and CUDA-enabled PyTorch are present; otherwise it sets `recommended_profile = "cpu_development"` and `gpu_validation_status = "PENDING_GPU_VALIDATION"`. Full GPU workloads require a `local_gpu` machine or an explicit `external_engine` target rather than silent CPU fallback.
- **Consequences:** Local development, dataset validation, preprocessing, contracts, and unit tests run cleanly on CPU, while GPU readiness is explicitly tracked and enforced before claiming Nerfacto/Splatfacto integration complete.

## Decision 004: Phase 1.5 GPU Validation in a Separate Kaggle Environment

- **Date:** 2026-12-10
- **Status:** Accepted
- **Context:** The development laptop has no NVIDIA GPU. Kaggle provides 2x Tesla T4 with a different Python/CUDA/Nerfstudio stack than the CPU development environment.
- **Decision:** GPU dependencies live under a separate `kaggle/` installation path with their own pinned manifest. `engine/uv.lock`, `engine/.venv` and the CPU torch index remain untouched. GPU integration tests live in `engine/tests_gpu/` behind a `gpu` marker, outside the default CPU test suite, and fail (never skip) when run without CUDA. Physical GPU indices are distinguished from process-visible indices (`CUDA_VISIBLE_DEVICES`).
- **Consequences:** Real GPU validation is reproducible on Kaggle without destabilizing the CPU environment; unverified GPU paths stay explicitly `PENDING_GPU_VALIDATION` until executed.
