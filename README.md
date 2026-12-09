# General-Purpose 3D Scene Reconstruction

Local-first 3D scene reconstruction platform comparing **NeRF** (Nerfstudio `nerfacto`) and **3D Gaussian Splatting** (Nerfstudio `splatfacto` / `gsplat`), alongside an educational from-scratch **Tiny NeRF** implementation in PyTorch.

## Architecture Isolation

The repository keeps strict boundaries between layers:

- `engine/` (`scene-engine`): Standalone reconstruction package pinned to **Python 3.11.16** (`>=3.11,<3.12`) in its own virtual environment (`engine/.venv`). Never imports `backend`, `worker`, `apps`, FastAPI, SQLAlchemy, or SQLite.
- `pyproject.toml` (root): Application and worker dependencies (`fastapi`, `uvicorn`, `sqlalchemy`, `alembic`, `pydantic-settings`, `websockets`) isolated from the reconstruction engine.
- `scripts/check_environment.py`: Standard-library-only environment diagnostic checking host Python, `engine/.venv` Python 3.11 isolation, and external tools (`uv`, `ffmpeg`, `colmap`, `nvidia-smi`, `ns-train`).
- `storage/` & `datasets/`: Local filesystem storage outside version control.

## Current Hardware & Validation Profile

This development workstation has no NVIDIA CUDA GPU (see [docs/environment.md](docs/environment.md)). The engine detects hardware automatically and defaults to:

- `recommended_profile = "cpu_development"`
- `gpu_validation_status = "PENDING_GPU_VALIDATION"`

Full-scale `nerfacto` and `splatfacto` GPU runs are deferred until validated on a CUDA-capable machine or configured `external_engine` target.

## Quick Start (Engine)

```bash
# 1. Check host tools and engine Python 3.11 isolation
python3 scripts/check_environment.py

# 2. Sync the isolated Python 3.11.16 engine environment
uv sync --project engine --extra dev

# 3. Run engine tests
uv run --project engine pytest -v
```

See [docs/decisions.md](docs/decisions.md) for architecture decisions and [docs/3d_scene_reconstruction_project_spec.md](docs/3d_scene_reconstruction_project_spec.md) for the full project specification.
