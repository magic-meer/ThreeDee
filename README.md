# General-Purpose 3D Scene Reconstruction

Local-first 3D scene reconstruction platform comparing **NeRF** (Nerfstudio `nerfacto`) and **3D Gaussian Splatting** (Nerfstudio `splatfacto` / `gsplat`), alongside an educational from-scratch **Tiny NeRF** implementation in PyTorch.

## Current progress (phase 1.5 — GPU validation)

| Phase | Status | Summary |
|-------|--------|---------|
| Phase 1 — Engine foundation | Done | `engine/` standalone Python 3.11 package, hardware/GPU readiness tiers, CLI, CPU tests, layer isolation enforced. |
| Phase 1.5 — GPU validation | In progress (blocked on upstream tiny-cuda-nn build) | Kaggle T4 x2 environment scaffolding works; probe **PASSED** for torch/nerfstudio/gsplat/colmap/ffmpeg. `tiny-cuda-nn` source build **BLOCKED upstream**: torch 2.13+ headers need C++20, but tiny-cuda-nn master hardcodes `-std=c++17` (not fixable in `setup_gpu_env.py`). Nerfacto falls back to slow native MLP without tinycudann; splatfacto/gsplat unaffected. Fix: torch now matches nvcc (cu130 index → torch 2.14.1+cu130, CUDA 13.0), Python 3.11 pinned for GPU venv. |

Full-scale `nerfacto`/`splatfacto` GPU training is **not yet validated**. Unverified GPU paths stay explicitly `PENDING_GPU_VALIDATION` until real Kaggle/CUDA evidence is returned. The CPU-only dev machine cannot run full Nerfacto/Splatfacto training.

## Architecture isolation

The repository keeps strict boundaries between layers:

- `engine/` (`scene-engine`): Standalone reconstruction package pinned to **Python 3.11.16** (`>=3.11,<3.12`) in its own virtual environment (`engine/.venv`). Never imports `backend`, `worker`, `apps`, FastAPI, SQLAlchemy, or SQLite.
- `pyproject.toml` (root): Application and worker dependencies (`fastapi`, `uvicorn`, `sqlalchemy`, `alembic`, `pydantic-settings`, `websockets`) isolated from the reconstruction engine.
- `scripts/check_environment.py`: Standard-library-only environment diagnostic checking host Python, `engine/.venv` Python 3.11 isolation, and external tools (`uv`, `ffmpeg`, `colmap`, `nvidia-smi`, `ns-train`).
- `storage/` & `datasets/`: Local filesystem storage outside version control.

## Current hardware & validation profile

This development workstation has no NVIDIA CUDA GPU (see [docs/environment.md](docs/environment.md)). The engine detects hardware automatically and defaults to:

- `recommended_profile = "cpu_development"`
- `gpu_validation_status = "PENDING_GPU_VALIDATION"`

## Quick Start (Engine)

```bash
# 1. Check host tools and engine Python 3.11 isolation
python3 scripts/check_environment.py

# 2. Sync the isolated Python 3.11.16 engine environment
uv sync --project engine --extra dev

# 3. Run engine tests
uv run --project engine pytest -v
```

## Phase 1.5 Kaggle GPU validation (`kaggle/`)

Real GPU validation runs on Kaggle (2x Tesla T4) in a separate `.venv-gpu` environment — the CPU `engine/.venv` is never touched.

```bash
# On Kaggle (GPU T4 x2, internet enabled, repo root as cwd):
python kaggle/setup_gpu_env.py
.venv-gpu/bin/python kaggle/probe_gpu.py
```

Or run the thin driver `kaggle/phase1_5.ipynb`.

### What works (probe PASSED, `kaggle/gpu_probe_manifest.json`)
- 2x Tesla T4 (15 GiB each), Python 3.11.17, torch `2.15.0+cu132` (CUDA runtime 13.2), real CUDA tensor operation
- Nerfstudio `1.1.5`, gsplat `1.4.0`, COLMAP `3.9.1`, FFmpeg `6.1.1`
- Process-visible vs physical GPU indices are distinguished (`CUDA_VISIBLE_DEVICES` handling)

### What is blocked
- `tiny-cuda-nn` source build is **upstream-blocked**: torch 2.13+ headers need C++20, but tiny-cuda-nn master hardcodes `-std=c++17` (`error: C++20 or later compatible compiler is required to use PyTorch`). This is an upstream tiny-cuda-nn limitation (NVlabs has not migrated setup.py/CMakeLists to C++20), **not** fixable in `kaggle/setup_gpu_env.py`.
- Fix path already applied: `setup_gpu_env.py` now derives the torch index from detected nvcc (nvcc 13.0 → `cu130` index) and ignores a contradicting `PYTORCH_CUDA_INDEX_URL` override with a warning; `requirements-gpu.txt` uses valid PEP 440 `torch>=2.13,<2.16` (resolves to torch 2.14.1+cu130, CUDA 13.0 matching nvcc 13.0); Python 3.11 pinned for the GPU venv via `SCENE_ENGINE_GPU_PYTHON`. The prior CUDA-version-mismatch `RuntimeError` is resolved.
- Nerfacto falls back to a slow native MLP without tinycudann (still functional); splatfacto/gsplat are unaffected and fully usable. See `kaggle/README.md` for exact Kaggle install commands.

### Evidence to return
Return logs + `kaggle/kaggle_environment.json` + `kaggle/gpu_probe_manifest.json`. Failed/unavailable items are evidence, not silent success. Do not return checkpoints, datasets, large PLY files, or renders; keep them on Kaggle/local disk.

See [docs/decisions.md](docs/decisions.md) for architecture decisions and [docs/3d_scene_reconstruction_project_spec.md](docs/3d_scene_reconstruction_project_spec.md) for the full project specification.