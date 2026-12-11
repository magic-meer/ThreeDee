# ANNaDL 3D Scene Reconstruction — Demo & Run Guide

> **Course Project:** AIC380 Artificial Neural Networks & Deep Learning  
> **Group:** Meher Ali (059) · Hammad Ali (007) · Hafiz Muhammad Ali (006) · Ahmad Yousuf (016)  
> **Status:** Phase 1.5 — GPU validation environment ready; Kaggle T4 ×2 required for full training

---

## 1. Project Overview

This is a local-first 3D scene reconstruction platform comparing **NeRF** (Nerfstudio `nerfacto`) and **3D Gaussian Splatting** (Nerfstudio `splatfacto` / `gsplat`), alongside an educational from-scratch **Tiny NeRF** implementation in PyTorch.

The repository enforces strict layer isolation: the reconstruction `engine/` never imports `backend`, `worker`, `apps`, `fastapi`, `sqlalchemy`, or `sqlite3`.

---

## 2. Prerequisites

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.11.x | Host & engine |
| `uv` | 0.13.10 | Package management |
| `uv` | 0.13.10 | Package management |
| NVIDIA GPU + CUDA | — | Required for nerfacto/splatfacto training (Kaggle T4 ×2 recommended) |
| CPU-only host | — | OK for engine tests, Tiny NeRF, preprocessing, API development |

---

## 3. Quick Start — Engine (CPU, works on this laptop)

```bash
cd "/home/meher/projects/ANNaDL Semester Project"

# 1. Check host tools & engine isolation
python3 scripts/check_environment.py

# 2. Sync the isolated Python 3.11.16 engine environment
uv sync --project engine --extra dev

# 3. Run engine tests (90 tests pass; GPU tests correctly fail without CUDA)
uv run --project engine pytest -v

# 4. Run the Tiny NeRF smoke test (part of the test suite)
uv run --project engine pytest -v engine/tests/test_tiny_nerf.py
```

Expected output: **90 passed**. GPU tests in `engine/tests_gpu/` fail on CPU-only hosts (by design — they report `PENDING_GPU_VALIDATION`, never skip).

---

## 4. Quick Start — Backend API + Worker (CPU)

```bash
cd "/home/meher/projects/ANNaDL Semester Project"

# Terminal 1: API server
uv run uvicorn backend.app.main:app --reload --port 8000

# Terminal 2: Worker
uv run python -m worker.main

# Terminal 3: Frontend
cd apps/web
# (install pnpm dependencies, then) pnpm dev
```

The API exposes:
- `GET /api/v1/health` — health check
- `GET /api/v1/system/info` — engine status
- `POST /api/v1/projects` — create project
- `POST /api/v1/projects/{id}/runs` — queue a reconstruction run
- `GET /api/v1/runs/{id}` — run status
- WebSocket `/api/v1/ws/runs/{id}` — live updates

---

## 5. GPU Validation — Kaggle T4 ×2 (Required for nerfacto/splatfacto training)

Full-scale nerfacto and splatfacto training **cannot run on this CPU-only laptop**. Use Kaggle:

```bash
# On Kaggle (GPU T4 ×2, internet enabled, repo at /kaggle/working/ThreeDee):
cd /kaggle/working/ThreeDee

# 1. (First time only) Delete any stale venv created with Python 3.13
rm -rf .venv-gpu

# 2. Provision the GPU environment (installs torch cu130, nerfstudio 1.1.5, gsplat 1.4.0)
python kaggle/setup_gpu_env.py

# 3. Verify the environment
.venv-gpu/bin/python kaggle/probe_gpu.py
#   → torch-cuda: installed, nerfstudio: installed, gsplat: installed,
#   → colmap: installed, ffmpeg: installed, tinycudann: blocked (upstream C++17/C++20)

# 4. Run the experiments
.venv-gpu/bin/python kaggle/run_gpu_experiments.py \
    --data-dir /kaggle/working/data \
    --output-dir /kaggle/working/experiments/results
```

- **tiny-cuda-nn is blocked** (upstream C++17 vs torch C++20). Nerfacto falls back to its native PyTorch MLP — still functional. Splatfacto/gsplat are unaffected.
- Keep the 2 T4 GPUs independently addressable (nerfacto → GPU 0, splatfacto → GPU 1); do not pool VRAM.
- Results, checkpoints, and the progress ledger are written to `kaggle/phase1_5_ledger.json` and `kaggle/`.

---

## 6. Running the Full Test Suite

```bash
# All CPU-safe tests (90 tests):
uv run --project engine pytest -v

# Including GPU tests (will fail on CPU-only hosts — expected):
uv run --project engine pytest -v engine/tests_gpu/
```

---

## 7. Demo Script for Professor

For a 5-minute in-lab demo:

1. **Show the environment check:** `python3 scripts/check_environment.py`
2. **Show engine tests passing:** `uv run --project engine pytest -v` (90 passed)
3. **Show Tiny NeRF training:** `uv run --project engine pytest -v engine/tests/test_tiny_nerf.py`
4. **Show the API:** Start `uvicorn backend.app.main:app`, visit `http://localhost:8000/api/v1/health`
5. **Show Kaggle GPU results:** Open `kaggle/phase1_5_ledger.json` and `kaggle/kaggle_environment.json`
6. **Explain the architecture:** Strict layer isolation, engine independence, no fabricated metrics

---

## 7. Group Members

| Member | Registration |
|--------|-------------|
| Meher Ali | CIIT/FA23-BCS-059/ATK |
| Hammad Ali | CIIT/FA23-BCS-007/ATK |
| Hafiz Muhammad Ali | CIIT/FA23-BCS-006/ATK |
| Ahmad Yousuf | CIIT/FA23-BCS-016/ATK |

---

## 8. Important Rules (Do Not Violate)

- **No fabricated results:** Never fake metrics, progress, or outputs.
- **No silent CPU fallback:** GPU training failures report `PENDING_GPU_VALIDATION` explicitly.
- **No shell injection:** All `subprocess` calls use argument lists with `shell=False`.
- **No hardcoded paths/secrets:** Keep configs relative and portable.
- **Layer isolation:** `engine/` never imports backend/worker/FastAPI/SQLAlchemy/sqlite3.
