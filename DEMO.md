# ThreeDee 3D Scene Reconstruction — Demo & Run Guide

> **Course Project:** AIC380 Artificial Neural Networks & Deep Learning
> **Group:** Meher Ali (059) · Hammad Ali (007) · Hafiz Muhammad Ali (006) · Ahmad Yousuf (016)
> **Status:** Phase 1.5 done on Kaggle T4 ×2 — COLMAP 78/78 registered, nerfacto and splatfacto trained, evaluated and rendered with real metrics. The engine and app run locally on CPU.

---

## 1. Project Overview

ThreeDee is a local-first 3D scene reconstruction platform comparing **NeRF** (Nerfstudio `nerfacto`) and **3D Gaussian Splatting** (Nerfstudio `splatfacto` / `gsplat`), alongside an educational from-scratch **Tiny NeRF** implementation in PyTorch.

The reconstruction `engine/` is strictly isolated: it never imports `backend`, `worker`, `apps`, `fastapi`, `sqlalchemy`, or `sqlite3`. The FastAPI backend, worker, and React frontend orchestrate the engine through versioned JSON contracts and its CLI.

---

## 2. Prerequisites

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.11.x | Host & engine |
| `uv` | 0.13.10 | Package management |
| NVIDIA GPU + CUDA | — | Required for nerfacto/splatfacto training (Kaggle T4 ×2 used) |
| CPU-only host | — | OK for engine tests, Tiny NeRF, mock runs, app development |

---

## 3. Engine (CPU, works on this laptop)

```bash
cd "/home/meher/projects/ANNaDL Semester Project"

# 1. Check host tools & engine isolation
python3 scripts/check_environment.py

# 2. Sync the isolated Python 3.11 engine environment
uv sync --project engine --extra dev

# 3. Run engine tests (from engine/, as AGENTS.md requires)
cd engine && uv run pytest -v
```

Measured now: **84 passed, 1 skipped**. GPU tests in `engine/tests_gpu/` fail on a CPU-only host by design (they report `PENDING_GPU_VALIDATION`, never skip silently).

The engine CLI is standalone:

```bash
uv run --project engine scene-engine --help
uv run --project engine scene-engine doctor

# A deterministic mock run (clearly labeled synthetic, never a real reconstruction):
uv run --project engine scene-engine run --method mock \
    --data /tmp/demo_data --output /tmp/demo_run
```

The mock run writes `result_manifest.json`, `job.json` and a 4×4 PNG render tagged *"Synthetic mock engine output; not a real reconstruction."*

---

## 4. App lifecycle (project → upload → run → viewer)

Three terminals from the repository root:

```bash
# Terminal 1: API server
uv run uvicorn backend.app.main:app --reload --port 8000

# Terminal 2: worker (dispatches runs to the engine CLI)
uv run python -m worker.main

# Terminal 3: frontend
cd apps/web && pnpm install && pnpm dev   # or: bun install && bun run dev (repo has a bun.lock)
```

The worker launches `./engine/.venv/bin/scene-engine` as a subprocess (`shell=False`; override with `ENGINE_EXECUTABLE`). Local demo uses the **mock** method; real methods need the GPU.

API (all under `/api/v1`, defaults: SQLite at `storage/scene_reconstruction.db`, artifacts under `storage/`):

| Step | Endpoint |
|------|----------|
| health | `GET /health` |
| create project | `POST /projects` |
| create dataset | `POST /projects/{project_id}/datasets` |
| upload images | `POST /datasets/{dataset_id}/files` |
| queue run | `POST /projects/{project_id}/runs` (method `mock`) |
| run status | `GET /runs/{run_id}` |
| logs / artifacts / metrics | `GET /runs/{run_id}/logs`, `/artifacts`, `/metrics` |
| live updates | WebSocket `/ws/runs/{run_id}` |

In the web UI: create a project, upload images, queue a run, watch the run detail page (polled status, streamed logs, metrics shown as **"not measured"** when absent, artifact list with download links), then open the viewer. The PLY viewer is exercised locally with the clearly labeled synthetic fixtures in `apps/web/fixtures/`; real Gaussian PLYs come from Kaggle splatfacto runs.

---

## 5. Kaggle GPU reconstruction (real runs, already executed)

Full nerfacto/splatfacto training cannot run on this CPU-only laptop. On Kaggle (GPU T4 ×2, internet enabled, repo at `/kaggle/working/ThreeDee`), using `kaggle/phase1_5.ipynb`:

```bash
cd /kaggle/working/ThreeDee

# 1. Provision the GPU environment (torch cu130, nerfstudio 1.1.5, gsplat 1.4.0)
python kaggle/setup_gpu_env.py

# 2. Verify the environment
.venv-gpu/bin/python kaggle/probe_gpu.py

# 3. COLMAP poses + transforms are prepared in the notebook (A1 cells),
#    then smoke (100 it, every8 subset) and real (500 it, full dataset):
.venv-gpu/bin/python kaggle/run_gpu_experiments.py \
    --skip-download --skip-colmap --data-dir /kaggle/working/data/room_s4_1200 --smoke-only
.venv-gpu/bin/python kaggle/run_gpu_experiments.py \
    --skip-download --skip-colmap --data-dir /kaggle/working/data/room_s4_1200 --real-only
```

Dataset: Mip-NeRF 360 **room**, every 4th image at max 1200 px (78 images). COLMAP 3.9.1 registered **78/78** images and produced **16,213** sparse points; splatfacto was initialized from that point cloud. nerfacto ran on physical GPU 0, splatfacto on GPU 1 (two separate 15 GiB T4s, not pooled).

Results, checkpoints and renders stay on Kaggle under `kaggle/runs/`; only the summaries come back in `kaggle/phase1_5_ledger.json`.

- **tiny-cuda-nn is unavailable** (upstream C++17/C++20 incompatibility with the torch headers). nerfacto ran on its native PyTorch MLP fallback (`mlp_fallback_used: true`); a speed comparison against tcnn is not possible yet. gsplat/splatfacto are unaffected.

---

## 6. Measured results

Latest run of each configuration (Kaggle T4 ×2, from `kaggle/phase1_5_ledger.json`; 8 experiments in total):

| Method | Run | Iters | Duration | Peak VRAM | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Trajectory render |
|--------|-----|-------|----------|-----------|--------|--------|---------|-------------------|
| nerfacto | smoke (every8) | 100 | 66.2 s | 3.18 GiB | 13.24 | 0.473 | 0.747 | failed (recorded) |
| splatfacto | smoke (every8) | 100 | 1098.2 s | 0.25 GiB | 14.29 | 0.518 | 0.694 | failed (recorded) |
| nerfacto | full | 500 | 209.2 s | 3.18 GiB | **20.23** | **0.651** | **0.530** | 952,771 B in 515 s |
| splatfacto | full | 500 | 31.3 s | 8.73 GiB | **21.51** | **0.719** | **0.520** | 465,429 B in 22 s |

Checkpoints (full runs): nerfacto 242,889,729 B; splatfacto 21,380,713 B; splat Gaussian PLY 4,021,424 B.

**Caveat:** both full runs use 500 iterations on the same data, poses and evaluation views. Both models are **undertrained** at 500 it, so these numbers compare methods at equal budget, not at convergence. Splatfacto leads on every metric at 500 it (+1.28 dB PSNR) with ~7× less training time, but its peak VRAM is higher after point-cloud initialization (8.73 GiB vs 3.18 GiB). Longer runs are needed before claiming a general result.

The every8 smoke subset has only one evaluation pose, so camera interpolation for the smoke trajectory renders fails; the ledger records the exact `render.error` and no video artifact was invented. The full runs rendered successfully.

---

## 7. Five-minute demo script

| Time | Step |
|------|------|
| 0:00 | `python3 scripts/check_environment.py` — host tools, isolated engine venv, layer isolation |
| 0:30 | `cd engine && uv run pytest -v` — **84 passed, 1 skipped** (Tiny NeRF included) |
| 1:30 | `uv run --project engine scene-engine run --method mock --data /tmp/demo_data --output /tmp/demo_run` — show the honest mock warnings in `result_manifest.json` |
| 2:00 | Start API + worker + web. Create project → upload images → queue a **mock** run → run detail (logs, "not measured" metrics, artifacts) → viewer (labeled synthetic PLY fixture) |
| 4:00 | Open `kaggle/phase1_5_ledger.json`: COLMAP 78/78, the measured table above, trajectory renders. Explain the caveat: 500 iterations, both undertrained |
| 4:45 | Close on the architecture: strict layer isolation, no fabricated metrics, no silent CPU fallback |

Full suites at any point: `uv run pytest backend/tests worker/tests -v` (measured: 114 passed).

---

## 8. Group Members

| Member | Registration |
|--------|-------------|
| Meher Ali | CIIT/FA23-BCS-059/ATK |
| Hammad Ali | CIIT/FA23-BCS-007/ATK |
| Hafiz Muhammad Ali | CIIT/FA23-BCS-006/ATK |
| Ahmad Yousuf | CIIT/FA23-BCS-016/ATK |

---

## 9. Important Rules (Do Not Violate)

- **No fabricated results:** Never fake metrics, progress, or outputs. Missing values stay `null` / "not measured".
- **No silent CPU fallback:** GPU training failures report `PENDING_GPU_VALIDATION` explicitly; the tiny-cuda-nn fallback is recorded, not hidden.
- **No shell injection:** All `subprocess` calls use argument lists with `shell=False`.
- **No hardcoded paths/secrets:** Keep configs relative and portable.
- **Layer isolation:** `engine/` never imports backend/worker/FastAPI/SQLAlchemy/sqlite3.
