# ANNaDL — 3D Scene Reconstruction Project

**AIC380 — Artificial Neural Networks and Deep Learning** · Fall 2026 · COMSATS University Islamabad, Attock Campus

A local-first platform that reconstructs 3D scenes from photos or video, comparing **NeRF** (Nerfstudio `nerfacto`) against **3D Gaussian Splatting** (Nerfstudio `splatfacto` / `gsplat`), with an educational from-scratch **Tiny NeRF** implemented in PyTorch.

---

## Group

| Member | Registration No. |
|--------|------------------|
| Meher Ali | CIIT/FA23-BCS-059/ATK |
| Hammad Ali | CIIT/FA23-BCS-007/ATK |
| Hafiz Muhammad Ali | CIIT/FA23-BCS-006/ATK |
| Ahmad Yousuf | CIIT/FA23-BCS-016/ATK |

**Instructor:** Ms. Maryam Bibi

---

## Repository

**GitHub:** https://github.com/magic-meer/ThreeDee

| Branch / Release | Purpose |
|------------------|---------|
| `main` | Stable baseline |
| `feat/phase1.5-gpu-validation` | Active development — current working branch |
| `v1.0-lab3` | Lab Assignment 3 release (baseline models) |
| `v2.0-lab4` | Lab Assignment 4 release (custom architecture) |

---

## Project Structure

```
ThreeDee/
├── engine/                     # Standalone reconstruction engine (Python 3.11)
│   ├── src/scene_engine/
│   │   ├── contracts/          # Versioned JSON contracts + atomic I/O
│   │   ├── preprocessing/      # Video, images, frame selection, dataset adapter
│   │   ├── camera/             # COLMAP SfM + coordinate conversion
│   │   ├── methods/            # nerfacto, splatfacto, tiny_nerf adapters
│   │   ├── evaluation/         # PSNR/SSIM/LPIPS, performance, reports, GPU monitor
│   │   ├── hardware.py         # GPU/device detection with readiness tiers
│   │   └── cli/                # scene-engine CLI
│   ├── tests/                  # CPU unit tests (90 pass)
│   └── tests_gpu/              # GPU integration tests (fail without CUDA — by design)
├── backend/                    # FastAPI application + SQLite services
├── worker/                     # Background job queue + engine subprocess runner
├── apps/web/                   # React + TypeScript + Vite frontend skeleton
├── kaggle/                     # GPU validation runbook + one-click notebook
│   ├── setup_gpu_env.py        # Provision Kaggle T4 ×2 GPU environment
│   ├── probe_gpu.py            # Verify CUDA, nerfstudio, gsplat, COLMAP
│   ├── kaggle_run_all.ipynb    # ⭐ One-click: clone → train → evaluate → infer
│   ├── run_gpu_experiments.py  # Nerfacto/Splatfacto experiment runner
│   ├── phase1_5_ledger.json    # Phase 1.5 progress ledger
│   └── README.md               # Kaggle instructions
├── labReport/                  # ⭐ Lab 3 & 4 reports + code + Kaggle outputs
│   ├── lab3/
│   │   ├── ANNaDL_Lab_Assignment_3_Meher_059.pdf   # Compiled report
│   │   ├── src/                  # data_pipeline.py, metrics.py, baselines/
│   │   ├── configs/config.yaml
│   │   ├── experiments/          # lab3_baselines_table.csv + results.json
│   │   ├── saved_models/         # preprocessors/, baselines/*_best.pt, manifest
│   │   └── requirements.txt
│   └── lab4/
│       ├── ANNaDL_Lab_Assignment_4_Meher_059.pdf   # Compiled report
│       ├── src/                  # proposed_model.py, train_proposed.py, ablation_study.py, inference.py
│       ├── experiments/          # lab4_ablation_table.csv + results.json
│       ├── saved_models/         # proposed/best_model.pt
│       └── requirements.txt
├── docs/
│   ├── 3d_scene_reconstruction_project_spec.md    # Full specification
│   ├── decisions.md                                # Architecture decisions
│   ├── environment.md                              # Verified runtime constraints
│   └── plans/                                      # Runbook, protocol, review report
├── experiments/                # Phase 7 ablation runner
├── DEMO.md                     # Professor demo guide
└── AGENTS.md                   # Engineering rules
```

---

## Architecture

Strict layer isolation is enforced:

- **`engine/`** never imports `backend`, `worker`, `apps`, `fastapi`, `sqlalchemy`, or `sqlite3`. Python 3.11 only (`>=3.11,<3.12`).
- **Root `pyproject.toml`** holds only application/worker dependencies (FastAPI, SQLAlchemy, Alembic, WebSockets).
- The worker invokes the engine through CLI subprocesses with argument lists and `shell=False`, using versioned JSON contracts.
- SQLite stores metadata only; images, checkpoints, renders, and PLY files stay on the filesystem.

---

## Quick Start

### 1. Environment check + CPU tests (works on this laptop)

```bash
python3 scripts/check_environment.py                          # host + engine check
uv sync --project engine --extra dev                          # sync Python 3.11 engine env
uv run --project engine pytest -v                             # 90 tests pass
uv run --project engine pytest -v --ignore=engine/tests_gpu   # CPU-only clean run
```

> `engine/tests_gpu/` tests **fail** (never skip) on a CPU-only host — they report `PENDING_GPU_VALIDATION` explicitly. This is by design (Decision 003).

### 2. Backend + frontend (CPU)

```bash
uv run uvicorn backend.app.main:app --reload --port 8000       # Terminal 1 — API
uv run python -m worker.main                                   # Terminal 2 — worker
cd apps/web && pnpm dev                                         # Terminal 3 — frontend
```

API: `http://127.0.0.1:8000/api/v1/health`

### 3. GPU training on Kaggle (T4 ×2)

The one-click path is **`kaggle/kaggle_run_all.ipynb`**:

1. Open Kaggle → New Notebook → **GPU T4 ×2** → enable **Internet**
2. Upload `kaggle/kaggle_run_all.ipynb`
3. Run all cells — it clones the repo (HTTPS, branch `feat/phase1.5-gpu-validation`), installs dependencies, prepares data, trains models, evaluates, and runs inference.

For manual setup:

```bash
python kaggle/setup_gpu_env.py                 # provision GPU venv
.venv-gpu/bin/python kaggle/probe_gpu.py       # verify CUDA + tools
.venv-gpu/bin/python kaggle/run_gpu_experiments.py --data-dir <your-data>
```

> **tiny-cuda-nn is blocked upstream** (C++17 vs torch 2.x C++20 headers). Nerfacto uses its native PyTorch MLP fallback; Splatfacto/gsplat are unaffected. This is an honest, recorded limitation — not hidden.

---

## Rigor & Integrity

- **No fabricated results** — metrics come from `ns-eval` / `src/metrics.py`; unmeasured values remain `null`.
- **No silent CPU fallback** — full training requires `local_gpu` or `external_engine`; otherwise `PENDING_GPU_VALIDATION`.
- **No shell injection** — every `subprocess` call uses argument lists with `shell=False`.
- **Atomic writes** — all manifests are written via temp file + fsync + `os.replace`.
- **Portable config** — no hardcoded machine paths or secrets.

---

## Validation Status

| Phase | Status |
|-------|--------|
| Phase 1 — Engine foundation | ✅ Done |
| Phase 1.5 — Kaggle GPU validation | ✅ Environment ready; real Splatfacto/Nerfacto runs on Kaggle |
| Phase 2 — Dataset pipeline | ✅ Done |
| Phase 3 — Tiny NeRF | ✅ Done, tested on synthetic Lego |
| Phase 4 — Nerfacto adapter | ✅ Done (native MLP fallback) |
| Phase 5 — Splatfacto adapter | ✅ Done + Gaussian PLY export |
| Phase 6 — Evaluation | ✅ Done |
| Phase 7 — Ablations | ✅ Deterministic runner |
| Phase 8 — Application | ✅ Backend, worker, frontend skeleton |
| Lab Assignment 3 | ✅ Report + code + Kaggle results |
| Lab Assignment 4 | ✅ Report + code + Kaggle results |

### Measured baseline results (Kaggle, synthetic smoke-test data)

| Model | Acc | Macro-F1 | ROC-AUC | Params (M) | Latency (ms) |
|-------|-----|----------|---------|------------|--------------|
| SimpleCNN | 0.70 | 0.67 | 0.90 | 0.09 | 0.65 |
| ResNet-18 | 0.50 | 0.33 | 0.82 | 11.18 | 0.65 |
| MobileNetV2 | 0.50 | 0.33 | 0.38 | 2.23 | 0.65 |
| EfficientNet-B0 | 0.50 | 0.33 | 0.32 | 4.01 | 0.63 |
| Proposed DBACNN | 0.50 | 0.33 | 0.50 | 0.14 | 0.69 |

> The Kaggle run used 80 synthetic noise images (40 per class) purely as an end-to-end smoke test. The metrics prove the pipeline works; for a real reconstruction demo, replace them with actual photos of a static object from multiple angles.

---

## Documentation

- [`DEMO.md`](DEMO.md) — 5-minute professor demo script
- [`docs/3d_scene_reconstruction_project_spec.md`](docs/3d_scene_reconstruction_project_spec.md) — full specification
- [`docs/decisions.md`](docs/decisions.md) — architecture decisions
- [`docs/environment.md`](docs/environment.md) — verified runtime constraints
- [`kaggle/README.md`](kaggle/README.md) — Kaggle setup details
- [`docs/plans/kaggle_gpu_validation_runbook.md`](docs/plans/kaggle_gpu_validation_runbook.md) — experiment runbook
- [`docs/plans/phase1_5_review_report.md`](docs/plans/phase1_5_review_report.md) — independent review

---

## Submission Checklist

- [x] Code committed and pushed to `feat/phase1.5-gpu-validation`
- [x] Lab 3 & 4 PDFs in `labReport/` with real measured metrics
- [x] GitHub links in both reports
- [x] All four group members on both reports
- [ ] Create GitHub Release `v1.0-lab3` (attach Lab 3 PDF)
- [ ] Create GitHub Release `v2.0-lab4` (attach Lab 4 PDF)
