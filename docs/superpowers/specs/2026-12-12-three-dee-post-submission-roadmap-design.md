# ThreeDee Post-Submission Roadmap — Design Doc

**Date:** 2026-12-12  
**Author:** Main agent (OpenCode session)  
**Status:** Approved by human partner ("yes continue")

## Intent and Why

ThreeDee is a multi-view 2D-to-3D scene reconstruction platform. After course submission, the project needs to become a genuinely functional, technically defensible 3D reconstruction system with real experimental evidence. The final demonstration must show: upload photos/video → prepare dataset → estimate camera poses (COLMAP) → reconstruct (Nerfacto or Splatfacto) → inspect result → compare measured performance.

The honest audit found:
- The **engine** is substantially complete and real, but nerfacto/splatfacto training has **never been executed** (no NVIDIA GPU on dev host; Kaggle T4 ×2 environment is probe-validated but the Phase 1.5 ledger is empty).
- The **application layer** (backend, worker, frontend) is scaffolding/stubs — no real DB persistence, no worker job loop, no file upload, no frontend beyond dashboard.

## Goals (Priority Order)

**Priority A — Prove real reconstruction (Kaggle T4 ×2):**
- COLMAP SfM on Mip-NeRF 360 `Room` with registration quality inspection (not just exit code)
- Nerfacto training (smoke + real) and Splatfacto training (smoke + real) on same inputs
- `ns-eval` evaluation recording PSNR/SSIM/LPIPS
- All results recorded atomically in `phase1_5_ledger.json`
- Document tiny-cuda-nn MLP fallback performance impact

**Priority B — Make the application genuinely functional:**
- Backend DB persistence (replace in-memory dicts)
- Real file upload and storage
- Worker job claiming loop with SQLite persistence
- Worker → engine CLI connection (`shell=False`)
- Persisted run status, progress, logs, artifacts, metrics
- Cancellation and error reporting; abandoned job recovery
- Frontend: upload, config form, progress display, run detail, artifacts

**Priority C — Viewer and visualization:**
- Gaussian PLY viewer for splatfacto
- Rendered camera trajectories for nerfacto (labeled as non-interactive)
- Clear artifact identification

**Priority D — Scientific evaluation:**
- Controlled experiments (indoor/outdoor, image counts, resolutions)
- Nerfacto vs splatfacto on same inputs (fair comparison)
- Honest metrics: duration, peak VRAM, FPS, checkpoint size, preprocessing time

## Non-Goals

- Do NOT replace actual functionality with mocks (except CI-only mock engine, already labeled)
- Do NOT fabricate metrics, progress, or outputs
- Do NOT silently fall back from GPU to CPU for nerfacto/splatfacto
- Do NOT add Redis/Celery unless a demonstrated requirement justifies it
- Do NOT make Lab 3/4 classification the central architecture
- Do NOT commit large artifacts (checkpoints, .ply, .pt, datasets) to Git

## Anti-Goals (Failure Even If Technically Works)

- Fake dashboards with hardcoded progress percentages
- Fabricated reconstruction results
- Comparing models trained on different inputs without explaining the difference
- Claiming a rendered image sequence is an interactive 3D viewer

## Constraints (Non-Negotiable, from AGENTS.md and docs/decisions.md)

- Strict layer isolation: `engine/` never imports backend/worker/apps/fastapi/sqlalchemy/sqlite3
- Python 3.11 pin for `engine/` (`>=3.11,<3.12`); run via `uv run --project engine ...`
- No shell injection: `subprocess.run`/`Popen` with `shell=False` always
- No hardcoded machine paths or secrets; relative and portable configs
- No fabricated results or silent fallbacks; report `cpu_development`/`PENDING_GPU_VALIDATION` explicitly
- Atomic writes & safety; validate untrusted paths/files
- Engine remains independently executable
- Backend and frontend must not contain reconstruction algorithm implementations
- Explicit, versioned JSON contracts between components
- CPU development dependencies separate from CUDA dependencies
- Keep engine CPU lockfile untouched
- Detect hardware capabilities and fail clearly when unmet
- Local-first; no unnecessary infrastructure

## Approaches Considered

### Approach 1: Execute all Phase A tasks on Kaggle T4 ×2 (CHOSEN)
- Use existing Kaggle infrastructure (setup_gpu_env.py, probe_gpu.py, run_gpu_experiments.py)
- Run COLMAP, nerfacto, splatfacto, ns-eval on real Mip-NeRF 360 Room data
- Record results in `phase1_5_ledger.json`
- **Trade-off:** Cannot execute Kaggle jobs directly from this harness; must prepare scripts/notebooks and validate locally where possible. Kaggle execution is external.
- **Why chosen:** The GPU environment is already probe-validated; this is the only path to real reconstruction results.

### Approach 2: Run everything on local CPU host
- **Rejected:** Host has no NVIDIA GPU; nerfacto/splatfacto are GPU-gated and return `PENDING_GPU_VALIDATION`. Cannot produce real results.

### Approach 3: Use external SSH/Docker GPU target via `runtime/external.py`
- **Rejected:** No external GPU host configured; would require additional infrastructure not yet available.

## Design Decisions (Already Made by the Project)

| Decision | Source |
|----------|--------|
| Python 3.11.16 isolated env for engine | docs/decisions.md #001 |
| Separate root pyproject.toml for app + worker | docs/decisions.md #002 |
| `cpu_development` profile + `external_engine` GPU guard; no silent CPU fallback | docs/decisions.md #003 |
| Phase 1.5 GPU validation in separate Kaggle env; physical vs visible GPU indices | docs/decisions.md #004 |
| Worker → engine via CLI subprocess (`shell=False`) + versioned JSON contracts | docs/decisions.md #002 + spec Section 4 |
| SQLite for metadata only; filesystem for large data | spec Section 8 |
| No Celery/Redis/Kafka in MVP | spec Section 12 |
| Mip-NeRF 360 `Room` as initial scene | spec Section 11 + Phase 1.5 protocol |
| tiny-cuda-nn blocked; nerfacto uses native PyTorch MLP fallback | docs/environment.md + README |

## What's Left to the Builder

The roadmap is split into four phases with bounded tasks:

**Phase A (GPU validation on Kaggle):** A1–A8 as listed in the roadmap.  
**Phase B (Application):** B1–B8 as listed.  
**Phase C (Viewer):** C1–C3 as listed.  
**Phase D (Evaluation):** D1–D3 as listed.

Each task has acceptance criteria and dependencies. The builder should execute one bounded task at a time, with the reviewer inspecting the actual diff and rerunning relevant tests.

## Next Immediate Task

**Task A1:** COLMAP SfM on Mip-NeRF 360 `Room` scene. Validate registration quality (inspect poses, not just exit code). Acceptance: COLMAP completes with registered/total ratio ≥ 0.5; `transforms.json` exported with valid camera poses.
