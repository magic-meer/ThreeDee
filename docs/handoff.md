# Handoff — Phase 2 (Application)

This file is the recovery point for interrupted work. Update it in every pull request.

## Current state

| Item | Value |
|---|---|
| Milestone | Phase 2 — application |
| Branch | `feat/phase2-datasets` (PR 5), stacked on `feat/phase2-projects` (PR 4) -> `feat/phase2-api` (PR 3) -> `feat/phase2-db` (PR 2) -> `feat/phase2-core-config` (PR 1); every PR targets `main` |
| Last completed | PR 5: dataset creation, safe image/video upload, image validation via engine CLI, manifest read endpoint |
| Next task | PR 6: preprocessing/worker (`prepare`), run queue, and video validation |
| Engine status | Phase 1 complete; real GPU runs still `PENDING_GPU_VALIDATION` |

## Verified on this machine

```powershell
# Engine tests must run from engine/ so pytest uses engine/pyproject.toml
Push-Location engine
uv run --python 3.11.15 --offline pytest -q
Pop-Location
# engine/tests: 53 passed, 1 skipped (Tiny NeRF needs the torch extra)

.\.venv\Scripts\python.exe -m pytest -q
# backend/tests: 64 passed

.\.venv\Scripts\alembic.exe upgrade head
.\.venv\Scripts\alembic.exe check
# 0001 (head); "No new upgrade operations detected."

.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --port 8010
# GET /api/v1/health -> {"status":"ok",...,"checks":{"api":"ok","database":"ok"}}
# Project smoke: POST 201, GET 200, PATCH 200, DELETE 204, GET-after-delete 404
# Dataset smoke: create 201, upload 200, validate 200 (ready), GET 200
# Manifest before prepare -> 409 {"code":"manifest_not_ready"}
```

Engine doctor on this host: `os=Windows`, `cpu_cores=4`, no NVIDIA GPU,
`recommended_profile=cpu_development`, `gpu_validation_status=PENDING_GPU_VALIDATION`.
Missing tools: `ffmpeg`, `colmap`, `nvidia-smi`, Nerfstudio CLIs. No SQLite install is
needed — Python ships the `sqlite3` module (3.49.1 here).

## Environment notes (Windows dev host)

- **Engine pin:** `engine/.python-version` requests `3.11.16`, but uv's registry only
  offers up to `3.11.15`. Always pass `--python 3.11.15` and the offline flag:
  `uv run --project engine --python 3.11.15 --offline ...`. Do not edit the engine pin
  or `engine/uv.lock` from this branch.
- **Slow PyPI link (~70 KB/s):** install with
  `--default-index https://pypi.tuna.tsinghua.edu.cn/simple`, then restore any
  mirror-generated lock with `git checkout -- engine/uv.lock`. Do not commit mirror URLs.
- **App environment:** root `.venv` is Python 3.13 (`uv sync --extra dev --no-install-project`).
  There is intentionally no committed root `uv.lock` yet; it will be added from PyPI in a
  later PR/CI task. Multipart uploads require `python-multipart` (declared in
  `pyproject.toml`, installed into the root venv).
- **Engine resolver:** tries `ENGINE_EXECUTABLE`, then `engine/.venv/Scripts/scene-engine.exe`,
  `.venv/Scripts/scene-engine`, `.venv/bin/scene-engine`, then `uv run --project engine`
  (honoring `ENGINE_PYTHON`). Set `ENGINE_PYTHON=3.11.15` in `.env` on this host.
- **Database:** SQLite metadata only. `DATABASE_URL` defaults to
  `sqlite:///./storage/scene_reconstruction.db` and relative SQLite paths are anchored to
  the repo root. The engine enables `foreign_keys=ON`, WAL, `synchronous=NORMAL`, and a
  30s busy timeout on every connection. Timestamps are written as UTC (SQLite returns
  them naive on read).
- **Schema head:** `0001`. Applied with `.\.venv\Scripts\alembic.exe upgrade head`;
  parity enforced by `alembic check` and `test_migration_matches_models`.
- **HTTP API:** all routes live under `/api/v1`. Failing requests return
  `{"error": {"code", "message", "details"}}` for 4xx and 5xx. The app creates the SQLite
  engine in its lifespan and disposes it on shutdown; `/api/v1/health` returns `503` with
  `status=degraded` when the `SELECT 1` probe fails. Start it with
  `.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload`.
- **Projects API:** `/api/v1/projects` supports list/create/get/patch/delete over SQLite
  metadata. Names are trimmed and limited to 200 characters; `PATCH` accepts partial
  changes and `{"description": null}` clears the description. DELETE removes metadata only
  and relies on foreign-key cascades for datasets, runs, artifacts, metrics, and
  comparisons; deleting project files is deferred to a later storage-cleanup task.
- **Datasets API:** `POST /projects/{id}/datasets` creates metadata plus
  `storage/uploads/{dataset_id}/original/`; `POST /datasets/{id}/files` streams multipart
  images or one video with atomic writes, extension/magic checks, filename traversal
  rejection, `MAX_UPLOAD_MB`, `MAX_IMAGES_PER_DATASET`, and free-disk checks. Image
  validation runs synchronously through `scene-engine validate-dataset --json` and stores
  a sanitized report; video validation is deferred to the preprocessing worker. The
  manifest endpoint returns `409 manifest_not_ready` until `prepare` writes
  `storage/datasets/{dataset_id}/dataset_manifest.json`. `prepared_dataset`/ZIP input and
  file deletion are deferred.

## Commands

```powershell
# App tests
.\.venv\Scripts\python.exe -m pytest -q

# Engine baseline (run from engine/ to use engine/pyproject.toml testpaths)
Push-Location engine
uv run --python 3.11.15 --offline pytest -q
Pop-Location

# Engine doctor (from repository root)
uv run --project engine --python 3.11.15 --offline scene-engine doctor --json

# Database: apply schema / verify parity
.\.venv\Scripts\alembic.exe upgrade head
.\.venv\Scripts\alembic.exe check

# API dev server (from repository root)
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --port 8000
```

## Branch stack

`feat/phase2-core-config` (PR 1) -> `feat/phase2-db` (PR 2) -> `feat/phase2-api` (PR 3)
-> `feat/phase2-projects` (PR 4) -> `feat/phase2-datasets` (PR 5). Every PR targets
`magic-meer:main` directly. Until a
parent PR merges, GitHub's three-dot diff also shows the parent commits; once the parent
merges, the child PR collapses to its own changes - no retarget, rebase, or force-push
needed. Merge in order. Push branches to the `fork` remote (`Muhammad-Ali006:ThreeDee`);
direct pushes to `origin` return HTTP 403.

## Working agreement

- One branch and one PR per task; branch from the latest `origin/main`.
- Commit in small conventional commits; push after every completed sub-step so
  interrupted work is never lost.
- Never modify `engine/` sources, `engine/uv.lock`, or its torch index from Phase 2 work.
- No fabricated progress, metrics, or results; GPU paths stay `PENDING_GPU_VALIDATION`
  until real Kaggle evidence exists.
- Report format per branch: changed files, exact verification commands, next task,
  blockers. The PR body is pasted by the repo owner (no `gh` CLI on this host).

## Blockers

- Push access: `Muhammad-Ali006` gets HTTP 403 on `magic-meer/ThreeDee`. The working path
  is pushing to the `fork` remote and opening cross-repo PRs to `main`; the repo owner
  must review and merge. Patch files under `%TEMP%\opencode\ThreeDee-pr<N>` are the fallback.
- Real Nerfacto/Splatfacto runs: blocked on Kaggle `tiny-cuda-nn` build; Splatfacto
  (gsplat) should be validated first.
- Video validation and normalized manifests: blocked on the preprocessing worker
  (`scene-engine prepare`) and local FFmpeg/COLMAP; PR 5 stores video and defers these
  steps explicitly.
