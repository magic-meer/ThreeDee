# Handoff — Phase 2 (Application)

This file is the recovery point for interrupted work. Update it in every pull request.

## Current state

| Item | Value |
|---|---|
| Milestone | Phase 2 — application |
| Branch | `feat/phase2-core-config` (PR 1) |
| Last completed | PR 1: backend core config, safe storage paths, logging, engine resolver |
| Next task | PR 2: DB session, models, Alembic migration (`feat/phase2-db`) |
| Engine status | Phase 1 complete; real GPU runs still `PENDING_GPU_VALIDATION` |

## Verified on this machine

```powershell
# Engine tests must run from engine/ so pytest uses engine/pyproject.toml
Push-Location engine
uv run --python 3.11.15 --offline pytest -q
Pop-Location
# engine/tests: 53 passed, 1 skipped (Tiny NeRF needs the torch extra)

.\.venv\Scripts\python.exe -m pytest -q
# backend/tests: 23 passed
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
  later PR/CI task.
- **Engine resolver:** tries `ENGINE_EXECUTABLE`, then `engine/.venv/Scripts/scene-engine.exe`,
  `.venv/Scripts/scene-engine`, `.venv/bin/scene-engine`, then `uv run --project engine`
  (honoring `ENGINE_PYTHON`). Set `ENGINE_PYTHON=3.11.15` in `.env` on this host.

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
```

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

- Push access: `Muhammad-Ali006` currently gets HTTP 403 on `magic-meer/ThreeDee`.
  Repo owner must push the branch or grant write access.
- Real Nerfacto/Splatfacto runs: blocked on Kaggle `tiny-cuda-nn` build; Splatfacto
  (gsplat) should be validated first.
