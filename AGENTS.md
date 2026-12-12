# AGENTS.md

Instructions for AI coding agents working in this repository.

## Required Reading

1. Read `docs/3d_scene_reconstruction_project_spec.md` and `docs/decisions.md` before making architectural or interface changes.
2. Check `docs/environment.md` for verified host and engine runtime constraints.

## Non-Negotiable Engineering Rules

- **Strict layer isolation:** `engine/` must NEVER import `backend`, `worker`, `apps`, `fastapi`, `sqlalchemy`, or `sqlite3`. Keep `engine/pyproject.toml` independent from the root `pyproject.toml`.
- **Python 3.11 pin for `engine/`:** `engine/.python-version` is pinned to `3.11.16` (`requires-python = ">=3.11,<3.12"`). Run engine commands through `uv run --project engine ...`.
- **No shell injection:** Always pass argument lists with `shell=False` to `subprocess.run` / `subprocess.Popen`.
- **No fabricated results or silent fallbacks:** Never fake metrics, progress, or outputs. Never silently fall back from GPU to CPU for full `nerfacto`/`splatfacto` training; report `cpu_development` / `PENDING_GPU_VALIDATION` explicitly.
- **No hardcoded machine paths or secrets:** Keep configs relative and portable; do not commit `.env`, datasets, checkpoints, `.ply`, `.ckpt`, or `.pt` files.
- **Atomic writes & safety:** Validate untrusted paths/files and write manifests atomically.

## Verification Commands

```bash
python3 scripts/check_environment.py
(cd engine && uv run pytest -v)   # run from engine/: the root invocation also collects backend/worker tests, which need the root venv
uv run pytest backend/tests worker/tests -v
```
