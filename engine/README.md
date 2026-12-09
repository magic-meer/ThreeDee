# scene-engine

Isolated 3D scene reconstruction engine package pinned to Python `3.11.16` (`>=3.11,<3.12`).

## Boundaries

- Must never import `backend`, `worker`, `apps`, `fastapi`, `sqlalchemy`, or `sqlite3`.
- Uses `shell=False` for all subprocess probes and external tool invocations.
- Detects hardware capabilities explicitly via `scene_engine.hardware.inspect_environment()`.

## Setup & Tests

```bash
uv sync --project engine --extra dev
uv run --project engine pytest -v
```
