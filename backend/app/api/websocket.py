"""WebSocket endpoint streaming run state changes from the database.

The worker is the only writer of run status/progress/heartbeat; this endpoint
polls the shared SQLite row and forwards changes as JSON events. It never
invents progress: an event is sent only when a watched field actually changed.
"""

from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.app.api.routes.runs import _run_to_dict
from backend.app.db.models import Run
from backend.app.db.session import get_session

router = APIRouter(tags=["websocket"])

WS_POLL_SECONDS = 1.0


def _snapshot(run_id: str) -> dict | None:
    session = get_session()
    try:
        run = session.get(Run, run_id)
        return _run_to_dict(run) if run is not None else None
    finally:
        session.close()


def _watch_key(snapshot: dict) -> tuple:
    return (
        snapshot["status"],
        json.dumps(snapshot["progress"], sort_keys=True),
        snapshot["heartbeat_at"],
        json.dumps(snapshot["error"], sort_keys=True),
    )


def _changed_event(previous: tuple, current: dict) -> str:
    if previous[0] != current["status"]:
        return "status_changed"
    if previous[1] != json.dumps(current["progress"], sort_keys=True):
        return "progress"
    if previous[3] != json.dumps(current["error"], sort_keys=True):
        return "error"
    return "heartbeat"


@router.websocket("/ws/runs/{run_id}")
async def run_websocket(websocket: WebSocket, run_id: str) -> None:
    """Send the current run snapshot, then one event per actual change."""
    await websocket.accept()
    snapshot = _snapshot(run_id)
    if snapshot is None:
        await websocket.send_json({"type": "error", "run_id": run_id, "error": "Run not found"})
        await websocket.close(code=4404)
        return

    await websocket.send_json({"type": "snapshot", "run_id": run_id, "run": snapshot})
    last = _watch_key(snapshot)
    try:
        while True:
            try:
                # Wait for a client message (ignored) or the poll interval,
                # whichever comes first; this also notices a disconnect.
                await asyncio.wait_for(websocket.receive_text(), timeout=WS_POLL_SECONDS)
            except asyncio.TimeoutError:
                pass
            current = _snapshot(run_id)
            if current is None:
                await websocket.send_json(
                    {"type": "error", "run_id": run_id, "error": "Run not found"}
                )
                await websocket.close(code=4404)
                return
            key = _watch_key(current)
            if key == last:
                continue
            event = _changed_event(last, current)
            last = key
            await websocket.send_json(
                {"type": "update", "run_id": run_id, "event": event, "run": current}
            )
    except WebSocketDisconnect:
        return
    except RuntimeError:
        # The peer closed the socket while we were polling.
        return
