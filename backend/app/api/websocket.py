"""WebSocket endpoint for live run updates with polling fallback."""

from __future__ import annotations

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter(tags=["websocket"])


@router.websocket("/ws/runs/{run_id}")
async def run_websocket(websocket: WebSocket, run_id: str) -> None:
    """WebSocket for live job updates."""
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            # Echo-based placeholder; real implementation streams job events.
            await websocket.send_json(
                {
                    "type": "event",
                    "run_id": run_id,
                    "event": "ack",
                    "payload": {"received": data},
                }
            )
    except WebSocketDisconnect:
        return
