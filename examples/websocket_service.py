"""
WebSocket audio-streaming service template for Omega-KWS v2.6.

Receives 16 kHz mono float32 (or int16) PCM frames over WebSocket, processes
them through OmegaKWSEngine in 1,280-sample (80 ms) hops, and pushes JSON
TriggerEvent payloads back to connected clients.

Requires optional runtime dependency: `pip install websockets`
"""
from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import asyncio
import json
from pathlib import Path
from typing import Any

import numpy as np

from omega_kws import OmegaKWSEngine


class OmegaWebSocketHandler:
    """Per-connection streaming handler wrapping an isolated OmegaKWSEngine state."""

    def __init__(self, config_path: Path, profiles_dir: Path, profile: str = "balanced") -> None:
        self.engine = OmegaKWSEngine.from_config(
            config_path=config_path,
            profile=profile,
            profiles_dir=profiles_dir,
        )

    async def handle_client(self, websocket: Any) -> None:
        self.engine.reset()
        async for message in websocket:
            if isinstance(message, bytes):
                pcm = np.frombuffer(message, dtype=np.float32)
                events = self.engine.process_pcm(pcm)
                for ev in events:
                    await websocket.send(json.dumps(ev.to_dict(), ensure_ascii=True))
            elif isinstance(message, str):
                cmd = json.loads(message)
                if cmd.get("action") == "reset":
                    self.engine.reset()
                    await websocket.send(json.dumps({"status": "reset_ok"}))


async def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    import websockets  # Optional service dependency

    root = Path(__file__).resolve().parent.parent
    config_path = root / "models" / "runtime_config.json"
    profiles_dir = root / "profiles"

    async def _dispatch(websocket: Any) -> None:
        handler = OmegaWebSocketHandler(config_path=config_path, profiles_dir=profiles_dir)
        await handler.handle_client(websocket)

    async with websockets.serve(_dispatch, host, port):
        print(f"Omega-KWS WebSocket service listening on ws://{host}:{port}")
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(serve())
