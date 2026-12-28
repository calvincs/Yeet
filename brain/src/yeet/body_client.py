"""Async Unix-socket JSON-RPC client for Rust yeet-body + MockBodyClient for unit/replay tests."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path
from typing import Any, Callable

from PIL import Image


class BodyError(RuntimeError):
    pass


class BodyClient:
    """Connects to yeet-body over $XDG_RUNTIME_DIR/yeet/body.sock."""

    def __init__(self, sock_path: Path, on_event: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.sock_path = sock_path
        self._on_event = on_event
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._write_lock = asyncio.Lock()
        self._next_id = 1
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._rx_task: asyncio.Task[None] | None = None

    async def connect(self) -> None:
        # High stream limit (32 MiB) so large base64 JPEG capture frames never trip LimitOverrunError!
        self._reader, self._writer = await asyncio.open_unix_connection(
            str(self.sock_path),
            limit=32 * 1024 * 1024,
        )
        self._rx_task = asyncio.create_task(self._read_loop())

    async def close(self) -> None:
        if self._rx_task:
            self._rx_task.cancel()
        if self._writer:
            self._writer.close()
            try:
                await self._writer.wait_closed()
            except Exception:
                pass
        self._reader = None
        self._writer = None

    async def _read_loop(self) -> None:
        assert self._reader is not None
        err_msg = "yeet-body socket closed"
        try:
            while True:
                raw = await self._reader.readline()
                if not raw:
                    break
                msg = json.loads(raw.decode("utf-8"))
                if "event" in msg:
                    if self._on_event:
                        self._on_event(msg)
                    continue
                rid = msg.get("id")
                fut = self._pending.pop(rid, None)
                if fut and not fut.done():
                    fut.set_result(msg)
        except asyncio.CancelledError:
            return
        except Exception as e:
            err_msg = f"yeet-body reader failed: {e}"
        finally:
            self._writer = None
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(BodyError(err_msg))
            self._pending.clear()

    async def call(self, method: str, params: dict[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
        if not self._writer:
            raise BodyError("not connected to yeet-body")
        rid = self._next_id
        self._next_id += 1
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        payload = (json.dumps({"id": rid, "method": method, "params": params or {}}) + "\n").encode("utf-8")
        try:
            async with self._write_lock:
                if not self._writer:
                    raise BodyError("not connected to yeet-body")
                self._writer.write(payload)
                await self._writer.drain()
            msg = await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._pending.pop(rid, None)
        if msg.get("error"):
            raise BodyError(str(msg["error"]))
        return msg.get("result") or {}


class MockBodyClient:
    """In-process mock body for offline unit tests and deterministic replays."""

    def __init__(self, width: int = 1920, height: int = 1080, connector: str = "HDMI-1") -> None:
        self.width = width
        self.height = height
        self.connector = connector
        self.hands_state = "free"
        self.epoch = 0
        self.acts: list[dict[str, Any]] = []
        self.bar_updates: list[dict[str, Any]] = []
        self.drawings: list[dict[str, Any]] = []
        self.facts: dict[str, Any] = {
            "windows": [
                {
                    "id": 1,
                    "app_id": "mock.editor",
                    "title": "Untitled",
                    "monitor": connector,
                    "focused": True,
                    "rect": {"x": 0, "y": 0, "w": width, "h": height},
                }
            ],
            "locked": False,
            "monitors": [[connector, {"x": 0, "y": 0, "w": width, "h": height}]],
            "modal": None,
            "bar_rect": None,
        }
        self._frame_id = 1
        self._approvals: dict[str, dict[str, Any]] = {}

    async def connect(self) -> None:
        pass

    async def close(self) -> None:
        pass

    async def call(self, method: str, params: dict[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
        p = params or {}
        if method == "ping":
            return {"ok": True, "hands": self.hands_state, "epoch": self.epoch, "connector": self.connector}
        if method == "hands_state":
            return {"state": self.hands_state, "epoch": self.epoch}
        if method == "stop":
            self.hands_state = "stopped"
            self.epoch += 1
            return {"state": self.hands_state, "epoch": self.epoch}
        if method == "user_continue":
            self.hands_state = "free"
            return {"state": self.hands_state, "epoch": self.epoch}
        if method == "get_facts":
            return self.facts
        if method == "set_bar":
            self.bar_updates.append(p)
            return {"ok": True}
        if method == "draw":
            self.drawings.append(p)
            return {"ok": True}
        if method == "clear_drawings":
            self.drawings.clear()
            return {"ok": True}
        if method == "stop_glide":
            return {"ok": True}
        if method == "wait_frame":
            self._frame_id += 1
            return {"changed": True, "frame_id": self._frame_id, "screen_hash": "123456789"}
        if method == "capture":
            img = Image.new("RGB", (320, 180), color=(32, 36, 44))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=75)
            self._frame_id += 1
            return {
                "frame_id": self._frame_id,
                "screen_hash": "123456789",
                "monitor_w": self.width,
                "monitor_h": self.height,
                "width": 320,
                "height": 180,
                "jpeg_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
            }
        if method == "request_approval":
            aid = f"mock-appr-{len(self._approvals) + 1}"
            self._approvals[aid] = {"granted": False, "digest": p.get("action_digest", "")}
            return {"approval_id": aid, "screen_hash": "123456789"}
        if method == "grant_approval":
            self._approvals[p["approval_id"]]["granted"] = True
            return {"ok": True}
        if method == "act":
            if self.hands_state != "free":
                raise BodyError("hands halted")
            if p.get("risk") == "hard":
                aid = p.get("approval_id")
                if not aid or not self._approvals.get(aid, {}).get("granted"):
                    raise BodyError("approval required")
                self._approvals.pop(aid, None)
            self.acts.append(p)
            return {"end": "completed", "epoch": self.epoch}
        return {"ok": True}
