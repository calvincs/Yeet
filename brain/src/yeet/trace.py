"""Privacy-filtered Trace Recorder, LoRA Training Exporter, and Tiered Debug/Trace Recording."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

from yeet.perf import LOG_LEVELS, normalize_log_level


def _summarize_prompt_messages(messages: list[dict[str, Any]], tail: int = 4) -> list[dict[str, Any]]:
    """Strip base64 images and trim oversized blobs so trace prompt snapshots stay fast & readable."""
    out: list[dict[str, Any]] = []
    for m in messages[-tail:]:
        role = m.get("role")
        content = m.get("content")
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, dict) and p.get("type") == "image_url":
                    url = str((p.get("image_url") or {}).get("url") or "")
                    parts.append({"type": "image_url", "bytes_b64": len(url)})
                elif isinstance(p, dict) and p.get("type") == "text":
                    txt = str(p.get("text") or "")
                    parts.append({"type": "text", "text": txt[:400]})
                else:
                    parts.append(str(p)[:120])
            out.append({"role": role, "content": parts})
        elif isinstance(content, str):
            out.append({"role": role, "content": content[:600]})
        else:
            rec: dict[str, Any] = {"role": role}
            if m.get("tool_calls"):
                rec["tool_calls"] = [
                    {"name": (tc.get("function") or {}).get("name"), "id": tc.get("id")}
                    for tc in m["tool_calls"]
                ]
            out.append(rec)
    return out


class TraceRecorder:
    def __init__(
        self,
        root: Path,
        enabled: bool = True,
        max_days: int = 30,
        max_gb: float = 2.0,
        *,
        level: str = "normal",
        session_id: str | None = None,
    ) -> None:
        self.root = root
        self.enabled = enabled
        self.max_days = max_days
        self.max_gb = max(0.0, float(max_gb))
        self.level = normalize_log_level(level)
        # Preserve an explicit empty string ("", e.g. unattributed SessionDaemon(perf=None) runs)
        # while giving standalone/one-shot recorders (omitted session_id) a local session ID.
        self.session_id = f"trace-{uuid.uuid4().hex[:8]}" if session_id is None else session_id
        self._current_path: Path | None = None
        if enabled:
            self.root.mkdir(parents=True, exist_ok=True)
            os.chmod(self.root, 0o700)
            self._prune()

    @property
    def level_num(self) -> int:
        return LOG_LEVELS[self.level]

    def set_level(self, level: str) -> str:
        self.level = normalize_log_level(level)
        return self.level

    def start_job(self, request: str, *, job_id: str = "") -> None:
        if not self.enabled:
            return
        jid = job_id or f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        fname = f"{time.strftime('%Y%m%d-%H%M%S')}-{jid}.jsonl" if job_id else f"{jid}.jsonl"
        self._current_path = self.root / fname
        self._write({
            "type": "start",
            "at": time.time(),
            "session": self.session_id,
            "job_id": jid,
            "level": self.level,
            "request": request,
        })

    def record_turn(
        self,
        *,
        turn: int,
        content: str,
        tool_calls: list[dict[str, Any]],
        withheld: bool = False,
        model_id: str = "",
        tier: str = "",
        finish_reason: str = "",
        latency_ms: float = 0.0,
        messages_snapshot: list[dict[str, Any]] | None = None,
    ) -> None:
        if not self.enabled or not self._current_path:
            return
        if withheld:
            self._write({"type": "withheld", "turn": turn, "at": time.time()})
            return
        rec: dict[str, Any] = {
            "type": "turn",
            "turn": turn,
            "at": time.time(),
            "content": content,
            "tool_calls": tool_calls,
        }
        if self.level_num >= 1:
            if model_id:
                rec["model_id"] = model_id
            if tier:
                rec["tier"] = tier
            if finish_reason:
                rec["finish_reason"] = finish_reason
            if latency_ms:
                rec["latency_ms"] = round(latency_ms, 1)
        if self.level_num >= 2 and messages_snapshot:
            rec["prompt_tail"] = _summarize_prompt_messages(messages_snapshot, tail=5)
        self._write(rec)

    def record_event(
        self,
        kind: str,
        *,
        turn: int = 0,
        min_level: str = "debug",
        withheld: bool = False,
        **data: Any,
    ) -> None:
        """Record rich debug/trace events (tool results, live overrides, checkpoints, frames)."""
        if not self.enabled or not self._current_path:
            return
        if self.level_num < LOG_LEVELS.get(min_level, 1):
            return
        if withheld:
            self._write({"type": "withheld", "turn": turn, "at": time.time(), "kind": kind})
            return
        self._write({"type": kind, "turn": turn, "at": time.time(), **data})

    def finish(self, status: str, *, summary: str = "") -> str | None:
        if not self.enabled or not self._current_path:
            return None
        rec: dict[str, Any] = {"type": "end", "at": time.time(), "status": status}
        if summary and self.level_num >= 1:
            rec["summary"] = summary[:400]
        self._write(rec)
        p = str(self._current_path)
        self._prune()
        self._current_path = None
        return p

    def _write(self, obj: dict[str, Any]) -> None:
        assert self._current_path is not None
        with self._current_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        os.chmod(self._current_path, 0o600)

    def _prune(self) -> None:
        cutoff = time.time() - self.max_days * 86400
        active = self._current_path.resolve() if self._current_path is not None else None
        remaining: list[tuple[float, str, Path, int]] = []
        total_bytes = 0
        for p in self.root.glob("*.jsonl"):
            try:
                is_active = active is not None and p.resolve() == active
            except OSError:
                is_active = self._current_path is not None and p == self._current_path
            try:
                st = p.stat()
            except OSError:
                continue
            if not is_active and st.st_mtime < cutoff:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
                continue
            total_bytes += st.st_size
            if not is_active:
                remaining.append((st.st_mtime, p.name, p, st.st_size))

        max_bytes = int(self.max_gb * (1024 ** 3))
        if max_bytes >= 0 and total_bytes > max_bytes:
            remaining.sort(key=lambda item: (item[0], item[1]))
            for _, _, p, sz in remaining:
                if total_bytes <= max_bytes:
                    break
                try:
                    p.unlink(missing_ok=True)
                    total_bytes -= sz
                except OSError:
                    pass


def export_training_jsonl(
    traces_dir: Path,
    out_file: Path,
    only_done: bool = True,
    *,
    require_session: bool = True,
) -> int:
    """Export verified traces into OpenAI/LoRA chat JSONL format.

    When `require_session=True` (default), skips traces whose `start` record has no
    truthy `session` field (such as unattributed daemon/test traces with `session=""`).
    """
    count = 0
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as out:
        for p in sorted(traces_dir.glob("*.jsonl")):
            rows: list[dict[str, Any]] = []
            for raw_line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
            if not rows:
                continue
            start_rec = next((r for r in rows if r.get("type") == "start"), None)
            if start_rec is None:
                continue
            if require_session and not start_rec.get("session"):
                continue
            status = next((r.get("status") for r in reversed(rows) if r.get("type") == "end"), "")
            if only_done and status != "done":
                continue
            req = str(start_rec.get("request") or "")
            turns = [r for r in rows if r.get("type") == "turn"]
            if not req or not turns:
                continue
            sample = {
                "job_id": p.stem,
                "status": status,
                "messages": [
                    {"role": "user", "content": req},
                    {"role": "assistant", "content": json.dumps([t["tool_calls"] for t in turns])},
                ],
            }
            out.write(json.dumps(sample, ensure_ascii=False) + "\n")
            count += 1
    return count
