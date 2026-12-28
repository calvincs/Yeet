"""Background coding task manager with file checkout locks, optimistic CAS
conflict detection, and WayBack UndoLedger integration.
"""

from __future__ import annotations

import asyncio
import difflib
import hashlib
import inspect
import json
import os
import re
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from yeet.config import Config, ModelConfig, resolve_model_preset
from yeet.file_locks import FileLockRegistry, canonicalize_path
from yeet.model import ModelClient
from yeet.undo import UndoLedger


MAX_ACTIVE_TASKS = 2
MAX_INPUT_BYTES = 24_000


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(p: Path) -> str:
    try:
        h = hashlib.sha256()
        with p.open("rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return ""


def _atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text to `path` via a sibling temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    orig_mode: int | None = None
    if path.exists():
        try:
            orig_mode = path.stat().st_mode & 0o7777
        except OSError:
            orig_mode = None

    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        if orig_mode is not None:
            try:
                os.chmod(tmp_path, orig_mode)
            except OSError:
                pass
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _diff_counts(old_text: str, new_text: str) -> tuple[int, int]:
    """Return `(added_lines, removed_lines)` computed via `difflib.unified_diff`."""
    added = 0
    removed = 0
    for line in difflib.unified_diff(
        old_text.splitlines(),
        new_text.splitlines(),
        lineterm="",
    ):
        if line.startswith("+++") or line.startswith("---") or line.startswith("@@"):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            removed += 1
    return added, removed


def _staged_path_for(canon_path: str, task_id: str) -> Path:
    """Return a task-scoped staging path so sequential tasks never overwrite each other."""
    return Path(f"{canon_path}.{task_id}.yeet-staged")


def _target_from_staged(staged_str: str, task_id: str) -> str | None:
    """Extract the target path string from a task-scoped (or legacy) staged file path."""
    per_task_suffix = f".{task_id}.yeet-staged"
    if staged_str.endswith(per_task_suffix):
        return staged_str[: -len(per_task_suffix)]
    legacy_suffix = ".yeet-staged"
    if staged_str.endswith(legacy_suffix):
        return staged_str[: -len(legacy_suffix)]
    return None


@dataclass
class _FileSnapshot:
    path: str
    existed: bool
    sha256: str
    old_text: str


@dataclass
class BgTask:
    task_id: str
    goal: str
    files: list[str]
    status: str  # "queued" | "running" | "applying" | "done" | "conflict" | "review" | "failed" | "cancelled" | "discarded"
    model_label: str
    started_at: float
    finished_at: float | None = None
    summary: str = ""
    diff_summary: str = ""
    staged_files: list[str] = field(default_factory=list)
    applied_files: list[str] = field(default_factory=list)
    baselines: dict[str, dict[str, Any]] = field(default_factory=dict)
    mode: str = "auto"
    undo_job_id: str = ""
    error: str = ""
    gpu_serialized: bool = False

    def to_dict(self) -> dict[str, Any]:
        end = self.finished_at if self.finished_at is not None else time.time()
        return {
            "task_id": self.task_id,
            "goal": self.goal,
            "files": list(self.files),
            "status": self.status,
            "model_label": self.model_label,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_s": round(max(0.0, end - self.started_at), 2),
            "summary": self.summary,
            "diff_summary": self.diff_summary,
            "staged_files": list(self.staged_files),
            "applied_files": list(self.applied_files),
            "undo_job_id": self.undo_job_id,
            "error": self.error,
            "gpu_serialized": self.gpu_serialized,
        }


_FENCE_RE = re.compile(r"```([a-zA-Z0-9_.\-/]*)\s*\n(.*?)```", re.DOTALL)
_ELISION_MARKER_RE = re.compile(
    r"(?im)(?:"
    r"\.\.\.\s*existing\s+code"
    r"|//\s*\.\.\.\s*(?:rest\s+of|existing|unchanged|omitted)"
    r"|#\s*\.\.\.\s*(?:rest\s+of|existing|unchanged|omitted)"
    r"|/\*\s*\.\.\.\s*\*/"
    r"|<!--\s*\.\.\.\s*(?:existing|rest\s+of|unchanged|omitted)?\s*-->"
    r")"
)


def _has_new_elision_marker(old_text: str, new_content: str) -> bool:
    """Return True if `new_content` introduces a placeholder elision marker not already in `old_text`."""
    old_low = old_text.lower()
    for m in _ELISION_MARKER_RE.finditer(new_content):
        if m.group(0).lower() not in old_low:
            return True
    return False


def _try_parse_json_payload(raw_text: str) -> dict[str, Any] | None:
    """Attempt to extract a JSON object with a `files` list from `raw_text`."""
    text = (raw_text or "").strip()
    if not text:
        return None

    candidates: list[str] = [text]
    for lang, body in _FENCE_RE.findall(text):
        if lang.lower() in ("", "json", "jsonc"):
            candidates.append(body.strip())

    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1])

    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("files"), list):
            return obj
    return None


def _resolve_target_path(raw_path: str, allowed_paths: list[str]) -> str | None:
    """Match a model-returned path strictly against the checked-out `allowed_paths`."""
    if not raw_path:
        return None
    cleaned = raw_path.strip().strip("`'\"")
    if not cleaned:
        return None
    if cleaned in allowed_paths:
        return cleaned
    try:
        canon = canonicalize_path(cleaned)
        if canon in allowed_paths:
            return canon
    except Exception:
        pass

    # Fallback: unique basename match among checked-out files.
    base = Path(cleaned).name
    matches = [p for p in allowed_paths if Path(p).name == base]
    if len(matches) == 1:
        return matches[0]
    return None


def _parse_coder_response(
    raw_text: str,
    allowed_paths: list[str],
) -> tuple[str, dict[str, str], bool]:
    """Parse model output into `(summary, {canon_path: new_content}, used_fallback)`.

    Supports strict JSON (`{"summary": "...", "files": [{"path": "...", "content": "..."}]}`)
    with resilient fenced-code fallback (`used_fallback=True`).
    """
    payload = _try_parse_json_payload(raw_text)
    if payload is not None:
        summary = str(payload.get("summary") or "").strip()
        updates: dict[str, str] = {}
        for item in payload.get("files") or []:
            if not isinstance(item, dict):
                continue
            raw_p = str(item.get("path") or "")
            content = item.get("content")
            if not isinstance(content, str):
                continue
            target = _resolve_target_path(raw_p, allowed_paths)
            if target is not None:
                updates[target] = content
        if updates:
            return summary, updates, False

    # Fallback: extract fenced code blocks.
    blocks = list(_FENCE_RE.finditer(raw_text or ""))
    if not blocks:
        return "", {}, False

    if len(allowed_paths) == 1:
        # Single checked-out file: pick the last non-json (or only) fenced block.
        chosen = blocks[-1].group(2)
        for m in reversed(blocks):
            if m.group(1).lower() not in ("json", "jsonc"):
                chosen = m.group(2)
                break
        return "", {allowed_paths[0]: chosen}, True

    # Multi-file fenced fallback: look for a checked-out path or basename in text before each fence.
    updates = {}
    prev_end = 0
    for m in blocks:
        header = (raw_text or "")[prev_end : m.start()]
        prev_end = m.end()
        matched: str | None = None
        for p in allowed_paths:
            if p in header or Path(p).name in header:
                matched = p
        if matched is not None:
            updates[matched] = m.group(2)
    return "", updates, bool(updates)


class BackgroundTaskManager:
    """Manages asynchronous text-only background coding workers."""

    _TERMINAL_STATUSES = frozenset({"done", "conflict", "review", "failed", "cancelled", "discarded"})

    def __init__(
        self,
        *,
        cfg: Config,
        model: Any,
        undo: UndoLedger,
        file_locks: FileLockRegistry,
        perf: Any = None,
        on_complete: Callable[[BgTask], Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self.model = model
        self.undo = undo
        self.file_locks = file_locks
        self.perf = perf
        self.on_complete = on_complete
        self._tasks: dict[str, BgTask] = {}
        self._handles: dict[str, asyncio.Task[None]] = {}
        self._coder_client: ModelClient | None = None
        self._coder_spec_cached: str = ""

    def _resolve_coder_client_and_label(self) -> tuple[Any, str]:
        """Return `(client_to_call, actual_model_label)` — never returning a misleading label."""
        coder_spec = (getattr(self.cfg.model, "coder", "") or "").strip()
        if coder_spec and coder_spec.lower() not in ("none", "off", "null"):
            spec_info = resolve_model_preset(
                coder_spec,
                custom_presets=getattr(self.cfg.model, "custom_presets", None),
                allow_none=True,
            )
            if spec_info is not None:
                if self._coder_client is None or self._coder_spec_cached != coder_spec:
                    self._close_coder_client_soon()
                    coder_cfg = ModelConfig(
                        primary=str(spec_info["id"]),
                        base_url=str(spec_info["base_url"]),
                        model=str(spec_info.get("model", "auto")),
                        reasoning_effort=str(
                            getattr(self.cfg.model, "coder_reasoning", "")
                            or spec_info.get("default_reasoning", "low")
                        ),
                        max_parallel=int(spec_info.get("max_parallel", 2)),
                        timeout_s=float(spec_info.get("timeout_s", 180.0)),
                        custom_presets=dict(getattr(self.cfg.model, "custom_presets", {}) or {}),
                    )
                    self._coder_client = ModelClient(coder_cfg)
                    self._coder_spec_cached = coder_spec
                label = str(getattr(self._coder_client, "_model_id", None) or spec_info["id"])
                return self._coder_client, label

        # No dedicated coder configured -> run in parallel on the active single model.
        label = (
            getattr(self.model, "_model_id", None)
            or getattr(self.model, "primary_name", None)
            or getattr(self.cfg.model, "primary", "model")
        )
        return self.model, str(label)

    def _infer_model_label(self) -> str:
        _, label = self._resolve_coder_client_and_label()
        return label

    def submit_code_task(
        self,
        *,
        goal: str,
        files: list[str],
        instructions: str = "",
        apply_mode: str = "auto",
    ) -> tuple[bool, BgTask | str]:
        """Checkout `files`, snapshot their on-disk state, and spawn a background coding task."""
        if not files:
            return False, "No files specified for background code task."
        if self.active_count() >= MAX_ACTIVE_TASKS:
            return (
                False,
                f"Background queue full ({MAX_ACTIVE_TASKS} tasks already running). Wait or cancel one first.",
            )

        try:
            coder_client, model_label = self._resolve_coder_client_and_label()
        except ValueError as exc:
            return False, f"Invalid background coder model configuration: {exc}"

        task_id = uuid.uuid4().hex[:8]
        owner_id = f"bg-{task_id}"

        ok, res = self.file_locks.checkout(files, owner_id, goal)
        if not ok:
            return False, str(res)

        assert isinstance(res, list)
        canon_files = [lease.path for lease in res]

        snapshots: list[_FileSnapshot] = []
        total_bytes = 0
        try:
            for canon in canon_files:
                p = Path(canon)
                if p.exists():
                    if not p.is_file():
                        raise ValueError(f"Path '{canon}' exists and is not a regular file.")
                    raw = p.read_bytes()
                    if b"\x00" in raw:
                        raise ValueError(
                            f"File '{p.name}' appears to be binary (contains NUL bytes) and cannot be edited by background coder."
                        )
                    try:
                        decoded = raw.decode("utf-8")
                    except UnicodeDecodeError as exc:
                        raise ValueError(
                            f"File '{p.name}' is not valid UTF-8 text (binary files are not supported by background coder)."
                        ) from exc
                    total_bytes += len(raw)
                    if total_bytes > MAX_INPUT_BYTES:
                        raise ValueError(
                            f"Combined input size ({total_bytes} bytes) exceeds the {MAX_INPUT_BYTES}-byte limit "
                            "for background code editing. Narrow the file list or edit normally."
                        )
                    snapshots.append(
                        _FileSnapshot(
                            path=canon,
                            existed=True,
                            sha256=_sha256_bytes(raw),
                            old_text=decoded,
                        )
                    )
                else:
                    snapshots.append(
                        _FileSnapshot(
                            path=canon,
                            existed=False,
                            sha256="",
                            old_text="",
                        )
                    )
        except Exception as exc:
            self.file_locks.release(owner_id)
            return False, f"Failed to snapshot files: {exc}"

        task = BgTask(
            task_id=task_id,
            goal=goal,
            files=canon_files,
            status="queued",
            model_label=model_label,
            started_at=time.time(),
            baselines={
                s.path: {"existed": s.existed, "sha256": s.sha256}
                for s in snapshots
            },
            mode=apply_mode,
            undo_job_id=owner_id,
            gpu_serialized=(int(getattr(getattr(coder_client, "cfg", self.cfg.model), "max_parallel", 2) or 2) <= 1),
        )
        self._tasks[task_id] = task
        handle = asyncio.create_task(
            self._run_code_worker(task, snapshots, instructions, apply_mode, coder_client=coder_client),
            name=f"yeet-bg-{task_id}",
        )
        self._handles[task_id] = handle
        return True, task

    def _build_messages(
        self,
        task: BgTask,
        snapshots: list[_FileSnapshot],
        instructions: str,
    ) -> list[dict[str, Any]]:
        system_prompt = (
            "You are a focused background coding worker. Edit ONLY the checked-out files provided below.\n"
            "Return ONLY valid JSON with this exact schema (no prose outside JSON):\n"
            '{"summary": "concise summary of changes", '
            '"files": [{"path": "/exact/path/from/input", "content": "complete updated file content"}]}\n'
            "Include the FULL content of every modified or created file."
        )
        parts: list[str] = [f"Goal: {task.goal}"]
        if instructions.strip():
            parts.append(f"Additional instructions:\n{instructions.strip()}")
        parts.append("Checked-out files:")
        for snap in snapshots:
            if snap.existed:
                parts.append(f"--- FILE: {snap.path} ---\n{snap.old_text}\n--- END FILE ---")
            else:
                parts.append(f"--- FILE: {snap.path} (NEW FILE — does not exist yet) ---\n--- END FILE ---")
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n\n".join(parts)},
        ]

    async def _call_coder_model(
        self,
        messages: list[dict[str, Any]],
        *,
        client: Any | None = None,
    ) -> tuple[str, str]:
        target = client if client is not None else self.model
        max_tokens = int(getattr(self.cfg.model, "coder_max_tokens", 8192))
        reasoning = getattr(self.cfg.model, "coder_reasoning", "low")
        if hasattr(target, "chat_text_meta"):
            try:
                return await target.chat_text_meta(
                    messages=messages,
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning,
                    role="heavy",
                    background=True,
                )
            except TypeError:
                return await target.chat_text_meta(
                    messages=messages,
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning,
                )
        try:
            text = await target.chat_text(
                messages=messages,
                max_tokens=max_tokens,
                reasoning_effort=reasoning,
                role="heavy",
            )
            return text, ""
        except TypeError:
            text = await target.chat_text(
                messages=messages,
                max_tokens=max_tokens,
                reasoning_effort=reasoning,
            )
            return text, ""

    async def _run_code_worker(
        self,
        task: BgTask,
        snapshots: list[_FileSnapshot],
        instructions: str,
        apply_mode: str,
        *,
        coder_client: Any | None = None,
    ) -> None:
        owner_id = f"bg-{task.task_id}"
        snap_by_path = {s.path: s for s in snapshots}
        if not task.baselines:
            task.baselines = {
                s.path: {"existed": s.existed, "sha256": s.sha256}
                for s in snapshots
            }
        effective_mode = (apply_mode or task.mode or "auto").strip().lower()
        try:
            task.status = "running"
            messages = self._build_messages(task, snapshots, instructions)
            raw_reply, finish_reason = await self._call_coder_model(messages, client=coder_client)
            if (finish_reason or "").strip().lower() == "length":
                task.status = "failed"
                task.error = "Output truncated at max_tokens (finish_reason=length); file not modified."
                return

            summary, updates, used_fallback = _parse_coder_response(raw_reply, task.files)
            if not updates:
                task.status = "failed"
                task.error = "Model response did not contain any valid file updates."
                return

            task.status = "applying"
            # Phase 1: evaluate conflicts and safety/review checks across ALL files before writing anything.
            evals: list[dict[str, Any]] = []
            had_conflict = False
            had_safety_review = False

            for canon_path, new_content in updates.items():
                snap = snap_by_path[canon_path]
                p = Path(canon_path)
                now_exists = p.exists() and p.is_file()
                now_sha = _sha256_file(p) if now_exists else ""
                modified_externally = (
                    (p.exists() and not p.is_file())
                    or (now_exists != snap.existed)
                    or (now_exists and now_sha != snap.sha256)
                )

                old_bytes_len = len(snap.old_text.encode("utf-8"))
                new_bytes_len = len(new_content.encode("utf-8"))
                shrank_too_much = (
                    snap.existed
                    and old_bytes_len >= 300
                    and new_bytes_len < old_bytes_len * 0.45
                )
                safety_reasons: list[str] = []
                if used_fallback:
                    safety_reasons.append("fallback-parse")
                if shrank_too_much:
                    shrink_pct = int(round((1.0 - (new_bytes_len / old_bytes_len)) * 100))
                    safety_reasons.append(f"shrank {shrink_pct}%")
                if _has_new_elision_marker(snap.old_text, new_content):
                    safety_reasons.append("elision-marker")
                needs_review = bool(safety_reasons)
                if modified_externally:
                    had_conflict = True
                if needs_review:
                    had_safety_review = True

                added, removed = _diff_counts(snap.old_text, new_content)
                evals.append({
                    "canon_path": canon_path,
                    "path": p,
                    "new_content": new_content,
                    "modified_externally": modified_externally,
                    "safety_reasons": safety_reasons,
                    "needs_review": needs_review,
                    "added": added,
                    "removed": removed,
                })

            # Phase 2: all-or-nothing apply vs stage.
            diff_parts: list[str] = []
            must_stage_all = had_conflict or had_safety_review or effective_mode != "auto"
            if not must_stage_all:
                task.applied_files = []
                for ev in evals:
                    p = ev["path"]
                    entry = self.undo.record_file_before_write(
                        p,
                        f"bg:{task.task_id} {task.goal[:60]}",
                        job_id=owner_id,
                    )
                    _atomic_write_text(p, ev["new_content"])
                    self.undo.finalize_write(entry.id)
                    task.applied_files.append(ev["canon_path"])
                    diff_parts.append(f"{p.name} (+{ev['added']}/-{ev['removed']} lines)")
                task.status = "done"
            else:
                task.applied_files = []
                for ev in evals:
                    p = ev["path"]
                    staged_path = _staged_path_for(ev["canon_path"], task.task_id)
                    _atomic_write_text(staged_path, ev["new_content"])
                    task.staged_files.append(str(staged_path))
                    if ev["modified_externally"]:
                        diff_parts.append(f"{p.name} (+{ev['added']}/-{ev['removed']} lines, conflict->staged)")
                    elif ev["needs_review"]:
                        reason_str = "/".join(ev["safety_reasons"])
                        diff_parts.append(f"{p.name} (+{ev['added']}/-{ev['removed']} lines, review:{reason_str}->staged)")
                    else:
                        diff_parts.append(f"{p.name} (+{ev['added']}/-{ev['removed']} lines, staged)")
                task.status = "conflict" if had_conflict else "review"

            task.summary = summary or f"Updated {len(updates)} file(s)."
            task.diff_summary = ", ".join(diff_parts)
        except asyncio.CancelledError:
            task.status = "cancelled"
        except Exception as exc:
            task.status = "failed"
            task.error = str(exc)
        finally:
            self.file_locks.release(owner_id)
            if task.finished_at is None:
                task.finished_at = time.time()
            self._handles.pop(task.task_id, None)

            if self.perf is not None:
                try:
                    self.perf.emit(
                        "bg_task_done",
                        console_msg=(
                            f"[bg:{task.task_id}] {task.status} "
                            f"({task.diff_summary or task.error or task.summary})"
                        ),
                        task_id=task.task_id,
                        status=task.status,
                        goal=task.goal[:120],
                        files=task.files,
                        diff_summary=task.diff_summary,
                        staged_files=task.staged_files,
                        error=task.error[:240],
                        elapsed_s=round(max(0.0, task.finished_at - task.started_at), 2),
                    )
                except Exception:
                    pass

            if self.on_complete is not None:
                try:
                    cb_res = self.on_complete(task)
                    if inspect.isawaitable(cb_res):
                        await cb_res
                except Exception:
                    pass

    def get_status(self, task_id: str | None = None) -> list[dict[str, Any]]:
        """Return task status dicts (specific task, or up to 10 most recent newest-first)."""
        if task_id is not None:
            t = self._tasks.get(task_id)
            return [t.to_dict()] if t is not None else []
        recent = list(reversed(list(self._tasks.values())))[:10]
        return [t.to_dict() for t in recent]

    def cancel(self, task_id: str) -> bool:
        """Cancel a running/queued background task and release its file locks."""
        task = self._tasks.get(task_id)
        if task is None or task.status in self._TERMINAL_STATUSES:
            return False
        task.status = "cancelled"
        if task.finished_at is None:
            task.finished_at = time.time()
        self.file_locks.release(f"bg-{task_id}")
        handle = self._handles.get(task_id)
        if handle is not None and not handle.done():
            handle.cancel()
        return True

    def _close_coder_client_soon(self) -> None:
        client = self._coder_client
        self._coder_client = None
        self._coder_spec_cached = ""
        if client is not None and hasattr(client, "close"):
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(client.close())
            except RuntimeError:
                pass

    def cancel_all(self) -> int:
        """Cancel all active background tasks and return the count cancelled."""
        cancelled = 0
        for tid, task in list(self._tasks.items()):
            if task.status not in self._TERMINAL_STATUSES:
                if self.cancel(tid):
                    cancelled += 1
        self._close_coder_client_soon()
        return cancelled

    async def close(self) -> None:
        """Cancel all active background tasks and cleanly close any dedicated coder client."""
        client = self._coder_client
        self._coder_client = None
        self._coder_spec_cached = ""
        for tid, task in list(self._tasks.items()):
            if task.status not in self._TERMINAL_STATUSES:
                self.cancel(tid)
        if client is not None and hasattr(client, "close"):
            try:
                await asyncio.wait_for(client.close(), timeout=2.0)
            except Exception:
                pass

    def active_count(self) -> int:
        """Return the number of currently active (non-terminal) background tasks."""
        return sum(1 for t in self._tasks.values() if t.status not in self._TERMINAL_STATUSES)

    def apply_staged(self, task_id: str) -> dict[str, Any]:
        """Atomically apply staged files for `task_id` with full lock checkout, baseline verification, and UndoLedger backup."""
        task = self._tasks.get(task_id)
        if task is None:
            return {"ok": False, "error": f"Unknown background task: {task_id}"}
        if not task.staged_files:
            return {"ok": False, "error": f"No staged files for task {task_id}"}

        pairs: list[tuple[Path, Path, str]] = []
        for staged_str in list(task.staged_files):
            target_str = _target_from_staged(staged_str, task.task_id)
            if target_str is None:
                return {"ok": False, "error": f"Invalid staged file path: {staged_str}"}
            canon_target = canonicalize_path(target_str)
            if canon_target not in task.files:
                return {"ok": False, "error": f"Staged target outside task scope: {canon_target}"}
            pairs.append((Path(staged_str), Path(canon_target), canon_target))

        lock_owner = f"bg-apply-{task.task_id}"
        ok_lock, lock_res = self.file_locks.checkout(
            [canon_target for _, _, canon_target in pairs],
            lock_owner,
            f"apply staged {task.task_id}: {task.goal}",
        )
        if not ok_lock:
            return {"ok": False, "error": str(lock_res)}

        undo_job = task.undo_job_id or f"bg-{task.task_id}"
        try:
            # 1. Verify every staged file still exists before touching any target.
            for staged_path, _, _ in pairs:
                if not staged_path.exists() or not staged_path.is_file():
                    return {"ok": False, "error": f"Staged file missing: {staged_path}"}

            # 2. Re-verify EVERY target's current disk state against task.baselines before writing any target.
            for _, target_path, canon_target in pairs:
                baseline = task.baselines.get(canon_target)
                if target_path.exists() and not target_path.is_file():
                    return {
                        "ok": False,
                        "conflict": True,
                        "error": f"File changed since staging: {canon_target}",
                    }
                if baseline is not None:
                    now_exists = target_path.exists() and target_path.is_file()
                    now_sha = _sha256_file(target_path) if now_exists else ""
                    base_existed = bool(baseline.get("existed", False))
                    base_sha = str(baseline.get("sha256") or "")
                    if (now_exists != base_existed) or (now_exists and now_sha != base_sha):
                        return {
                            "ok": False,
                            "conflict": True,
                            "error": f"File changed since staging: {canon_target}",
                        }

            # 3. Read all staged payloads before mutating any live target.
            payloads: list[tuple[Path, Path, str, str]] = []
            for staged_path, target_path, canon_target in pairs:
                try:
                    content = staged_path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError) as exc:
                    return {"ok": False, "error": f"Failed to read staged file {staged_path}: {exc}"}
                payloads.append((staged_path, target_path, canon_target, content))

            # 4. Back up each target via UndoLedger and write atomically.
            applied: list[str] = []
            for staged_path, target_path, canon_target, content in payloads:
                entry = self.undo.record_file_before_write(
                    target_path,
                    f"bg-apply:{task.task_id} {task.goal[:50]}",
                    job_id=undo_job,
                )
                _atomic_write_text(target_path, content)
                self.undo.finalize_write(entry.id)
                applied.append(canon_target)

            # 5. Clean up staged files and mark task done.
            for staged_path, _, _, _ in payloads:
                try:
                    staged_path.unlink(missing_ok=True)
                except OSError:
                    pass
            task.staged_files = []
            task.applied_files = list(applied)
            task.status = "done"
            task.error = ""
            return {"ok": True, "applied": applied}
        finally:
            self.file_locks.release(lock_owner)

    def discard_staged(self, task_id: str) -> dict[str, Any]:
        """Remove all staged files for `task_id` and mark the task discarded."""
        task = self._tasks.get(task_id)
        if task is None:
            return {"ok": False, "error": f"Unknown background task: {task_id}"}
        discarded: list[str] = []
        for staged_str in list(task.staged_files):
            sp = Path(staged_str)
            try:
                sp.unlink(missing_ok=True)
                discarded.append(staged_str)
            except OSError:
                pass
        task.staged_files = []
        task.status = "discarded"
        return {"ok": True, "discarded": discarded}

    def undo_task(self, task_id: str) -> list[str]:
        """Undo all file edits applied by `task_id` via the UndoLedger."""
        return self.undo.undo_job(f"bg-{task_id}")
