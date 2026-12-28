"""Persistent Session Daemon (`SessionDaemon`).

Bridges:
- `yeet-body` (Unix socket + async pushed GNOME Shell events: UserInput, StopPressed,
  ContinuePressed, Approval, ListenPressed, UndoPressed, CareToggled)
- `UnifiedAgent` with rolling multi-turn conversation memory + shared Notebook + UndoLedger
- Hardware-guarded bar Approvals AND spoken/CLI `"yes"`/`"no"` resolved asynchronously
- Local control Unix socket (`$XDG_RUNTIME_DIR/yeet/brain.sock`, mode 0600) so `yeet say`,
  `yeet stop`, `yeet continue`, and `yeet status` talk to the live session.
- Optional continuous `MicVadLoop` for hands-free voice operation.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

from yeet.agent import AgentResult, UnifiedAgent, _is_standalone_hint_request
from yeet.bg_tasks import BackgroundTaskManager
from yeet.body_client import BodyClient
from yeet.cdp import ReadOnlyCdp
from yeet.config import DEFAULT_MODEL_PRESET, MODEL_PRESETS, Config, apply_model_selection
from yeet.file_locks import FileLockRegistry
from yeet.model import ModelClient, build_model_client
from yeet.perf import PerfLogger
from yeet.tools import ToolRuntime
from yeet.trace import TraceRecorder
from yeet.undo import UndoLedger
from yeet.voice import (
    _HESITATION_FILLERS,
    MicVadLoop,
    VoiceClient,
    _extract_replace_request,
    classify_utterance,
    is_explicit_approval_pivot,
    is_stop_command,
    is_stop_everything,
)


_CONCRETE_STREAM_TARGETS = frozenset({
    "terminal", "calculator", "settings", "files", "browser",
    "fullscreen", "maximize", "minimize", "scroll", "pause", "play",
    "document", "spreadsheet", "diagram", "zoom", "tab", "game",
    "editor", "window", "page", "website", "folder", "file",
    "video", "music", "email", "calendar", "notes",
})

_DANGLING_STREAM_ENDINGS = frozenset({
    # Dangling transitive verbs
    "move", "go", "open", "launch", "visit", "navigate", "switch", "buy",
    "take", "put", "add", "find", "search", "click", "type", "write",
    # Dangling prepositions, articles, conjunctions, incomplete modifiers
    "to", "a", "an", "the", "for", "of", "in", "on", "at", "with", "and", "or",
    "about", "from", "into", "new",
})

_STREAM_DOMAIN_OR_FILE_EXTS = (
    ".com", ".org", ".net", ".gov", ".edu", ".io", ".ai", ".co", ".dev", ".app",
    ".pdf", ".png", ".jpg", ".jpeg", ".webp", ".svg", ".txt", ".md", ".csv", ".ods", ".docx",
)

_SPOKEN_TLDS = frozenset({"com", "org", "net", "io", "gov", "edu", "ai", "dev", "co", "app"})

_STREAM_TARGET_STOPWORDS = frozenset({
    "a", "an", "the", "this", "that", "these", "those", "my", "your", "our", "its",
    "some", "any", "all", "new", "other", "another", "up", "down", "out", "in", "on",
    "at", "to", "for", "of", "with", "from", "into", "about", "by", "as", "it", "them",
    "me", "you", "us", "here", "there", "now", "then", "just", "only", "more", "very",
    "really", "please", "something", "anything", "everything", "nothing", "thing", "stuff",
    "one", "ones", "way", "bit", "lot", "kind", "sort", "and", "or", "but", "so", "if",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does",
    "did", "can", "could", "would", "should", "will", "shall", "may", "might", "must",
    "um", "uh", "erm", "hmm",
})

_STREAM_LEADING_DETERMINERS = frozenset({"the", "a", "an", "my", "this", "that", "all"})
_STREAM_SINGLE_TARGET_VERBS = frozenset({"open", "launch", "visit", "close", "search"})
_STREAM_TWO_WORD_TARGET_VERBS = frozenset({
    ("go", "to"),
    ("navigate", "to"),
    ("switch", "to"),
})

_STREAM_FILLERS = frozenset({"um", "uh", "erm", "hmm"})


def _norm_stream_words(text: str) -> list[str]:
    """Normalize streaming STT words so punctuation/hyphen/um/uh jitter never triggers fake diffs or skips."""
    return [w for w in re.findall(r"[a-z0-9']+", text.lower().replace("-", " ")) if w not in _STREAM_FILLERS]


def extract_stream_delta(prev_text: str, curr_text: str, *, min_new_words: int = 2) -> str:
    """Return ONLY the genuinely new trailing words spoken since `prev_text`, or '' if unchanged.

    Handles Parakeet interim revisions (punctuation, capitalization, 'left-hand' <-> 'left hand',
    and small mid-sentence corrections) without ever re-emitting the already-sent prefix!
    """
    curr_clean = curr_text.strip()
    if not curr_clean:
        return ""
    prev_clean = prev_text.strip()
    if not prev_clean:
        return curr_clean

    prev_norm = _norm_stream_words(prev_clean)
    curr_norm = _norm_stream_words(curr_clean)
    if not curr_norm or len(curr_norm) <= len(prev_norm):
        return ""

    # Tokenize curr_clean with spans aligned to _norm_stream_words so we preserve natural casing/punctuation in output
    curr_spans = list(re.finditer(r"[A-Za-z0-9']+", curr_clean.replace("-", " ")))
    # 1. Try matching the last 3 (or 2) normalized words of prev_norm near the expected boundary in curr_norm
    cut_idx: int | None = None
    for anchor_len in (3, 2):
        if len(prev_norm) >= anchor_len:
            anchor = prev_norm[-anchor_len:]
            lo = max(0, len(prev_norm) - anchor_len - 4)
            hi = min(len(curr_norm) - anchor_len, len(prev_norm) + 4)
            for idx in range(hi, lo - 1, -1):
                if curr_norm[idx : idx + anchor_len] == anchor:
                    cut_idx = idx + anchor_len
                    break
            if cut_idx is not None:
                break

    # 2. Fallback: walk longest common prefix; if the beginning largely matches, slice after len(prev_norm)
    if cut_idx is None:
        common = 0
        for a, b in zip(prev_norm, curr_norm):
            if a == b:
                common += 1
            else:
                break
        if common >= max(2, len(prev_norm) // 2):
            cut_idx = len(prev_norm)
        else:
            # Check overall word overlap — if curr_norm is mostly a punctuation/wording revision of prev_norm,
            # slice cleanly after len(prev_norm) instead of re-sending the entire 200-char prefix!
            prev_set = set(prev_norm)
            overlap = sum(1 for w in curr_norm[: len(prev_norm)] if w in prev_set)
            if overlap >= max(2, int(len(prev_norm) * 0.6)):
                cut_idx = len(prev_norm)
            else:
                return curr_clean

    new_count = len(curr_norm) - cut_idx
    if new_count < min_new_words:
        return ""
    if cut_idx < len(curr_spans):
        return curr_clean[curr_spans[cut_idx].start() :].lstrip(" ,.;:-").rstrip()
    return " ".join(curr_norm[cut_idx:]).strip()


def _has_concrete_verb_target(words: list[str]) -> bool:
    """Return True when `words` contains a concrete navigation/app verb followed by a real target object."""
    n = len(words)
    for i, w in enumerate(words):
        obj_idx: int | None = None
        if i + 1 < n and (w, words[i + 1]) in _STREAM_TWO_WORD_TARGET_VERBS:
            obj_idx = i + 2
        elif w in _STREAM_SINGLE_TARGET_VERBS:
            obj_idx = i + 1
            if w == "open" and obj_idx < n and words[obj_idx] == "up":
                obj_idx += 1
            elif w == "search" and obj_idx < n and words[obj_idx] == "for":
                obj_idx += 1
        if obj_idx is None:
            continue
        skipped = 0
        while obj_idx < n and skipped < 2 and words[obj_idx] in _STREAM_LEADING_DETERMINERS:
            obj_idx += 1
            skipped += 1
        if obj_idx < n:
            cand = words[obj_idx]
            if (
                len(cand) >= 2
                and cand not in _STREAM_TARGET_STOPWORDS
                and cand not in _DANGLING_STREAM_ENDINGS
            ):
                return True
    return False


def _is_stream_actionable(cmd_text: str, *, extra_targets: set[str] | None = None) -> bool:
    """True ONLY when a mid-speech partial already states a concrete, non-dangling action.

    Allows immediate speculative launch on concrete commands (e.g. 'go to example.com and search...'
    or 'open the browser and...') while holding silently on incomplete clauses like
    'I don't want to just buy' or 'open up a new'.
    """
    if _is_standalone_hint_request(cmd_text):
        return False
    words = [w.strip(".,!?;:'\"").lower() for w in cmd_text.split() if w.strip(".,!?;:'\"")]
    if len(words) < 4:
        return False
    if words[-1] in _DANGLING_STREAM_ENDINGS:
        return False
    has_spoken_domain = any(
        words[i] == "dot" and words[i + 1] in _SPOKEN_TLDS
        for i in range(len(words) - 1)
    )
    extra_low = {t.strip().lower() for t in extra_targets if t and t.strip()} if extra_targets else set()
    has_concrete_target = (
        any(w in _CONCRETE_STREAM_TARGETS for w in words)
        or any(w.endswith(_STREAM_DOMAIN_OR_FILE_EXTS) for w in words)
        or has_spoken_domain
        or _has_concrete_verb_target(words)
        or bool(extra_low and any(w in extra_low for w in words))
        or ("full" in words and "screen" in words)
        or ("close" in words and "windows" in words)
    )
    return has_concrete_target


class SessionDaemon:
    def __init__(
        self,
        *,
        cfg: Config,
        body: Any,
        model: ModelClient,
        voice: VoiceClient | None = None,
        perf: PerfLogger | None = None,
        brain_socket: Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.body = body
        self.model = model
        self.voice = voice
        self.perf = perf
        self.brain_socket = brain_socket or Config.brain_socket()

        state = Config.state_dir()
        self.undo = UndoLedger(
            state / "undo",
            max_bytes=int(cfg.storage.undo_max_gb * (1 << 30)),
            keep_days=cfg.storage.undo_keep_days,
        )
        self.trace = TraceRecorder(
            state / "traces",
            enabled=cfg.storage.keep_traces,
            max_days=cfg.storage.traces_keep_days,
            max_gb=cfg.storage.traces_max_gb,
            level=perf.level if perf else "normal",
            session_id=perf.session_id if perf else "",
        )
        self.runtime = ToolRuntime(
            cfg=cfg,
            body=body,
            undo=self.undo,
            cdp=ReadOnlyCdp(cfg.web.cdp_port),
        )
        self.file_locks = FileLockRegistry()
        self.bg_tasks = BackgroundTaskManager(
            cfg=cfg,
            model=model,
            undo=self.runtime.undo,
            file_locks=self.file_locks,
            perf=perf,
            on_complete=self._on_bg_task_complete,
        )
        self.runtime.file_locks = self.file_locks
        self.runtime.bg_tasks = self.bg_tasks
        self.runtime.on_narrate = self._handle_narrate
        self._bg_pending_notices: list[dict[str, Any]] = []
        self.agent = UnifiedAgent(
            cfg=cfg,
            model=model,
            runtime=self.runtime,
            trace=self.trace,
            perf=self.perf,
            prompt_user_approval=self._await_approval,
            max_turns=cfg.model.max_turns,
        )

        self.conversation: list[tuple[str, str]] = []
        self._pending_approvals: dict[str, asyncio.Future[tuple[bool, str]]] = {}
        self.pending_approval_info: dict[str, str] | None = None
        self.last_status_text: str = "Ready"
        self._active_task: asyncio.Task[AgentResult] | None = None
        self._active_request: str = ""
        self._last_stopped_job: dict[str, str] | None = None
        self._lock = asyncio.Lock()
        self._mic_lock = asyncio.Lock()
        self._server: asyncio.AbstractServer | None = None
        self._mic: MicVadLoop | None = None
        self._listening = False
        self._wake_open_until: float = 0.0
        self._awaiting_answer_until: float = 0.0
        self._approval_opened_at: float = 0.0
        self._session_gen: int = 0
        self._utt_gen: dict[int, int] = {}
        self._utt_meta: dict[int, dict[str, Any]] = {}
        self.last_undo_failures: list[str] = []
        self._last_facts: dict[str, Any] | None = None
        self._last_utterance_key: str = ""
        self._last_utterance_ts: float = 0.0
        self._stream_utt_id: int = -1
        self._interim_stopped_utt_id: int = -1
        self._stream_started_job: bool = False
        self._stream_last_text: str = ""
        self._model_warmup_task: asyncio.Task[Any] | None = None
        self.agent.is_user_speaking = lambda: bool(self._mic and self._mic.is_user_speaking)
        self.agent.idle_bar_state = self._idle_bar_state

    def _idle_bar_state(self) -> dict[str, Any]:
        return {
            "state": "listening" if self._listening else "idle",
            "mic": self._listening,
            "bg_count": self.bg_tasks.active_count(),
        }

    async def set_model(
        self,
        *,
        model: str | None = None,
        primary: str | None = None,
        think: str | None = None,
    ) -> dict[str, Any]:
        """Atomically hot-swap the active single model after fast reachability verification."""
        target_model = model if model is not None else primary
        busy_err = "Wait for the active task or approval to finish (or click STOP) before switching models."
        bg_n = self.bg_tasks.active_count()
        if bg_n > 0:
            return {
                "ok": False,
                "error": (
                    f"Cannot switch models while {bg_n} background task(s) are running. "
                    "Wait for them to finish or cancel them first."
                ),
            }
        if self._lock.locked() or (self._active_task and not self._active_task.done()) or bool(self._pending_approvals):
            return {"ok": False, "error": busy_err}
        try:
            await asyncio.wait_for(self._lock.acquire(), timeout=0.05)
        except asyncio.TimeoutError:
            return {"ok": False, "error": busy_err}

        async def _safe_close(m: Any) -> None:
            if m is not None and hasattr(m, "close"):
                try:
                    await asyncio.wait_for(m.close(), timeout=2.0)
                except Exception:
                    pass

        try:
            bg_n = self.bg_tasks.active_count()
            if bg_n > 0:
                return {
                    "ok": False,
                    "error": (
                        f"Cannot switch models while {bg_n} background task(s) are running. "
                        "Wait for them to finish or cancel them first."
                    ),
                }
            if (self._active_task and not self._active_task.done()) or bool(self._pending_approvals):
                return {"ok": False, "error": busy_err}

            cand_cfg = copy.deepcopy(self.cfg)
            try:
                apply_model_selection(cand_cfg, model=target_model, think=think)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}

            new_model = build_model_client(cand_cfg, perf=self.perf)

            if hasattr(new_model, "probe_reachable"):
                ok_reach, reach_err = await new_model.probe_reachable(timeout_s=4.0)
                if not ok_reach:
                    await _safe_close(new_model)
                    err = f"Model ({cand_cfg.model.primary} @ {cand_cfg.model.base_url}) is unreachable: {reach_err}"
                    return {"ok": False, "error": err}

            try:
                mid = await asyncio.wait_for(new_model.discover_model(), timeout=8.0)
            except Exception as exc:
                await _safe_close(new_model)
                err = f"Model ({cand_cfg.model.primary} @ {cand_cfg.model.base_url}) is unreachable: {exc}"
                return {"ok": False, "error": err}

            # Commit atomically
            old_model = self.model
            self.cfg.model = cand_cfg.model
            self.model = new_model
            self.agent.set_model(new_model)
            self.bg_tasks.model = self.model

            # Cancel any prior background warmup task
            if self._model_warmup_task and not self._model_warmup_task.done():
                self._model_warmup_task.cancel()
                try:
                    await asyncio.wait_for(self._model_warmup_task, timeout=0.5)
                except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                    pass
            self._model_warmup_task = None

            # Fast non-blocking health probe; wake in background if cold
            waking = False
            if hasattr(new_model, "probe_health"):
                try:
                    health = await asyncio.wait_for(new_model.probe_health(), timeout=2.5)
                    engine = health.get("engine") if isinstance(health, dict) else None
                    if engine not in (None, "ready") and hasattr(new_model, "ensure_ready"):
                        waking = True

                        def _on_warm_status(msg: str) -> None:
                            if self.model is new_model and not (self._active_task and not self._active_task.done()):
                                self.last_status_text = msg[:160]
                            if self.perf:
                                self.perf.info(msg)

                        async def _bg_warmup(client: Any) -> None:
                            try:
                                ready_id = await client.ensure_ready(on_status=_on_warm_status)
                                if self.model is client and not (self._active_task and not self._active_task.done()):
                                    self.last_status_text = f"Model ready: {ready_id}"
                                if self.perf:
                                    self.perf.info(f"[model] ready: {ready_id}")
                            except asyncio.CancelledError:
                                pass
                            except Exception as exc:
                                if self.perf:
                                    self.perf.info(f"[model] warmup error: {exc}")

                        self._model_warmup_task = asyncio.create_task(_bg_warmup(new_model))
                except Exception:
                    pass

            status_line = f"Model: {self.cfg.model.primary}"
            if waking:
                status_line += " — waking..."
            self.last_status_text = status_line[:180]

            if self.perf:
                self.perf.emit(
                    "model_switch",
                    console_msg=f"[model] switched -> {status_line} [{mid}]",
                    model=self.cfg.model.primary,
                    model_id=mid,
                    waking=waking,
                )

            await _safe_close(old_model)
            return {
                "ok": True,
                "model": self.cfg.model.primary,
                "primary": self.cfg.model.primary,
                "model_id": mid,
            }
        finally:
            self._lock.release()

    def _bump_session_gen(self) -> int:
        self._session_gen += 1
        return self._session_gen

    def _prune_utt_meta(self) -> None:
        if len(self._utt_meta) > 64:
            for k in list(self._utt_meta.keys())[:-64]:
                self._utt_meta.pop(k, None)
        if len(self._utt_gen) > 128:
            for k in list(self._utt_gen.keys())[:-128]:
                self._utt_gen.pop(k, None)

    def wake_window_remaining_s(self) -> float:
        if self.cfg.voice.open_mic:
            return 0.0
        return round(max(0.0, self._wake_open_until - time.monotonic()), 1)

    def status_dict(
        self,
        *,
        hands: str | None = None,
        windows: list[str] | None = None,
        compositor_lost: str = "",
    ) -> dict[str, Any]:
        model_id = ""
        if self.model is not None:
            summary_fn = getattr(self.model, "routing_summary", None)
            if callable(summary_fn):
                try:
                    model_id = str(summary_fn() or "")
                except Exception:
                    model_id = ""
            if not model_id:
                model_id = str(
                    getattr(self.model, "_model_id", None)
                    or getattr(self.cfg.model, "model", "")
                    or getattr(self.cfg.model, "primary", "")
                )

        active_model = getattr(self.cfg.model, "primary", DEFAULT_MODEL_PRESET)
        all_presets = (
            self.cfg.model.all_presets()
            if hasattr(self.cfg.model, "all_presets")
            else MODEL_PRESETS
        )
        data: dict[str, Any] = {
            "hands": hands,
            "listening": self._listening,
            "open_mic": self.cfg.voice.open_mic,
            "wake_word": self.cfg.voice.wake_word,
            "wake_window_s": self.wake_window_remaining_s(),
            "speak_mode": self.cfg.voice.speak_mode,
            "status_text": self.last_status_text,
            "approval": self.pending_approval_info,
            "active_browser": self.runtime.active_browser,
            "care": self.cfg.safety.care,
            "turns_in_memory": len(self.conversation),
            "pending_approvals": len(self._pending_approvals),
            "model": active_model,
            "primary_model": active_model,
            "model_id": model_id,
            "model_presets": [{"id": k, "label": str(v.get("label") or k)} for k, v in all_presets.items()],
            "compositor_lost": compositor_lost,
            "bg_tasks": self.bg_tasks.get_status(),
            "bg_active": self.bg_tasks.active_count(),
            "file_locks": self.file_locks.list_locks(),
        }
        if windows is not None:
            data["windows"] = windows
        return data

    def get_stt_context_hints(self) -> tuple[str, str]:
        """Build compact (<=180 char) `(prompt, hotwords)` hints for STT from non-sensitive context."""
        excludes = [e.strip().lower() for e in (self.cfg.storage.trace_exclude_apps or []) if e.strip()]

        def _is_excluded(text: str) -> bool:
            if not text or not excludes:
                return False
            low = text.lower()
            return any(ex in low for ex in excludes)

        facts = getattr(self.runtime, "last_facts", None) or self._last_facts
        checked_focused = False
        if isinstance(facts, dict):
            if facts.get("locked") or facts.get("modal"):
                return ("", "")
            for w in facts.get("windows") or []:
                if w.get("focused"):
                    checked_focused = True
                    if _is_excluded(str(w.get("app_id") or "")) or _is_excluded(str(w.get("title") or "")):
                        return ("", "")
        if not checked_focused:
            foc_fn = getattr(self.runtime, "_focused_window_info", None)
            if callable(foc_fn):
                foc = foc_fn()
                if isinstance(foc, (tuple, list)) and len(foc) >= 2:
                    if _is_excluded(str(foc[0] or "")) or _is_excluded(str(foc[1] or "")):
                        return ("", "")

        def _clean_title(title: str) -> str:
            t = re.sub(
                r"\s*[-—–|]\s*(?:Google Chrome|Chromium|Mozilla Firefox|Firefox|Brave|Microsoft Edge).*$",
                "",
                title.strip(),
                flags=re.I,
            )
            return " ".join(t.split()).strip()[:60]

        hot_items: list[str] = []
        seen_low: set[str] = set()

        def _add_hot(item: str) -> None:
            s = " ".join(item.split()).strip(" ,.;:-")
            if not s or len(s) < 2 or _is_excluded(s):
                return
            low = s.lower()
            if low in seen_low:
                return
            seen_low.add(low)
            hot_items.append(s)

        if self.cfg.voice.wake_word.strip():
            _add_hot(self.cfg.voice.wake_word.strip())

        # Active page title from last_page_meta (if not excluded)
        page_meta = getattr(self.runtime, "last_page_meta", None) or {}
        if isinstance(page_meta, dict):
            ptitle = str(page_meta.get("title") or "").strip()
            purl = str(page_meta.get("url") or "").strip()
            if not _is_excluded(ptitle) and not _is_excluded(purl):
                cleaned_pt = _clean_title(ptitle)
                if cleaned_pt:
                    _add_hot(cleaned_pt)

        # Live/known window titles (prefer live_windows when available)
        wins_map = getattr(self.runtime, "live_windows", None) or self.runtime.known_windows
        win_titles: list[str] = []
        if isinstance(wins_map, dict):
            for app_id, title in list(wins_map.values())[-6:]:
                a_s = str(app_id or "")
                t_s = str(title or "")
                if _is_excluded(a_s) or _is_excluded(t_s):
                    continue
                ct = _clean_title(t_s)
                if ct and ct.lower() != "mock.app":
                    _add_hot(ct)
                    win_titles.append(ct)

        # Recent conversation summaries (proper nouns / short item phrases)
        recent_snippets: list[str] = []
        for req, summ in self.conversation[-3:]:
            combined = f"{req} {summ}"
            if _is_excluded(combined):
                continue
            s_clean = " ".join(summ.replace("[Asked user]:", "").split()).strip()
            if s_clean:
                recent_snippets.append(s_clean[:70])
            # Extract capitalized multi-word or proper-noun terms (e.g. product names, org names, app titles)
            for m in re.finditer(r"\b[A-Z][A-Za-z0-9']+(?:\s+(?:&\s+)?[A-Z][A-Za-z0-9']+){0,5}\b", combined):
                term = re.sub(
                    r"^(?:Added|Opened|Clicked|Closed|Saved|Found|Searched|Removed|Updated|Checked|Viewed|Created|Edited|Sent)\s+",
                    "",
                    m.group(0).strip(),
                ).strip()
                if term and term.lower() not in {"the", "this", "that", "done", "asked", "user", "open", "click", "window"}:
                    _add_hot(term)

        # User-configured STT hotwords from [voice] hotwords = [...]
        for hw in getattr(self.cfg.voice, "hotwords", None) or ():
            _add_hot(str(hw or ""))

        # Scopes from saved persistent hints (non-global, non-excluded)
        hint_store = getattr(self.runtime, "hints", None)
        if hint_store is not None and hasattr(hint_store, "list_hints"):
            try:
                for entry in hint_store.list_hints()[-12:]:
                    sc = str(getattr(entry, "scope", "") or "").strip()
                    if sc and sc.lower() != "global":
                        _add_hot(sc)
            except Exception:
                pass

        # Cap hotwords cleanly at <= 180 chars
        hw_parts: list[str] = []
        hw_len = 0
        for item in hot_items:
            sep = 2 if hw_parts else 0
            if hw_len + sep + len(item) > 180:
                break
            hw_parts.append(item)
            hw_len += sep + len(item)
        hotwords = ", ".join(hw_parts)

        prompt_parts: list[str] = []
        if win_titles:
            prompt_parts.append("Windows: " + ", ".join(win_titles[:3]))
        if recent_snippets:
            prompt_parts.append("Recent: " + "; ".join(recent_snippets[-2:]))
        prompt = " | ".join(prompt_parts).strip()
        if len(prompt) > 180:
            prompt = prompt[:180].rsplit(" ", 1)[0].rstrip(" ,;:-|")

        return (prompt, hotwords)

    async def user_continue(self, source: str = "ui", resume: bool = False) -> dict[str, Any]:
        """Unfreeze hands, refresh the follow-up wake window, log telemetry, and optionally resume stopped job."""
        await self.body.call("user_continue")
        now = time.monotonic()
        self._wake_open_until = max(self._wake_open_until, now + 18.0)
        resumed = False
        if resume and self._last_stopped_job and not (self._active_task and not self._active_task.done()):
            stopped = self._last_stopped_job
            self._last_stopped_job = None
            resume_req = f"Continue this previously stopped task: {stopped['request']}"
            self.last_status_text = f"Resuming... {stopped['request'][:120]}"
            self._active_task = asyncio.create_task(self._run_voice_job(resume_req))
            resumed = True
        else:
            self.last_status_text = "Hands free (listening)" if self._listening else "Hands free"
            if self._listening and not (self._active_task and not self._active_task.done()):
                try:
                    await self.body.call("set_bar", self._idle_bar_state())
                except Exception:
                    pass
        if self.perf:
            self.perf.emit(
                "user_continue",
                console_msg=f"[CONTINUE] {'Resuming...' if resumed else 'Hands free'} ({source})",
                source=source,
                listening=self._listening,
                resumed=resumed,
            )
        return {
            "ok": True,
            "status": "resuming" if resumed else "free",
            "resumed": resumed,
            "wake_window_s": self.wake_window_remaining_s(),
        }

    def _should_speak(self, *, is_question: bool) -> bool:
        if not self.voice or not self.cfg.voice.speak:
            return False
        mode = (self.cfg.voice.speak_mode or "questions").lower()
        if mode == "off":
            return False
        if mode == "all":
            return True
        return is_question

    async def _handle_narrate(self, text: str, *, wait: bool = True) -> dict[str, Any]:
        """Deliver a walkthrough narration step to status bar, logs, and optional TTS."""
        clean = " ".join(str(text or "").split()).strip()
        if not clean:
            return {"spoken": False, "interrupted": False}
        if self.perf:
            self.perf.info(f"[narrate] {clean}")
        self.last_status_text = clean[:160]
        try:
            await self.body.call("set_bar", {"state": "acting", "text": clean[:160]})
        except Exception:
            pass
        if self._mic and self._mic.is_user_speaking:
            return {"spoken": False, "interrupted": True}
        mode = (self.cfg.voice.speak_mode or "questions").strip().lower()
        can_speak = bool(self.voice and self.cfg.voice.speak and mode != "off")
        if not can_speak:
            return {"spoken": False, "interrupted": False}
        assert self.voice is not None
        if wait:
            epoch_before = getattr(self.voice, "_speak_epoch", None)
            await self.voice.speak(clean)
            epoch_after = getattr(self.voice, "_speak_epoch", None)
            interrupted = bool(self._mic and self._mic.is_user_speaking) or (
                isinstance(epoch_before, int)
                and isinstance(epoch_after, int)
                and epoch_after > epoch_before + 1
            )
            return {"spoken": True, "interrupted": interrupted}
        self._spawn_bg(self.voice.speak(clean))
        return {"spoken": True, "interrupted": False}

    def set_open_mic(self, on: bool) -> None:
        self.cfg.voice.open_mic = on
        if self.perf:
            self.perf.info(f"[mic] mode={'open-mic (no wake word needed)' if on else f'wake word ({self.cfg.voice.wake_word!r})'}")

    def set_speak_mode(self, mode: str) -> None:
        m = mode.lower().strip()
        if m not in ("off", "questions", "all"):
            return
        self.cfg.voice.speak_mode = m
        self.cfg.voice.speak = m != "off"
        if m == "off" and self.voice:
            self.voice.hush()
        elif m != "off" and self.voice and hasattr(self.voice, "start_tts_keepalive"):
            task = getattr(self.voice, "_keepalive_task", None)
            if task is None or task.done():
                try:
                    asyncio.get_running_loop()
                except RuntimeError:
                    pass
                else:
                    self.voice.start_tts_keepalive()
        if self.perf:
            self.perf.info(f"[tts] speak_mode={m}")

    def set_log_level(self, level: str) -> str:
        lv = self.perf.set_level(level) if self.perf else level.strip().lower()
        self.trace.set_level(lv)
        if self.perf:
            self.perf.emit("log_level", console_msg=f"[log] verbosity -> {lv}", level=lv)
        return lv

    def _on_bg_task_complete(self, task: Any) -> None:
        """Handle background task completion: log, earcon, conversation memory, and idle-safe notice."""
        task_id = str(getattr(task, "task_id", "") or "")
        status = str(getattr(task, "status", "done") or "done").lower()
        goal = str(getattr(task, "goal", "") or "").strip()
        summary = str(getattr(task, "summary", "") or "").strip()
        diff_summary = str(getattr(task, "diff_summary", "") or "").strip()
        error = str(getattr(task, "error", "") or "").strip()
        target_paths = list(getattr(task, "target_paths", None) or getattr(task, "files", None) or [])
        staged_files = list(getattr(task, "staged_files", None) or [])

        if self.perf:
            if status == "done":
                diff_part = f" ({diff_summary})" if diff_summary else ""
                self.perf.info(f"[bg:done] #{task_id} {summary or goal}{diff_part}")
            elif status in ("conflict", "review"):
                self.perf.info(f"[bg:{status}] #{task_id} {summary or diff_summary or error or goal}")
            else:
                self.perf.info(f"[bg:{status}] #{task_id} {summary or error or goal}")

        if status == "done":
            self._play_earcon("done")
        elif status in ("failed", "conflict"):
            self._play_earcon("error")

        if status in ("done", "conflict", "review"):
            files_note = ", ".join(Path(str(p)).name for p in target_paths[:4]) if target_paths else ""
            req_label = f"[Background #{task_id}] {goal or files_note or 'background task'}"
            if status == "done":
                diff_part = f" ({diff_summary})" if diff_summary else ""
                sum_label = f"[bg:done] {summary or 'Completed'}{diff_part}"
            else:
                staged_note = ", ".join(str(p) for p in staged_files[:3]) if staged_files else "staged files"
                detail = summary or error or diff_summary or goal
                sum_label = f"[bg:{status}] NOT applied (staged at {staged_note}): {detail}"
            self.conversation.append((req_label[:200], sum_label[:300]))
            self.conversation = self.conversation[-10:]

        if status == "done":
            bar_msg = f"Background done (#{task_id}): {summary or goal}"
            if diff_summary:
                bar_msg += f" ({diff_summary})"
            spoken_msg = f"Background task finished: {summary or goal}."
        elif status == "conflict":
            bar_msg = f"Background conflict (#{task_id}): {summary or error or goal}"
            spoken_msg = f"Background task hit a file conflict: {summary or error or goal}."
        elif status == "review":
            bar_msg = f"Background staged for review (#{task_id}): {diff_summary or summary or goal}"
            spoken_msg = f"Background task staged changes for review: {summary or goal}."
        elif status == "cancelled":
            bar_msg = f"Background cancelled (#{task_id}): {goal or summary}"
            spoken_msg = ""
        else:
            bar_msg = f"Background failed (#{task_id}): {summary or error or goal}"
            spoken_msg = f"Background task failed: {summary or error or goal}."

        notice = {
            "task_id": task_id,
            "status": status,
            "bar_text": bar_msg[:160],
            "spoken": spoken_msg[:220],
        }

        fg_busy = bool((self._active_task and not self._active_task.done()) or self._pending_approvals)
        if fg_busy:
            self._bg_pending_notices.append(notice)
            return

        self.last_status_text = notice["bar_text"]
        try:
            self._spawn_bg(self._deliver_bg_notice(notice))
        except RuntimeError:
            pass

    async def _deliver_bg_notice(self, notice: dict[str, Any]) -> None:
        bar_text = str(notice.get("bar_text") or "").strip()
        if bar_text:
            self.last_status_text = bar_text[:160]
        try:
            await self.body.call("set_bar", {**self._idle_bar_state(), "text": self.last_status_text})
        except Exception:
            pass
        spoken = str(notice.get("spoken") or "").strip()
        still_talking = bool(self._mic and self._mic.is_user_speaking)
        if (
            spoken
            and not still_talking
            and self.voice
            and self.cfg.voice.speak
            and (self.cfg.voice.speak_mode or "off").lower() != "off"
        ):
            if len(spoken) > 220:
                cut = spoken[:220].rsplit(" ", 1)[0].rstrip(" ,;:-")
                spoken = cut + ("." if cut and cut[-1] not in ".!?" else "")
            asyncio.create_task(self.voice.speak(spoken))

    async def _flush_bg_notices(self) -> None:
        if not self._bg_pending_notices:
            return
        if (self._active_task and not self._active_task.done()) or self._pending_approvals:
            return
        notices = list(self._bg_pending_notices)
        self._bg_pending_notices.clear()
        if len(notices) == 1:
            await self._deliver_bg_notice(notices[0])
            return
        bar_text = f"{len(notices)} background tasks finished: " + "; ".join(
            n.get("bar_text", "") for n in notices[-2:] if n.get("bar_text")
        )
        spoken_items = [n["spoken"] for n in notices if n.get("spoken")]
        spoken = " ".join(spoken_items[-2:]) if spoken_items else ""
        await self._deliver_bg_notice({"bar_text": bar_text[:160], "spoken": spoken[:220]})

    def cancel_bg_task(self, task_id: str) -> bool:
        ok = bool(self.bg_tasks.cancel(task_id))
        if ok:
            try:
                self._spawn_bg(self.body.call("set_bar", self._idle_bar_state()))
            except RuntimeError:
                pass
        return ok

    def _inspect_undo_outcome(self, raw_msgs: list[str]) -> tuple[list[str], list[str]]:
        """Split undo messages into `(succeeded, failures)` using structured UndoLedger outcomes when available."""
        ledger = self.runtime.undo
        outcomes = getattr(ledger, "last_outcomes", None)
        failures_attr = getattr(ledger, "last_failures", None)
        if isinstance(outcomes, list) and outcomes:
            succeeded = [str(o.get("message") or "") for o in outcomes if o.get("status") != "failed"]
            failed = [str(o.get("message") or "") for o in outcomes if o.get("status") == "failed"]
            self.last_undo_failures = failed
            return succeeded, failed
        if isinstance(failures_attr, list) and failures_attr:
            fail_set = set(str(f) for f in failures_attr)
            succeeded = [m for m in raw_msgs if m not in fail_set]
            failed = [str(f) for f in failures_attr]
            self.last_undo_failures = failed
            return succeeded, failed
        succeeded = []
        failed = []
        for m in raw_msgs:
            low = str(m).lower()
            if low.startswith(("cannot restore ", "failed to ", "undo failed")):
                failed.append(str(m))
            else:
                succeeded.append(str(m))
        self.last_undo_failures = failed
        return succeeded, failed

    def apply_bg_task(self, task_id: str) -> dict[str, Any]:
        """Apply staged files for a background task that completed in review/conflict state."""
        fn = getattr(self.bg_tasks, "apply_staged", None)
        if not callable(fn):
            return {"ok": False, "task_id": task_id, "applied": [], "error": "apply_staged is not supported"}
        raw = fn(task_id)
        if isinstance(raw, dict):
            res = dict(raw)
            res.setdefault("task_id", task_id)
            applied = list(res.get("applied") or [])
            res.setdefault("applied", applied)
            res.setdefault("ok", bool(applied) and not res.get("error"))
        else:
            applied = list(raw or [])
            res = {
                "ok": bool(applied),
                "task_id": task_id,
                "applied": applied,
                **({} if applied else {"error": f"No staged files applied for task #{task_id}."}),
            }
        if res.get("ok") and applied:
            n = len(applied)
            noun = "file" if n == 1 else "files"
            msg = f"Applied background task #{task_id} ({n} {noun}): " + ", ".join(Path(str(p)).name for p in applied[:4])
            self.last_status_text = msg[:160]
            if self.perf:
                self.perf.info(f"[bg:apply] {msg}")
        elif res.get("error"):
            self.last_status_text = f"Apply failed (#{task_id}): {res['error']}"[:160]
            if self.perf:
                self.perf.info(f"[bg:apply:err] #{task_id} {res['error']}")
        return res

    def discard_bg_task(self, task_id: str) -> dict[str, Any]:
        """Discard staged files for a background task without modifying live targets."""
        fn = getattr(self.bg_tasks, "discard_staged", None)
        if not callable(fn):
            return {"ok": False, "task_id": task_id, "discarded": [], "error": "discard_staged is not supported"}
        raw = fn(task_id)
        if isinstance(raw, dict):
            res = dict(raw)
            res.setdefault("task_id", task_id)
            discarded = list(res.get("discarded") or [])
            res.setdefault("discarded", discarded)
            res.setdefault("ok", not res.get("error"))
        else:
            discarded = list(raw or [])
            res = {
                "ok": bool(discarded),
                "task_id": task_id,
                "discarded": discarded,
                **({} if discarded else {"error": f"No staged files discarded for task #{task_id}."}),
            }
        if res.get("ok"):
            n = len(discarded)
            noun = "file" if n == 1 else "files"
            msg = f"Discarded staged files for background task #{task_id} ({n} {noun})"
            self.last_status_text = msg[:160]
            if self.perf:
                self.perf.info(f"[bg:discard] {msg}")
        return res

    def undo_bg_task(self, task_id: str) -> list[str]:
        raw = list(self.bg_tasks.undo_task(task_id) or [])
        succeeded, failed = self._inspect_undo_outcome(raw)
        if succeeded:
            n = len(succeeded)
            noun = "file" if n == 1 else "files"
            fail_note = f" ({len(failed)} failed)" if failed else ""
            msg = f"Undid background task #{task_id} ({n} {noun}{fail_note}): " + "; ".join(succeeded)
            self.last_status_text = msg[:160]
            if self.perf:
                self.perf.info(f"[bg:undo] {msg}")
            return succeeded
        if failed:
            msg = f"Undo failed for background task #{task_id}: " + "; ".join(failed)
            self.last_status_text = msg[:160]
            if self.perf:
                self.perf.info(f"[bg:undo:failed] {msg}")
        return []

    def undo_last(self, count: int = 1) -> dict[str, Any]:
        raw = list(self.runtime.undo.undo_last(count) or [])
        succeeded, failed = self._inspect_undo_outcome(raw)
        ok = bool(succeeded)
        if succeeded:
            msg = "Undid: " + "; ".join(succeeded)
            if failed:
                msg += f" ({len(failed)} failed)"
            self.last_status_text = msg[:160]
        elif failed:
            msg = "Undo failed: " + "; ".join(failed)
            self.last_status_text = msg[:160]
        return {
            "ok": ok,
            "undone": succeeded,
            "failed": failed,
            **({"error": "; ".join(failed)} if failed and not ok else {}),
        }

    async def stop_all(
        self,
        reason: str = "Stopped.",
        *,
        remember_for_continue: bool = True,
        cancel_background: bool = False,
    ) -> None:
        """Halt hands, cleanly cancel active agent job, cancel approvals, and hush TTS immediately."""
        self._bump_session_gen()
        await self.body.call("stop")
        self._cancel_pending_approvals(False)
        if cancel_background:
            cancel_res = self.bg_tasks.cancel_all()
            if inspect.isawaitable(cancel_res):
                await cancel_res
        if self.voice:
            self.voice.hush()
        task = self._active_task
        was_active = bool(task and not task.done())
        if was_active:
            assert task is not None
            if remember_for_continue and self._active_request:
                self._last_stopped_job = {
                    "request": self._active_request,
                    "status": self.last_status_text,
                }
            task.cancel()
            try:
                await asyncio.wait_for(task, timeout=0.6)
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                pass
        self._active_task = None
        self._active_request = ""
        self._stream_utt_id = -1
        self._stream_started_job = False
        self._stream_last_text = ""
        self.agent.mark_stream_finished()
        bg_n = self.bg_tasks.active_count()
        bg_note = f" ({bg_n} background task(s) still running)" if bg_n > 0 else ""
        base_status = f"{reason} (say a new command or 'continue')" if self._last_stopped_job else reason
        self.last_status_text = f"{base_status}{bg_note}"
        if self.perf:
            self.perf.emit(
                "user_stop",
                console_msg=f"[STOP] {reason}{bg_note}",
                reason=reason,
                had_active=was_active,
                bg_cancelled=cancel_background,
                bg_remaining=bg_n,
            )

    def _spawn_bg(self, coro: Any) -> asyncio.Task[Any]:
        """Launch a background coroutine and log any uncaught exception cleanly instead of leaking."""
        task = asyncio.create_task(coro)

        def _on_done(t: asyncio.Task[Any]) -> None:
            if t.cancelled():
                return
            exc = t.exception()
            if exc is not None and self.perf:
                self.perf.emit(
                    "error",
                    console_msg=f"[bg:ERR] {str(exc)[:200]}",
                    where="bg_task",
                    message=str(exc)[:300],
                )

        task.add_done_callback(_on_done)
        return task

    def handle_body_event(self, ev: dict[str, Any]) -> None:
        """Process asynchronous events pushed from Rust yeet-body / GNOME Shell."""
        kind = ev.get("event")
        if kind == "approval":
            aid = str(ev.get("id") or "")
            yes = bool(ev.get("yes"))
            fut = self._pending_approvals.pop(aid, None)
            if fut and not fut.done():
                fut.set_result((yes, ""))
        elif kind in ("stop_pressed", "user_input"):
            if kind == "user_input" and ev.get("kind") == "away":
                return
            self._bump_session_gen()
            if self.perf:
                self.perf.emit(
                    "body_halt",
                    console_msg=f"[body] Hands halted by {kind}" + (f" ({ev.get('kind')})" if ev.get("kind") else ""),
                    source=kind,
                    input_kind=str(ev.get("kind") or ""),
                )
            self._cancel_pending_approvals(False)
            if self.voice:
                self.voice.hush()
        elif kind == "continue_pressed":
            self._spawn_bg(self.user_continue(source="body"))
        elif kind == "undo_pressed":
            self._spawn_bg(self.run_request("undo that"))
        elif kind == "care_toggled":
            self.cfg.safety.care = "careful" if ev.get("careful") else "normal"
        elif kind == "listen_pressed":
            self._spawn_bg(self.set_listening(bool(ev.get("on"))))

    def resolve_approval_by_words(self, yes: bool, guidance: str = "") -> bool:
        """Resolve the oldest pending approval (with optional spoken/typed redirection guidance)."""
        if not self._pending_approvals:
            return False
        aid, fut = next(iter(self._pending_approvals.items()))
        self._pending_approvals.pop(aid, None)
        if not fut.done():
            fut.set_result((yes, guidance.strip()))
        return True

    def _cancel_pending_approvals(self, default: bool = False) -> None:
        self.pending_approval_info = None
        for aid in list(self._pending_approvals):
            fut = self._pending_approvals.pop(aid, None)
            if fut and not fut.done():
                fut.set_result((default, ""))

    async def _await_approval(
        self,
        approval_id: str,
        question: str,
        reason: str,
        yes_label: str,
        no_label: str,
    ) -> tuple[bool, str]:
        """Wait up to 120s for a bar click, viewer click, spoken yes/no, OR spoken guidance."""
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[tuple[bool, str]] = loop.create_future()
        self._approval_opened_at = time.monotonic()
        self._pending_approvals[approval_id] = fut
        self.pending_approval_info = {
            "id": approval_id,
            "question": question,
            "reason": reason,
            "yes_label": yes_label,
            "no_label": no_label,
        }
        self.last_status_text = f"Approval needed: {question}"
        if self.perf:
            self.perf.emit(
                "approval_prompt",
                console_msg=f"[APPROVAL NEEDED] {question} ({reason}) — say yes/no, speak guidance, or click bar",
                approval_id=approval_id,
                question=question[:200],
                reason=reason[:200],
                yes_label=yes_label,
                no_label=no_label,
            )
        if self._should_speak(is_question=True) and self.voice:
            asyncio.create_task(self.voice.speak(question))
        try:
            return await asyncio.wait_for(fut, timeout=120.0)
        except asyncio.TimeoutError:
            self._pending_approvals.pop(approval_id, None)
            return (False, "__timeout__")
        finally:
            if self.pending_approval_info and self.pending_approval_info.get("id") == approval_id:
                self.pending_approval_info = None

    def _play_earcon(self, kind: str) -> None:
        if self.voice is not None and hasattr(self.voice, "play_earcon"):
            try:
                asyncio.create_task(self.voice.play_earcon(kind))
            except RuntimeError:
                pass

    async def set_listening(self, on: bool) -> bool:
        if not self.voice:
            return False
        async with self._mic_lock:
            if on and not self._listening:
                mic_ref: list[MicVadLoop] = []

                def _on_mic_exit() -> None:
                    if not mic_ref or self._mic is mic_ref[0]:
                        self._listening = False

                mic = MicVadLoop(
                    voice=self.voice,
                    on_speech_start=self._on_speech_start,
                    on_false_alarm=self._on_false_alarm,
                    on_utterance=self._on_voice_utterance,
                    on_stream_partial=self._on_stream_partial,
                    on_interim_stop=self._on_interim_stop,
                    perf=self.perf,
                    is_busy=lambda: bool(self._active_task and not self._active_task.done()),
                    is_awaiting_approval=lambda: bool(self._pending_approvals),
                    is_stream_active=lambda: bool(self._stream_started_job),
                    is_wake_open=lambda: bool(self.cfg.voice.open_mic or time.monotonic() < self._wake_open_until),
                    get_stt_context=self.get_stt_context_hints,
                    is_active_task=lambda: bool(self._lock.locked() or (self._active_task and not self._active_task.done())),
                    on_exit=_on_mic_exit,
                )
                mic_ref.append(mic)
                self._mic = mic
                ok = await self._mic.start()
                self._listening = ok
                if ok:
                    self._wake_open_until = max(self._wake_open_until, time.monotonic() + 18.0)
                else:
                    self._play_earcon("error")
                await self.body.call("set_bar", self._idle_bar_state())
                return ok
            if not on and self._listening:
                self._bump_session_gen()
                if self._mic:
                    await self._mic.stop()
                    self._mic = None
                self._listening = False
                self._utt_meta.clear()
                self._stream_utt_id = -1
                self._interim_stopped_utt_id = -1
                self._stream_started_job = False
                self._stream_last_text = ""
                self.agent.mark_stream_finished()
                if self.perf:
                    self.perf.info("[mic] stopped listening")
                await self.body.call("set_bar", self._idle_bar_state())
            elif not on:
                self._bump_session_gen()
            return True

    async def _on_speech_start(self, utt_id: int = -1, start_ts: float | None = None) -> None:
        # Immediately silence TTS for natural talk-over barge-in, and anchor wake-window status at speech START
        # so long utterances never expire mid-sentence!
        now = start_ts if start_ts is not None else time.monotonic()
        if utt_id >= 0:
            self._utt_gen[utt_id] = self._session_gen
            self._utt_meta[utt_id] = {
                "utt_id": utt_id,
                "start_ts": now,
                "was_wake_open": bool(self.cfg.voice.open_mic or now < self._wake_open_until),
                "heard_wake": False,
            }
            self._prune_utt_meta()
        if self.voice:
            self.voice.hush()

    async def _on_false_alarm(self, utt_id: int = -1) -> None:
        if utt_id >= 0:
            self._utt_meta.pop(utt_id, None)
            self._utt_gen.pop(utt_id, None)
        if utt_id > 0 and utt_id == self._interim_stopped_utt_id:
            self._interim_stopped_utt_id = -1
        if utt_id < 0 or utt_id == self._stream_utt_id or not self._stream_started_job:
            self._stream_utt_id = -1
            self._stream_started_job = False
            self._stream_last_text = ""
            self.agent.mark_stream_finished()

    async def _on_interim_stop(self, raw_text: str, utt_id: int = -1) -> None:
        if utt_id > 0 and utt_id == self._interim_stopped_utt_id:
            return
        if utt_id > 0:
            self._interim_stopped_utt_id = utt_id
        if self.perf:
            self.perf.info(f"[stream:stop] instant mid-speech stop -> {raw_text!r}")
        self._stream_utt_id = -1
        self._stream_started_job = False
        self._stream_last_text = ""
        await self.stop_all("Stopped by voice.", cancel_background=is_stop_everything(raw_text))

    def _stream_extra_targets(self) -> set[str]:
        """Collect dynamic target tokens from open window titles and user-configured hotwords."""
        extras: set[str] = set()
        for hw in getattr(self.cfg.voice, "hotwords", None) or ():
            for tok in re.findall(r"[a-z0-9]{3,}", str(hw or "").lower()):
                if tok not in _STREAM_TARGET_STOPWORDS:
                    extras.add(tok)
        wins_map = getattr(self.runtime, "live_windows", None) or getattr(self.runtime, "known_windows", None)
        if isinstance(wins_map, dict):
            for app_id, title in list(wins_map.values())[-8:]:
                for blob in (str(app_id or ""), str(title or "")):
                    for tok in re.findall(r"[a-z0-9]{3,}", blob.lower()):
                        if tok not in _STREAM_TARGET_STOPWORDS and tok != "mock":
                            extras.add(tok)
        return extras

    async def _on_stream_partial(self, partial_text: str, utt_id: int) -> None:
        """Act incrementally while the user is still speaking!

        Once >= 4 actionable words of an addressed command arrive (e.g. 'go to example.com and search'),
        immediately kick off the fast agent — then stream each new spoken clause into the running
        agent so it flows seamlessly as you speak!
        """
        if self._interim_stopped_utt_id > 0 and utt_id == self._interim_stopped_utt_id:
            if is_stop_everything(partial_text):
                await self.stop_all("Stopped by voice.", cancel_background=True)
            return
        utt_gen = self._utt_gen.setdefault(utt_id, self._session_gen) if utt_id >= 0 else self._session_gen
        ww = "" if self.cfg.voice.open_mic else self.cfg.voice.wake_word
        stop_ww = self.cfg.voice.wake_word or "computer"
        if utt_gen < self._session_gen:
            if is_stop_command(partial_text, wake_word=ww, stop_wake_word=stop_ww):
                await self._on_interim_stop(partial_text, utt_id)
            return
        now = time.monotonic()
        meta = self._utt_meta.setdefault(
            utt_id,
            {
                "utt_id": utt_id,
                "start_ts": now,
                "was_wake_open": bool(self.cfg.voice.open_mic or now < self._wake_open_until),
                "heard_wake": False,
            },
        )
        self._prune_utt_meta()
        if self._pending_approvals:
            return  # Wait for clean final utterance during approvals
        wake_open = bool(
            self.cfg.voice.open_mic
            or meta["was_wake_open"]
            or meta["heard_wake"]
            or (now < self._wake_open_until)
        )
        intent = classify_utterance(
            partial_text,
            wake_word=ww,
            stop_wake_word=stop_ww,
            active_task=self._lock.locked(),
            awaiting_approval=False,
            wake_window_open=wake_open,
        )
        # Preserve wake detection from interim peek BEFORE any early return (e.g. too_short / not_actionable)
        # so if final STT drops the leading wake word, the utterance is still honored!
        if intent.kind == "wake_only" or intent.addressed_by_wake:
            meta["heard_wake"] = True
            self._wake_open_until = max(self._wake_open_until, now + 18.0)

        if intent.kind == "stop":
            await self._on_interim_stop(partial_text, utt_id)
            return
        if intent.kind != "request":
            if self.perf:
                self.perf.emit(
                    "stream_skip",
                    min_level="debug",
                    reason=f"intent={intent.kind}",
                    text=partial_text[:160],
                )
            return
        cmd_text = intent.text.strip()
        words = cmd_text.split()
        # Require enough substance (>=4 words, e.g. 'go to example dot com' or 'open the browser and')
        # before speculatively launching, and require explicit wake word unless open-mic/follow-up is active
        if len(words) < 4:
            if self.perf:
                self.perf.emit("stream_skip", min_level="debug", reason="too_short", text=cmd_text[:160])
            return

        # Never clobber an active streamed job's utterance ID when a different utterance peeks in!
        if self._stream_started_job and self._active_task and not self._active_task.done():
            if utt_id != self._stream_utt_id:
                return
        elif utt_id != self._stream_utt_id:
            self._stream_utt_id = utt_id
            self._stream_started_job = False
            self._stream_last_text = ""

        # Stream deltas ONLY for the utterance that speculatively launched the current job!
        # Never inject garbled mid-speech interim STT into an already-running non-streamed job
        # (wait for clean final voice_stt for mid-task steering, while instant `stop` still fires above).
        if self._stream_started_job:
            delta = extract_stream_delta(self._stream_last_text, cmd_text, min_new_words=2)
            if not delta:
                return
            self._stream_last_text = cmd_text
            if self.perf:
                self.perf.emit(
                    "stream_update",
                    console_msg=f"[stream:delta] +{delta[:100]!r}",
                    delta=delta[:200],
                    full=cmd_text[:280],
                )
            self.agent.inject_stream_update(cmd_text, delta)
            return
        if self._active_task and not self._active_task.done():
            return

        # Only speculatively launch mid-speech when a concrete opening target (site/app/window action) is already clear!
        if not _is_stream_actionable(cmd_text, extra_targets=self._stream_extra_targets()):
            if self.perf:
                self.perf.emit("stream_skip", min_level="debug", reason="not_actionable", text=cmd_text[:160])
            return

        # Speculatively launch the fast job WHILE the user is still finishing their sentence!
        # Assign `_active_task` synchronously (calling `user_continue` inside `_run_voice_job`)
        # so `stop_all()` or `_on_voice_utterance` can never race in between!
        self._stream_utt_id = utt_id
        self._stream_started_job = True
        self._stream_last_text = cmd_text
        self._last_stopped_job = None
        self._wake_open_until = max(self._wake_open_until, now + 18.0)
        if self.perf:
            self.perf.emit(
                "stream_start",
                console_msg=f"[stream:act] acting live while speaking -> {cmd_text[:110]!r}",
                text=cmd_text[:240],
            )
        self._play_earcon("accepted")
        self._active_task = asyncio.create_task(
            self._run_voice_job(cmd_text, streaming=True, ensure_continue=True)
        )

    async def _on_voice_utterance(self, raw_text: str, utt_id: int = -1) -> None:
        now = time.monotonic()
        ww = "" if self.cfg.voice.open_mic else self.cfg.voice.wake_word
        stop_ww = self.cfg.voice.wake_word or "computer"
        utt_gen = self._utt_gen.pop(utt_id, self._session_gen) if utt_id >= 0 else self._session_gen

        # Check stop-everything FIRST so a "stop everything" utterance ALWAYS executes immediately
        # regardless of session generation!
        if is_stop_everything(raw_text):
            if utt_id >= 0:
                self._utt_meta.pop(utt_id, None)
            if utt_id > 0 and utt_id == self._interim_stopped_utt_id:
                self._interim_stopped_utt_id = -1
            await self.stop_all("Stopped by voice.", cancel_background=True)
            return

        was_interim_stopped = utt_id > 0 and utt_id == self._interim_stopped_utt_id
        if utt_gen < self._session_gen:
            if is_stop_command(raw_text, wake_word=ww, stop_wake_word=stop_ww):
                if utt_id >= 0:
                    self._utt_meta.pop(utt_id, None)
                if was_interim_stopped:
                    self._interim_stopped_utt_id = -1
                    if self.perf:
                        self.perf.info("[voice] interim-stopped utterance finished (stop) -> staying stopped")
                    return
                await self.stop_all("Stopped by voice.", cancel_background=False)
                return
            # Preserve one-breath stop-and-replace ONLY when THIS exact utterance triggered the interim stop
            # and no subsequent external Stop occurred afterward (`session_gen == utt_gen + 1`).
            allow_interim_replace = (
                was_interim_stopped
                and self._session_gen == utt_gen + 1
                and bool(_extract_replace_request(raw_text, wake_word=ww, stop_wake_word=stop_ww))
            )
            if not allow_interim_replace:
                if utt_id >= 0:
                    self._utt_meta.pop(utt_id, None)
                if was_interim_stopped:
                    self._interim_stopped_utt_id = -1
                if self.perf:
                    self.perf.emit(
                        "voice_stale",
                        console_msg=(
                            f"[voice:stale] discarding pre-stop transcript "
                            f"(utt#{utt_id} gen={utt_gen}<{self._session_gen}): {raw_text[:80]!r}"
                        ),
                        utt_id=utt_id,
                        utt_gen=utt_gen,
                        session_gen=self._session_gen,
                        text=raw_text[:200],
                    )
                return

        meta = self._utt_meta.pop(utt_id, None) if utt_id >= 0 else None
        if meta is None:
            meta = {"utt_id": utt_id, "start_ts": now, "was_wake_open": False, "heard_wake": False}
        elif "utt_id" not in meta:
            meta["utt_id"] = utt_id

        if was_interim_stopped:
            self._interim_stopped_utt_id = -1

        was_streamed = self._stream_started_job and (utt_id < 0 or utt_id == self._stream_utt_id)
        stream_prev = self._stream_last_text if was_streamed else ""
        if was_streamed or utt_id < 0 or utt_id == self._stream_utt_id:
            self._stream_utt_id = -1
            self._stream_started_job = False
            self._stream_last_text = ""
            self.agent.mark_stream_finished()

        wake_window_open = bool(
            self.cfg.voice.open_mic
            or meta["was_wake_open"]
            or meta["heard_wake"]
            or (now < self._wake_open_until)
        )

        # Prevent streaming-vs-approval race: if an approval prompt opened AFTER this utterance started
        # (or while this exact utterance was streaming), NEVER route the finishing transcript into
        # awaiting_approval=True (which would falsely deny/pivot the brand-new approval card)!
        if self._pending_approvals and (was_streamed or meta["start_ts"] < self._approval_opened_at):
            if was_streamed:
                st_intent = classify_utterance(
                    raw_text,
                    wake_word=ww,
                    stop_wake_word=self.cfg.voice.wake_word or "computer",
                    active_task=True,
                    awaiting_approval=False,
                    wake_window_open=wake_window_open,
                )
                if st_intent.kind == "stop":
                    await self.stop_all("Stopped by voice.", cancel_background=is_stop_everything(raw_text))
                    return
                if st_intent.kind == "request" and self._active_task and not self._active_task.done():
                    final_txt = st_intent.text.strip()
                    if final_txt:
                        delta = extract_stream_delta(stream_prev, final_txt, min_new_words=1)
                        if delta:
                            if self.perf:
                                self.perf.emit(
                                    "stream_final",
                                    console_msg=f"[stream:final] +{delta[:100]!r}",
                                    delta=delta[:200],
                                    full=final_txt[:280],
                                )
                            self.agent.inject_stream_update(final_txt, delta, is_final=True)
                if self.perf:
                    self.perf.emit(
                        "voice_intent",
                        raw_text=raw_text[:480],
                        kind="stream_final_during_approval",
                        text=raw_text[:480],
                        guidance="",
                        addressed_by_wake=bool(meta["heard_wake"]),
                        awaiting_approval=True,
                        active_task=self._lock.locked(),
                    )
                return
            pre_intent = classify_utterance(
                raw_text,
                wake_word=ww,
                stop_wake_word=self.cfg.voice.wake_word or "computer",
                active_task=self._lock.locked(),
                awaiting_approval=False,
                wake_window_open=wake_window_open,
            )
            if pre_intent.kind == "stop":
                await self.stop_all("Stopped by voice.", cancel_background=is_stop_everything(raw_text))
                return
            ap_intent = classify_utterance(
                raw_text,
                wake_word=ww,
                stop_wake_word=self.cfg.voice.wake_word or "computer",
                active_task=self._lock.locked(),
                awaiting_approval=True,
                wake_window_open=wake_window_open,
            )
            if ap_intent.kind == "stop":
                await self.stop_all("Stopped by voice.", cancel_background=is_stop_everything(raw_text))
                return
            explicit_approval = ap_intent.kind in ("approve_yes", "approve_no") or (
                ap_intent.kind == "approve_pivot"
                and is_explicit_approval_pivot(
                    raw_text,
                    wake_word=ww,
                    stop_wake_word=self.cfg.voice.wake_word or "computer",
                )
            )
            if not explicit_approval:
                guide_text = (pre_intent.text or raw_text).strip()
                meaningful_words = [
                    w for w in re.findall(r"[a-z0-9']+", guide_text.lower())
                    if w not in _HESITATION_FILLERS
                ]
                if len(meaningful_words) >= 3:
                    self.agent.inject_user_guidance(guide_text)
                    if self.perf:
                        self.perf.emit(
                            "voice_intent",
                            raw_text=raw_text[:480],
                            kind="pre_approval_guidance",
                            text=guide_text[:480],
                            guidance=guide_text[:200],
                            addressed_by_wake=bool(meta["heard_wake"]),
                            awaiting_approval=True,
                            active_task=self._lock.locked(),
                        )
                    await self.body.call("unfreeze")
                    return
                if self.perf:
                    self.perf.emit(
                        "voice_intent",
                        raw_text=raw_text[:480],
                        kind="ignored_pre_approval",
                        text="",
                        guidance="",
                        addressed_by_wake=bool(meta["heard_wake"]),
                        awaiting_approval=True,
                        active_task=self._lock.locked(),
                    )
                return

        awaiting_answer = bool(now < self._awaiting_answer_until)
        intent = classify_utterance(
            raw_text,
            wake_word=ww,
            stop_wake_word=self.cfg.voice.wake_word or "computer",
            active_task=self._lock.locked(),
            awaiting_approval=bool(self._pending_approvals),
            wake_window_open=wake_window_open,
            awaiting_answer=(awaiting_answer or bool(meta["heard_wake"])),
        )
        if meta["heard_wake"] and intent.kind == "request" and not intent.addressed_by_wake:
            intent.addressed_by_wake = True

        if self.perf:
            self.perf.emit(
                "voice_intent",
                raw_text=raw_text[:480],
                kind=intent.kind,
                text=intent.text[:480],
                guidance=intent.guidance[:200],
                addressed_by_wake=intent.addressed_by_wake,
                awaiting_approval=bool(self._pending_approvals),
                active_task=self._lock.locked(),
            )
        if was_interim_stopped and intent.kind in ("stop", "ignored", "wake_only"):
            if intent.kind == "stop" and is_stop_everything(raw_text) and self.bg_tasks.active_count() > 0:
                cancel_res = self.bg_tasks.cancel_all()
                if inspect.isawaitable(cancel_res):
                    await cancel_res
            if self.perf:
                self.perf.info(f"[voice] interim-stopped utterance finished ({intent.kind}) -> staying stopped")
            return
        if intent.kind == "stop":
            await self.stop_all("Stopped by voice.", cancel_background=is_stop_everything(raw_text))
            return
        if intent.kind == "replace":
            if self.perf:
                self.perf.info(f"[voice] stop & switch -> {intent.text!r}")
            if not was_interim_stopped or (self._active_task and not self._active_task.done()):
                await self.stop_all("Switching to new command.", remember_for_continue=False)
            else:
                self._bump_session_gen()
            self._last_stopped_job = None
            self._play_earcon("accepted")
            await self.body.call("user_continue")
            self._active_task = asyncio.create_task(self._run_voice_job(intent.text))
            return
        if intent.kind == "there":
            await self.body.call("stop_glide")
            await self.body.call("unfreeze")
            return
        if intent.kind == "approve_yes":
            if intent.text == "always":
                self.agent.grant_job_auto_approve()
            if intent.guidance and self.perf:
                self.perf.emit(
                    "user_guidance",
                    console_msg=f"[voice:approve+guide] approved with direction -> {intent.guidance!r}",
                    source="approval_voice",
                    text=intent.guidance[:480],
                )
            self.resolve_approval_by_words(True, guidance=intent.guidance)
            await self.body.call("unfreeze")
            return
        if intent.kind == "approve_no":
            self.resolve_approval_by_words(False)
            await self.body.call("unfreeze")
            return
        if intent.kind == "approve_pivot":
            if self.perf:
                self.perf.emit(
                    "user_guidance",
                    console_msg=f"[voice:pivot] approval redirected -> {intent.text!r}",
                    source="approval_voice",
                    text=intent.text[:480],
                )
            self.last_status_text = f"Pivot: {intent.text[:120]}"
            self.agent.inject_user_guidance(intent.text)
            self.resolve_approval_by_words(False, guidance=intent.text)
            await self.body.call("unfreeze")
            return
        if intent.kind == "continue":
            await self.user_continue(source="voice")
            if self._last_stopped_job and not (self._active_task and not self._active_task.done()):
                stopped = self._last_stopped_job
                self._last_stopped_job = None
                extra = intent.text.strip()
                if extra:
                    resume_req = (
                        f"Continue this previously stopped task: {stopped['request']}\n"
                        f"Additional direction from user: {extra}"
                    )
                else:
                    resume_req = f"Continue this previously stopped task: {stopped['request']}"
                if self.perf:
                    self.perf.info(f"[voice] resuming stopped task -> {resume_req[:120]!r}")
                self._active_task = asyncio.create_task(self._run_voice_job(resume_req))
            elif (intent.text.strip() or self.conversation) and not (self._active_task and not self._active_task.done()):
                follow = f"Continue: {intent.text.strip()}" if intent.text.strip() else "keep going"
                if self.perf:
                    self.perf.info(f"[voice] continue follow-up -> {follow!r}")
                self._active_task = asyncio.create_task(self._run_voice_job(follow))
            return
        if intent.kind == "ignored":
            words = re.findall(r"[a-z0-9']+", raw_text.lower())
            if len(words) >= 4 and not self.cfg.voice.open_mic and not wake_window_open:
                self.last_status_text = (
                    f"Ignored (say '{self.cfg.voice.wake_word}' or enable Open Mic): {raw_text[:55]}"
                )
            if self.perf:
                self.perf.info(f"[voice] ignored (unaddressed/chatter): {raw_text[:80]!r}")
            await self.body.call("unfreeze")
            return
        if intent.kind == "wake_only":
            if self.perf:
                if self.cfg.voice.open_mic:
                    self.perf.info("[voice] wake acknowledged (open-mic)")
                else:
                    self.perf.info("[voice] wake word heard — listening (18s)")
            self._wake_open_until = max(self._wake_open_until, now + 18.0)
            self._play_earcon("wake")
            await self.body.call("unfreeze")
            return
        if intent.kind == "request":
            # Keep a crisp 18s follow-up window after an addressed request so natural follow-ups work
            # without forcing you to repeat 'computer' while still expiring before unrelated room chatter!
            self._wake_open_until = max(self._wake_open_until, now + 18.0)
            self._awaiting_answer_until = 0.0
            norm_key = " ".join(intent.text.lower().split())
            if norm_key and norm_key == self._last_utterance_key and (now - self._last_utterance_ts) < 3.5:
                if self.perf:
                    self.perf.info(f"[voice] deduplicated repeated utterance: {intent.text!r}")
                await self.body.call("unfreeze")
                return
            self._last_utterance_key = norm_key
            self._last_utterance_ts = now

            # If this utterance ALREADY started executing via streaming partial, deliver the clean final clause!
            if was_streamed and self._active_task and not self._active_task.done():
                final_txt = intent.text.strip()
                if final_txt:
                    delta = extract_stream_delta(stream_prev, final_txt, min_new_words=1)
                    if delta:
                        if self.perf:
                            self.perf.emit(
                                "stream_final",
                                console_msg=f"[stream:final] +{delta[:100]!r}",
                                delta=delta[:200],
                                full=final_txt[:280],
                            )
                        self.agent.inject_stream_update(final_txt, delta, is_final=True)
                await self.body.call("unfreeze")
                return

            if was_streamed and (not self._active_task or self._active_task.done()):
                # Early streamed job already finished before user finished speaking:
                # if user added substantial remaining instructions, pass the FULL final intent cleanly!
                final_txt = intent.text.strip()
                rem = extract_stream_delta(stream_prev, final_txt, min_new_words=3)
                if not rem:
                    await self.body.call("unfreeze")
                    return
                if self.perf:
                    self.perf.info(f"[stream:continue] finishing complete spoken request -> {final_txt!r}")
                await self.body.call("user_continue")
                self._active_task = asyncio.create_task(self._run_voice_job(final_txt))
                return

            # If a job is already running (not from this stream), steer it live!
            if self._active_task and not self._active_task.done():
                if self.perf:
                    self.perf.emit(
                        "user_guidance",
                        console_msg=f"[voice:guidance] mid-task override -> {intent.text!r}",
                        source="mid_task_voice",
                        text=intent.text[:480],
                    )
                self.last_status_text = f"Pivoting: {intent.text[:120]}"
                self.agent.inject_user_guidance(intent.text)
                await self.body.call("unfreeze")
                return
            if self.perf:
                self.perf.info(f"[voice] accepted request -> {intent.text!r}")
            self._play_earcon("accepted")
            self._last_stopped_job = None
            await self.body.call("user_continue")
            self._active_task = asyncio.create_task(self._run_voice_job(intent.text))
            return
        await self.body.call("unfreeze")

    async def _run_voice_job(
        self,
        text: str,
        *,
        streaming: bool = False,
        ensure_continue: bool = False,
    ) -> AgentResult:
        self.last_status_text = f"Working: {text[:100]}"
        try:
            if ensure_continue:
                await self.body.call("user_continue")
            res = await self.run_request(text, streaming=streaming)
            self.last_status_text = res.summary[:160] if res.summary else res.status
            # Open a crisp 18s follow-up window (longer only if the computer asked a question!)
            now = time.monotonic()
            is_q = res.status == "asked"
            self._wake_open_until = max(self._wake_open_until, now + (25.0 if is_q else 18.0))
            self._awaiting_answer_until = (now + 25.0) if is_q else 0.0
            still_talking = bool(self._mic and self._mic.is_user_speaking)
            if not still_talking and self._should_speak(is_question=is_q) and self.voice and res.summary:
                spoken = res.summary.strip()
                if len(spoken) > 220:
                    cut = spoken[:220].rsplit(" ", 1)[0].rstrip(" ,;:-")
                    spoken = cut + ("." if cut and cut[-1] not in ".!?" else "")
                asyncio.create_task(self.voice.speak(spoken))
            elif not still_talking and res.status == "done":
                self._play_earcon("done")
            return res
        except asyncio.CancelledError:
            self.last_status_text = "Stopped."
            return AgentResult(status="stopped", summary="Stopped by voice.")
        except Exception as exc:
            self._play_earcon("error")
            if self.perf:
                self.perf.emit(
                    "error",
                    console_msg=f"[job:ERR] {str(exc)[:200]}",
                    where="run_voice_job",
                    message=str(exc)[:300],
                )
            self.last_status_text = f"Error: {str(exc)[:140]}"
            try:
                await self.body.call(
                    "set_bar",
                    {
                        **self._idle_bar_state(),
                        "status": self.last_status_text,
                    },
                )
            except Exception:
                pass
            return AgentResult(status="failed", summary=str(exc)[:200])
        finally:
            if self._active_task is asyncio.current_task():
                self._active_task = None
            if self._bg_pending_notices and not self._active_task and not self._pending_approvals:
                self._spawn_bg(self._flush_bg_notices())

    def start_foreground(
        self,
        text: str,
        *,
        streaming: bool = False,
        source: str = "cli",
        ensure_continue: bool = True,
    ) -> asyncio.Task[AgentResult]:
        """Start a foreground request registered under `self._active_task` so stop_all() cancels it cleanly."""
        del source

        async def _runner() -> AgentResult:
            self.last_status_text = f"Working: {text[:100]}"
            try:
                if ensure_continue:
                    await self.body.call("user_continue")
                res = await self.run_request(text, streaming=streaming)
                self.last_status_text = res.summary[:160] if res.summary else res.status
                return res
            except asyncio.CancelledError:
                if "stop" not in self.last_status_text.lower():
                    self.last_status_text = "Stopped."
                return AgentResult(status="stopped", summary="Stopped.", turns=0, evidence_ids=[])
            finally:
                if self._active_task is asyncio.current_task():
                    self._active_task = None
                if self._bg_pending_notices and not self._active_task and not self._pending_approvals:
                    self._spawn_bg(self._flush_bg_notices())

        task: asyncio.Task[AgentResult] = asyncio.create_task(_runner())
        self._active_task = task
        self._active_request = text
        return task

    async def run_foreground(
        self,
        text: str,
        *,
        streaming: bool = False,
        source: str = "cli",
        ensure_continue: bool = True,
    ) -> AgentResult:
        """Submit a foreground request under the unified `_active_task` owner and await its result."""
        gen0 = self._session_gen
        while self._active_task is not None and not self._active_task.done():
            prev = self._active_task
            try:
                await asyncio.shield(prev)
            except (asyncio.CancelledError, Exception):
                pass
            if self._session_gen != gen0:
                return AgentResult(status="stopped", summary="Stopped.", turns=0, evidence_ids=[])

        task = self.start_foreground(
            text,
            streaming=streaming,
            source=source,
            ensure_continue=ensure_continue,
        )
        try:
            return await task
        except asyncio.CancelledError:
            if not task.done():
                task.cancel()
                try:
                    await asyncio.wait_for(task, timeout=0.6)
                except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                    pass
            if self._active_task is task:
                self._active_task = None
            if "stop" not in self.last_status_text.lower():
                self.last_status_text = "Stopped."
            return AgentResult(status="stopped", summary="Stopped.", turns=0, evidence_ids=[])

    async def run_request(self, text: str, *, streaming: bool = False) -> AgentResult:
        async with self._lock:
            norm_req = re.sub(r"[.!?,]+$", "", " ".join(text.strip().lower().split()))
            if norm_req in ("undo last job", "undo the last job", "undo the whole job", "undo whole job", "undo job"):
                raw_undone = self.runtime.undo.undo_job()
                succeeded, failed = self._inspect_undo_outcome(raw_undone)
                if succeeded:
                    n = len(succeeded)
                    noun = "file" if n == 1 else "files"
                    fail_note = f" ({len(failed)} failed: {'; '.join(failed)})" if failed else ""
                    summary = f"Rolled back {n} {noun} from the last job: " + "; ".join(succeeded) + fail_note
                    return AgentResult(status="done", summary=summary, turns=0, effective_request=text)
                if failed:
                    summary = "Undo failed for the last job: " + "; ".join(failed)
                    return AgentResult(status="failed", summary=summary, turns=0, effective_request=text)
                return AgentResult(status="done", summary="Nothing to undo for the last job.", turns=0, effective_request=text)

            self._active_request = text
            prev_job_id = self.runtime.undo.current_job_id
            self.runtime.undo.current_job_id = uuid.uuid4().hex[:8]
            try:
                res = await self.agent.run(text, conversation_history=self.conversation, streaming=streaming)
                if res.status in ("done", "partial", "asked"):
                    saved_req = (res.effective_request or text).strip()
                    saved_sum = f"[Asked user]: {res.summary}" if res.status == "asked" else res.summary
                    self.conversation.append((saved_req, saved_sum))
                    self.conversation = self.conversation[-10:]
                elif res.status == "stopped":
                    saved_req = (res.effective_request or text).strip()
                    detail = (res.summary or "Stopped.").strip()
                    self.conversation.append((saved_req, f"[Stopped mid-task] {detail}"[:300]))
                    self.conversation = self.conversation[-10:]
                return res
            finally:
                self.runtime.undo.current_job_id = prev_job_id
                self._active_request = ""

    async def start_control_server(self) -> None:
        self.brain_socket.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(self.brain_socket.parent, 0o700)
        if self.brain_socket.exists():
            if await is_brain_socket_live(self.brain_socket, timeout=0.5):
                raise RuntimeError(f"yeet daemon is already running on {self.brain_socket}")
            self.brain_socket.unlink()
        self._server = await asyncio.start_unix_server(
            self._handle_control_client, path=str(self.brain_socket), limit=4 * 1024 * 1024
        )
        os.chmod(self.brain_socket, 0o600)

    async def stop(self) -> None:
        self._cancel_pending_approvals(False)
        if hasattr(self.bg_tasks, "close"):
            await self.bg_tasks.close()
        else:
            cancel_res = self.bg_tasks.cancel_all()
            if inspect.isawaitable(cancel_res):
                await cancel_res
        if self._model_warmup_task and not self._model_warmup_task.done():
            self._model_warmup_task.cancel()
            try:
                await asyncio.wait_for(self._model_warmup_task, timeout=1.0)
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                pass
        self._model_warmup_task = None
        if self._active_task and not self._active_task.done():
            self._active_task.cancel()
            try:
                await asyncio.wait_for(self._active_task, timeout=1.5)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
        try:
            await asyncio.wait_for(self.set_listening(False), timeout=1.5)
        except Exception:
            pass
        self.runtime.cleanup_spawned()
        if self._server:
            self._server.close()
            try:
                await asyncio.wait_for(self._server.wait_closed(), timeout=1.0)
            except Exception:
                pass
        if self.brain_socket.exists():
            self.brain_socket.unlink(missing_ok=True)

    async def _handle_control_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw = await reader.readline()
            if not raw:
                return
            try:
                req = json.loads(raw.decode("utf-8"))
                cmd = req.get("cmd")
                if cmd == "status":
                    hs = await self.body.call("hands_state")
                    resp = {"ok": True, **self.status_dict(hands=hs.get("state"))}
                elif cmd == "stop":
                    await self.stop_all("Stopped via CLI.")
                    resp = {"ok": True, "status": "stopped"}
                elif cmd == "continue":
                    resp = await self.user_continue(source="socket", resume=bool(req.get("resume", False)))
                elif cmd == "approve":
                    hit = self.resolve_approval_by_words(bool(req.get("yes")))
                    resp = {"ok": hit}
                elif cmd in ("model", "models"):
                    resp = await self.set_model(
                        model=req.get("model") or req.get("primary"),
                        think=req.get("think"),
                    )
                elif cmd == "say":
                    text = str(req.get("text") or "").strip()
                    # If an approval is waiting and user types yes/no/continue/guidance via CLI, resolve it directly!
                    if self._pending_approvals and text:
                        low_t = text.lower()
                        if low_t in ("yes", "y", "no", "n"):
                            self.resolve_approval_by_words(low_t in ("yes", "y"))
                        else:
                            ap_intent = classify_utterance(text, wake_word="", awaiting_approval=True)
                            if ap_intent.kind == "approve_yes":
                                if ap_intent.text == "always":
                                    self.agent.grant_job_auto_approve()
                                self.resolve_approval_by_words(True, guidance=ap_intent.guidance)
                            elif ap_intent.kind in ("approve_no", "stop"):
                                self.resolve_approval_by_words(False)
                            else:
                                self.resolve_approval_by_words(False, guidance=ap_intent.text or text)
                        resp = {"ok": True, "status": "done", "summary": f"Approval answered: {text}", "turns": 0}
                    else:
                        res = await self.run_foreground(text, source="cli")
                        resp = {
                            "ok": res.status in ("done", "partial"),
                            "status": res.status,
                            "summary": res.summary,
                            "evidence_ids": res.evidence_ids,
                            "turns": res.turns,
                        }
                else:
                    resp = {"ok": False, "error": f"unknown cmd '{cmd}'"}
            except Exception as exc:
                resp = {
                    "ok": False,
                    "status": "failed",
                    "turns": 0,
                    "summary": str(exc),
                    "error": str(exc),
                }
            writer.write((json.dumps(resp) + "\n").encode("utf-8"))
            await writer.drain()
        except Exception:
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass


async def is_brain_socket_live(sock: Path, timeout: float = 0.5) -> bool:
    """Return True if an active SessionDaemon responds to a quick status probe on `sock`."""
    if not sock.exists():
        return False
    try:
        resp = await asyncio.wait_for(send_brain_cmd(sock, {"cmd": "status"}, timeout=timeout), timeout=timeout)
        return isinstance(resp, dict) and bool(resp.get("ok"))
    except (FileNotFoundError, ConnectionRefusedError, TimeoutError, asyncio.TimeoutError, OSError, json.JSONDecodeError):
        return False


async def send_brain_cmd(sock: Path, payload: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    r, w = await asyncio.open_unix_connection(str(sock), limit=4 * 1024 * 1024)
    try:
        w.write((json.dumps(payload) + "\n").encode("utf-8"))
        await w.drain()
        raw = await asyncio.wait_for(r.readline(), timeout=timeout)
        return json.loads(raw.decode("utf-8"))
    finally:
        w.close()
        try:
            await w.wait_closed()
        except Exception:
            pass
