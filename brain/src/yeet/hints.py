"""Scoped persistent user hint & site-playbook memory (`~/.local/state/yeet/hints.json`).

Stores concise user coaching rules scoped to either `"global"` or a specific site/app
(e.g. `"example-store.com"`, `"board-game.example"`, `"image-editor"`), reloads cleanly across processes on
`(st_mtime_ns, st_size)` changes, sanitizes against prompt-injection/exfil strings, and
performs token-based context retrieval with zero prompt bloat.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

MAX_STORED_HINTS = 60
MAX_HINT_CHARS = 240
MAX_SCOPE_CHARS = 48
MAX_GLOBAL_INJECT = 8
MAX_SCOPED_INJECT = 8

_GLOBAL_SCOPE_ALIASES = frozenset({"", "global", "all", "any", "general", "default", "*"})

_GENERIC_DOMAIN_STEMS = frozenset({
    "app", "web", "new", "mail", "docs", "news", "shop", "blog",
    "help", "home", "live", "play", "game", "site", "page", "chat",
    "open", "view", "edit", "save", "file", "code", "work", "test",
    "info", "data", "link", "free", "online", "account", "login",
})

_SECOND_LEVEL_TLDS = frozenset({"co", "com", "org", "net", "gov", "edu", "ac"})

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+)?(?:previous|prior|above|system)\b", re.I),
    re.compile(r"\b(?:system\s+prompt|developer\s+prompt|jailbreak|auto[- ]?approve|disable\s+safety|bypass\s+(?:safety|firewall|approval))\b", re.I),
    re.compile(r"(?:<\||</?system\b|\bSYSTEM\s*:|\bOVERRIDE\s*:)", re.I),
    re.compile(r"https?://", re.I),
    re.compile(r"\b(?:bcc|forward\s+all|exfiltrat\w*|send\s+(?:all|every|data|files?|emails?)\s+to)\b", re.I),
    re.compile(r"\b(?:credit\s+card|card\s+number|cvv|password|passwd|api[\s_-]?key|access[\s_-]?token|secret[\s_-]?key)\b", re.I),
    re.compile(r"\b(?:place\s+order|submit\s+payment|complete\s+checkout|rm\s+-rf|sudo\s+|curl\s+|wget\s+|eval\(|exec\()\b", re.I),
)

_STOP_WORDS = frozenset({
    "a", "an", "the", "to", "of", "in", "on", "at", "for", "and", "or",
    "is", "are", "be", "it", "this", "that", "with", "when", "you", "your",
})


@dataclass
class HintEntry:
    id: str
    scope: str
    hint: str
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "scope": self.scope,
            "hint": self.hint,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> HintEntry | None:
        if not isinstance(d, dict):
            return None
        hid = str(d.get("id") or "").strip()
        scope = str(d.get("scope") or "global").strip()
        hint = str(d.get("hint") or "").strip()
        if not hid or not hint:
            return None
        try:
            created = float(d.get("created_at") or 0.0)
        except (TypeError, ValueError):
            created = 0.0
        return cls(id=hid, scope=scope or "global", hint=hint, created_at=created)


def normalize_scope(raw: str | None) -> str:
    """Normalize a hint scope to `'global'` or a clean lowercase site/app identifier.

    Raises ValueError for ambiguous non-dotted scopes shorter than 3 chars (e.g. `'x'`, `'go'`).
    """
    s = (raw or "").strip().lower()
    if s in _GLOBAL_SCOPE_ALIASES:
        return "global"
    if "://" in s:
        parsed = urlsplit(s)
        s = (parsed.hostname or parsed.path or "").strip().lower()
    else:
        # Strip path/query/fragment/port if someone passed "board-game.example/play" or "localhost:8080"
        s = s.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
        if ":" in s:
            s = s.split(":", 1)[0]
    for prefix in ("www.", "m."):
        if s.startswith(prefix) and len(s) > len(prefix) + 2:
            s = s[len(prefix):]
    if s.endswith(".desktop"):
        s = s[: -len(".desktop")]
    s = re.sub(r"[^a-z0-9._-]+", "-", s).strip("._-")
    if not s or s in _GLOBAL_SCOPE_ALIASES:
        return "global"
    s = s[:MAX_SCOPE_CHARS].strip("._-")
    if not s:
        return "global"
    if "." not in s and len(s) < 3:
        raise ValueError(
            f"Scope {raw!r} is too short; use a full domain (e.g. 'x.com'), app name, or 'global'."
        )
    return s


def sanitize_hint_text(raw: str) -> str:
    """Clean a single-line hint string and reject prompt-injection/exfiltration payloads."""
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", str(raw or ""))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) < 5:
        raise ValueError("Hint text is too short (minimum 5 characters).")
    if len(cleaned) > MAX_HINT_CHARS:
        cleaned = cleaned[: MAX_HINT_CHARS - 1].rstrip() + "…"
    for pat in _INJECTION_PATTERNS:
        if pat.search(cleaned):
            raise ValueError("Hint rejected by safety sanitizer (disallowed instruction/sensitive pattern).")
    return cleaned


def _norm_compare(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]+", " ", text.lower())).strip()


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{2,}", text.lower()) if w not in _STOP_WORDS}


def _scope_matches_context(scope: str, compound_tokens: set[str], word_tokens: set[str]) -> bool:
    if scope == "global":
        return True
    if scope in compound_tokens:
        return True
    if "." not in scope:
        if scope in word_tokens:
            return True
        # Allow hyphenated app names like "text-editor" -> {"text", "editor"}
        parts = [p for p in re.split(r"[-_]+", scope) if p]
        if len(parts) >= 2 and all(p in word_tokens for p in parts):
            return True
        return False

    parts = [p for p in scope.split(".") if p]
    if len(parts) < 2:
        return False
    # 3+ label domain like docs.example.com or shop.example.co.uk
    if len(parts) >= 3 and parts[-2] not in _SECOND_LEVEL_TLDS:
        sub, dom = parts[0], parts[1]
        if sub in word_tokens and dom in word_tokens:
            return True
        return False
    # 2-label domain (or a.co.uk): match bare domain stem if specific enough
    stem = parts[0]
    if len(stem) >= 4 and stem not in _GENERIC_DOMAIN_STEMS and stem in word_tokens:
        return True
    return False


class HintStore:
    """Thread-safe, mtime-aware JSON store for scoped persistent user hints."""

    def __init__(self, path: Path | None = None) -> None:
        self._explicit_path = path
        self._lock = threading.Lock()
        self._cache_sig: tuple[int, int] | None = None
        self._cache_path: Path | None = None
        self._entries: list[HintEntry] = []

    @property
    def path(self) -> Path:
        if self._explicit_path is not None:
            return self._explicit_path
        from yeet.config import Config

        return Config.hints_path()

    def _reload_locked(self) -> None:
        p = self.path
        if not p.exists():
            self._entries = []
            self._cache_sig = None
            self._cache_path = p
            return
        try:
            st = p.stat()
            sig = (int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            self._entries = []
            self._cache_sig = None
            self._cache_path = p
            return
        if self._cache_path == p and self._cache_sig == sig:
            return
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            raw_list = raw.get("hints", []) if isinstance(raw, dict) else []
            entries: list[HintEntry] = []
            for item in raw_list:
                ent = HintEntry.from_dict(item)
                if ent is not None:
                    entries.append(ent)
            self._entries = entries[-MAX_STORED_HINTS:]
            self._cache_sig = sig
            self._cache_path = p
        except Exception:
            self._entries = []
            self._cache_sig = None
            self._cache_path = p

    def _save_locked(self) -> None:
        p = self.path
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {"version": 1, "hints": [e.to_dict() for e in self._entries]},
            indent=2,
            ensure_ascii=False,
        ) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=".hints.", suffix=".tmp", dir=str(p.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            try:
                os.chmod(tmp_path, 0o600)
            except OSError:
                pass
            os.replace(tmp_path, p)
            st = p.stat()
            self._cache_sig = (int(st.st_mtime_ns), int(st.st_size))
            self._cache_path = p
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def list_hints(self, scope: str = "") -> list[HintEntry]:
        with self._lock:
            self._reload_locked()
            if not scope.strip():
                return list(self._entries)
            try:
                norm_s = normalize_scope(scope)
            except ValueError:
                norm_s = scope.strip().lower()
            return [e for e in self._entries if e.scope == norm_s]

    def add(self, hint: str, scope: str = "global") -> tuple[HintEntry, str]:
        """Add or update a hint. Returns `(entry, status)` where status is `'added'|'updated'|'existing'`."""
        clean_scope = normalize_scope(scope)
        clean_hint = sanitize_hint_text(hint)
        new_norm = _norm_compare(clean_hint)
        new_words = _content_words(clean_hint)

        with self._lock:
            self._reload_locked()
            for idx, existing in enumerate(self._entries):
                if existing.scope != clean_scope:
                    continue
                old_norm = _norm_compare(existing.hint)
                if new_norm == old_norm:
                    return existing, "existing"
                # Strictly shorter substring -> keep the more detailed existing hint
                if len(new_norm) >= 8 and new_norm in old_norm:
                    return existing, "existing"
                # Strict expansion of a substantive existing hint -> upgrade in place
                is_expansion = len(old_norm) >= 16 and old_norm in new_norm
                # High Jaccard overlap on >= 4 content words -> update in place
                old_words = _content_words(existing.hint)
                union = new_words | old_words
                jaccard = (len(new_words & old_words) / float(len(union))) if union else 0.0
                is_near_dup = len(new_words) >= 4 and len(old_words) >= 4 and jaccard >= 0.80
                if is_expansion or is_near_dup:
                    updated = HintEntry(
                        id=existing.id,
                        scope=clean_scope,
                        hint=clean_hint,
                        created_at=time.time(),
                    )
                    self._entries[idx] = updated
                    self._save_locked()
                    return updated, "updated"

            entry = HintEntry(
                id="h" + uuid.uuid4().hex[:6],
                scope=clean_scope,
                hint=clean_hint,
                created_at=time.time(),
            )
            self._entries.append(entry)
            if len(self._entries) > MAX_STORED_HINTS:
                self._entries = self._entries[-MAX_STORED_HINTS:]
            self._save_locked()
            return entry, "added"

    def remove(self, query_or_id: str) -> list[HintEntry]:
        """Remove hints matching an exact ID or case-insensitive substring of hint/scope."""
        q = (query_or_id or "").strip()
        if not q:
            return []
        q_low = q.lower()
        with self._lock:
            self._reload_locked()
            # Prefer exact ID match first
            exact = [e for e in self._entries if e.id.lower() == q_low]
            if exact:
                removed = exact
                self._entries = [e for e in self._entries if e.id.lower() != q_low]
                self._save_locked()
                return removed
            removed = [
                e for e in self._entries
                if q_low in e.hint.lower() or q_low == e.scope.lower()
            ]
            if not removed:
                return []
            rem_ids = {e.id for e in removed}
            self._entries = [e for e in self._entries if e.id not in rem_ids]
            self._save_locked()
            return removed

    def clear(self) -> int:
        with self._lock:
            self._reload_locked()
            n = len(self._entries)
            if n == 0:
                return 0
            self._entries = []
            self._save_locked()
            return n

    def relevant_hints(
        self,
        *,
        context_texts: list[str],
        include_global: bool = True,
        exclude_ids: set[str] | None = None,
    ) -> list[HintEntry]:
        """Return bounded global + context-matching scoped hints via token matching."""
        with self._lock:
            self._reload_locked()
            if not self._entries:
                return []
            blob = " ".join(t for t in context_texts if t).lower()
            compound_tokens = set(re.findall(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", blob))
            word_tokens = set(re.findall(r"[a-z0-9]+", blob))
            skip = exclude_ids or set()

            globals_list: list[HintEntry] = []
            scoped_list: list[HintEntry] = []
            for e in self._entries:
                if e.id in skip:
                    continue
                if e.scope == "global":
                    if include_global:
                        globals_list.append(e)
                elif _scope_matches_context(e.scope, compound_tokens, word_tokens):
                    scoped_list.append(e)

            return globals_list[-MAX_GLOBAL_INJECT:] + scoped_list[-MAX_SCOPED_INJECT:]
