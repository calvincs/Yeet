"""Cross-app Undo Ledger with atomic bounded storage (mode 0600/0700).

Before any reversible file/setting mutation, record a WayBack entry:
- `file_created`: moves the newly created file to Trash (or `kept/`) — never raw unlink
- `file_modified`: restores the saved backup copy (preserving later user edits in `kept/` if changed)
- `gsetting`: restores the previous GSettings value
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


def _copy_private(src: Path, dst: Path) -> None:
    """Copy file bytes from `src` to `dst` with mode 0600 (never transiently world-readable)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(dst), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "wb") as out_f, src.open("rb") as in_f:
            shutil.copyfileobj(in_f, out_f)
        os.chmod(dst, 0o600)
    except Exception:
        try:
            dst.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _sha256_file(p: Path) -> str:
    """Return hex SHA-256 of file `p`, or '' if unreadable/missing."""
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


@dataclass
class UndoEntry:
    id: str
    at: float
    kind: str  # "file_created" | "file_modified" | "gsetting"
    summary: str
    target: str
    backup_path: str | None = None
    old_value: str | None = None
    undone: bool = False
    job_id: str = ""
    post_sha256: str = ""
    orig_mode: int | None = None


_ENTRY_FIELDS = frozenset(f.name for f in fields(UndoEntry))


class UndoLedger:
    _PRUNE_WRITE_INTERVAL = 25
    _PRUNE_TIME_INTERVAL_S = 60.0

    def __init__(self, root: Path, max_bytes: int = 1 << 30, keep_days: int = 7) -> None:
        self.root = root
        self.base_dir = root
        self.kept_dir = root / "kept"
        self.log_path = root / "list.jsonl"
        self.max_bytes = max_bytes
        self.keep_days = keep_days
        self.current_job_id: str = ""
        self.last_outcomes: list[dict[str, Any]] = []
        self.last_failures: list[str] = []
        self._writes_since_prune: int = 0
        self._last_prune_ts: float = 0.0
        self.root.mkdir(parents=True, exist_ok=True)
        self.kept_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.root, 0o700)
        os.chmod(self.kept_dir, 0o700)
        self._prune()

    def record_file_before_write(self, path: Path, summary: str, job_id: str = "") -> UndoEntry:
        eid = uuid.uuid4().hex[:12]
        eff_job_id = job_id or self.current_job_id
        if path.exists() and path.is_file():
            orig_mode = stat.S_IMODE(path.stat().st_mode)
            bpath = self.kept_dir / f"{eid}_{path.name}"
            _copy_private(path, bpath)
            entry = UndoEntry(
                id=eid,
                at=time.time(),
                kind="file_modified",
                summary=summary,
                target=str(path),
                backup_path=str(bpath),
                job_id=eff_job_id,
                orig_mode=orig_mode,
            )
        else:
            entry = UndoEntry(
                id=eid,
                at=time.time(),
                kind="file_created",
                summary=summary,
                target=str(path),
                job_id=eff_job_id,
            )
        self._append(entry)
        self._maybe_prune()
        return entry

    def finalize_write(self, entry_id: str) -> str:
        """Record the post-write SHA-256 for `entry_id` after the write finishes."""
        items = self.entries()
        digest = ""
        changed = False
        for it in reversed(items):
            if it.id == entry_id:
                tp = Path(it.target)
                if tp.exists() and tp.is_file():
                    digest = _sha256_file(tp)
                    if digest and it.post_sha256 != digest:
                        it.post_sha256 = digest
                        changed = True
                break
        if changed:
            self._rewrite(items)
        return digest

    def record_gsetting(
        self,
        schema: str,
        key: str,
        old_value: str,
        summary: str,
        job_id: str = "",
    ) -> UndoEntry:
        entry = UndoEntry(
            id=uuid.uuid4().hex[:12],
            at=time.time(),
            kind="gsetting",
            summary=summary,
            target=f"{schema} {key}",
            old_value=old_value,
            job_id=job_id or self.current_job_id,
        )
        self._append(entry)
        return entry

    def entries(self) -> list[UndoEntry]:
        if not self.log_path.exists():
            return []
        out: list[UndoEntry] = []
        for line in self.log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                if not isinstance(raw, dict):
                    continue
                filtered = {k: v for k, v in raw.items() if k in _ENTRY_FIELDS}
                out.append(UndoEntry(**filtered))
            except Exception:
                continue
        return out

    def undo_last(self, count: int = 1) -> list[str]:
        all_entries = self.entries()
        self.last_outcomes = []
        self.last_failures = []
        results: list[str] = []
        remaining = count
        changed = False
        for entry in reversed(all_entries):
            if entry.undone or remaining <= 0:
                continue
            status, msg = self._apply_undo(entry)
            self.last_outcomes.append({
                "id": entry.id,
                "kind": entry.kind,
                "target": entry.target,
                "status": status,
                "message": msg,
            })
            if status in ("ok", "skipped"):
                entry.undone = True
                changed = True
            else:
                self.last_failures.append(msg)
            results.append(msg)
            remaining -= 1
        if changed:
            self._rewrite(all_entries)
        return results

    def undo_job(self, job_id: str | None = None) -> list[str]:
        """Roll back all undone entries belonging to `job_id` (or the latest non-empty job_id)."""
        all_entries = self.entries()
        self.last_outcomes = []
        self.last_failures = []
        target_job_id = (job_id or "").strip()
        if not target_job_id or target_job_id == "last":
            target_job_id = ""
            for entry in reversed(all_entries):
                if not entry.undone and entry.job_id:
                    target_job_id = entry.job_id
                    break
        if not target_job_id:
            return []

        results: list[str] = []
        changed = False
        for entry in reversed(all_entries):
            if entry.undone or entry.job_id != target_job_id:
                continue
            status, msg = self._apply_undo(entry)
            self.last_outcomes.append({
                "id": entry.id,
                "kind": entry.kind,
                "target": entry.target,
                "status": status,
                "message": msg,
            })
            if status in ("ok", "skipped"):
                entry.undone = True
                changed = True
            else:
                self.last_failures.append(msg)
            results.append(msg)
        if changed:
            self._rewrite(all_entries)
        return results

    def _apply_undo(self, e: UndoEntry) -> tuple[str, str]:
        if e.kind == "file_modified":
            if not e.backup_path:
                return ("failed", f"Cannot restore {e.target}: backup missing")
            bp = Path(e.backup_path)
            if not bp.exists() or not bp.is_file():
                return ("failed", f"Cannot restore {e.target}: backup missing")
            tp = Path(e.target)
            saved_post_note = ""
            tmp_path: Path | None = None
            try:
                if tp.exists() and tp.is_file() and e.post_sha256:
                    cur_sha = _sha256_file(tp)
                    if cur_sha and cur_sha != e.post_sha256:
                        self.kept_dir.mkdir(parents=True, exist_ok=True)
                        post_copy = self.kept_dir / f"{e.id}_post_{tp.name}"
                        _copy_private(tp, post_copy)
                        saved_post_note = f" (saved your later edits to {post_copy})"
                mode = (
                    e.orig_mode
                    if e.orig_mode is not None
                    else (stat.S_IMODE(tp.stat().st_mode) if tp.exists() else 0o644)
                )
                tp.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_name = tempfile.mkstemp(
                    prefix=f".{tp.name}.",
                    suffix=".undo.tmp",
                    dir=str(tp.parent),
                )
                tmp_path = Path(tmp_name)
                with os.fdopen(fd, "wb") as out_f, bp.open("rb") as in_f:
                    shutil.copyfileobj(in_f, out_f)
                    out_f.flush()
                    os.fsync(out_f.fileno())
                os.chmod(tmp_path, mode)
                os.replace(tmp_path, tp)
                tmp_path = None
            except OSError as exc:
                if tmp_path is not None:
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                return ("failed", f"Failed to restore {e.target}: {exc}")
            return ("ok", f"Restored {e.target} ({e.summary}){saved_post_note}")
        if e.kind == "file_created":
            tp = Path(e.target)
            if not tp.exists():
                return ("skipped", f"{e.target} was already removed")
            hash_warn = ""
            if tp.is_file() and e.post_sha256:
                cur_sha = _sha256_file(tp)
                if cur_sha and cur_sha != e.post_sha256:
                    hash_warn = " (warning: file was modified since Yeet created it)"
            gio_bin = shutil.which("gio")
            if gio_bin:
                try:
                    res = subprocess.run(
                        [gio_bin, "trash", str(tp)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                        timeout=5,
                    )
                    if res.returncode == 0 and not tp.exists():
                        return ("ok", f"Moved newly created {e.target} to Trash{hash_warn}")
                except Exception:
                    pass
            try:
                self.kept_dir.mkdir(parents=True, exist_ok=True)
                kept_dest = self.kept_dir / f"{e.id}_{tp.name}"
                shutil.move(str(tp), str(kept_dest))
                try:
                    os.chmod(kept_dest, 0o600)
                except OSError:
                    pass
                return ("ok", f"Moved newly created {e.target} to {kept_dest}{hash_warn}")
            except OSError as exc:
                return ("failed", f"Failed to remove {e.target}: {exc}")
        if e.kind == "gsetting" and e.old_value is not None:
            try:
                schema, key = e.target.split(" ", 1)
            except ValueError:
                return ("failed", f"Failed to restore {e.target}: malformed gsetting target")
            try:
                proc = subprocess.run(
                    ["gsettings", "set", schema, key, e.old_value],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                return ("failed", f"Failed to restore {e.target}: {exc}")
            if proc.returncode != 0:
                err = proc.stderr.strip() or f"exit {proc.returncode}"
                return ("failed", f"Failed to restore {e.target}: {err}")
            return ("ok", f"Restored {schema} {key} to {e.old_value}")
        return ("skipped", f"Nothing to undo for {e.summary}")

    def _append(self, entry: UndoEntry) -> None:
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(entry)) + "\n")
        os.chmod(self.log_path, 0o600)

    def _rewrite(self, items: list[UndoEntry]) -> None:
        tmp = self.log_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(asdict(it)) + "\n")
        os.chmod(tmp, 0o600)
        tmp.replace(self.log_path)

    def _maybe_prune(self) -> None:
        self._writes_since_prune += 1
        if (
            self._writes_since_prune >= self._PRUNE_WRITE_INTERVAL
            or (time.monotonic() - self._last_prune_ts) >= self._PRUNE_TIME_INTERVAL_S
        ):
            self._prune()

    def _prune(self) -> None:
        self._writes_since_prune = 0
        self._last_prune_ts = time.monotonic()
        cutoff = time.time() - self.keep_days * 86400
        items = self.entries()
        kept: list[UndoEntry] = []
        total_bytes = 0
        active_job_id = self.current_job_id
        for it in reversed(items):
            is_active = bool(active_job_id and it.job_id == active_job_id)
            sz = Path(it.backup_path).stat().st_size if it.backup_path and Path(it.backup_path).exists() else 0
            if not is_active:
                if it.at < cutoff:
                    self._drop_backup(it)
                    continue
                if total_bytes + sz > self.max_bytes:
                    self._drop_backup(it)
                    continue
            total_bytes += sz
            kept.append(it)
        kept.reverse()
        if len(kept) != len(items):
            self._rewrite(kept)

    @staticmethod
    def _drop_backup(it: UndoEntry) -> None:
        if it.backup_path:
            p = Path(it.backup_path)
            if p.exists():
                p.unlink(missing_ok=True)
