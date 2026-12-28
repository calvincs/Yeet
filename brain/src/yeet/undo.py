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
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass, fields
from pathlib import Path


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


_ENTRY_FIELDS = frozenset(f.name for f in fields(UndoEntry))


class UndoLedger:
    def __init__(self, root: Path, max_bytes: int = 1 << 30, keep_days: int = 7) -> None:
        self.root = root
        self.base_dir = root
        self.kept_dir = root / "kept"
        self.log_path = root / "list.jsonl"
        self.max_bytes = max_bytes
        self.keep_days = keep_days
        self.current_job_id: str = ""
        self.root.mkdir(parents=True, exist_ok=True)
        self.kept_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.root, 0o700)
        os.chmod(self.kept_dir, 0o700)
        self._prune()

    def record_file_before_write(self, path: Path, summary: str, job_id: str = "") -> UndoEntry:
        eid = uuid.uuid4().hex[:12]
        eff_job_id = job_id or self.current_job_id
        if path.exists() and path.is_file():
            bpath = self.kept_dir / f"{eid}_{path.name}"
            shutil.copy2(path, bpath)
            os.chmod(bpath, 0o600)
            entry = UndoEntry(
                id=eid,
                at=time.time(),
                kind="file_modified",
                summary=summary,
                target=str(path),
                backup_path=str(bpath),
                job_id=eff_job_id,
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
        self._prune()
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
        results: list[str] = []
        remaining = count
        for entry in reversed(all_entries):
            if entry.undone or remaining <= 0:
                continue
            msg = self._apply_undo(entry)
            entry.undone = True
            results.append(msg)
            remaining -= 1
        self._rewrite(all_entries)
        return results

    def undo_job(self, job_id: str | None = None) -> list[str]:
        """Roll back all undone entries belonging to `job_id` (or the latest non-empty job_id)."""
        all_entries = self.entries()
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
        for entry in reversed(all_entries):
            if entry.undone or entry.job_id != target_job_id:
                continue
            msg = self._apply_undo(entry)
            entry.undone = True
            results.append(msg)
        if results:
            self._rewrite(all_entries)
        return results

    def _apply_undo(self, e: UndoEntry) -> str:
        if e.kind == "file_modified" and e.backup_path:
            bp = Path(e.backup_path)
            if not bp.exists():
                return f"Cannot restore {e.target}: backup missing"
            tp = Path(e.target)
            saved_post_note = ""
            if tp.exists() and tp.is_file() and e.post_sha256:
                cur_sha = _sha256_file(tp)
                if cur_sha and cur_sha != e.post_sha256:
                    self.kept_dir.mkdir(parents=True, exist_ok=True)
                    post_copy = self.kept_dir / f"{e.id}_post_{tp.name}"
                    shutil.copy2(tp, post_copy)
                    try:
                        os.chmod(post_copy, 0o600)
                    except OSError:
                        pass
                    saved_post_note = f" (saved your later edits to {post_copy})"
            shutil.copy2(bp, e.target)
            return f"Restored {e.target} ({e.summary}){saved_post_note}"
        if e.kind == "file_created":
            tp = Path(e.target)
            if not tp.exists():
                return f"{e.target} was already removed"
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
                        return f"Moved newly created {e.target} to Trash{hash_warn}"
                except Exception:
                    pass
            self.kept_dir.mkdir(parents=True, exist_ok=True)
            kept_dest = self.kept_dir / f"{e.id}_{tp.name}"
            shutil.move(str(tp), str(kept_dest))
            try:
                os.chmod(kept_dest, 0o600)
            except OSError:
                pass
            return f"Moved newly created {e.target} to {kept_dest}{hash_warn}"
        if e.kind == "gsetting" and e.old_value is not None:
            schema, key = e.target.split(" ", 1)
            subprocess.run(["gsettings", "set", schema, key, e.old_value], check=False)
            return f"Restored {schema} {key} to {e.old_value}"
        return f"Nothing to undo for {e.summary}"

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

    def _prune(self) -> None:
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
