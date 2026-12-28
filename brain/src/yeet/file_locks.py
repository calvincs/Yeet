"""File Checkout Mutex Registry for concurrent background coding tasks.

Prevents the foreground desktop agent and background coding workers from
clobbering the same file at the same time.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def canonicalize_path(p: str | Path) -> str:
    """Return a normalized, absolute canonical path string."""
    return str(Path(p).expanduser().resolve())


@dataclass
class FileLease:
    path: str
    owner_id: str
    goal: str
    acquired_at: float


class FileLockRegistry:
    """In-memory atomic file checkout registry keyed by canonical file path."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._leases: dict[str, FileLease] = {}

    def checkout(
        self,
        paths: Sequence[str | Path],
        owner_id: str,
        goal: str,
    ) -> tuple[bool, list[FileLease] | str]:
        """Atomically acquire leases for all `paths` for `owner_id`.

        All-or-nothing: if any path is already held by a different `owner_id`,
        no leases are acquired and `(False, error_message)` is returned.
        """
        canon_paths: list[str] = []
        seen: set[str] = set()
        for raw in paths:
            canon = canonicalize_path(raw)
            if canon not in seen:
                seen.add(canon)
                canon_paths.append(canon)

        with self._lock:
            for canon in canon_paths:
                existing = self._leases.get(canon)
                if existing is not None and existing.owner_id != owner_id:
                    return (
                        False,
                        f"File '{Path(canon).name}' is currently checked out by "
                        f"{existing.owner_id} ('{existing.goal}'). "
                        "Wait for it to finish or cancel it first.",
                    )

            now = time.time()
            acquired: list[FileLease] = []
            for canon in canon_paths:
                lease = FileLease(
                    path=canon,
                    owner_id=owner_id,
                    goal=goal,
                    acquired_at=now,
                )
                self._leases[canon] = lease
                acquired.append(lease)
            return True, acquired

    def release(self, owner_id: str) -> int:
        """Release all leases held by `owner_id` and return the count removed."""
        with self._lock:
            to_remove = [p for p, lease in self._leases.items() if lease.owner_id == owner_id]
            for p in to_remove:
                del self._leases[p]
            return len(to_remove)

    def check_locked(self, path: str | Path, *, exclude_owner: str = "") -> FileLease | None:
        """Return the active FileLease for `path` (ignoring `exclude_owner`), or None."""
        canon = canonicalize_path(path)
        with self._lock:
            lease = self._leases.get(canon)
            if lease is None:
                return None
            if exclude_owner and lease.owner_id == exclude_owner:
                return None
            return lease

    def list_locks(self) -> list[dict[str, Any]]:
        """Return JSON-serializable metadata for all currently held file leases."""
        now = time.time()
        with self._lock:
            return [
                {
                    "path": lease.path,
                    "name": Path(lease.path).name,
                    "owner_id": lease.owner_id,
                    "goal": lease.goal,
                    "age_s": round(max(0.0, now - lease.acquired_at), 1),
                }
                for lease in self._leases.values()
            ]
