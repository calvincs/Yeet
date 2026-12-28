"""Pytest fixtures isolating Yeet state writes from the user's real XDG_STATE_HOME."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_xdg_state_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Redirect XDG_STATE_HOME per-test so SessionDaemon/UndoLedger/TraceRecorder never pollute ~/.local/state."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "yeet-state"))
