"""Built-in plugin: `desktop_a11y` (read-only AT-SPI `ui_controls`)."""

from __future__ import annotations

import importlib.util
import json
import os
import time
from typing import Any

from yeet.a11y import snapshot_focused_window_async
from yeet.plugin_api import ToolOutcome, ToolPlugin, fn_schema


def _detect_gi_backend() -> bool:
    """Fast O(1) static check (no subprocess) for PyGObject (`gi`) in venv or system Python."""
    if importlib.util.find_spec("gi") is not None:
        return True
    if not os.path.exists("/usr/bin/python3"):
        return False
    if os.path.isdir("/usr/lib/python3/dist-packages/gi"):
        return True
    for base in ("/usr/lib", "/usr/lib64"):
        if os.path.isdir(base):
            try:
                for entry in os.scandir(base):
                    if entry.name.startswith("python3") and entry.is_dir():
                        if os.path.isdir(os.path.join(entry.path, "site-packages", "gi")):
                            return True
            except OSError:
                pass
    return False


class DesktopA11yPlugin(ToolPlugin):
    name = "desktop_a11y"
    description = "Read-only desktop widget inspection via AT-SPI accessibility (`ui_controls`)"
    builtin = True

    def __init__(self) -> None:
        self._has_gi: bool = _detect_gi_backend()

    def is_available(self, runtime: Any) -> bool:
        if bool(getattr(runtime, "atspi_unavailable", False)):
            return False
        return self._has_gi or bool(getattr(runtime, "_allow_a11y_without_gi", False))

    def prompt_hint(self) -> str:
        return "Use `ui_controls` to inspect named buttons/fields (`c1`, `c2`) in native GNOME/GTK dialogs when visual clicks miss."

    def schemas(self) -> list[dict[str, Any]]:
        return [
            fn_schema(
                "ui_controls",
                "Read the focused desktop window's named controls (c1, c2, ...) via AT-SPI accessibility.",
                {},
            )
        ]

    def classify_risk(self, name: str, args: dict[str, Any], runtime: Any) -> tuple[str, bool, str]:
        del runtime
        return ("read", True, f"{name}({json.dumps(args)[:80]})")

    async def execute(self, name: str, args: dict[str, Any], runtime: Any) -> ToolOutcome:
        del name, args
        res = await snapshot_focused_window_async()
        if not res.get("ok"):
            reason = str(res.get("reason") or "")
            low = reason.lower()
            if "timed out" in low or "timeout" in low:
                return ToolOutcome("AT-SPI was slow this time (timed out); use see() instead.", ok=False)
            if any(
                tok in low
                for tok in ("no module named", "not available", "no at-spi desktop", "cannot connect")
            ):
                runtime.atspi_unavailable = True
            return ToolOutcome(f"AT-SPI unavailable: {reason}. Use `see`.", ok=False)
        foc_wid: int | None = None
        foc_app_id = ""
        foc_title = ""
        try:
            facts = await runtime.body.call("get_facts")
            if hasattr(runtime, "remember_windows"):
                runtime.remember_windows(facts)
            foc = next((w for w in (facts.get("windows") or []) if w.get("focused")), None)
            if foc:
                if "id" in foc:
                    foc_wid = int(foc["id"])
                foc_app_id = str(foc.get("app_id") or "").strip()
                foc_title = str(foc.get("title") or "").strip()
        except Exception:
            pass
        runtime.last_ui_refs = {c["ref"]: c for c in res["controls"]}
        runtime.last_ui_meta = {
            "window_id": foc_wid,
            "app_id": foc_app_id or str(res.get("app") or "").strip(),
            "title": foc_title or str(res.get("title") or "").strip(),
            "ts": time.monotonic(),
        }
        runtime.last_zoom_crop = None
        lines = [f"Window: {res.get('app')} — {res.get('title')}", "Controls:"]
        for c in res["controls"]:
            v = f" = {c['value']!r}" if c.get("value") else ""
            lines.append(f"  {c['ref']} [{c['role']}] {c['name']}{v}")
        trunc_note = str(res.get("truncation_note") or "").strip()
        if trunc_note:
            lines.append(trunc_note)
        return ToolOutcome("\n".join(lines))


def register() -> ToolPlugin:
    return DesktopA11yPlugin()
