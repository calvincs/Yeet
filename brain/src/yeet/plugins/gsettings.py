"""Built-in plugin: `gsettings` (Undo-backed GNOME desktop settings read/write)."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from typing import Any

from yeet.plugin_api import ToolOutcome, ToolPlugin, fn_schema


class GsettingsPlugin(ToolPlugin):
    name = "gsettings"
    description = "Read or update GNOME desktop settings via gsettings (Undo-backed)"
    builtin = True

    def __init__(self) -> None:
        self._has_gsettings: bool = shutil.which("gsettings") is not None

    def is_available(self, runtime: Any) -> bool:
        del runtime
        return self._has_gsettings

    def schemas(self) -> list[dict[str, Any]]:
        return [
            fn_schema(
                "gsettings_op",
                "Read or update a GNOME desktop setting via gsettings (changes are recorded in Undo).",
                {
                    "action": {"type": "string", "enum": ["get", "set"]},
                    "schema": {"type": "string"},
                    "key": {"type": "string"},
                    "value": {"type": "string", "description": "Value when action=set"},
                },
                ["action", "schema", "key"],
            )
        ]

    def classify_risk(self, name: str, args: dict[str, Any], runtime: Any) -> tuple[str, bool, str]:
        del name, runtime
        if args.get("action") == "get":
            return ("read", True, f"read gsetting {args.get('schema')} {args.get('key')}")
        return ("settings", True, f"set {args.get('schema')} {args.get('key')} = {args.get('value')}")

    async def execute(self, name: str, args: dict[str, Any], runtime: Any) -> ToolOutcome:
        del name
        if not self._has_gsettings:
            return ToolOutcome("gsettings is not installed on this system.", ok=False)
        schema, key = str(args["schema"]), str(args["key"])
        if args["action"] == "get":
            try:
                r = await asyncio.to_thread(
                    subprocess.run,
                    ["gsettings", "get", schema, key],
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                )
            except subprocess.TimeoutExpired:
                return ToolOutcome(f"gsettings get {schema} {key} timed out after 2.0s.", ok=False)
            return ToolOutcome(r.stdout.strip() if r.returncode == 0 else r.stderr.strip(), ok=(r.returncode == 0))
        try:
            old = await asyncio.to_thread(
                subprocess.run,
                ["gsettings", "get", schema, key],
                capture_output=True,
                text=True,
                timeout=2.0,
            )
        except subprocess.TimeoutExpired:
            return ToolOutcome(f"gsettings get {schema} {key} timed out after 2.0s.", ok=False)
        val = str(args.get("value", ""))
        if old.returncode == 0:
            runtime.undo.record_gsetting(schema, key, old.stdout.strip(), f"gsettings {schema} {key}")
        try:
            r = await asyncio.to_thread(
                subprocess.run,
                ["gsettings", "set", schema, key, val],
                capture_output=True,
                text=True,
                timeout=2.0,
            )
        except subprocess.TimeoutExpired:
            return ToolOutcome(f"gsettings set {schema} {key} timed out after 2.0s.", ok=False, is_write=True)
        try:
            after = await asyncio.to_thread(
                subprocess.run,
                ["gsettings", "get", schema, key],
                capture_output=True,
                text=True,
                timeout=2.0,
            )
        except subprocess.TimeoutExpired:
            return ToolOutcome(
                f"Set {schema} {key} (verification timed out after 2.0s)",
                ok=(r.returncode == 0),
                is_write=True,
            )
        return ToolOutcome(f"Set {schema} {key} -> {after.stdout.strip()}", ok=(r.returncode == 0), is_write=True)


def register() -> ToolPlugin:
    return GsettingsPlugin()
