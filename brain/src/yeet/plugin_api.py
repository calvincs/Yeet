"""Lightweight, zero-overhead Tool Plugin API & Registry for Yeet.

Performance design:
- Plugins are discovered and loaded ONCE at startup (<2ms for all built-in plugins).
- Tool routing (`classify_risk`, `execute`) uses an O(1) dict lookup (`tool_name -> ToolPlugin`).
- Disabled or unavailable plugins are omitted from BOTH `schemas()` and `prompt_hints()`,
  reducing LLM prompt tokens on every turn instead of adding overhead!

Authoring a user drop-in plugin (`~/.config/yeet/plugins/my_tool.py`):
    from yeet.plugin_api import ToolOutcome, ToolPlugin, fn_schema

    class MyPlugin(ToolPlugin):
        name = "my_tool"
        description = "Short description"
        def schemas(self):
            return [fn_schema("my_action", "Does X", {"arg": {"type": "string"}}, ["arg"])]
        def classify_risk(self, name, args, runtime):
            return ("read", True, f"my_action({args.get('arg')})")
        async def execute(self, name, args, runtime):
            return ToolOutcome(f"Ran with {args['arg']}")

    PLUGIN = MyPlugin()
"""

from __future__ import annotations

import copy
import importlib.util
import inspect
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def fn_schema(
    name: str,
    desc: str,
    props: dict[str, Any],
    required: list[str] | None = None,
) -> dict[str, Any]:
    """Build an OpenAI-compatible function tool schema dict."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": props,
                "required": required or [],
            },
        },
    }


@dataclass
class ToolOutcome:
    text: str
    ok: bool = True
    image_b64: str | None = None
    is_write: bool = False
    last_relative: dict[str, Any] | None = None
    settle_ms: float = 0.0
    screen_changed: bool | None = None
    screen_xy: tuple[int, int] | None = None
    screen_hash: str = ""
    capture_meta: dict[str, Any] | None = None


class ToolPlugin:
    """Base contract for built-in and user drop-in Yeet tool plugins."""

    name: str = ""
    description: str = ""
    version: str = "1.0.0"
    builtin: bool = False

    def schemas(self) -> list[dict[str, Any]]:
        return []

    def prompt_hint(self) -> str:
        """Optional 1-line guidance injected into SYSTEM_PROMPT only when this plugin is enabled & available."""
        return ""

    def is_available(self, runtime: Any) -> bool:
        """Fast O(1) availability check (never run blocking subprocesses here)."""
        del runtime
        return True

    def classify_risk(self, name: str, args: dict[str, Any], runtime: Any) -> tuple[str, bool, str]:
        """Return `(effect, reversible, human_summary)` — fail-safe default requires Layer-2 review if non-read."""
        del runtime
        return ("none", False, f"{name}({json.dumps(args)[:80]})")

    async def execute(self, name: str, args: dict[str, Any], runtime: Any) -> ToolOutcome:
        del args, runtime
        return ToolOutcome(f"Plugin '{self.name}' did not implement tool '{name}'.", ok=False)


def _fresh_plugin_instance(plugin: ToolPlugin) -> ToolPlugin:
    """Return a fresh instance of `plugin` so state/capability probes are never shared across registries."""
    cls = type(plugin)
    try:
        sig = inspect.signature(cls.__init__)
    except (TypeError, ValueError):
        return copy.copy(plugin)
    params = list(sig.parameters.values())[1:]
    can_zero_arg = all(
        p.default is not inspect.Parameter.empty
        or p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        for p in params
    )
    if can_zero_arg:
        return cls()
    return copy.copy(plugin)


def extract_plugins_from_module(mod: Any, *, fresh: bool = False) -> list[ToolPlugin]:
    """Extract `ToolPlugin` instance(s) from a module via the unified discovery protocol.

    Resolution order (used for BOTH built-in modules and user drop-in files):
      1. `mod.PLUGIN` (instance of `ToolPlugin`)
      2. `mod.PLUGINS` (list/tuple of `ToolPlugin`)
      3. `mod.register()` (callable returning `ToolPlugin` or list/tuple of `ToolPlugin`)
      4. Fallback: any concrete `ToolPlugin` subclass defined in `mod`
         (`cls.__module__ == mod.__name__`), instantiated with no args.
    """
    raw_plugin = getattr(mod, "PLUGIN", None)
    if isinstance(raw_plugin, ToolPlugin):
        return [_fresh_plugin_instance(raw_plugin) if fresh else raw_plugin]

    raw_plugins = getattr(mod, "PLUGINS", None)
    if isinstance(raw_plugins, (list, tuple)):
        found = [p for p in raw_plugins if isinstance(p, ToolPlugin)]
        return [_fresh_plugin_instance(p) if fresh else p for p in found]

    reg_fn = getattr(mod, "register", None)
    if callable(reg_fn):
        res = reg_fn()
        if isinstance(res, ToolPlugin):
            return [res]
        if isinstance(res, (list, tuple)):
            return [p for p in res if isinstance(p, ToolPlugin)]
        return []

    mod_name = getattr(mod, "__name__", "")
    discovered: list[ToolPlugin] = []
    for obj in vars(mod).values():
        if (
            isinstance(obj, type)
            and issubclass(obj, ToolPlugin)
            and obj is not ToolPlugin
            and not inspect.isabstract(obj)
            and getattr(obj, "__module__", "") == mod_name
        ):
            discovered.append(obj())
    return discovered


@dataclass
class PluginEntry:
    plugin: ToolPlugin
    source: str  # "builtin" | path string
    enabled: bool = True
    tool_names: tuple[str, ...] = ()
    cached_schemas: tuple[dict[str, Any], ...] = ()
    cached_hint: str = ""


class PluginRegistry:
    """O(1) tool plugin registry with startup-only discovery and safe user drop-in loading."""

    def __init__(self) -> None:
        self._entries: dict[str, PluginEntry] = {}
        self._tool_map: dict[str, PluginEntry] = {}
        self.load_errors: list[str] = []

    def register(self, plugin: ToolPlugin, *, source: str = "builtin", enabled: bool = True) -> None:
        pname = (plugin.name or plugin.__class__.__name__).strip()
        if not pname:
            return
        schemas = tuple(plugin.schemas())
        tnames = tuple(str((s.get("function") or {}).get("name") or "") for s in schemas if (s.get("function") or {}).get("name"))
        hint = (plugin.prompt_hint() or "").strip()
        entry = PluginEntry(
            plugin=plugin,
            source=source,
            enabled=enabled,
            tool_names=tnames,
            cached_schemas=schemas,
            cached_hint=hint,
        )
        self._entries[pname] = entry
        self._rebuild_tool_map()

    def set_enabled(self, plugin_name: str, on: bool) -> bool:
        entry = self._entries.get(plugin_name)
        if entry is None:
            return False
        entry.enabled = on
        self._rebuild_tool_map()
        return True

    def _rebuild_tool_map(self) -> None:
        self._tool_map.clear()
        for entry in self._entries.values():
            if entry.enabled:
                for tn in entry.tool_names:
                    self._tool_map[tn] = entry

    def lookup_tool(self, tool_name: str) -> ToolPlugin | None:
        """O(1) dict lookup for tool dispatch."""
        entry = self._tool_map.get(tool_name)
        return entry.plugin if entry and entry.enabled else None

    def is_tool_available(self, tool_name: str, runtime: Any) -> bool:
        """O(1) availability check: True iff `tool_name` belongs to an enabled, available plugin."""
        entry = self._tool_map.get(tool_name)
        if entry is None or not entry.enabled:
            return False
        return bool(entry.plugin.is_available(runtime))

    def active_tool_names(self, runtime: Any) -> set[str]:
        """Return the set of tool names currently active (enabled + available) on `runtime`."""
        out: set[str] = set()
        for entry in self._entries.values():
            if entry.enabled and entry.plugin.is_available(runtime):
                out.update(entry.tool_names)
        return out

    def active_schemas(self, runtime: Any) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for entry in self._entries.values():
            if entry.enabled and entry.plugin.is_available(runtime):
                out.extend(entry.cached_schemas)
        return out

    def active_prompt_hints(self, runtime: Any) -> list[str]:
        out: list[str] = []
        for entry in self._entries.values():
            if entry.enabled and entry.cached_hint and entry.plugin.is_available(runtime):
                out.append(entry.cached_hint)
        return out

    def list_plugins(self) -> list[dict[str, Any]]:
        return [
            {
                "name": name,
                "description": e.plugin.description,
                "version": e.plugin.version,
                "builtin": e.plugin.builtin,
                "source": e.source,
                "enabled": e.enabled,
                "tools": list(e.tool_names),
            }
            for name, e in self._entries.items()
        ]

    def load_directory(self, directory: Path, *, disabled: set[str], enabled_only: set[str]) -> int:
        """Load user drop-in plugins from `directory` (`*.py` or `<subpkg>/plugin.py`)."""
        if not directory.is_dir():
            return 0
        disabled_norm = {d.strip().lower() for d in disabled if d.strip()}
        enabled_only_norm = {e.strip().lower() for e in enabled_only if e.strip()}
        loaded = 0
        candidates: list[Path] = []
        try:
            for item in sorted(directory.iterdir()):
                if item.name.startswith("_") or item.name.startswith("."):
                    continue
                if item.is_file() and item.suffix == ".py":
                    candidates.append(item)
                elif item.is_dir() and (item / "plugin.py").is_file():
                    candidates.append(item / "plugin.py")
        except OSError as e:
            self.load_errors.append(f"{directory}: {e}")
            return 0

        for path in candidates:
            try:
                mod_name = f"yeet_user_plugin_{path.stem}_{abs(hash(str(path))) & 0xFFFF:x}"
                spec = importlib.util.spec_from_file_location(mod_name, path)
                if not spec or not spec.loader:
                    continue
                mod = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = mod
                spec.loader.exec_module(mod)
                plugins = extract_plugins_from_module(mod)
                for p in plugins:
                    p.builtin = False
                    pname = (p.name or p.__class__.__name__).strip().lower()
                    en = (pname not in disabled_norm) and (not enabled_only_norm or pname in enabled_only_norm)
                    self.register(p, source=str(path), enabled=en)
                    loaded += 1
            except Exception as e:
                self.load_errors.append(f"{path.name}: {e}")
        return loaded
