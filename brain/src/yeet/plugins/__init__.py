"""Built-in loadable tool plugins for Yeet.

All built-in and user drop-in plugins are dynamically discovered via the unified
protocol in `yeet.plugin_api` (`PLUGIN`, `PLUGINS`, `register()`, or concrete
`ToolPlugin` subclass fallback). Broken or missing-dependency plugin modules are
isolated into `load_errors` and never crash Yeet startup.
"""

from __future__ import annotations

import importlib
import os
import pkgutil
from pathlib import Path

from yeet.config import Config
from yeet.plugin_api import PluginRegistry, ToolPlugin, extract_plugins_from_module


def builtin_plugins(errors: list[str] | None = None) -> list[ToolPlugin]:
    """Dynamically discover and instantiate all built-in plugins in this package.

    Returns fresh plugin instances on each call so state and capability probes
    are never shared across registries or tests.
    """
    discovered: list[ToolPlugin] = []
    for mod_info in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        if mod_info.name.startswith("_"):
            continue
        try:
            mod = importlib.import_module(f"{__name__}.{mod_info.name}")
            plugins = extract_plugins_from_module(mod, fresh=True)
            for p in plugins:
                p.builtin = True
                discovered.append(p)
        except Exception as exc:
            if errors is not None:
                errors.append(f"builtin:{mod_info.name}: {exc}")
    return discovered


def build_plugin_registry(cfg: Config) -> PluginRegistry:
    """Create and populate the startup PluginRegistry (O(1) dispatch, <2ms startup)."""
    reg = PluginRegistry()
    disabled = {d.strip().lower() for d in cfg.plugins.disabled if d.strip()}
    enabled_only = {e.strip().lower() for e in cfg.plugins.enabled if e.strip()}

    for plugin in builtin_plugins(errors=reg.load_errors):
        plugin.builtin = True
        pname = (plugin.name or plugin.__class__.__name__).strip().lower()
        en = (pname not in disabled) and (not enabled_only or pname in enabled_only)
        reg.register(plugin, source="builtin", enabled=en)

    if cfg.plugins.load_user_plugins:
        dirs: list[Path] = [Config.user_plugins_dir()]
        env_dirs = os.environ.get("YEET_PLUGINS_DIR", "")
        if env_dirs:
            for raw in env_dirs.split(os.pathsep):
                if raw.strip():
                    dirs.append(Path(os.path.expanduser(raw.strip())))
        for extra in cfg.plugins.extra_dirs:
            if extra.strip():
                dirs.append(Path(os.path.expanduser(extra.strip())))
        seen_dirs: set[Path] = set()
        for d in dirs:
            try:
                key = d.resolve()
            except OSError:
                key = d
            if key in seen_dirs:
                continue
            seen_dirs.add(key)
            if d.is_dir():
                reg.load_directory(d, disabled=disabled, enabled_only=enabled_only)

    return reg
