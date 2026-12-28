# Yeet Tool Plugins

Yeet's desktop and document capabilities are organized as lightweight, dynamically discovered tool plugins (`brain/src/yeet/plugin_api.py` and `brain/src/yeet/plugins/`). Plugins load once at startup (<2 ms for all built-in plugins), dispatch in **O(1)** time, and automatically hide unavailable tools on systems that lack optional dependencies.

---

## How Plugin Discovery Works

At startup, `build_plugin_registry(cfg)` discovers and registers plugins in two stages with **zero hardcoded plugin imports**:

### 1. Built-in Plugins (`pkgutil.iter_modules`)

Yeet scans `brain/src/yeet/plugins/` via `pkgutil.iter_modules(__path__)` in sorted module order:
- Modules starting with `_` (such as `__init__.py`) are skipped.
- Each module is imported and instantiated freshly per registry so capability probes and state are never shared across runs or tests.

### 2. User Drop-In Plugins

When `[plugins].load_user_plugins = true` (the default), Yeet scans the following directories in order (deduplicated by resolved path):

1. `~/.config/yeet/plugins/` (or `<parent of YEET_CONFIG>/plugins/`)
2. Any directories listed in `YEET_PLUGINS_DIR` (`:`-separated)
3. Any directories listed in `[plugins].extra_dirs` in `config.toml`

Within each directory, Yeet loads:
- Single-file plugins: `my_plugin.py`
- Package plugins: `my_plugin/plugin.py`

Files or folders starting with `_` or `.` are ignored.

### Unified Extraction Protocol

Both built-in modules and user drop-ins use the exact same resolution order (`extract_plugins_from_module`):

1. **`PLUGIN`**: a module-level `ToolPlugin` instance
2. **`PLUGINS`**: a module-level `list` or `tuple` of `ToolPlugin` instances
3. **`register()`**: a zero-argument callable returning a `ToolPlugin` or a `list`/`tuple` of `ToolPlugin`
4. **Subclass fallback**: any concrete `ToolPlugin` subclass defined directly in that module, instantiated with zero arguments

### Isolation & Built-In Overrides

- **Broken-plugin isolation**: Any syntax error, missing dependency, or runtime exception while importing or registering a plugin is caught and recorded in `registry.load_errors` (shown by `yeet plugins` and `/plugins`). A broken plugin **never crashes** Yeet startup.
- **Built-in override support**: User drop-ins load after built-ins and register by `plugin.name`. Defining a user plugin with the same `name` as a built-in (for example `name = "file_search"`) cleanly replaces the built-in entry and its tool mappings.

---

## O(1) Runtime Dispatch & Capability Gating

### O(1) Dispatch

When a plugin registers, `PluginRegistry` caches its `schemas()`, `prompt_hint()`, and tool names in a `PluginEntry` and builds a flat `_tool_map: dict[str, PluginEntry]`. During execution:
- `lookup_tool(tool_name)` is a single dictionary lookup (`O(1)`).
- `classify_risk()` and `execute()` route straight to the owning `ToolPlugin` without iterating over plugins.

### System-Capability Gating (`is_available(runtime)`)

Every `ToolPlugin` implements `is_available(runtime) -> bool` as a fast, non-blocking **O(1)** check (binary/package checks such as `shutil.which` or `importlib.util.find_spec` are cached once in `__init__`, never run as subprocesses per turn).

When a plugin is disabled **or** `is_available(runtime)` returns `False`, Yeet omits it from **both**:
- `registry.active_schemas(runtime)` — the tool definitions sent to the model
- `registry.active_prompt_hints(runtime)` — the 1-line guidance injected into the system prompt

This gives two immediate benefits:
1. **Graceful portability**: Machines without `gsettings` (e.g. non-GNOME desktops), Pillow (`PIL`), PyGObject/AT-SPI (`gi`), or an active Chrome CDP port never fail on missing tools.
2. **Lower latency & token savings**: Unavailable or disabled plugins consume **zero prompt tokens** on every turn.

---

## Built-In Plugins Reference

Yeet ships with **9 built-in plugins**:

| Plugin Name | Tool(s) | Description | Capability / Availability Requirement (`is_available`) |
| :--- | :--- | :--- | :--- |
| `browser_cdp` | `page_snapshot` | Read-only Chrome DevTools Protocol DOM & accessibility snapshot (`e1`, `e2`, …) | `[web].enabled = true`, non-zero `cdp_port`, `active_browser != "firefox"`, and CDP probe has not failed |
| `code_delegate` | `delegate_code_task`, `code_task_status`, `cancel_code_task` | Async background thinking-model code/file editing with file checkout locks | `runtime.bg_tasks` and `runtime.model` attached, and `bg_tasks_enabled` is true |
| `desktop_a11y` | `ui_controls` | Read-only focused desktop widget inspection via AT-SPI (`c1`, `c2`, …) | PyGObject (`gi`) importable in venv or system Python, and AT-SPI not marked unavailable |
| `file_search` | `file_search` | Fast read-only filename + decompressed PDF/DOCX/ODT/ODS/text search | Always available |
| `gsettings` | `gsettings_op` | Undo-backed GNOME desktop setting read/write | `gsettings` binary found on `PATH` (`shutil.which("gsettings")`) |
| `hints` | `save_hint`, `list_hints`, `forget_hint` | Scoped persistent memory for user coaching rules and site/app playbooks | `runtime.hints` (`HintStore`) attached |
| `image_edit` | `image_edit` | Undo-backed pixel, SVG, screenshot, clipboard & PDF-page image editor (`info`, `svg_render`, `screenshot_save`, `clipboard_save`, `pdf_render`, `recolor`, `fill_region`, `blur_region`, `remove_bg`, `crop`, `resize`, `rotate`, `brightness_contrast`) | Pillow (`PIL`) installed (`importlib.util.find_spec("PIL")`) |
| `notebook` | `notebook_add`, `notebook_query`, `notebook_export` | Structured comparison table with deterministic math/sort and Undo-backed `.ods`/`.csv`/`.md` export | `runtime.notebook` attached |
| `watch_until` | `watch_until` | Real-time (~2–3 checks/sec) visual reflex watcher with instant `<20 ms` `on_match_key` / `on_match_click` | `runtime.model` attached |

---

## Developer Guide: Authoring a User Drop-In Plugin

### Core API (`yeet.plugin_api`)

Import the three public building blocks from `yeet.plugin_api`:

```python
from yeet.plugin_api import ToolOutcome, ToolPlugin, fn_schema
```

#### `fn_schema(name, desc, props, required=None)`

Builds an OpenAI-compatible function tool schema:

```python
fn_schema(
    "project_note_append",
    "Append a timestamped bullet to a local project notes file.",
    {
        "path": {"type": "string", "description": "Target Markdown file path"},
        "note": {"type": "string", "description": "Single-line note to append"},
    },
    required=["path", "note"],
)
```

#### `ToolOutcome`

Returned by `async def execute(self, name, args, runtime)`:

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `text` | `str` | *(required)* | Observation text returned to the model |
| `ok` | `bool` | `True` | Whether the tool call succeeded |
| `image_b64` | `str \| None` | `None` | Optional base64 JPEG preview image attached to the observation |
| `is_write` | `bool` | `False` | Mark `True` when the tool mutated files, settings, or external state |
| `last_relative` | `dict \| None` | `None` | Optional relative coordinate metadata |
| `settle_ms` | `float` | `0.0` | Optional post-action UI settle duration |
| `screen_changed` | `bool \| None` | `None` | Optional visual delta flag |
| `screen_xy` | `tuple[int, int] \| None` | `None` | Optional screen click coordinates |
| `screen_hash` | `str` | `""` | Optional screen state hash |
| `capture_meta` | `dict \| None` | `None` | Optional capture tier / size metadata |

#### `ToolPlugin` Base Class

| Member | Default | Guidance |
| :--- | :--- | :--- |
| `name: str` | `""` | Unique lowercase identifier (e.g. `"project_notes"`). Used in `config.toml`, `yeet plugins`, and `/plugins`. |
| `description: str` | `""` | Short 1-line summary displayed by `yeet plugins`. |
| `version: str` | `"1.0.0"` | Optional plugin version string. |
| `schemas(self) -> list[dict]` | `[]` | Return list of `fn_schema(...)` dicts. Called once at registration and cached. |
| `prompt_hint(self) -> str` | `""` | Optional 1-line instruction injected into the system prompt **only** when enabled & available. Keep concise. |
| `is_available(self, runtime) -> bool` | `True` | Fast O(1) capability probe. Cache `shutil.which(...)` or `importlib.util.find_spec(...)` in `__init__()`. |
| `classify_risk(self, name, args, runtime) -> tuple[str, bool, str]` | `("none", False, ...)` | Return `(effect, reversible, human_summary)` for Layer 2 safety review. |
| `async def execute(self, name, args, runtime) -> ToolOutcome` | error | Perform the tool action asynchronously (offload blocking I/O/subprocesses with `asyncio.to_thread`). |

### Risk Classification (`classify_risk`)

Every tool call passes through Layer 2 (`brain/src/yeet/safety.py`) using your `classify_risk()` return value `(effect, reversible, human_summary)`:

- **Read-only tools**: return `("read", True, "short human summary")` → auto-allowed in both `normal` and `careful` modes.
- **Reversible local writes (with Undo)**: record a backup with `runtime.undo.record_file_before_write(path, summary)` and `runtime.undo.finalize_write(entry.id)`, then return `("none", True, ...)` (or `("overwrite", True, ...)` if overwriting an existing file so Layer 2 can verify intent).
- **Irreversible, external, or destructive actions**: use one of `HARD_RISK_EFFECTS` (`"send"`, `"buy"`, `"pay"`, `"delete"`, `"delete_permanent"`, `"overwrite"`, `"publish"`, `"install"`, `"terminal_write"`, `"terminal_destructive"`, `"security"`) with `reversible=False`.
- **Fail-safe default**: If you omit `classify_risk()`, `ToolPlugin` defaults to `("none", False, ...)`, which routes through Layer 2 review rather than silently auto-allowing unknown mutations.

---

### Complete Example: Drop-In Plugin

Save the following file to `~/.config/yeet/plugins/project_notes.py`:

```python
"""Example user drop-in plugin: Undo-backed timestamped Markdown project notes."""

from __future__ import annotations

import asyncio
import datetime as dt
from pathlib import Path
from typing import Any

from yeet.plugin_api import ToolOutcome, ToolPlugin, fn_schema


class ProjectNotesPlugin(ToolPlugin):
    name = "project_notes"
    description = "Read or append timestamped entries to a local Markdown notes file (Undo-backed)"
    version = "1.0.0"

    def __init__(self) -> None:
        self._home_ok = Path.home().is_dir()

    def is_available(self, runtime: Any) -> bool:
        return self._home_ok and getattr(runtime, "undo", None) is not None

    def prompt_hint(self) -> str:
        return "Use `project_note_append` when the user asks to log a timestamped project note to a Markdown file."

    def schemas(self) -> list[dict[str, Any]]:
        return [
            fn_schema(
                "project_note_read",
                "Read the last N lines of a Markdown notes file.",
                {
                    "path": {"type": "string", "description": "Path to the Markdown file"},
                    "lines": {"type": "integer", "description": "Number of trailing lines (default 20)"},
                },
                ["path"],
            ),
            fn_schema(
                "project_note_append",
                "Append a timestamped bullet entry to a Markdown notes file (recorded in Undo).",
                {
                    "path": {"type": "string", "description": "Path to the Markdown file"},
                    "note": {"type": "string", "description": "Note text to append"},
                },
                ["path", "note"],
            ),
        ]

    def classify_risk(self, name: str, args: dict[str, Any], runtime: Any) -> tuple[str, bool, str]:
        del runtime
        path = str(args.get("path") or "")
        if name == "project_note_read":
            return ("read", True, f"read notes from {path}")
        return ("none", True, f"append note to {path}")

    async def execute(self, name: str, args: dict[str, Any], runtime: Any) -> ToolOutcome:
        raw_path = str(args.get("path") or "").strip()
        if not raw_path:
            return ToolOutcome("Missing required `path`.", ok=False)
        target = runtime._expand(raw_path)

        if name == "project_note_read":
            if not target.is_file():
                return ToolOutcome(f"Notes file not found: {target}", ok=False)
            limit = max(1, min(int(args.get("lines", 20)), 200))
            content = await asyncio.to_thread(target.read_text, encoding="utf-8", errors="replace")
            tail = "\n".join(content.splitlines()[-limit:])
            return ToolOutcome(tail or "(empty notes file)")

        if name == "project_note_append":
            note = str(args.get("note") or "").strip()
            if not note:
                return ToolOutcome("Missing required `note`.", ok=False)
            stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
            line = f"- [{stamp}] {note}\n"

            def _write() -> None:
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("a", encoding="utf-8") as f:
                    f.write(line)

            undo_entry = runtime.undo.record_file_before_write(target, f"append note to {target.name}")
            await asyncio.to_thread(_write)
            if undo_entry is not None:
                runtime.undo.finalize_write(undo_entry.id)
            return ToolOutcome(f"Appended note to {target}.", ok=True, is_write=True)

        return ToolOutcome(f"Unknown tool '{name}'.", ok=False)


# Export via PLUGIN, PLUGINS = [...], or def register() -> ToolPlugin
PLUGIN = ProjectNotesPlugin()
```

### Exporting Multiple Plugins from One File

You can export multiple plugins from a single drop-in file using `PLUGINS` or `register()`:

```python
PLUGINS = [PluginA(), PluginB()]

# or:
def register() -> list[ToolPlugin]:
    return [PluginA(), PluginB()]
```

---

## Configuring, Testing & Live Toggling

### Enable / Disable in `config.toml`

```toml
[plugins]
# Leave `enabled` empty to enable all discovered plugins except `disabled`:
enabled = []
disabled = ["browser_cdp"]
load_user_plugins = true
extra_dirs = ["~/dev/yeet-custom-plugins"]
```

Or pass extra directories for one run via environment variable:

```bash
YEET_PLUGINS_DIR="$HOME/dev/yeet-custom-plugins" yeet plugins
```

### Inspect from the CLI

```bash
yeet plugins
```

This prints every discovered plugin, its `[ON ]`/`[OFF]` status, tool names, description, source (`builtin` or file path), and any `Load errors:` from broken drop-ins.

### Live Toggling & Hot Reloading in `yeet test`

Inside the interactive REPL (`yeet test`), you can manage plugins without restarting `yeet-body`:

```text
/plugins                       # List all plugins and any load errors
/plugins disable project_notes # Disable immediately (omitted from next turn's prompt)
/plugins enable project_notes  # Re-enable immediately
/plugins reload                # Re-scan built-ins and user drop-ins from disk
```

### Unit Testing a Drop-In Plugin

You can test a plugin directly against `PluginRegistry` without launching a desktop session:

```python
from pathlib import Path
from yeet.plugin_api import PluginRegistry


def test_project_notes_loads(tmp_path: Path) -> None:
    reg = PluginRegistry()
    loaded = reg.load_directory(
        Path("~/.config/yeet/plugins").expanduser(),
        disabled=set(),
        enabled_only=set(),
    )
    assert loaded >= 1
    assert not reg.load_errors
    assert reg.lookup_tool("project_note_append") is not None
```
