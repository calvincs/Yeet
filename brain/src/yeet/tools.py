"""3-Tier Orthogonal Tool Suite for Yeet.

Tier 1 (Direct OS / Files / Data — instant, exact, Undo-backed):
  file_read, file_edit, file_write, shell_read, open_app, gsettings_op,
  notebook_add, notebook_query, notebook_export

Tier 2 (Structured UI — fast, read-only introspection):
  page_snapshot (read-only CDP), ui_controls (AT-SPI)

Tier 3 (Visual & Reflex — universal fallback + creative/spatial tasks):
  see (screenshot / zoom), click, type_text, press_key, scroll, drag_path,
  window_op, guide_draw, wait

Control:
  ask_user, done (requires Observation IDs proving completion)
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from yeet.cdp import ReadOnlyCdp, map_viewport_to_monitor
from yeet.config import Config, resolve_capture_spec
from yeet.hints import HintStore
from yeet.notebook import Notebook
from yeet.plugin_api import PluginRegistry, ToolOutcome, fn_schema
from yeet.plugins import build_plugin_registry, builtin_plugins
from yeet.safety import is_reversible_cart_remove, validate_readonly_command
from yeet.som import annotate_screenshot, draw_click_marker, draw_zoom_grid
from yeet.undo import UndoLedger


_FILE_READ_MAX_BYTES: int = 2 * 1024 * 1024
_FILE_READ_MAX_LINE_CHARS: int = 400
_FILE_READ_MAX_OUTPUT_CHARS: int = 12_000
_FILE_READ_NARROW_WINDOW_LINES: int = 500
_SHELL_READ_TIMEOUT_S: float = 20.0


def clip_text(text: str, limit: int, *, hint: str = "") -> str:
    """Clip text to at most `limit` characters, appending an explicit truncation notice if clipped."""
    if len(text) <= limit:
        return text
    suffix = f"; {hint}" if hint else ""
    return text[:limit] + f"\n[truncated: showing {limit} of {len(text)} chars{suffix}]"


def _format_read_line(line_no: int, line: str) -> str:
    if len(line) > _FILE_READ_MAX_LINE_CHARS:
        return f"{line_no}|{line[:_FILE_READ_MAX_LINE_CHARS]}... [line truncated, {len(line)} chars]"
    return f"{line_no}|{line}"


def _read_file_lines_sync(
    p: Path,
    *,
    start_line: int,
    end_line: int,
    stream_large: bool,
) -> tuple[list[str], int, int, bool]:
    """Read a line window from `p` off the event loop.

    Returns `(formatted_lines, actual_end_line, total_lines_seen, more_lines_exist)`.
    """
    if not stream_large:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        e = min(total, end_line)
        formatted = [_format_read_line(i, lines[i - 1]) for i in range(start_line, e + 1)]
        return formatted, e, total, False

    formatted: list[str] = []
    last_idx = 0
    more_exist = False
    with p.open("r", encoding="utf-8", errors="replace") as fh:
        for idx, raw_line in enumerate(fh, start=1):
            last_idx = idx
            if idx < start_line:
                continue
            if idx > end_line:
                more_exist = True
                break
            formatted.append(_format_read_line(idx, raw_line.rstrip("\r\n")))
    actual_end = min(last_idx, end_line) if formatted else (start_line - 1)
    return formatted, actual_end, last_idx, more_exist


# Core Kernel tool schemas — cached once at import time for zero per-turn overhead!
_CORE_SCHEMAS: tuple[dict[str, Any], ...] = (
    # --- Tier 1 Core: Files, RO Shell, App Launcher ---
    fn_schema(
        "file_read",
        "Read a text file directly from disk (with line numbers). Prefer this over opening a text editor just to read.",
        {
            "path": {"type": "string", "description": "Path to file (supports ~)"},
            "start_line": {"type": "integer", "description": "1-based start line (default 1)"},
            "end_line": {"type": "integer", "description": "1-based inclusive end line (default 200)"},
        },
        ["path"],
    ),
    fn_schema(
        "file_edit",
        "Edit a text file precisely by replacing exact text or a 1-based line range (`line_number` to optional inclusive `end_line`; empty `new_text` deletes lines). Automatically saves an Undo backup.",
        {
            "path": {"type": "string"},
            "old_text": {"type": "string", "description": "Exact text to replace (or omit if using line_number)"},
            "new_text": {"type": "string", "description": "Replacement text (empty string deletes the target text/lines)"},
            "line_number": {"type": "integer", "description": "Optional 1-based start line number to replace"},
            "end_line": {"type": "integer", "description": "Optional 1-based inclusive end line number (requires line_number) for multi-line block replacement or deletion"},
        },
        ["path", "new_text"],
    ),
    fn_schema(
        "file_write",
        "Create or write a file on disk. Automatically backs up any existing file in the Undo ledger.",
        {
            "path": {"type": "string"},
            "content": {"type": "string"},
            "overwrite": {"type": "boolean", "description": "Must be true to overwrite an existing file"},
        },
        ["path", "content"],
    ),
    fn_schema(
        "shell_read",
        "Run a strictly read-only shell command (ls, rg, find, pdftotext <file> -, pdfinfo, strings, localsearch search, xargs + RO command, wc, grep, stat, df, du, git status/log, etc.). No writes or redirects allowed.",
        {"command": {"type": "string"}},
        ["command"],
    ),
    fn_schema(
        "open_app",
        "Launch an application or open a URL/file. For URLs, automatically opens in the session's active browser or the explicit `app` parameter (falling back to the system default via xdg-open). Understands generic names like 'web browser', 'terminal', 'files', 'settings', 'calculator', 'text editor', installed desktop app names, .desktop IDs, executables, file paths, or URLs.",
        {
            "target": {"type": "string", "description": "App name ('web browser', 'terminal', or installed app name), URL ('https://example.com'), file path, or .desktop ID"},
            "app": {"type": "string", "description": "Optional browser or application name to open a URL or file with"},
        },
        ["target"],
    ),
    # --- Tier 3 Core: Visual & Reflex ---
    fn_schema(
        "see",
        "Capture a fresh screenshot of the controlled monitor (optionally zoomed around normalized 0-1000 x,y) and list open windows.",
        {
            "zoom_x": {"type": "number", "description": "Optional 0-1000 X center for close-up detail crop"},
            "zoom_y": {"type": "number", "description": "Optional 0-1000 Y center for close-up detail crop"},
            "detail": {
                "type": "string",
                "enum": ["standard", "high"],
                "description": "Optional resolution hint ('high' requests 720p+ full-screen clarity for dense small text)",
            },
        },
    ),
    fn_schema(
        "click",
        "Click a control by ref (e12 or c12 from page_snapshot/ui_controls) OR at normalized 0-1000 coordinates (x, y). You MUST provide numeric x and y unless passing a valid ref.",
        {
            "ref": {"type": "string", "description": "Optional element ref e.g. 'e5' or 'c3'"},
            "x": {"type": "number", "description": "Normalized 0-1000 X (REQUIRED unless ref is set)"},
            "y": {"type": "number", "description": "Normalized 0-1000 Y (REQUIRED unless ref is set)"},
            "button": {"type": "string", "enum": ["left", "right", "middle"]},
            "count": {"type": "integer", "description": "1=single, 2=double, 3=triple"},
            "effect": {
                "type": "string",
                "enum": ["none", "send", "buy", "delete", "overwrite", "publish", "install", "security"],
                "description": "Honest consequence of this click ('buy' is ONLY for checkout/placing an order/paying money; 'delete' is ONLY for permanent file/email/account deletion — adding or removing items in a shopping cart is reversible, use 'none')",
            },
            "label": {"type": "string", "description": "Human description of what you are clicking"},
        },
        ["effect", "label"],
    ),
    fn_schema(
        "type_text",
        "Type text into the focused field (or click ref first, select-all, and replace).",
        {
            "text": {"type": "string"},
            "ref": {"type": "string", "description": "Optional eN or cN field ref to click first"},
            "replace_existing": {"type": "boolean"},
            "press_enter": {"type": "boolean"},
            "effect": {
                "type": "string",
                "enum": ["none", "navigate", "send", "overwrite", "terminal_write"],
                "description": "Use 'none' or 'navigate' for search boxes, filters, and browser URL bars. Use 'send' ONLY when submitting a message/email/post to other people.",
            },
        },
        ["text"],
    ),
    fn_schema(
        "press_key",
        "Press a keyboard key, shortcut combination (e.g. ['ctrl', 's'], ['Return'], ['Escape']), or a short sequence of up to 4 non-modifier keys for deterministic UI navigation (e.g. ['Tab', 'Tab', 'Return']).",
        {
            "keys": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
            "effect": {"type": "string", "enum": ["none", "send", "delete", "overwrite", "terminal_write"]},
        },
        ["keys"],
    ),
    fn_schema(
        "scroll",
        "Scroll vertically or horizontally at the pointer or optional normalized (x, y). Use dy=3..5 for fine adjustments or dy=12..18 for a full screen (for long pages, use larger dy or press_key(['Page_Down'])/(['End'])/(['Home'])).",
        {
            "dy": {"type": "number", "description": "Positive=down, negative=up (3..5 fine, 12..18 full screen)"},
            "dx": {"type": "number"},
            "x": {"type": "number"},
            "y": {"type": "number"},
        },
        ["dy"],
    ),
    fn_schema(
        "drag_path",
        "Press and smoothly drag along a sequence of normalized 0-1000 points (for drawing strokes, sliders, map panning).",
        {
            "points": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
                    "required": ["x", "y"],
                },
            },
            "duration_ms": {"type": "integer"},
            "label": {"type": "string"},
        },
        ["points"],
    ),
    fn_schema(
        "glide",
        "Continuously move the pointer slowly in (dx_px_s, dy_px_s) until the user says 'there' or 'stop'.",
        {
            "dx_px_s": {"type": "number"},
            "dy_px_s": {"type": "number"},
            "max_ms": {"type": "integer"},
        },
        ["dx_px_s", "dy_px_s"],
    ),
    fn_schema(
        "window_op",
        "Focus, maximize, unmaximize, tile_left, tile_right, close, close_all, or move a window by its id from `see` (for maximize/unmaximize/tile_left/tile_right, window_id may be omitted to target the focused window; for close_all, omit window_id).",
        {
            "op": {"type": "string", "enum": ["focus", "maximize", "unmaximize", "tile_left", "tile_right", "close", "close_all", "move_to_monitor"]},
            "window_id": {"type": "integer"},
            "connector": {
                "type": "string",
                "description": "Monitor connector name from get_facts (e.g. 'Meta-0', 'HDMI-1', 'DP-1'), NOT 'left'/'right'",
            },
        },
        ["op"],
    ),
    fn_schema(
        "guide_draw",
        "Draw temporary non-blocking labels or boxes on the screen overlay to point something out to the user.",
        {
            "shapes": {"type": "array", "items": {"type": "object"}},
            "ttl_ms": {"type": "integer"},
        },
        ["shapes"],
    ),
    fn_schema(
        "narrate",
        "Speak and display a short 1-2 sentence explanation of the current step during a walkthrough/teach-me request, optionally highlighting a screen location (normalized 0-1000 x, y) with a label.",
        {
            "text": {
                "type": "string",
                "description": "Short, conversational 1-2 sentence explanation spoken aloud and shown to the user describing what you are about to show or do and why.",
            },
            "x": {
                "type": "number",
                "description": "Optional normalized 0-1000 X coordinate to highlight on screen while explaining.",
            },
            "y": {
                "type": "number",
                "description": "Optional normalized 0-1000 Y coordinate to highlight on screen while explaining.",
            },
            "label": {
                "type": "string",
                "description": "Optional short label shown next to the screen highlight (e.g. 'Export button').",
            },
            "ttl_ms": {
                "type": "integer",
                "description": "How long the screen highlight stays visible in ms (default 5000, clamped 1000..15000).",
            },
            "wait": {
                "type": "boolean",
                "description": "Wait for speech playback to finish before continuing so steps stay paced (default true).",
            },
        },
        ["text"],
    ),
    fn_schema(
        "wait",
        "Wait briefly for a page or app to finish loading (0.2 to 5.0 seconds).",
        {"seconds": {"type": "number"}},
        ["seconds"],
    ),
    # --- Control ---
    fn_schema(
        "ask_user",
        "Ask the user a short question when only they can decide or supply missing info.",
        {"question": {"type": "string"}},
        ["question"],
    ),
    fn_schema(
        "done",
        "Finish the task. You MUST cite valid Observation IDs (e.g. ['o1', 'o3']) from this job that prove every part is complete.",
        {
            "summary": {"type": "string", "description": "Concise answer/result for the user"},
            "evidence_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Observation IDs (o1, o2, ...) from this job proving the result",
            },
            "incomplete_parts": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Any parts of the request that could NOT be completed",
            },
        },
        ["summary", "evidence_ids"],
    ),
)

_CORE_TOOL_NAMES: frozenset[str] = frozenset(
    str((s.get("function") or {}).get("name") or "")
    for s in _CORE_SCHEMAS
    if (s.get("function") or {}).get("name")
)


def tool_schemas() -> list[dict[str, Any]]:
    """OpenAI-compatible tool definitions (core kernel + all built-in plugins)."""
    out = list(_CORE_SCHEMAS)
    for plugin in builtin_plugins():
        out.extend(plugin.schemas())
    return out


_BROWSER_ALIASES = frozenset({
    "browser", "web browser", "my web browser", "default browser", "internet", "web",
})
_BROWSER_NAMES: dict[str, tuple[str, ...]] = {
    "firefox": ("firefox",),
    "google-chrome": ("google-chrome", "google-chrome-stable"),
    "chrome": ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"),
    "google chrome": ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"),
    "chromium": ("chromium", "chromium-browser", "google-chrome"),
    "brave": ("brave-browser", "brave"),
    "epiphany": ("epiphany",),
}
_APP_ALIASES: dict[str, tuple[str, ...]] = {
    "files": ("nautilus", "dolphin", "thunar", "nemo", "pcmanfm"),
    "file manager": ("nautilus", "dolphin", "thunar", "nemo", "pcmanfm"),
    "terminal": ("ptyxis", "kgx", "gnome-terminal", "konsole", "xfce4-terminal", "alacritty", "kitty", "wezterm", "foot", "xterm"),
    "text editor": ("gnome-text-editor", "gedit", "kate", "mousepad", "xed", "pluma"),
    "editor": ("gnome-text-editor", "gedit", "kate", "mousepad", "code"),
    "notepad": ("gnome-text-editor", "gedit", "kate", "mousepad", "xed"),
    "document editor": ("lowriter", "libreoffice", "gnome-text-editor", "kate"),
    "word processor": ("lowriter", "libreoffice", "gnome-text-editor", "kate"),
    "libreoffice writer": ("lowriter", "libreoffice", "gnome-text-editor"),
    "writer": ("lowriter", "libreoffice", "gnome-text-editor"),
    "libreoffice": ("lowriter", "libreoffice", "gnome-text-editor"),
    "spreadsheet": ("localc", "libreoffice"),
    "libreoffice calc": ("localc", "libreoffice"),
    "calc": ("localc", "libreoffice"),
    "image viewer": ("loupe", "eog", "gwenview", "ristretto", "gthumb", "feh", "gimp"),
    "eog": ("eog", "loupe", "gwenview", "gthumb", "gimp"),
    "loupe": ("loupe", "eog", "gwenview", "gimp"),
    "pdf viewer": ("papers", "evince", "okular", "atril", "zathura", "firefox"),
    "calculator": ("gnome-calculator", "kcalc", "galculator", "qalculate-gtk"),
    "settings": ("gnome-control-center", "systemsettings", "xfce4-settings-manager"),
    **_BROWSER_NAMES,
}

_EXT_VIEWERS: dict[str, tuple[str, ...]] = {
    ".png": ("loupe", "eog", "gthumb", "gimp"),
    ".jpg": ("loupe", "eog", "gthumb", "gimp"),
    ".jpeg": ("loupe", "eog", "gthumb", "gimp"),
    ".webp": ("loupe", "eog", "gthumb", "gimp"),
    ".gif": ("loupe", "eog", "firefox"),
    ".bmp": ("loupe", "eog", "gimp"),
    ".svg": ("loupe", "eog", "firefox", "gimp"),
    ".pdf": ("papers", "evince", "okular", "firefox"),
    ".txt": ("gnome-text-editor", "gedit", "kate", "mousepad"),
    ".md": ("gnome-text-editor", "gedit", "kate", "mousepad"),
    ".log": ("gnome-text-editor", "gedit", "kate", "mousepad"),
}


_STATELESS_VIEWER_APPS = frozenset({
    "loupe",
    "org.gnome.loupe",
    "eog",
    "org.gnome.eog",
    "papers",
    "org.gnome.papers",
    "evince",
    "org.gnome.evince",
    "okular",
    "org.kde.okular",
    "zathura",
    "feh",
    "gthumb",
})

_MODIFIER_KEYS = frozenset({
    "ctrl",
    "control",
    "control_l",
    "control_r",
    "ctrl_l",
    "ctrl_r",
    "alt",
    "alt_l",
    "alt_r",
    "altgr",
    "shift",
    "shift_l",
    "shift_r",
    "super",
    "super_l",
    "super_r",
    "win",
    "meta",
    "meta_l",
    "meta_r",
    "cmd",
    "command",
})


def _looks_like_url(target: str) -> str | None:
    t = target.strip()
    if not t or any(ch.isspace() for ch in t):
        return None
    if t.startswith(("http://", "https://")):
        return t
    # Bare domain like "example.com" or "www.example.com/path" (no spaces, not an existing file/exe)
    if "." in t and not t.endswith(".desktop") and not Path(os.path.expanduser(t)).exists() and not shutil.which(t):
        host = t.split("/", 1)[0]
        tld = host.rsplit(".", 1)[-1].lower()
        if tld in {"com", "org", "net", "gov", "edu", "io", "ai", "co", "dev", "app", "us", "uk", "ca", "de", "info"}:
            return f"https://{t}"
    return None


_BROWSER_APP_TOKENS: tuple[str, ...] = (
    "chrome", "chromium", "firefox", "brave", "edge", "vivaldi", "opera", "epiphany",
)

_TERMINAL_APPS: frozenset[str] = frozenset({
    "org.gnome.ptyxis",
    "org.gnome.terminal",
    "org.gnome.console",
    "alacritty",
    "kitty",
    "xterm",
    "wezterm",
    "foot",
    "konsole",
})
_TERMINAL_SUBSTRINGS: tuple[str, ...] = (
    "terminal", "ptyxis", "console", "alacritty", "kitty", "xterm", "wezterm", "konsole",
)

_FILE_MANAGER_APPS: frozenset[str] = frozenset({
    "org.gnome.nautilus",
    "dolphin",
    "thunar",
    "nemo",
    "pcmanfm",
    "org.gnome.files",
})
_FILE_MANAGER_SUBSTRINGS: tuple[str, ...] = (
    "nautilus", "dolphin", "thunar", "nemo", "pcmanfm",
)

_DESTRUCTIVE_TERMINAL_RE = re.compile(
    r"(?:"
    r"\brm\s+(?:-[a-zA-Z]*[rf][a-zA-Z]*\b|--recursive\b|--force\b)"
    r"|\bdd\s+"
    r"|\bshred\s+"
    r"|\btruncate\s+"
    r"|\bfind\b[^\n;]*\s-delete\b"
    r"|\bgit\s+reset\s+--hard\b"
    r"|\bgit\s+clean\b"
    r"|\bchmod\s+-[a-zA-Z]*R[a-zA-Z]*\b"
    r"|\bchown\s+-[a-zA-Z]*R[a-zA-Z]*\b"
    r"|\bsudo\s+"
    r")",
    re.I,
)


def _is_terminal_app(app_id: str) -> bool:
    low = (app_id or "").strip().lower().removesuffix(".desktop")
    if not low:
        return False
    return low in _TERMINAL_APPS or any(tok in low for tok in _TERMINAL_SUBSTRINGS)


def _is_file_manager_app(app_id: str) -> bool:
    low = (app_id or "").strip().lower().removesuffix(".desktop")
    if not low:
        return False
    return low in _FILE_MANAGER_APPS or any(tok in low for tok in _FILE_MANAGER_SUBSTRINGS)


def _is_browser_app(app_id: str) -> bool:
    low = (app_id or "").strip().lower()
    return any(tok in low for tok in _BROWSER_APP_TOKENS)


def _canonical_browser(name: str) -> str:
    low = name.strip().lower()
    if "firefox" in low:
        return "firefox"
    if "chrome" in low:
        return "google-chrome"
    if "chromium" in low:
        return "chromium"
    if "brave" in low:
        return "brave"
    if "epiphany" in low or "gnome-web" in low:
        return "epiphany"
    return ""


def _browser_from_facts(facts: dict[str, Any]) -> str:
    """Detect an already-open browser from live GNOME Shell window facts (preferring focused)."""
    wins = facts.get("windows") or []
    ordered = sorted(wins, key=lambda w: (0 if w.get("focused") else 1))
    for w in ordered:
        blob = f"{w.get('app_id', '')} {w.get('title', '')}"
        b = _canonical_browser(blob)
        if b:
            return b
    return ""


def _build_browser_cmd(
    browser_id: str,
    url: str | None = None,
    *,
    sandbox_dir: Path | None = None,
    cdp_port: int = 9222,
    already_running: bool = False,
) -> tuple[list[str] | None, str, dict[str, str]]:
    """Build command + env for launching a browser (or opening a URL in an active browser)."""
    cands = _BROWSER_NAMES.get(browser_id.lower(), (browser_id,))
    exe = next((shutil.which(c) for c in cands if shutil.which(c)), None)
    if not exe:
        return (None, browser_id, {})

    canon = _canonical_browser(browser_id) or Path(exe).name
    env_extra: dict[str, str] = {}

    if canon == "firefox":
        env_extra["MOZ_ENABLE_WAYLAND"] = "1"
        env_extra["MOZ_DBUS_REMOTE"] = "1"
        # Inside an isolated virtual desktop sandbox, Snap's `snap-confine` overrides
        # XDG_RUNTIME_DIR and cannot see our private Wayland socket. Run the underlying
        # Firefox ELF directly when present so it connects cleanly to the virtual display.
        if sandbox_dir:
            snap_elf = Path("/snap/firefox/current/usr/lib/firefox/firefox")
            if snap_elf.is_file() and os.access(snap_elf, os.X_OK):
                exe = str(snap_elf)
        cmd = [exe]
        if sandbox_dir:
            prof = sandbox_dir / "profiles" / "firefox"
            prof.mkdir(parents=True, exist_ok=True)
            user_js = prof / "user.js"
            if not user_js.exists():
                user_js.write_text(
                    'user_pref("browser.aboutwelcome.enabled", false);\n'
                    'user_pref("trailhead.firstrun.didSeeAboutWelcome", true);\n'
                    'user_pref("datareporting.policy.firstRunURL", "");\n'
                    'user_pref("browser.shell.checkDefaultBrowser", false);\n'
                    'user_pref("browser.tabs.loadDivertedInBackground", false);\n',
                    encoding="utf-8",
                )
            cmd += ["--profile", str(prof)]
        if url:
            cmd += ["--new-tab", url] if already_running else [url]
        return (cmd, "firefox", env_extra)

    if canon in ("google-chrome", "chromium", "brave"):
        cmd = [exe]
        if sandbox_dir:
            prof = sandbox_dir / "profiles" / canon
            prof.mkdir(parents=True, exist_ok=True)
            cmd += [
                f"--user-data-dir={prof}",
                f"--remote-debugging-port={cdp_port}",
                "--no-first-run",
                "--no-default-browser-check",
                "--ozone-platform=wayland",
            ]
        if url:
            cmd.append(url)
        return (cmd, canon, env_extra)

    cmd = [exe, url] if url else [exe]
    return (cmd, canon, env_extra)


def _default_browser_name() -> str:
    """Resolve the user's configured default web browser canonical name."""
    # Inside the isolated virtual desktop sandbox, prefer Chrome/Chromium when installed so Tier-2 CDP works!
    if os.environ.get("YEET_SANDBOX_DIR"):
        for cand in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
            if shutil.which(cand):
                return _canonical_browser(cand)
    if shutil.which("xdg-settings"):
        try:
            r = subprocess.run(
                ["xdg-settings", "get", "default-web-browser"],
                capture_output=True,
                text=True,
                timeout=1.5,
            )
            desktop = r.stdout.strip()
            if r.returncode == 0 and desktop:
                canon = _canonical_browser(desktop)
                if canon:
                    return canon
        except Exception:
            pass
    for cand in ("google-chrome", "chromium", "firefox"):
        if shutil.which(cand):
            return cand
    return ""


def _launch_local_file(
    ep: Path,
    *,
    display_name: str,
    app_hint: str,
    active_browser: str,
    sandbox_dir: Path | None,
    cdp_port: int,
    already_running_browser: bool,
) -> tuple[list[str] | None, str, dict[str, str], str]:
    """Launch an existing local file, routing HTML and browser targets through `_build_browser_cmd`."""
    resolved = ep.resolve()
    resolved_str = str(resolved)
    file_uri = resolved.as_uri()
    is_html = resolved.suffix.lower() in (".html", ".htm")
    hint_browser = _canonical_browser(app_hint)

    # 1. Explicit browser app_hint -> route via _build_browser_cmd (preserves sandbox/CDP and file:// URI).
    if hint_browser:
        cmd, label, env_x = _build_browser_cmd(
            hint_browser,
            file_uri,
            sandbox_dir=sandbox_dir,
            cdp_port=cdp_port,
            already_running=already_running_browser and (hint_browser == _canonical_browser(active_browser)),
        )
        if cmd:
            return (cmd, f"{label} ({display_name})", env_x, _canonical_browser(label))

    # 2. Explicit non-browser app_hint (e.g. open_app("index.html", app="gedit")) -> honor before default HTML routing.
    if app_hint:
        ah_low = app_hint.strip().lower()
        ah_cands = _APP_ALIASES.get(ah_low, (app_hint.strip(), ah_low.replace(" ", "-")))
        ah_exe = next((shutil.which(c) for c in ah_cands if shutil.which(c)), None)
        if ah_exe:
            ah_browser = _canonical_browser(ah_exe)
            if ah_browser:
                cmd, label, env_x = _build_browser_cmd(
                    ah_browser,
                    file_uri,
                    sandbox_dir=sandbox_dir,
                    cdp_port=cdp_port,
                    already_running=already_running_browser and (ah_browser == _canonical_browser(active_browser)),
                )
                if cmd:
                    return (cmd, f"{label} ({display_name})", env_x, _canonical_browser(label))
            return ([ah_exe, resolved_str], f"{Path(ah_exe).name} ({display_name})", {}, "")
        desk_app = _lookup_desktop_app(app_hint)
        if desk_app is not None and desk_app.exec_cmd:
            return ([*desk_app.exec_cmd, resolved_str], f"{desk_app.name or app_hint} ({display_name})", {}, "")

    # 3. Default .html/.htm files -> route via _build_browser_cmd with file:// URI.
    if is_html:
        chosen = _canonical_browser(active_browser) or _default_browser_name()
        if chosen:
            cmd, label, env_x = _build_browser_cmd(
                chosen,
                file_uri,
                sandbox_dir=sandbox_dir,
                cdp_port=cdp_port,
                already_running=already_running_browser and (chosen == _canonical_browser(active_browser)),
            )
            if cmd:
                return (cmd, f"{label} ({display_name})", env_x, _canonical_browser(label))

    # Direct native viewer by file extension avoids `gio open` exit-code-2 inside isolated sandboxes!
    ext_cands = _EXT_VIEWERS.get(resolved.suffix.lower(), ())
    if ext_cands:
        v_exe = next((shutil.which(c) for c in ext_cands if shutil.which(c)), None)
        if v_exe:
            v_browser = _canonical_browser(v_exe)
            if v_browser:
                cmd, label, env_x = _build_browser_cmd(
                    v_browser,
                    file_uri,
                    sandbox_dir=sandbox_dir,
                    cdp_port=cdp_port,
                    already_running=already_running_browser and (v_browser == _canonical_browser(active_browser)),
                )
                if cmd:
                    return (cmd, f"{label} ({display_name})", env_x, _canonical_browser(label))
            return ([v_exe, resolved_str], f"{Path(v_exe).name} ({display_name})", {}, "")

    if shutil.which("xdg-open"):
        return (["xdg-open", resolved_str], display_name, {}, "")
    if shutil.which("gio"):
        return (["gio", "open", resolved_str], display_name, {}, "")
    return (None, display_name, {}, "")


_DESKTOP_FIELD_CODES = frozenset({"%f", "%F", "%u", "%U", "%d", "%D", "%n", "%N", "%i", "%c", "%k", "%v", "%m"})


@dataclass(frozen=True)
class _DesktopApp:
    desktop_id: str
    name: str
    generic_name: str
    exec_cmd: tuple[str, ...]
    in_xdg_data_dirs: bool


class _DesktopAppIndex:
    """Fast O(1) lookup index over installed XDG `.desktop` applications."""

    def __init__(self, dirs: tuple[Path, ...], *, gtk_dirs: set[Path] | None = None) -> None:
        self.by_id: dict[str, _DesktopApp] = {}
        self.by_name: dict[str, _DesktopApp] = {}
        self.by_generic: dict[str, _DesktopApp] = {}
        self.by_short_id: dict[str, _DesktopApp] = {}
        self._scan(dirs, gtk_dirs=gtk_dirs)

    def _scan(self, dirs: tuple[Path, ...], *, gtk_dirs: set[Path] | None = None) -> None:
        for d in dirs:
            if not d.is_dir():
                continue
            in_gtk = True if gtk_dirs is None else (d in gtk_dirs)
            try:
                entries = sorted(d.iterdir())
            except OSError:
                continue
            for path in entries:
                if not path.is_file() or path.suffix.lower() != ".desktop":
                    continue
                app = _parse_desktop_file(path, in_xdg_data_dirs=in_gtk)
                if app is None:
                    continue
                did_low = app.desktop_id.lower()
                stem_low = did_low.removesuffix(".desktop")
                self.by_id.setdefault(did_low, app)
                self.by_id.setdefault(stem_low, app)
                if "." in stem_low:
                    short = stem_low.rsplit(".", 1)[-1]
                    if short and len(short) >= 2:
                        self.by_short_id.setdefault(short, app)
                if app.name:
                    self.by_name.setdefault(app.name.lower(), app)
                if app.generic_name:
                    self.by_generic.setdefault(app.generic_name.lower(), app)

    def lookup(self, query: str) -> _DesktopApp | None:
        low = (query or "").strip().lower()
        if not low:
            return None
        slug = re.sub(r"\s+", "-", low)
        for key in (low, slug, f"{low}.desktop", f"{slug}.desktop"):
            hit = self.by_id.get(key)
            if hit is not None:
                return hit
        if hit := self.by_name.get(low):
            return hit
        if hit := self.by_generic.get(low):
            return hit
        if hit := self.by_short_id.get(low):
            return hit
        if slug != low and (hit := self.by_short_id.get(slug)):
            return hit
        return None


def _parse_desktop_exec(raw_exec: str) -> tuple[str, ...]:
    """Parse a `.desktop` `Exec=` line into an argv tuple with field codes stripped."""
    if not raw_exec:
        return ()
    try:
        tokens = shlex.split(raw_exec)
    except ValueError:
        tokens = raw_exec.split()
    out: list[str] = []
    for tok in tokens:
        if tok in _DESKTOP_FIELD_CODES:
            continue
        cleaned = tok.replace("%%", "%")
        # Strip inline field codes like --url=%u
        for code in _DESKTOP_FIELD_CODES:
            if code in cleaned:
                cleaned = cleaned.replace(code, "")
        if cleaned and not cleaned.endswith("="):
            out.append(cleaned)
    return tuple(out)


def _parse_desktop_file(path: Path, *, in_xdg_data_dirs: bool = True) -> _DesktopApp | None:
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    in_main = False
    no_display = False
    hidden = False
    entry_type = "Application"
    entry_name = ""
    generic_name = ""
    raw_exec = ""
    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            if in_main:
                break
            in_main = line == "[Desktop Entry]"
            continue
        if not in_main or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if k == "NoDisplay" and v.lower() == "true":
            no_display = True
        elif k == "Hidden" and v.lower() == "true":
            hidden = True
        elif k == "Type":
            entry_type = v
        elif k == "Name":
            entry_name = v
        elif k == "GenericName":
            generic_name = v
        elif k == "Exec":
            raw_exec = v
    if no_display or hidden or entry_type != "Application":
        return None
    return _DesktopApp(
        desktop_id=path.name,
        name=entry_name,
        generic_name=generic_name,
        exec_cmd=_parse_desktop_exec(raw_exec),
        in_xdg_data_dirs=in_xdg_data_dirs,
    )


def _xdg_application_dirs() -> tuple[tuple[Path, ...], set[Path]]:
    """Return `(all_dirs, gtk_launch_dirs)` across XDG, Flatpak, and Snap application dirs."""
    data_home_env = os.environ.get("XDG_DATA_HOME", "").strip()
    data_home = Path(data_home_env).expanduser() if data_home_env else (Path.home() / ".local" / "share")
    data_dirs_env = os.environ.get("XDG_DATA_DIRS", "").strip()
    raw_data_dirs = [p.strip() for p in data_dirs_env.split(":") if p.strip()] if data_dirs_env else [
        "/usr/local/share",
        "/usr/share",
    ]
    gtk_dirs: set[Path] = {data_home / "applications"}
    ordered: list[Path] = [data_home / "applications"]
    for d_str in raw_data_dirs:
        p = Path(d_str).expanduser() / "applications"
        gtk_dirs.add(p)
        ordered.append(p)
    extra_standard = (
        Path.home() / ".local" / "share" / "applications",
        Path.home() / ".local" / "share" / "flatpak" / "exports" / "share" / "applications",
        Path("/usr/local/share/applications"),
        Path("/usr/share/applications"),
        Path("/var/lib/flatpak/exports/share/applications"),
        Path("/var/lib/snapd/desktop/applications"),
    )
    ordered.extend(extra_standard)
    deduped: list[Path] = []
    seen: set[str] = set()
    for p in ordered:
        key = str(p)
        if key not in seen:
            seen.add(key)
            deduped.append(p)
    return (tuple(deduped), gtk_dirs)


_DESKTOP_INDEX_CACHE: dict[tuple[str, ...], _DesktopAppIndex] = {}


def clear_desktop_index_cache() -> None:
    """Clear the cached XDG `.desktop` application index."""
    _DESKTOP_INDEX_CACHE.clear()


def _desktop_app_index(*, search_dirs: tuple[Path, ...] | None = None) -> _DesktopAppIndex:
    if search_dirs is not None:
        return _DesktopAppIndex(search_dirs)
    dirs, gtk_dirs = _xdg_application_dirs()
    cache_key = tuple(str(d) for d in dirs)
    cached = _DESKTOP_INDEX_CACHE.get(cache_key)
    if cached is not None:
        return cached
    idx = _DesktopAppIndex(dirs, gtk_dirs=gtk_dirs)
    _DESKTOP_INDEX_CACHE[cache_key] = idx
    return idx


def _lookup_desktop_app(target: str, *, search_dirs: tuple[Path, ...] | None = None) -> _DesktopApp | None:
    return _desktop_app_index(search_dirs=search_dirs).lookup(target)


def _desktop_launch_cmd(app: _DesktopApp) -> tuple[list[str] | None, str, str]:
    """Build `(cmd, label, detected_browser)` for a discovered `_DesktopApp`."""
    label = app.name or app.desktop_id.removesuffix(".desktop")
    det_browser = _canonical_browser(app.desktop_id) or _canonical_browser(app.name)
    if app.in_xdg_data_dirs and shutil.which("gtk-launch"):
        return (["gtk-launch", app.desktop_id], app.desktop_id.removesuffix(".desktop"), det_browser)
    if app.exec_cmd:
        exe0 = app.exec_cmd[0]
        if Path(exe0).is_file() or shutil.which(exe0):
            return (list(app.exec_cmd), label, det_browser)
    if shutil.which("gtk-launch"):
        return (["gtk-launch", app.desktop_id], app.desktop_id.removesuffix(".desktop"), det_browser)
    return (None, label, det_browser)


def _find_desktop_entry(target: str, *, search_dirs: tuple[Path, ...] | None = None) -> str | None:
    """Lookup installed `.desktop` ID matching desktop ID, `Name=`, or `GenericName=` (cached O(1))."""
    hit = _lookup_desktop_app(target, search_dirs=search_dirs)
    return hit.desktop_id if hit is not None else None


def _resolve_open_target(
    target: str,
    *,
    active_browser: str = "",
    app_hint: str = "",
    sandbox_dir: Path | None = None,
    cdp_port: int = 9222,
    already_running_browser: bool = False,
) -> tuple[list[str] | None, str, dict[str, str], str]:
    """Resolve target -> `(cmd, label, env_extra, detected_browser)`.

    Respects session context: URLs open in `app_hint` > `active_browser` > default browser/xdg-open,
    so saying 'open <browser>' then 'go to example.com' opens it in that browser!
    """
    t = target.strip()
    low = t.lower()

    # 1. URL target -> open in explicit app_hint, active session browser, sandbox browser, or xdg-open
    url = _looks_like_url(t)
    if url:
        explicit_browser = _canonical_browser(app_hint) or _canonical_browser(active_browser)
        if explicit_browser or sandbox_dir is not None:
            chosen = explicit_browser or _default_browser_name()
            if chosen:
                cmd, label, env_x = _build_browser_cmd(
                    chosen,
                    url,
                    sandbox_dir=sandbox_dir,
                    cdp_port=cdp_port,
                    already_running=already_running_browser and (chosen == _canonical_browser(active_browser)),
                )
                if cmd:
                    return (cmd, f"{label} ({url})", env_x, _canonical_browser(label))
        if shutil.which("xdg-open"):
            return (["xdg-open", url], url, {}, _default_browser_name())
        chosen = _default_browser_name()
        if chosen:
            cmd, label, env_x = _build_browser_cmd(
                chosen,
                url,
                sandbox_dir=sandbox_dir,
                cdp_port=cdp_port,
                already_running=already_running_browser,
            )
            if cmd:
                return (cmd, f"{label} ({url})", env_x, _canonical_browser(label))
        if shutil.which("gio"):
            return (["gio", "open", url], url, {}, "")
        return (None, t, {}, "")

    # 1b. Dedicated file:// URI branch (localhost/empty netloc only, no NUL bytes)
    if low.startswith("file:"):
        parsed = urllib.parse.urlparse(t)
        if parsed.scheme.lower() != "file" or parsed.netloc.lower() not in ("", "localhost"):
            return (None, t, {}, "")
        decoded = urllib.parse.unquote(parsed.path)
        if not decoded or "\x00" in decoded:
            return (None, t, {}, "")
        ep = Path(decoded).resolve()
        if not ep.exists():
            return (None, t, {}, "")
        return _launch_local_file(
            ep,
            display_name=ep.name,
            app_hint=app_hint,
            active_browser=active_browser,
            sandbox_dir=sandbox_dir,
            cdp_port=cdp_port,
            already_running_browser=already_running_browser,
        )

    # 2. Generic 'web browser' -> reuse active browser if open, else OS default browser
    if low in _BROWSER_ALIASES:
        chosen = _canonical_browser(app_hint) or _canonical_browser(active_browser) or _default_browser_name()
        if chosen:
            cmd, label, env_x = _build_browser_cmd(
                chosen,
                None,
                sandbox_dir=sandbox_dir,
                cdp_port=cdp_port,
                already_running=already_running_browser,
            )
            if cmd:
                return (cmd, label, env_x, _canonical_browser(label))

    # 3. Named browser ('firefox', 'google-chrome', 'chrome', 'chromium', ...)
    canon_b = _canonical_browser(t)
    if canon_b and low in _BROWSER_NAMES:
        cmd, label, env_x = _build_browser_cmd(
            canon_b,
            None,
            sandbox_dir=sandbox_dir,
            cdp_port=cdp_port,
            already_running=already_running_browser and (canon_b == _canonical_browser(active_browser)),
        )
        if cmd:
            return (cmd, label, env_x, canon_b)

    # 4. Generic desktop role aliases ('terminal', 'files', 'settings', 'calculator', ...)
    if low in _APP_ALIASES:
        for cand in _APP_ALIASES[low]:
            if exe := shutil.which(cand):
                return ([exe], cand, {}, _canonical_browser(cand))

    # 5. Explicit .desktop ID (via gtk-launch or parsed Exec= fallback for non-GTK desktops)
    if t.endswith(".desktop"):
        desk_app = _lookup_desktop_app(t)
        if desk_app is not None:
            cmd, label, det_b = _desktop_launch_cmd(desk_app)
            if cmd:
                return (cmd, label, {}, det_b)
        if shutil.which("gtk-launch"):
            return (["gtk-launch", t], t.removesuffix(".desktop"), {}, _canonical_browser(t))

    # 6. Existing file/folder path (routes .html/browser targets through _build_browser_cmd, else native viewer/xdg-open)
    expanded_t = os.path.expanduser(t)
    ep = Path(expanded_t)
    if ep.exists():
        return _launch_local_file(
            ep,
            display_name=t,
            app_hint=app_hint,
            active_browser=active_browser,
            sandbox_dir=sandbox_dir,
            cdp_port=cdp_port,
            already_running_browser=already_running_browser,
        )

    # 7. Direct executable on PATH
    if exe := shutil.which(t):
        return ([exe], t, {}, _canonical_browser(t))
    if exe := shutil.which(low.replace(" ", "-")):
        return ([exe], low.replace(" ", "-"), {}, _canonical_browser(low))

    # 8. Dynamic XDG .desktop lookup (Name=, GenericName=, desktop ID, Flatpak/Snap; cached O(1))
    desk_app = _lookup_desktop_app(t)
    if desk_app is not None:
        cmd, label, det_b = _desktop_launch_cmd(desk_app)
        if cmd:
            return (cmd, label, {}, det_b)
    return (None, t, {}, "")


@dataclass
class ToolRuntime:
    cfg: Config
    body: Any
    undo: UndoLedger
    notebook: Notebook = field(default_factory=Notebook)
    cdp: ReadOnlyCdp = field(default_factory=ReadOnlyCdp)
    plugins: PluginRegistry | None = None
    last_page_refs: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_page_meta: dict[str, Any] = field(default_factory=dict)
    last_ui_refs: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_ui_meta: dict[str, Any] = field(default_factory=dict)
    last_ui_refs_clear_reason: str = ""
    has_page_snapshot_in_job: bool = False
    cdp_reachable: bool | None = None
    session_created_files: set[str] = field(default_factory=set)
    monitor_size: tuple[int, int] = (1920, 1080)
    last_frame_id: int = 0
    last_screen_hash: str = ""
    last_zoom_crop: tuple[int, int, int, int] | None = None
    active_browser: str = ""
    last_opened_app: str = ""
    user_layout_note: str = ""
    bar_corner: str = "top-right"
    atspi_unavailable: bool = False
    auto_screenshot: bool = True
    has_sent_screen_in_job: bool = False
    last_capture_tier: str = ""
    last_capture_meta: dict[str, Any] | None = None
    prefer_standard_capture: bool = False
    known_windows: dict[int, tuple[str, str]] = field(default_factory=dict)
    live_windows: dict[int, tuple[str, str]] = field(default_factory=dict)
    last_facts: dict[str, Any] = field(default_factory=dict)
    live_monitors: list[str] = field(default_factory=list)
    focused_window_id: int | None = None
    model: Any = None
    perf: Any = None
    watch_should_abort: Any = None
    on_narrate: Any = None
    file_locks: Any = None
    bg_tasks: Any = None
    hints: HintStore = field(default_factory=HintStore)
    last_opened_url: str = ""
    sandbox_dir: Path | None = field(
        default_factory=lambda: Path(os.environ["YEET_SANDBOX_DIR"]) if os.environ.get("YEET_SANDBOX_DIR") else None
    )
    spawned_procs: list[subprocess.Popen[Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.plugins is None:
            self.plugins = build_plugin_registry(self.cfg)

    def reload_plugins(self) -> PluginRegistry:
        self.plugins = build_plugin_registry(self.cfg)
        return self.plugins

    def has_tool(self, tool_name: str) -> bool:
        """Return True if `tool_name` is a core tool or an enabled & available plugin tool."""
        if tool_name in _CORE_TOOL_NAMES:
            return True
        if self.plugins is None:
            return False
        plugin = self.plugins.lookup_tool(tool_name)
        return bool(plugin is not None and plugin.is_available(self))

    def tool_schemas(self) -> list[dict[str, Any]]:
        """Fast pre-cached list of core + active plugin tool schemas (zero per-turn dict rebuilding)."""
        assert self.plugins is not None
        out = list(_CORE_SCHEMAS)
        out.extend(self.plugins.active_schemas(self))
        return out

    def active_plugin_hints(self) -> list[str]:
        assert self.plugins is not None
        return self.plugins.active_prompt_hints(self)

    def cleanup_spawned(self) -> None:
        """Terminate any apps launched inside the isolated virtual desktop sandbox."""
        if not self.sandbox_dir:
            return
        for p in list(self.spawned_procs):
            if p.poll() is None:
                try:
                    p.terminate()
                except OSError:
                    pass
        for p in list(self.spawned_procs):
            if p.poll() is None:
                try:
                    p.wait(timeout=1.0)
                except Exception:
                    try:
                        p.kill()
                    except OSError:
                        pass
        self.spawned_procs.clear()

    def _expand(self, p: str) -> Path:
        return Path(os.path.expanduser(p)).resolve()

    def clear_ui_refs(self, reason: str = "") -> None:
        """Clear stale Set-of-Mark refs, snapshot metadata, and active zoom crop."""
        self.last_page_refs.clear()
        self.last_page_meta.clear()
        self.last_ui_refs.clear()
        self.last_ui_meta.clear()
        self.last_zoom_crop = None
        if reason == "new job":
            self.has_page_snapshot_in_job = False
            self.last_ui_refs_clear_reason = ""
        elif reason:
            self.last_ui_refs_clear_reason = reason

    def _ref_error_message(self, ref: str) -> str:
        """Build a clear, actionable error when a DOM/AT-SPI ref cannot be resolved."""
        if ref in self.last_page_refs or ref in self.last_ui_refs:
            return f"Ref '{ref}' has no visible bounding box on screen — scroll or use `see` with coordinates."
        if not self.last_page_refs and not self.last_ui_refs:
            if not self.has_page_snapshot_in_job and not ref.startswith("c"):
                return "No page_snapshot taken yet in this job — call page_snapshot first"
            if self.last_ui_refs_clear_reason:
                return f"Refs expired after {self.last_ui_refs_clear_reason} — call page_snapshot again"
            return "No page_snapshot taken yet in this job — call page_snapshot first"
        refs_dict = self.last_page_refs if (self.last_page_refs and not ref.startswith("c")) else (self.last_ui_refs or self.last_page_refs)
        keys = list(refs_dict.keys())
        valid_str = f"{keys[0]}..{keys[-1]}" if len(keys) > 3 else ", ".join(keys)
        return f"Unknown ref '{ref}' — valid refs: {valid_str}"

    def remember_windows(self, facts: dict[str, Any]) -> None:
        """Rebuild live_windows/live_monitors from facts and update historical known_windows cache."""
        self.last_facts = facts
        if "windows" in facts:
            live: dict[int, tuple[str, str]] = {}
            focused_wid: int | None = None
            for w in facts.get("windows") or []:
                try:
                    wid = int(w["id"])
                except Exception:
                    continue
                app_id = str(w.get("app_id") or "").strip()
                title = str(w.get("title") or "").strip()
                live[wid] = (app_id, title)
                if app_id or title:
                    self.known_windows[wid] = (app_id, title)
                if w.get("focused"):
                    focused_wid = wid
            if focused_wid is None and facts.get("focused_window_id") is not None:
                try:
                    fw = int(facts["focused_window_id"])
                    if fw in live:
                        focused_wid = fw
                except Exception:
                    pass
            self.live_windows = live
            self.focused_window_id = focused_wid
        if "monitors" in facts and facts.get("monitors") is not None:
            raw_mons = facts.get("monitors")
            mons: list[str] = []
            if isinstance(raw_mons, dict):
                mons = [str(k).strip() for k in raw_mons.keys() if str(k).strip()]
            elif isinstance(raw_mons, (list, tuple)):
                for m in raw_mons:
                    if isinstance(m, str) and m.strip():
                        mons.append(m.strip())
                    elif isinstance(m, (list, tuple)) and m and str(m[0]).strip():
                        mons.append(str(m[0]).strip())
                    elif isinstance(m, dict):
                        cname = str(m.get("connector") or m.get("name") or m.get("id") or "").strip()
                        if cname:
                            mons.append(cname)
            self.live_monitors = mons

    def _focused_window_info(self) -> tuple[str, str] | None:
        win_map = self.live_windows if self.live_windows else self.known_windows
        if not win_map:
            return None
        if self.focused_window_id is not None and self.focused_window_id in win_map:
            return win_map[self.focused_window_id]
        if len(win_map) == 1:
            return next(iter(win_map.values()))
        return None

    @staticmethod
    def _refs_match_focused(
        meta: dict[str, Any],
        *,
        foc_wid: int | None,
        foc_app: str,
        require_browser_if_untagged: bool = False,
    ) -> bool:
        now = time.monotonic()
        if "ts" in meta and meta["ts"] is not None:
            if (now - float(meta["ts"])) >= 30.0:
                return False
        has_wid = "window_id" in meta and meta["window_id"] is not None
        if has_wid:
            if foc_wid is None or int(meta["window_id"]) != foc_wid:
                return False
        if meta.get("app_id"):
            meta_app = str(meta["app_id"]).strip().lower()
            if foc_app and meta_app != foc_app:
                return False
        if require_browser_if_untagged and not has_wid:
            if foc_app and not _is_browser_app(foc_app):
                return False
        return True

    def describe_window(self, wid: Any) -> str:
        """Return a human-readable window description like \"Text Editor ('notes.txt')\" instead of '#1146492223'."""
        try:
            wid_int = int(wid)
        except Exception:
            return f"window #{wid}"
        info = self.known_windows.get(wid_int)
        if not info:
            return f"window #{wid_int}"
        app_id, title = info
        desk = _lookup_desktop_app(app_id) if app_id else None
        if desk is not None and desk.name:
            app_label = desk.name
        elif app_id:
            app_label = app_id.removesuffix(".desktop")
        else:
            app_label = ""
        short_title = title[:55]
        if app_label and short_title and app_label.lower() not in short_title.lower():
            return f"{app_label} ('{short_title}')"
        if short_title:
            return f"'{short_title}'"
        if app_label:
            return app_label
        return f"window #{wid_int}"

    def _norm_to_px(self, x: float, y: float) -> tuple[float, float]:
        mw, mh = self.monitor_size
        px = max(0.0, min(mw - 1.0, (x / 1000.0) * mw))
        py = max(0.0, min(mh - 1.0, (y / 1000.0) * mh))
        return px, py

    def _focused_window_rect(self, facts: dict[str, Any]) -> dict[str, float]:
        for w in facts.get("windows") or []:
            if w.get("focused") and isinstance(w.get("rect"), dict):
                return w["rect"]
        return {"x": 0.0, "y": 0.0, "w": float(self.monitor_size[0]), "h": float(self.monitor_size[1])}

    def _browser_window_for_refs(self, facts: dict[str, Any]) -> dict[str, Any] | None:
        """Return the browser window matching `last_page_meta.window_id`, or any open browser window.

        NEVER returns a non-browser focused window (e.g. `org.gnome.TextEditor`)!
        """
        wins = facts.get("windows") or []
        meta_wid = self.last_page_meta.get("window_id")
        if meta_wid is not None:
            try:
                target_wid = int(meta_wid)
                for w in wins:
                    if "id" in w and int(w["id"]) == target_wid:
                        return w
            except Exception:
                pass
        browser_wins = [w for w in wins if _is_browser_app(str(w.get("app_id") or ""))]
        if not browser_wins:
            return None
        focused_browser = next((w for w in browser_wins if w.get("focused")), None)
        return focused_browser or browser_wins[0]

    async def ensure_ref_browser_focused(self, facts: dict[str, Any] | None = None) -> None:
        """Focus the browser window backing page refs if it is not already focused (polls up to 150ms)."""
        if facts is None:
            try:
                facts = await self.body.call("get_facts")
                self.remember_windows(facts)
            except Exception:
                return
        target = self._browser_window_for_refs(facts)
        if not target or target.get("focused") or "id" not in target:
            return
        try:
            wid = int(target["id"])
            await self.body.call("focus_window", {"id": wid})
        except Exception:
            return
        deadline = time.monotonic() + 0.15
        while True:
            try:
                f_now = await self.body.call("get_facts")
                self.remember_windows(f_now)
                wins_now = f_now.get("windows") or []
                if any("id" in w and int(w["id"]) == wid and w.get("focused") for w in wins_now):
                    return
            except Exception:
                return
            if time.monotonic() >= deadline:
                return
            await asyncio.sleep(0.02)

    async def _resolve_ref(
        self, ref: str, facts: dict[str, Any] | None = None
    ) -> tuple[tuple[float, float, bool] | None, str]:
        """Resolve eN (CDP viewport -> monitor px via browser window rect + layout metrics) or cN (AT-SPI screen px).

        Returns `((cx, cy, is_password), "")` on success, or `(None, error_message)` on failure.
        """
        if ref in self.last_page_refs:
            el = self.last_page_refs[ref]
            if facts is None:
                facts = await self.body.call("get_facts")
                self.remember_windows(facts)
            bwin = self._browser_window_for_refs(facts)
            if bwin is None:
                return (None, f"No open browser window found for ref '{ref}' — call page_snapshot again.")
            wrect = (
                bwin["rect"]
                if isinstance(bwin.get("rect"), dict)
                else {"x": 0.0, "y": 0.0, "w": float(self.monitor_size[0]), "h": float(self.monitor_size[1])}
            )
            vp = dict(self.last_page_meta.get("viewport") or {"w": 0.0, "h": 0.0, "scale": 1.0})
            css_r = el.get("rect")
            # Scroll into view and re-read live CSS rect when websocket is known
            ws_url = self.last_page_meta.get("ws_url")
            bnid = el.get("backend_node_id")
            if ws_url and bnid:
                try:
                    located = await self.cdp.scroll_and_locate(str(ws_url), int(bnid))
                    if isinstance(located, dict) and located.get("gone"):
                        return (None, f"Ref '{ref}' is no longer visible/present on the page — call page_snapshot again.")
                    if isinstance(located, tuple) and len(located) == 2:
                        live_r, live_vp = located
                        if live_r:
                            css_r = list(live_r)
                            vp = live_vp
                except Exception:
                    pass
            if css_r and len(css_r) == 4:
                vp_w = float(vp.get("w", 0.0))
                vp_h = float(vp.get("h", 0.0))
                vp_scale = float(vp.get("scale", 1.0))
                mx, my, mw, mh = map_viewport_to_monitor(
                    (float(css_r[0]), float(css_r[1]), float(css_r[2]), float(css_r[3])),
                    window_rect=wrect,
                    viewport_w=vp_w,
                    viewport_h=vp_h,
                    scale=vp_scale,
                )
                cx = mx + mw / 2.0
                cy = my + mh / 2.0
                mon_w, mon_h = self.monitor_size
                wx = float(wrect.get("x", 0.0))
                wy = float(wrect.get("y", 0.0))
                ww = float(wrect.get("w", mon_w))
                wh = float(wrect.get("h", mon_h))
                eff_scale = vp_scale if vp_scale > 0.1 else 1.0
                if ww > 0 and vp_w > 0:
                    inferred = ww / vp_w
                    scrollbar_gap = ww - (vp_w * eff_scale)
                    is_scrollbar_delta = 0.0 < scrollbar_gap <= 24.0 * eff_scale
                    if 0.5 <= inferred <= 4.0 and abs(inferred - eff_scale) > 0.05 and not is_scrollbar_delta:
                        eff_scale = inferred
                if wh > 0 and vp_h > 0:
                    delta = wh - (vp_h * eff_scale)
                    chrome_top = delta if 0.0 <= delta <= 320.0 else 88.0 * eff_scale
                    viewport_top = wy + chrome_top
                else:
                    viewport_top = wy
                in_monitor = (0.0 <= cx < float(mon_w)) and (0.0 <= cy < float(mon_h))
                in_window = (wx <= cx < wx + ww) and (viewport_top <= cy < wy + wh)
                if not (in_monitor and in_window):
                    return (
                        None,
                        f"Ref '{ref}' is currently off-screen ({cx:.0f}, {cy:.0f}) — scroll or call page_snapshot again.",
                    )
                return ((cx, cy, bool(el.get("is_password"))), "")
        if ref in self.last_ui_refs:
            el = self.last_ui_refs[ref]
            r = el.get("rect")
            if r and len(r) == 4:
                cx = float(r[0]) + float(r[2]) / 2.0
                cy = float(r[1]) + float(r[3]) / 2.0
                mon_w, mon_h = self.monitor_size
                if not ((0.0 <= cx < float(mon_w)) and (0.0 <= cy < float(mon_h))):
                    return (
                        None,
                        f"Ref '{ref}' is currently off-screen ({cx:.0f}, {cy:.0f}) — scroll or call page_snapshot again.",
                    )
                return ((cx, cy, bool(el.get("is_password"))), "")
        return (None, self._ref_error_message(ref))

    async def _act(self, payload: dict[str, Any], *, timeout: float = 30.0) -> Any:
        """Send a motor action to yeet-body, waiting up to 6s if Hands are momentarily frozen by VAD."""
        for _ in range(120):  # up to 6.0s so natural multi-clause mid-task guidance finishes STT cleanly
            hs = await self.body.call("hands_state")
            st = hs.get("state")
            if st != "frozen":
                break
            await asyncio.sleep(0.05)
        return await self.body.call("act", payload, timeout=timeout)

    async def _auto_capture(
        self,
        *,
        mark_xy_px: tuple[float, float] | None = None,
        tier: str = "standard",
        max_width: int | None = None,
        quality: int | None = None,
    ) -> str | None:
        """Capture a fresh post-action overview JPEG so the model sees results immediately without a separate `see` turn."""
        self.last_zoom_crop = None
        if not self.auto_screenshot:
            self.last_capture_meta = None
            return None
        eff_tier = "standard" if (tier == "lite" and self.prefer_standard_capture) else tier
        res_w, res_q = resolve_capture_spec(self.cfg.model, eff_tier)
        req_w = int(max_width) if max_width is not None else res_w
        req_q = int(quality) if quality is not None else res_q
        try:
            cap = await self.body.call("capture", {"max_width": req_w, "quality": req_q})
            b64 = cap.get("jpeg_b64")
            if not b64:
                self.last_capture_meta = None
                return None
            if cap.get("monitor_w") and cap.get("monitor_h"):
                self.monitor_size = (int(cap["monitor_w"]), int(cap["monitor_h"]))
            if cap.get("frame_id"):
                self.last_frame_id = int(cap["frame_id"])
            if cap.get("screen_hash"):
                self.last_screen_hash = str(cap["screen_hash"])
            if mark_xy_px is not None:
                b64 = draw_click_marker(
                    b64,
                    monitor_w=self.monitor_size[0],
                    monitor_h=self.monitor_size[1],
                    px=mark_xy_px[0],
                    py=mark_xy_px[1],
                )
            b64_str = str(b64)
            self.has_sent_screen_in_job = True
            self.last_capture_tier = eff_tier
            self.last_capture_meta = {
                "tier": eff_tier,
                "w": int(cap.get("width") or req_w),
                "h": int(cap.get("height") or 0),
                "kb": round((len(b64_str) * 0.75) / 1024.0, 1),
                "quality": req_q,
            }
            return b64_str
        except Exception:
            self.last_capture_meta = None
            return None

    async def _settle_note(
        self,
        *,
        min_wait_ms: int = 0,
        timeout_ms: int = 450,
        quiesce_ms: int = 0,
        wait_for_change: bool = False,
    ) -> tuple[str, float, bool]:
        """Adaptive post-act settle using HUD-excluded pixel hashing."""
        t0 = time.perf_counter()
        try:
            params: dict[str, Any] = {
                "after_frame_id": self.last_frame_id,
                "timeout_ms": timeout_ms,
            }
            if min_wait_ms > 0:
                params["min_wait_ms"] = min_wait_ms
            if quiesce_ms > 0:
                params["quiesce_ms"] = quiesce_ms
            if wait_for_change:
                params["wait_for_change"] = True
            if self.last_screen_hash:
                params["prev_hash"] = self.last_screen_hash
            wf = await self.body.call("wait_frame", params)
            ms = (time.perf_counter() - t0) * 1000.0
            if wf.get("frame_id"):
                self.last_frame_id = int(wf["frame_id"])
            if wf.get("screen_hash"):
                self.last_screen_hash = str(wf["screen_hash"])
            changed = bool(wf.get("changed"))
            return ("screen changed" if changed else "no visual change"), ms, changed
        except Exception:
            return "settle skipped", (time.perf_counter() - t0) * 1000.0, False

    def validate_args(self, name: str, args: dict[str, Any]) -> str | None:
        """Fast pre-validation run BEFORE Safety Judge & user approval so malformed calls fail in 0ms."""
        if name == "file_write":
            if not str(args.get("path") or "").strip():
                return "file_write requires a non-empty `path`."
            if not isinstance(args.get("content"), str):
                return (
                    "file_write requires string `content` (your call may have been truncated — "
                    "pass a valid, more compact `content` string or split into smaller edits)."
                )
        elif name == "file_edit":
            if not str(args.get("path") or "").strip():
                return "file_edit requires a non-empty `path`."
            if not isinstance(args.get("new_text"), str):
                return "file_edit requires string `new_text`."
            has_line = args.get("line_number") is not None
            has_end = args.get("end_line") is not None
            has_old = isinstance(args.get("old_text"), str) and len(args["old_text"]) > 0
            if has_end and not has_line:
                return "file_edit `end_line` requires `line_number`."
            if has_line and has_end:
                try:
                    if int(args["end_line"]) < int(args["line_number"]):
                        return f"file_edit `end_line` ({args['end_line']}) must be >= `line_number` ({args['line_number']})."
                except (TypeError, ValueError):
                    return "file_edit `line_number` and `end_line` must be integers."
            if not has_line and not has_old:
                return "file_edit requires either non-empty `old_text` or `line_number` along with `new_text`."
        elif name == "click":
            if not args.get("ref") and (args.get("x") is None or args.get("y") is None):
                return "click requires either `ref` or numeric `x` and `y` (0-1000). Inspect the screenshot and pass exact x, y."
        elif name == "window_op":
            op = str(args.get("op") or "").strip()
            if op in ("focus", "close", "move_to_monitor") and args.get("window_id") is None:
                win_src = self.live_windows if self.live_windows else self.known_windows
                win_hint = "; ".join(
                    f"id={wid} ({app} — {title[:38]})" for wid, (app, title) in list(win_src.items())[:6]
                )
                extra = " (or use op='close_all' to close all open windows)" if op == "close" else ""
                return f"window_op '{op}' requires `window_id`{extra}. Known windows: {win_hint or 'call see() first'}."
            if op == "move_to_monitor":
                conn = str(args.get("connector") or "").strip()
                if conn:
                    if self.live_monitors and conn not in self.live_monitors:
                        valid_str = ", ".join(repr(c) for c in self.live_monitors)
                        return (
                            f"Invalid monitor connector {conn!r} for window_op 'move_to_monitor'. "
                            f"Use an exact connector name from get_facts ({valid_str}), NOT 'left'/'right'."
                        )
                    if not self.live_monitors and conn.lower() in ("left", "right", "top", "bottom"):
                        return (
                            f"Invalid monitor connector {conn!r} for window_op 'move_to_monitor'. "
                            "Call see() first and pass an exact connector name (e.g. 'Meta-0', 'HDMI-1', 'DP-1'), NOT 'left'/'right'."
                        )
        elif name == "press_key":
            raw_keys = args.get("keys")
            if not isinstance(raw_keys, list) or not raw_keys:
                return "press_key requires a non-empty `keys` array."
            if len(raw_keys) > 4:
                return (
                    f"press_key accepts at most 4 keys per call (got {len(raw_keys)}). "
                    "For stateful games or interactive UIs, send 1 move per turn so you see the updated screen."
                )
        elif name == "open_app":
            t = str(args.get("target") or "").strip()
            if t.startswith(("http://", "https://")) and any(ch.isspace() for ch in t):
                return f"open_app target URL must be a single URL with no spaces (got {t[:80]!r})."
        elif name == "drag_path":
            raw_pts = args.get("points")
            if not isinstance(raw_pts, list) or len(raw_pts) < 2:
                return "drag_path requires `points` with at least 2 points (each `{x, y}` or `[x, y]` in 0-1000)."
            for idx, p in enumerate(raw_pts):
                if isinstance(p, dict):
                    if p.get("x") is None or p.get("y") is None:
                        return f"drag_path point #{idx} must have numeric `x` and `y`."
                    try:
                        float(p["x"])
                        float(p["y"])
                    except (TypeError, ValueError):
                        return f"drag_path point #{idx} has non-numeric `x`/`y`."
                elif isinstance(p, (list, tuple)) and len(p) >= 2:
                    try:
                        float(p[0])
                        float(p[1])
                    except (TypeError, ValueError):
                        return f"drag_path point #{idx} has non-numeric coordinates."
                else:
                    return f"drag_path point #{idx} must be `{{x, y}}` or `[x, y]`."
        elif name == "save_hint":
            if not str(args.get("hint") or "").strip():
                return "save_hint requires a non-empty `hint` string."
        elif name == "narrate":
            if not str(args.get("text") or "").strip():
                return "narrate requires non-empty `text`."
        return None

    def classify_risk(self, name: str, args: dict[str, Any]) -> tuple[str, bool, str]:
        """Return (effect, reversible, human_summary). O(1) plugin lookup first, then core tools."""
        if self.plugins is not None:
            plugin = self.plugins.lookup_tool(name)
            if plugin is not None:
                return plugin.classify_risk(name, args, self)
        if name == "narrate":
            txt = " ".join(str(args.get("text") or "").split())
            return ("read", True, f"narrate: {txt[:60]}")
        if name in ("file_read", "shell_read", "see", "guide_draw", "wait"):
            return ("read", True, f"{name}({json.dumps(args)[:80]})")
        if name == "file_write":
            raw_path = str(args.get("path") or "").strip()
            if not raw_path:
                return ("read", True, "file_write(missing path)")
            p = self._expand(raw_path)
            if p.exists() and p.is_dir():
                return ("read", True, f"file_write(invalid directory {p})")
            if p.exists():
                if str(p.resolve()) in self.session_created_files:
                    return ("none", True, f"update session file {p}")
                return ("overwrite", True, f"overwrite existing file {p}")
            return ("none", True, f"create new file {p}")
        if name == "file_edit":
            return ("none", True, f"edit file {args.get('path')}")
        if name == "open_app":
            return ("none", True, f"open {args.get('target')}")
        if name == "click":
            eff = str(args.get("effect") or "none")
            # Strictly bounded downgrade via unified safety.is_reversible_cart_remove().
            if eff.lower().strip() == "delete":
                page_url = ""
                if (
                    self.last_page_meta.get("url")
                    and self.focused_window_id is not None
                    and self.last_page_meta.get("window_id") == self.focused_window_id
                    and (time.monotonic() - float(self.last_page_meta.get("ts") or 0.0)) < 30.0
                ):
                    page_url = str(self.last_page_meta.get("url") or "")
                if is_reversible_cart_remove(
                    tool_name=name,
                    args=args,
                    effect=eff,
                    focused_window=self._focused_window_info(),
                    page_url=page_url,
                ):
                    eff = "none"
            rev = eff not in ("send", "buy", "pay", "delete", "publish", "install", "security")
            return (eff, rev, f"click '{args.get('label', args.get('ref', ''))}'")
        if name == "type_text":
            txt = str(args.get("text", ""))
            eff = str(args.get("effect") or "none")
            # Typing a URL into an address bar is navigation, not sending a message to someone.
            if eff == "send" and txt.strip().startswith(("http://", "https://")):
                eff = "navigate"
            foc = self._focused_window_info()
            foc_app = foc[0] if foc else ""
            if (bool(args.get("press_enter")) or "\n" in txt) and _is_terminal_app(foc_app):
                if _DESTRUCTIVE_TERMINAL_RE.search(txt):
                    eff = "terminal_destructive"
                else:
                    eff = "terminal_write"
            rev = eff not in ("send", "terminal_write", "terminal_destructive")
            # Show a safe preview to the Safety Judge (redact long digit runs so card numbers never leak)
            safe_prev = txt.replace("\n", " ")[:140]
            if sum(c.isdigit() for c in safe_prev) >= 13:
                safe_prev = "<digits redacted>"
            enter_note = " + Enter" if args.get("press_enter") else ""
            return (eff, rev, f"type '{safe_prev}'{enter_note}")
        if name == "press_key":
            keys = [str(k) for k in (args.get("keys") or [])]
            kset = {k.strip().lower() for k in keys}
            summary = f"press {'+'.join(keys)}"
            has_shift = bool(kset & {"shift", "shift_l", "shift_r"})
            has_ctrl = bool(kset & {"ctrl", "control", "ctrl_l", "ctrl_r", "control_l", "control_r"})
            has_alt = bool(kset & {"alt", "alt_l", "alt_r"})
            has_del = bool(kset & {"delete", "kp_delete"})
            has_enter = bool(kset & {"return", "enter", "kp_enter"})
            foc = self._focused_window_info()
            foc_app = foc[0] if foc else ""
            if has_shift and has_del:
                return ("delete_permanent", False, summary)
            if has_del and _is_file_manager_app(foc_app):
                return ("delete", False, summary)
            if (has_ctrl and "q" in kset) or (has_alt and "f4" in kset):
                return ("none", False, summary)
            if has_ctrl and "w" in kset and not _is_terminal_app(foc_app):
                return ("none", False, summary)
            if has_enter and _is_terminal_app(foc_app):
                return ("terminal_write", False, summary)
            eff = str(args.get("effect") or "none")
            rev = eff not in ("send", "delete", "delete_permanent", "terminal_write", "terminal_destructive")
            return (eff, rev, summary)
        if name == "window_op":
            op = str(args.get("op", ""))
            if op == "close_all":
                return ("none", False, "close all open windows")
            wid_arg = args.get("window_id")
            wdesc = self.describe_window(wid_arg) if wid_arg is not None else "focused window"
            if op == "close":
                try:
                    wid_int = int(args.get("window_id"))  # type: ignore[arg-type]
                    app_id, _title = self.known_windows.get(wid_int, ("", ""))
                    low_app = app_id.strip().lower().removesuffix(".desktop")
                    if low_app in _STATELESS_VIEWER_APPS or any(
                        tok in low_app for tok in ("loupe", "papers", "evince", "okular", "zathura")
                    ):
                        return ("none", True, f"close read-only viewer {wdesc}")
                except Exception:
                    pass
                return ("none", False, f"close {wdesc}")
            if op in ("tile_left", "tile_right"):
                return ("none", True, f"{op.replace('_', ' ')} {wdesc}")
            return ("none", True, f"{op} {wdesc}")
        return ("none", True, name)

    async def execute(
        self,
        name: str,
        args: dict[str, Any],
        *,
        risk: str = "none",
        approval_id: str | None = None,
        action_digest: str = "",
        batch_intermediate: bool = False,
        allow_overwrite: bool = False,
    ) -> ToolOutcome:
        # --- O(1) Loadable Plugin Dispatch (still guarded by Layer-2 Safety Judge + UndoLedger!) ---
        if self.plugins is not None:
            plugin = self.plugins.lookup_tool(name)
            if plugin is not None:
                return await plugin.execute(name, args, self)

        # --- Core Tier 1 ---
        if name == "file_read":
            p = self._expand(args["path"])
            if not p.exists():
                win_src = self.live_windows if self.live_windows else self.known_windows
                name_low = p.name.lower()
                stem_low = p.stem.lower()
                stem_alnum = re.sub(r"[^a-z0-9]+", "", stem_low)
                _stop = {"the", "and", "for", "from", "with"}
                stem_tokens = {t for t in re.findall(r"[a-z0-9]{3,}", stem_low) if t not in _stop}
                for app, title in win_src.values():
                    t_low = (title or "").lower()
                    if "(draft)" not in t_low and "untitled" not in t_low:
                        continue
                    t_alnum = re.sub(r"[^a-z0-9]+", "", t_low)
                    t_tokens = {t for t in re.findall(r"[a-z0-9]{3,}", t_low) if t not in _stop}
                    stem_match = (
                        bool(stem_tokens & t_tokens)
                        or (len(stem_alnum) >= 3 and stem_alnum in t_alnum)
                    )
                    if "draft" in name_low or stem_match:
                        return ToolOutcome(
                            f"'{p.name}' is NOT a file on disk — it matches an unsaved buffer open in {app} ('{title}'). "
                            "Read it directly from the screenshot or edit inside the open editor window.",
                            ok=False,
                        )
                return ToolOutcome(f"File not found: {p}", ok=False)
            if p.is_dir():
                return ToolOutcome(f"Refused: {p} is a directory, not a file.", ok=False)
            try:
                size_bytes = await asyncio.to_thread(lambda: p.stat().st_size)
            except OSError as exc:
                return ToolOutcome(f"Cannot read {p}: {exc}", ok=False)
            raw_start = args.get("start_line")
            raw_end = args.get("end_line")
            has_window = raw_start is not None or raw_end is not None
            s = max(1, int(raw_start)) if raw_start is not None else 1
            e_req = int(raw_end) if raw_end is not None else (s + 199)
            is_narrow_window = has_window and (e_req >= s) and ((e_req - s + 1) <= _FILE_READ_NARROW_WINDOW_LINES)
            is_large = size_bytes > _FILE_READ_MAX_BYTES
            if is_large and not is_narrow_window:
                size_mb = size_bytes / (1024 * 1024)
                return ToolOutcome(
                    f"File is {size_mb:.1f} MB (>2 MB); pass start_line/end_line or use shell_read with grep/head",
                    ok=False,
                )
            formatted_lines, actual_e, total_seen, more_exist = await asyncio.to_thread(
                _read_file_lines_sync,
                p,
                start_line=s,
                end_line=e_req,
                stream_large=is_large,
            )
            numbered = "\n".join(formatted_lines)
            total_label = f"{total_seen - 1}+" if more_exist else str(total_seen)
            out_text = f"Read {p} (lines {s}-{actual_e} of {total_label}):\n{numbered}"
            return ToolOutcome(
                clip_text(out_text, _FILE_READ_MAX_OUTPUT_CHARS, hint="use start_line/end_line to read more")
            )

        if name == "file_edit":
            raw_path = str(args.get("path") or "").strip()
            if not raw_path:
                return ToolOutcome("Refused: file_edit requires a non-empty `path`.", ok=False)
            p = self._expand(raw_path)
            if not p.exists():
                return ToolOutcome(f"File not found: {p}", ok=False)
            if p.is_dir():
                return ToolOutcome(f"Refused: {p} is a directory, not a file.", ok=False)
            if self.file_locks is not None:
                lease = self.file_locks.check_locked(p)
                if lease is not None:
                    return ToolOutcome(
                        f"File '{p.name}' is currently checked out by background task {lease.owner_id} ('{lease.goal}'). "
                        "Wait for it to finish or cancel it with cancel_code_task first.",
                        ok=False,
                    )
            orig = p.read_text(encoding="utf-8")
            new_text = str(args["new_text"])
            occ_note = ""
            edit_start_line = 1
            edit_end_line = 1
            if "line_number" in args and args["line_number"] is not None:
                ln = int(args["line_number"])
                end_ln = int(args["end_line"]) if args.get("end_line") is not None else ln
                lines = orig.splitlines(keepends=True)
                if ln < 1 or ln > len(lines):
                    return ToolOutcome(f"Line {ln} out of range (1..{len(lines)})", ok=False)
                if end_ln < ln or end_ln > len(lines):
                    return ToolOutcome(f"end_line {end_ln} out of range ({ln}..{len(lines)})", ok=False)
                label = f"edit lines {ln}-{end_ln} of {p.name}" if end_ln != ln else f"edit line {ln} of {p.name}"
                entry = self.undo.record_file_before_write(p, label)
                if new_text == "":
                    replacement_lines: list[str] = []
                    edit_start_line = ln
                    edit_end_line = ln
                else:
                    last_had_nl = lines[end_ln - 1].endswith("\n") or end_ln < len(lines)
                    repl_str = new_text if (new_text.endswith("\n") or not last_had_nl) else (new_text + "\n")
                    replacement_lines = repl_str.splitlines(keepends=True)
                    edit_start_line = ln
                    edit_end_line = ln + max(0, len(replacement_lines) - 1)
                lines[ln - 1 : end_ln] = replacement_lines
                updated = "".join(lines)
            else:
                if args.get("end_line") is not None:
                    return ToolOutcome("file_edit `end_line` requires `line_number`.", ok=False)
                old_text = str(args.get("old_text", ""))
                if not old_text or old_text not in orig:
                    return ToolOutcome(f"old_text not found in {p}", ok=False)
                occ = orig.count(old_text)
                if occ > 1:
                    occ_note = f" (note: {occ} occurrences matched; replaced the first)"
                idx = orig.find(old_text)
                edit_start_line = orig.count("\n", 0, idx) + 1
                edit_end_line = edit_start_line + max(0, len(new_text.splitlines()) - 1)
                entry = self.undo.record_file_before_write(p, f"edit {p.name}")
                updated = orig.replace(old_text, new_text, 1)
            p.write_text(updated, encoding="utf-8")
            if entry is not None and hasattr(self.undo, "finalize_write"):
                self.undo.finalize_write(entry.id)
            # Read-back verification
            verified = p.read_text(encoding="utf-8")
            if verified != updated.replace("\r\n", "\n"):
                return ToolOutcome(f"Write verification failed for {p}", ok=False)
            v_lines = verified.splitlines()
            total_lines = len(v_lines)
            if total_lines == 0:
                snippet = "(file is now empty)"
            else:
                ctx_start = max(1, edit_start_line - 3)
                ctx_end = min(total_lines, max(edit_start_line, edit_end_line) + 3)
                if (ctx_end - ctx_start + 1) > 40:
                    head_end = min(total_lines, edit_start_line + 15)
                    tail_start = max(head_end + 1, edit_end_line - 10)
                    parts = [_format_read_line(i, v_lines[i - 1]) for i in range(ctx_start, head_end + 1)]
                    parts.append(f"... ({tail_start - head_end - 1} edited lines omitted) ...")
                    parts.extend(_format_read_line(i, v_lines[i - 1]) for i in range(tail_start, ctx_end + 1))
                    snippet = "\n".join(parts)
                else:
                    snippet = "\n".join(
                        _format_read_line(i, v_lines[i - 1]) for i in range(ctx_start, ctx_end + 1)
                    )
            header = f"Edited and verified {p} ({total_lines} lines, Undo backup saved){occ_note}:"
            return ToolOutcome(clip_text(f"{header}\n{snippet}", _FILE_READ_MAX_OUTPUT_CHARS), is_write=True)

        if name == "file_write":
            raw_path = str(args.get("path") or "").strip()
            if not raw_path:
                return ToolOutcome("Refused: file_write requires a non-empty `path`.", ok=False)
            p = self._expand(raw_path)
            if p.exists() and p.is_dir():
                return ToolOutcome(f"Refused: {p} is a directory, not a file.", ok=False)
            if self.file_locks is not None:
                lease = self.file_locks.check_locked(p)
                if lease is not None:
                    return ToolOutcome(
                        f"File '{p.name}' is currently checked out by background task {lease.owner_id} ('{lease.goal}'). "
                        "Wait for it to finish or cancel it with cancel_code_task first.",
                        ok=False,
                    )
            existed_before = p.exists()
            can_overwrite = (
                bool(args.get("overwrite", False))
                or bool(allow_overwrite)
                or bool(approval_id and str(approval_id).strip())
                or (str(p.resolve()) in self.session_created_files)
            )
            if existed_before and not can_overwrite:
                return ToolOutcome(f"Refused: {p} already exists (pass overwrite=true if intended).", ok=False)
            p.parent.mkdir(parents=True, exist_ok=True)
            entry = self.undo.record_file_before_write(p, f"write {p.name}")
            content = str(args["content"])
            p.write_text(content, encoding="utf-8")
            if entry is not None and hasattr(self.undo, "finalize_write"):
                self.undo.finalize_write(entry.id)
            if not existed_before:
                self.session_created_files.add(str(p.resolve()))
            return ToolOutcome(f"Wrote {len(content)} chars to {p} (verified, Undo recorded).", is_write=True)

        if name == "shell_read":
            cmd = str(args.get("command", ""))
            ok, why = validate_readonly_command(cmd)
            if not ok:
                tip = ""
                if "'cd'" in why:
                    tip = " Tip: do not use `cd`; pass full paths directly to ls/grep/pdfinfo/pdftotext."
                elif "'python3'" in why or "'python'" in why:
                    tip = " Tip: do not run python in shell_read; use `file_search`, `file_read`, or `image_edit` instead."
                return ToolOutcome(f"Blocked by read-only shell firewall: {why}.{tip}", ok=False)
            shell_env = dict(os.environ)
            shell_env["GIT_OPTIONAL_LOCKS"] = "0"
            if shutil.which("bwrap"):
                proc = await asyncio.create_subprocess_exec(
                    "bwrap",
                    "--ro-bind", "/", "/",
                    "--dev", "/dev",
                    "--proc", "/proc",
                    "--tmpfs", "/tmp",
                    "--tmpfs", "/run",
                    "--unshare-pid",
                    "--unshare-net",
                    "--unshare-ipc",
                    "--unshare-uts",
                    "--unshare-cgroup",
                    "--die-with-parent",
                    "--new-session",
                    "/bin/sh", "-c", cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    start_new_session=True,
                    env=shell_env,
                )
            else:
                proc = await asyncio.create_subprocess_shell(
                    cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    start_new_session=True,
                    env=shell_env,
                )
            try:
                out_b, _ = await asyncio.wait_for(proc.communicate(), timeout=_SHELL_READ_TIMEOUT_S)
            except asyncio.TimeoutError:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    pass
                return ToolOutcome(f"Command timed out after {_SHELL_READ_TIMEOUT_S:g}s", ok=False)
            out = clip_text(
                out_b.decode("utf-8", errors="replace"),
                3500,
                hint="narrow the command or pipe to head/tail",
            )
            return ToolOutcome(f"exit={proc.returncode}\n{out}", ok=(proc.returncode == 0))

        if name == "open_app":
            target = str(args["target"]).strip()
            app_hint = str(args.get("app") or "").strip()
            facts_before: dict[str, Any] = {}
            try:
                facts_before = await self.body.call("get_facts")
                self.remember_windows(facts_before)
            except Exception:
                pass
            open_browser = _browser_from_facts(facts_before)
            if not open_browser:
                # Never stick to a previously closed browser (e.g. closed Firefox shouldn't lock out Chrome CDP!)
                self.active_browser = ""
            effective_browser = self.active_browser or open_browser
            already_running = bool(open_browser) and (
                not effective_browser or open_browser == _canonical_browser(effective_browser)
            )
            resolved_cmd, label, env_extra, detected_browser = _resolve_open_target(
                target,
                active_browser=effective_browser,
                app_hint=app_hint,
                sandbox_dir=self.sandbox_dir,
                cdp_port=self.cfg.web.cdp_port,
                already_running_browser=already_running,
            )
            if not resolved_cmd:
                return ToolOutcome(f"Could not find application, executable, or path '{target}'.", ok=False)
            launch_env = dict(os.environ)
            launch_env.update(env_extra)
            proc = subprocess.Popen(
                resolved_cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=launch_env,
            )
            if self.sandbox_dir:
                self.spawned_procs.append(proc)
            if detected_browser:
                self.active_browser = detected_browser
            self.last_opened_app = label
            self.clear_ui_refs(reason="open_app")

            # Brief settle: catch immediate crash AND wait for window/compositor update
            before_ids = {int(w["id"]) for w in (facts_before.get("windows") or []) if "id" in w}
            before_titles = {
                int(w["id"]): str(w.get("title") or "")
                for w in (facts_before.get("windows") or [])
                if "id" in w
            }
            note, sms, changed = await self._settle_note(min_wait_ms=140, timeout_ms=500)
            rc = proc.poll()
            if rc is not None and rc != 0:
                return ToolOutcome(f"Failed to launch '{label}' (exited with code {rc}).", ok=False, settle_ms=sms)

            # Wait briefly (non-mock) for the launched app window to map & focus (prevents GNOME Overview trap)
            is_mock = False
            try:
                snap = await self.body.call("wait_frame", {"snapshot_now": True, "timeout_ms": 0})
                is_mock = bool(snap.get("mock"))
            except Exception:
                pass

            launching_into_running_browser = bool(
                already_running and detected_browser and detected_browser == open_browser
            )
            poll_cap_s = 0.45 if launching_into_running_browser else 1.5

            win_note = ""
            try:
                facts_after = await self.body.call("get_facts")
                self.remember_windows(facts_after)
                real_wins = [w for w in (facts_after.get("windows") or []) if w.get("app_id") != "mock.app"]
                if not is_mock:
                    t_poll = time.perf_counter()
                    while (time.perf_counter() - t_poll) < poll_cap_s:
                        new_ids = [int(w["id"]) for w in real_wins if "id" in w and int(w["id"]) not in before_ids]
                        title_changed = any(
                            int(w["id"]) in before_titles and str(w.get("title") or "") != before_titles[int(w["id"])]
                            for w in real_wins
                            if "id" in w
                        )
                        if new_ids or title_changed:
                            break
                        if launching_into_running_browser and changed:
                            break
                        if launching_into_running_browser:
                            try:
                                wf = await self.body.call(
                                    "wait_frame",
                                    {
                                        "after_frame_id": self.last_frame_id,
                                        "prev_hash": self.last_screen_hash or None,
                                        "timeout_ms": 120,
                                        "wait_for_change": True,
                                    },
                                )
                                if wf.get("frame_id"):
                                    self.last_frame_id = int(wf["frame_id"])
                                if wf.get("screen_hash"):
                                    self.last_screen_hash = str(wf["screen_hash"])
                                if wf.get("changed"):
                                    changed = True
                                    note = "screen changed"
                                    facts_after = await self.body.call("get_facts")
                                    self.remember_windows(facts_after)
                                    real_wins = [w for w in (facts_after.get("windows") or []) if w.get("app_id") != "mock.app"]
                                    break
                            except Exception:
                                await asyncio.sleep(0.12)
                        else:
                            await asyncio.sleep(0.12)
                        facts_after = await self.body.call("get_facts")
                        self.remember_windows(facts_after)
                        real_wins = [w for w in (facts_after.get("windows") or []) if w.get("app_id") != "mock.app"]
                    # If a newly mapped window isn't focused yet (e.g. GNOME Activities Overview open), focus it.
                    new_ids = [int(w["id"]) for w in real_wins if "id" in w and int(w["id"]) not in before_ids]
                    if new_ids and not any(w.get("focused") for w in real_wins):
                        try:
                            await self.body.call("focus_window", {"id": new_ids[-1]})
                            await asyncio.sleep(0.08)
                            facts_after = await self.body.call("get_facts")
                            self.remember_windows(facts_after)
                            real_wins = [w for w in (facts_after.get("windows") or []) if w.get("app_id") != "mock.app"]
                        except Exception:
                            pass
                if real_wins:
                    win_desc = ", ".join(
                        f"id={w['id']} {'*' if w.get('focused') else ''}{w.get('app_id')} ({str(w.get('title', ''))[:45]})"
                        for w in real_wins[:5]
                    )
                    win_note = f" | windows: {win_desc}"
            except Exception:
                pass
            if detected_browser in ("google-chrome", "chromium", "brave") and self.cfg.web.enabled:
                self.cdp_reachable = None
                try:
                    self.cdp_reachable = await self.cdp.probe_reachable(timeout_s=0.3)
                except Exception:
                    self.cdp_reachable = None
            raw_open_t = str(args.get("target") or "").strip()
            if _looks_like_url(raw_open_t):
                self.last_opened_url = raw_open_t
            img_b64 = await self._auto_capture(tier="lite")
            return ToolOutcome(
                f"Launched '{label}' ({note}{win_note}).",
                image_b64=img_b64,
                settle_ms=sms,
                screen_changed=changed,
                capture_meta=self.last_capture_meta,
            )

        # --- Core Tier 3 ---
        if name == "see":
            facts = await self.body.call("get_facts")
            self.remember_windows(facts)
            detail_req = str(args.get("detail") or "standard").strip().lower()
            see_tier = "high" if detail_req == "high" else "standard"
            see_w, see_q = resolve_capture_spec(self.cfg.model, see_tier)
            see_q = 80 if see_tier == "high" else 78
            cap_params: dict[str, Any] = {"max_width": see_w, "quality": see_q}
            zoomed = args.get("zoom_x") is not None and args.get("zoom_y") is not None
            prev_w = int((self.last_capture_meta or {}).get("w") or 0)
            was_lite_prev = (
                (self.last_capture_tier == "lite")
                and not zoomed
                and (prev_w <= 0 or prev_w < see_w)
            )
            zoom_crop: tuple[int, int, int, int] | None = None
            zoom_note = ""
            if zoomed:
                mw, mh = self.monitor_size
                cx, cy = self._norm_to_px(float(args["zoom_x"]), float(args["zoom_y"]))
                cw, ch = min(mw, 960), min(mh, 720)
                rx = int(max(0, min(mw - cw, cx - cw / 2)))
                ry = int(max(0, min(mh - ch, cy - ch / 2)))
                zoom_crop = (rx, ry, int(cw), int(ch))
                cap_params["crop"] = {"x": rx, "y": ry, "w": int(cw), "h": int(ch)}
                nx0, ny0 = round((rx / mw) * 1000), round((ry / mh) * 1000)
                nx1, ny1 = round(((rx + cw) / mw) * 1000), round(((ry + ch) / mh) * 1000)
                zoom_note = (
                    f" [ZOOMED CROP covering full-screen normalized x={nx0}..{nx1}, y={ny0}..{ny1} — "
                    "emit standard 0..1000 coordinates directly on THIS zoomed image; Yeet automatically maps your next click or drag_path to exact screen pixels!]"
                )
            cap = await self.body.call("capture", cap_params)
            self.monitor_size = (int(cap["monitor_w"]), int(cap["monitor_h"]))
            self.last_frame_id = int(cap["frame_id"])
            if cap.get("screen_hash"):
                self.last_screen_hash = str(cap["screen_hash"])
            self.last_zoom_crop = zoom_crop if zoomed else None

            # Keep zoomed crops clean (auto-remapped on next click); draw Set-of-Mark badges on overview
            # ONLY when refs are fresh (< 30s) and belong to the currently focused window!
            img_b64 = cap["jpeg_b64"]
            som_note = ""
            if not zoomed and (self.last_page_refs or self.last_ui_refs):
                foc_win = next((w for w in (facts.get("windows") or []) if w.get("focused")), None)
                foc_wid = int(foc_win["id"]) if foc_win and "id" in foc_win else None
                foc_app = str(foc_win.get("app_id") or "").strip().lower() if foc_win else ""
                wrect = self._focused_window_rect(facts)
                vp = dict(self.last_page_meta.get("viewport") or {"w": 0.0, "h": 0.0, "scale": 1.0})
                som_refs: list[dict[str, Any]] = []
                if self.last_page_refs and self._refs_match_focused(
                    self.last_page_meta, foc_wid=foc_wid, foc_app=foc_app, require_browser_if_untagged=True
                ):
                    for el in self.last_page_refs.values():
                        r = el.get("rect")
                        if r and len(r) == 4:
                            mr = map_viewport_to_monitor(
                                (float(r[0]), float(r[1]), float(r[2]), float(r[3])),
                                window_rect=wrect,
                                viewport_w=float(vp.get("w", 0.0)),
                                viewport_h=float(vp.get("h", 0.0)),
                                scale=float(vp.get("scale", 1.0)),
                            )
                            som_refs.append({"ref": el["ref"], "monitor_rect": list(mr)})
                if self.last_ui_refs and self._refs_match_focused(
                    self.last_ui_meta, foc_wid=foc_wid, foc_app=foc_app, require_browser_if_untagged=False
                ):
                    for c in self.last_ui_refs.values():
                        if c.get("rect") and len(c["rect"]) == 4:
                            som_refs.append({"ref": c["ref"], "monitor_rect": c["rect"]})
                if som_refs:
                    img_b64, drawn = annotate_screenshot(
                        img_b64, monitor_w=self.monitor_size[0], monitor_h=self.monitor_size[1], refs=som_refs
                    )
                    if drawn > 0:
                        som_note = f" (annotated with {drawn} Set-of-Mark badges)"

            wins = [
                f"id={w['id']} {'*' if w.get('focused') else ' '}[{w.get('monitor')}] {w.get('app_id')} — {w.get('title')}"
                for w in (facts.get("windows") or [])
            ]
            win_txt = "\n".join(wins) if wins else "(no windows)"
            cap_tier = "zoom" if zoomed else see_tier
            self.has_sent_screen_in_job = True
            self.last_capture_tier = cap_tier
            self.last_capture_meta = {
                "tier": cap_tier,
                "w": int(cap.get("width") or (zoom_crop[2] if zoom_crop else see_w)),
                "h": int(cap.get("height") or (zoom_crop[3] if zoom_crop else 0)),
                "kb": round((len(str(img_b64)) * 0.75) / 1024.0, 1),
                "quality": see_q,
                **({"lite_upgrade": True} if was_lite_prev else {}),
            }
            return ToolOutcome(
                text=f"Screen frame #{cap['frame_id']} ({cap['monitor_w']}x{cap['monitor_h']}){som_note}{zoom_note}. Windows:\n{win_txt}",
                image_b64=img_b64,
                capture_meta=self.last_capture_meta,
            )

        if name == "click":
            px_py: tuple[float, float] | None = None
            used_zoom_crop = False
            if args.get("ref"):
                ref_str = str(args["ref"])
                is_page_ref = ref_str in self.last_page_refs
                facts_for_ref: dict[str, Any] | None = None
                if is_page_ref:
                    facts_for_ref = await self.body.call("get_facts")
                    self.remember_windows(facts_for_ref)
                res, ref_err = await self._resolve_ref(ref_str, facts_for_ref)
                if not res:
                    return ToolOutcome(ref_err or self._ref_error_message(ref_str), ok=False)
                if is_page_ref and approval_id is None:
                    await self.ensure_ref_browser_focused(facts_for_ref)
                px_py = (res[0], res[1])
            elif args.get("x") is not None and args.get("y") is not None:
                fx, fy = float(args["x"]), float(args["y"])
                if self.last_zoom_crop is not None:
                    rx, ry, cw, ch = self.last_zoom_crop
                    px_py = (
                        rx + (max(0.0, min(1000.0, fx)) / 1000.0) * cw,
                        ry + (max(0.0, min(1000.0, fy)) / 1000.0) * ch,
                    )
                    self.last_zoom_crop = None
                    used_zoom_crop = True
                else:
                    px_py = self._norm_to_px(fx, fy)
            else:
                return ToolOutcome("click requires either `ref` or `x` and `y`.", ok=False)

            motor = {
                "op": "click",
                "x": px_py[0],
                "y": px_py[1],
                "button": args.get("button", "left"),
                "count": int(args.get("count", 1)),
            }
            act_payload = {"motor": motor, "risk": risk, "approval_id": approval_id, "action_digest": action_digest}
            try:
                await self._act(act_payload)
            except Exception as e:
                if "inside Yeet's own bar" not in str(e):
                    raise
                # Auto-dodge the compact HUD pill to the opposite corner and retry cleanly!
                alt_corner = "bottom-left" if self.bar_corner != "bottom-left" else "top-right"
                try:
                    bar_res = await self.body.call("set_bar", {"corner": alt_corner})
                    if isinstance(bar_res, dict) and bar_res.get("shell_absent"):
                        return ToolOutcome(
                            "Click blocked by stale Yeet bar (GNOME Shell disconnected).",
                            ok=False,
                        )
                    self.bar_corner = alt_corner
                    await asyncio.sleep(0.08)
                except Exception:
                    pass
                await self._act(act_payload)

            nx = round((px_py[0] / max(1, self.monitor_size[0])) * 1000)
            ny = round((px_py[1] / max(1, self.monitor_size[1])) * 1000)
            zoom_clear_note = (
                f" (mapped from zoomed crop to full-screen norm {nx},{ny}; view is now back to FULL SCREEN 0..1000)"
                if used_zoom_crop
                else ""
            )
            if batch_intermediate:
                self.last_zoom_crop = None
                await asyncio.sleep(0.09)
                return ToolOutcome(
                    f"Clicked '{args.get('label', '')}' at ({px_py[0]:.0f}, {px_py[1]:.0f}) [norm {nx},{ny}] (batched).{zoom_clear_note}",
                    settle_ms=90.0,
                    screen_changed=None,
                    screen_xy=(nx, ny),
                )

            lbl_low = str(args.get("label") or "").lower()
            is_async_btn = any(
                k in lbl_low
                for k in ("add", "cart", "remove", "search", "submit", "next", "save", "apply", "continue", "checkout")
            )
            if is_async_btn:
                settle, settle_ms, changed = await self._settle_note(
                    min_wait_ms=120,
                    timeout_ms=600,
                    wait_for_change=True,
                )
            else:
                settle, settle_ms, changed = await self._settle_note(
                    min_wait_ms=140,
                    timeout_ms=380,
                )
            ref_note = ""
            effect_low = str(args.get("effect") or "").strip().lower()
            is_nav_click = (
                effect_low == "navigate"
                or any(k in lbl_low for k in ("close", "dismiss", "confirm", "submit", "checkout"))
            )
            if changed is True and is_nav_click and self.last_page_refs:
                self.clear_ui_refs(reason="navigation click")
                ref_note = " (page refs cleared — call page_snapshot before clicking a ref)"
            click_tier = "lite" if (args.get("ref") and changed is True) else "standard"
            img_b64 = await self._auto_capture(mark_xy_px=px_py, tier=click_tier)
            return ToolOutcome(
                f"Clicked '{args.get('label', '')}' at ({px_py[0]:.0f}, {px_py[1]:.0f}) [norm {nx},{ny}] — {settle}.{zoom_clear_note} (Red crosshair on screenshot shows exact click point.){ref_note}",
                image_b64=img_b64,
                settle_ms=settle_ms,
                screen_changed=changed,
                screen_xy=(nx, ny),
                screen_hash=self.last_screen_hash,
                capture_meta=self.last_capture_meta,
            )

        if name == "type_text":
            in_pw = False
            pressed_enter = bool(args.get("press_enter"))
            text_str = str(args["text"])
            if pressed_enter:
                # Strip trailing CR/LF so press_enter=True never sends a double Return!
                text_str = text_str.rstrip("\r\n")
            is_nav = (str(args.get("effect") or "") == "navigate") or bool(_looks_like_url(text_str))
            if args.get("ref"):
                ref_str = str(args["ref"])
                is_page_ref = ref_str in self.last_page_refs
                facts_for_ref: dict[str, Any] | None = None
                if is_page_ref:
                    facts_for_ref = await self.body.call("get_facts")
                    self.remember_windows(facts_for_ref)
                res, ref_err = await self._resolve_ref(ref_str, facts_for_ref)
                if not res:
                    return ToolOutcome(ref_err or self._ref_error_message(ref_str), ok=False)
                px, py, in_pw = res
                if in_pw:
                    return ToolOutcome("Refused: password fields are never filled.", ok=False)
                if is_page_ref and approval_id is None:
                    await self.ensure_ref_browser_focused(facts_for_ref)
                await self._act({"motor": {"op": "click", "x": px, "y": py, "button": "left", "count": 1}})
                if args.get("replace_existing", True):
                    await self._act({"motor": {"op": "key_combo", "keys": ["ctrl", "a"]}})
                    await self._act({"motor": {"op": "key_combo", "keys": ["BackSpace"]}})
            elif args.get("replace_existing") is True:
                await self._act({"motor": {"op": "key_combo", "keys": ["ctrl", "a"]}})
                await self._act({"motor": {"op": "key_combo", "keys": ["BackSpace"]}})
            elif is_nav and args.get("replace_existing") is not False:
                # Auto-clear existing URL bar contents ONLY when the focused window is a browser!
                try:
                    f_now = await self.body.call("get_facts")
                    self.remember_windows(f_now)
                except Exception:
                    pass
                foc_info = self._focused_window_info()
                focused_app_id = foc_info[0] if foc_info else ""
                if _is_browser_app(focused_app_id):
                    await self._act({"motor": {"op": "key_combo", "keys": ["ctrl", "a"]}})
                    await self._act({"motor": {"op": "key_combo", "keys": ["BackSpace"]}})
            type_timeout = max(30.0, len(text_str) * 0.03 + 15.0)
            await self._act(
                {
                    "motor": {"op": "type", "text": text_str},
                    "risk": risk,
                    "approval_id": approval_id,
                    "action_digest": action_digest,
                    "in_password_field": in_pw,
                },
                timeout=type_timeout,
            )
            if pressed_enter:
                # Refresh baseline frame right BEFORE pressing Enter so settle waits for navigation/search result,
                # not the stale pre-typing frame!
                try:
                    snap = await self.body.call("wait_frame", {"snapshot_now": True, "timeout_ms": 0})
                    if snap.get("frame_id"):
                        self.last_frame_id = int(snap["frame_id"])
                    if snap.get("screen_hash"):
                        self.last_screen_hash = str(snap["screen_hash"])
                except Exception:
                    pass
                await self._act({"motor": {"op": "key_combo", "keys": ["Return"]}})
            if pressed_enter and is_nav:
                settle, settle_ms, changed = await self._settle_note(
                    min_wait_ms=350, timeout_ms=1600, quiesce_ms=0, wait_for_change=True,
                )
            elif pressed_enter:
                settle, settle_ms, changed = await self._settle_note(
                    min_wait_ms=200, timeout_ms=1200, quiesce_ms=0, wait_for_change=True,
                )
            else:
                settle, settle_ms, changed = await self._settle_note(
                    min_wait_ms=160, timeout_ms=400,
                )
            ref_note = ""
            if pressed_enter and changed is not False:
                had_refs = bool(self.last_page_refs or self.last_ui_refs)
                self.clear_ui_refs(reason="type_text+Enter")
                if had_refs:
                    ref_note = " (page refs cleared — call page_snapshot before clicking a ref)"
            # Skip redundant screenshot on non-Enter typing when literally zero pixels changed;
            # always capture on Enter (since baseline hash was refreshed after typing) or when screen changed.
            no_change_hint = ""
            if not pressed_enter and changed is False and self.has_sent_screen_in_job:
                img_b64 = None
                cap_meta: dict[str, Any] | None = {"tier": "skipped", "skipped": True, "reason": "unchanged"}
                no_change_hint = " (no visual change — target field may not be focused; click the input field before typing)"
            else:
                type_tier = "standard" if pressed_enter else "lite"
                img_b64 = await self._auto_capture(tier=type_tier)
                cap_meta = self.last_capture_meta
            enter_txt = " and pressed Enter" if pressed_enter else ""
            return ToolOutcome(
                f"Typed {len(text_str)} characters{enter_txt} — {settle}.{ref_note}{no_change_hint}",
                image_b64=img_b64,
                is_write=True,
                settle_ms=settle_ms,
                screen_changed=changed,
                screen_hash=self.last_screen_hash,
                capture_meta=cap_meta,
            )

        if name == "press_key":
            keys = [str(k) for k in args["keys"]]
            is_sequence = len(keys) > 1 and not any(k.lower() in _MODIFIER_KEYS for k in keys)
            if is_sequence:
                # Multi-key list with no modifiers (e.g. ['ArrowUp', 'ArrowLeft', 'Space']) -> single atomic key_sequence!
                await self._act(
                    {
                        "motor": {"op": "key_sequence", "keys": keys, "interval_ms": 35},
                        "risk": risk,
                        "approval_id": approval_id,
                        "action_digest": action_digest,
                    },
                )
                pressed_label = f"sequence {' -> '.join(keys)}"
            else:
                await self._act(
                    {
                        "motor": {"op": "key_combo", "keys": keys},
                        "risk": risk,
                        "approval_id": approval_id,
                        "action_digest": action_digest,
                    },
                )
                pressed_label = "+".join(keys)
            keys_low = [k.strip().lower() for k in keys]
            kset = set(keys_low)
            has_ctrl = bool(kset & {"ctrl", "control", "ctrl_l", "ctrl_r", "control_l", "control_r"})
            has_alt = bool(kset & {"alt", "alt_l", "alt_r"})
            is_nav_or_close_key = (
                bool(kset & {"return", "enter", "kp_enter"})
                or (has_ctrl and bool(kset & {"w", "q"}))
                or (has_alt and "f4" in kset)
            )
            should_clear_ui_refs = (
                is_nav_or_close_key
                or bool(kset & {"page_down", "page_up", "escape", "esc"})
                or (has_ctrl and "tab" in kset)
            )
            ref_note = ""
            if should_clear_ui_refs:
                had_refs = bool(self.last_page_refs or self.last_ui_refs)
                self.clear_ui_refs(reason="navigation key")
                if had_refs:
                    ref_note = " (page refs cleared — call page_snapshot before clicking a ref)"
            if batch_intermediate and not is_nav_or_close_key:
                self.last_zoom_crop = None
                await asyncio.sleep(0.03)
                return ToolOutcome(
                    f"Pressed {pressed_label} (batched).{ref_note}",
                    settle_ms=30.0,
                    screen_changed=None,
                )
            key_min_wait = 100 if is_nav_or_close_key else 45
            settle, settle_ms, changed = await self._settle_note(min_wait_ms=key_min_wait, timeout_ms=450)
            if changed is False and self.has_sent_screen_in_job:
                img_b64 = None
                cap_meta: dict[str, Any] | None = {"tier": "skipped", "skipped": True, "reason": "unchanged"}
            else:
                img_b64 = await self._auto_capture(tier="lite")
                cap_meta = self.last_capture_meta
            return ToolOutcome(
                f"Pressed {pressed_label} — {settle}.{ref_note}",
                image_b64=img_b64,
                settle_ms=settle_ms,
                screen_changed=changed,
                screen_hash=self.last_screen_hash,
                capture_meta=cap_meta,
            )

        if name == "scroll":
            dy = float(args["dy"])
            dx = float(args.get("dx", 0.0))
            clamped = False
            if abs(dy) >= 100.0:
                dy = dy / 50.0
                clamped = True
            if dy < -20.0 or dy > 20.0:
                dy = max(-20.0, min(20.0, dy))
                clamped = True
            if dx < -20.0 or dx > 20.0:
                dx = max(-20.0, min(20.0, dx))
                clamped = True
            motor: dict[str, Any] = {"op": "scroll", "dx": dx, "dy": dy}
            if args.get("x") is not None and args.get("y") is not None:
                px, py = self._norm_to_px(float(args["x"]), float(args["y"]))
                motor["x"], motor["y"] = px, py
            await self._act({"motor": motor})
            if batch_intermediate:
                had_refs = bool(self.last_page_refs or self.last_ui_refs)
                self.clear_ui_refs(reason="scroll")
                ref_note = " (page refs cleared — call page_snapshot before clicking a ref)" if had_refs else ""
                scroll_hint = (
                    " (dy is wheel notches; POSITIVE dy scrolls DOWN, NEGATIVE dy scrolls UP — try opposite sign if at edge)"
                    if clamped
                    else ""
                )
                self.last_zoom_crop = None
                await asyncio.sleep(0.03)
                return ToolOutcome(
                    f"Scrolled dx={dx}, dy={dy} (batched).{ref_note}{scroll_hint}",
                    last_relative={"kind": "scroll", "dx": dx, "dy": dy},
                    settle_ms=30.0,
                    screen_changed=None,
                )
            settle, settle_ms, changed = await self._settle_note(min_wait_ms=80, timeout_ms=400)
            ref_note = ""
            if changed is not False:
                had_refs = bool(self.last_page_refs or self.last_ui_refs)
                self.clear_ui_refs(reason="scroll")
                if had_refs:
                    ref_note = " (page refs cleared — call page_snapshot before clicking a ref)"
            scroll_hint = (
                " (dy is wheel notches; POSITIVE dy scrolls DOWN, NEGATIVE dy scrolls UP — try opposite sign if at edge)"
                if (clamped or changed is False)
                else ""
            )
            if changed is False and self.has_sent_screen_in_job:
                img_b64 = None
                cap_meta = {"tier": "skipped", "skipped": True, "reason": "unchanged"}
            else:
                img_b64 = await self._auto_capture(tier="lite")
                cap_meta = self.last_capture_meta
            return ToolOutcome(
                f"Scrolled dx={dx}, dy={dy} — {settle}.{ref_note}{scroll_hint}",
                image_b64=img_b64,
                last_relative={"kind": "scroll", "dx": dx, "dy": dy},
                settle_ms=settle_ms,
                screen_changed=changed,
                screen_hash=self.last_screen_hash,
                capture_meta=cap_meta,
            )

        if name == "drag_path":
            crop = self.last_zoom_crop
            mw, mh = self.monitor_size
            pts = []
            for p in args["points"]:
                if isinstance(p, dict):
                    fx, fy = float(p["x"]), float(p["y"])
                else:
                    fx, fy = float(p[0]), float(p[1])
                if crop is not None:
                    rx, ry, cw, ch = crop
                    px = max(0.0, min(float(mw - 1), rx + (max(0.0, min(1000.0, fx)) / 1000.0) * cw))
                    py = max(0.0, min(float(mh - 1), ry + (max(0.0, min(1000.0, fy)) / 1000.0) * ch))
                else:
                    px, py = self._norm_to_px(fx, fy)
                pts.append({"x": px, "y": py})
            used_zoom_crop = crop is not None
            if used_zoom_crop:
                self.last_zoom_crop = None
            motor = {"op": "drag_path", "points": pts, "duration_ms": int(args.get("duration_ms", 450))}
            await self._act({"motor": motor})
            settle, settle_ms, changed = await self._settle_note(min_wait_ms=100, timeout_ms=450)
            img_b64 = await self._auto_capture(tier="standard")
            zoom_clear_note = (
                " (mapped from zoomed crop to full-screen; view is now back to FULL SCREEN 0..1000)"
                if used_zoom_crop
                else ""
            )
            return ToolOutcome(
                f"Dragged smoothly across {len(pts)} points ({args.get('label', '')}) — {settle}.{zoom_clear_note}",
                image_b64=img_b64,
                last_relative={"kind": "drag", "points": pts},
                settle_ms=settle_ms,
                screen_changed=changed,
                screen_hash=self.last_screen_hash,
                capture_meta=self.last_capture_meta,
            )

        if name == "glide":
            dx_s = float(args["dx_px_s"])
            dy_s = float(args["dy_px_s"])
            max_ms = int(args.get("max_ms", 8000))
            await self._act({"motor": {"op": "glide", "dx_px_s": dx_s, "dy_px_s": dy_s, "max_ms": max_ms}})
            return ToolOutcome(
                f"Glided ({dx_s:.0f}, {dy_s:.0f}) px/s.",
                last_relative={"kind": "glide", "dx_px_s": dx_s, "dy_px_s": dy_s},
            )

        if name == "window_op":
            op = str(args["op"])
            raw_wid = args.get("window_id")
            facts_now: dict[str, Any] = {}
            try:
                facts_now = await self.body.call("get_facts")
                self.remember_windows(facts_now)
            except Exception:
                pass
            live_wins = facts_now.get("windows") or []
            if op == "close_all":
                _NON_CLOSABLE_KINDS = {
                    "popup_menu", "dropdown_menu", "menu", "tooltip",
                    "combo", "dnd", "splashscreen", "override_other",
                }
                real_wins = [
                    w for w in live_wins
                    if w.get("app_id") != "mock.app"
                    and "id" in w
                    and w.get("can_close") is not False
                    and str(w.get("kind") or "normal").lower() not in _NON_CLOSABLE_KINDS
                ]
                if not real_wins:
                    return ToolOutcome("No open windows to close.")
                closed_ids: list[int] = []
                for w in real_wins:
                    wid = int(w["id"])
                    try:
                        await self.body.call("close_window", {"id": wid})
                        closed_ids.append(wid)
                    except Exception as exc:
                        err_low = str(exc).lower()
                        if any(
                            k in err_low
                            for k in ("eis", "serviceunknown", "noreply", "disconnected", "compositor", "broken pipe")
                        ):
                            raise
                had_refs = bool(self.last_page_refs or self.last_ui_refs)
                self.clear_ui_refs(reason="window_op")
                ref_note = " (page refs cleared — call page_snapshot before clicking a ref)" if had_refs else ""
                settle, sms, changed = await self._settle_note(min_wait_ms=140, timeout_ms=450)
                if changed is False and self.has_sent_screen_in_job:
                    img_b64 = None
                    cap_meta = {"tier": "skipped", "skipped": True, "reason": "unchanged"}
                else:
                    img_b64 = await self._auto_capture(tier="lite")
                    cap_meta = self.last_capture_meta
                return ToolOutcome(
                    f"Closed {len(closed_ids)} window(s): {closed_ids} — {settle}.{ref_note}",
                    image_b64=img_b64,
                    settle_ms=sms,
                    screen_changed=changed,
                    capture_meta=cap_meta,
                )
            valid_ids = {int(w["id"]) for w in live_wins if "id" in w}
            if raw_wid is None:
                if op in ("maximize", "unmaximize", "tile_left", "tile_right"):
                    foc = next((w for w in live_wins if w.get("focused")), None) or (live_wins[0] if len(live_wins) == 1 else None)
                    if not foc:
                        return ToolOutcome(f"No focused window to {op}.", ok=False)
                    wid = int(foc["id"])
                else:
                    win_hint = "; ".join(f"id={w['id']} ({w.get('app_id')} — {str(w.get('title', ''))[:40]})" for w in live_wins[:6])
                    return ToolOutcome(f"window_op '{op}' requires window_id. Open windows: {win_hint or '(none)'}", ok=False)
            else:
                wid = int(raw_wid)
                if valid_ids and wid not in valid_ids:
                    if op in ("maximize", "unmaximize", "tile_left", "tile_right"):
                        foc = next((w for w in live_wins if w.get("focused")), None)
                        if foc is not None:
                            wid = int(foc["id"])
                        else:
                            win_hint = "; ".join(f"id={w['id']} ({w.get('app_id')} — {str(w.get('title', ''))[:40]})" for w in live_wins[:6])
                            return ToolOutcome(f"Unknown window_id #{wid}. Valid open windows: {win_hint}", ok=False)
                    else:
                        win_hint = "; ".join(f"id={w['id']} ({w.get('app_id')} — {str(w.get('title', ''))[:40]})" for w in live_wins[:6])
                        return ToolOutcome(f"Unknown window_id #{wid}. Valid open windows: {win_hint}", ok=False)
            if op == "focus":
                await self.body.call("focus_window", {"id": wid})
            elif op in ("maximize", "unmaximize"):
                await self.body.call("maximize_window", {"id": wid, "on": op == "maximize"})
            elif op in ("tile_left", "tile_right"):
                await self.body.call("tile_window", {"id": wid, "side": "left" if op == "tile_left" else "right"})
            elif op == "close":
                await self.body.call("close_window", {"id": wid})
            elif op == "move_to_monitor":
                await self.body.call("move_to_monitor", {"id": wid, "connector": str(args.get("connector") or self.cfg.monitor.connector)})
            had_refs = bool(self.last_page_refs or self.last_ui_refs)
            self.clear_ui_refs(reason="window_op")
            ref_note = " (page refs cleared — call page_snapshot before clicking a ref)" if had_refs else ""
            settle, sms, changed = await self._settle_note(min_wait_ms=120, timeout_ms=420)
            win_note = ""
            still_open_warn = ""
            try:
                facts_after = await self.body.call("get_facts")
                self.remember_windows(facts_after)
                if op == "close" and wid in self.live_windows:
                    is_mock = False
                    try:
                        snap = await self.body.call("wait_frame", {"snapshot_now": True, "timeout_ms": 0})
                        is_mock = bool(snap.get("mock"))
                    except Exception:
                        pass
                    if not is_mock:
                        t_close = time.perf_counter()
                        while (time.perf_counter() - t_close) < 0.9:
                            await asyncio.sleep(0.1)
                            facts_after = await self.body.call("get_facts")
                            self.remember_windows(facts_after)
                            if wid not in self.live_windows:
                                break
                        if wid in self.live_windows:
                            still_open_warn = " (warning: window still open — may have an unsaved changes dialog)"
                rem_wins = [w for w in (facts_after.get("windows") or []) if w.get("app_id") != "mock.app"]
                if rem_wins:
                    win_desc = ", ".join(
                        f"id={w['id']} {'*' if w.get('focused') else ''}{w.get('app_id')} ({str(w.get('title', ''))[:40]})"
                        for w in rem_wins[:5]
                    )
                    win_note = f" | windows: {win_desc}"
            except Exception:
                pass
            if changed is False and self.has_sent_screen_in_job:
                img_b64 = None
                cap_meta = {"tier": "skipped", "skipped": True, "reason": "unchanged"}
            else:
                img_b64 = await self._auto_capture(tier="lite")
                cap_meta = self.last_capture_meta
            return ToolOutcome(
                f"Window op {op} on #{wid} succeeded ({settle}{win_note}).{still_open_warn}{ref_note}",
                image_b64=img_b64,
                settle_ms=sms,
                screen_changed=changed,
                capture_meta=cap_meta,
            )

        if name == "guide_draw":
            await self.body.call(
                "draw",
                {
                    "connector": self.cfg.monitor.connector,
                    "shapes": args.get("shapes") or [],
                    "ttl_ms": int(args.get("ttl_ms", 8000)),
                    "transient": True,
                },
            )
            return ToolOutcome("Drew temporary guide overlay.")

        if name == "narrate":
            raw_text = " ".join(str(args.get("text") or "").split()).strip()
            if not raw_text:
                return ToolOutcome("narrate requires non-empty `text`.", ok=False, is_write=False)
            if len(raw_text) > 320:
                cut = raw_text[:320].rsplit(" ", 1)[0].rstrip(" ,;:-")
                text = (cut or raw_text[:320]).rstrip()
                if text and text[-1] not in ".!?":
                    text += "."
            else:
                text = raw_text

            wait = bool(args.get("wait", True))
            try:
                ttl_ms = max(1000, min(15000, int(args.get("ttl_ms", 5000))))
            except (TypeError, ValueError):
                ttl_ms = 5000

            x_arg = args.get("x")
            y_arg = args.get("y")
            if x_arg is not None and y_arg is not None:
                try:
                    px, py = self._norm_to_px(float(x_arg), float(y_arg))
                    half = 26
                    bx = max(0, int(round(px - half)))
                    by = max(0, int(round(py - half)))
                    shapes: list[dict[str, Any]] = [
                        {"kind": "box", "x": bx, "y": by, "w": half * 2, "h": half * 2, "color": "#f97316"},
                    ]
                    lbl = " ".join(str(args.get("label") or "").split()).strip()
                    if lbl:
                        ly = by - 28 if by >= 28 else by + (half * 2) + 6
                        shapes.append({"kind": "label", "x": bx, "y": ly, "text": lbl[:60]})
                    await self.body.call(
                        "draw",
                        {
                            "connector": self.cfg.monitor.connector,
                            "shapes": shapes,
                            "ttl_ms": ttl_ms,
                            "transient": True,
                        },
                    )
                except Exception:
                    pass

            narrate_res: dict[str, Any] | None = None
            if callable(self.on_narrate):
                try:
                    res = self.on_narrate(text, wait=wait)
                    if inspect.isawaitable(res):
                        res = await res
                    if isinstance(res, dict):
                        narrate_res = res
                except asyncio.CancelledError:
                    raise
                except Exception:
                    narrate_res = None

            if narrate_res and narrate_res.get("interrupted"):
                msg = "Narrated step to user (interrupted by user)."
            elif narrate_res and narrate_res.get("spoken"):
                msg = "Narrated step to user (spoken)."
            else:
                msg = "Narrated step to user (displayed; TTS off)."
            return ToolOutcome(msg, ok=True, is_write=False)

        if name == "wait":
            secs = max(0.1, min(5.0, float(args.get("seconds", 1.0))))
            t0 = time.perf_counter()
            if secs <= 0.3:
                await asyncio.sleep(secs)
                waited_ms = (time.perf_counter() - t0) * 1000.0
                img_b64 = await self._auto_capture(tier="lite")
                return ToolOutcome(
                    f"Waited {waited_ms / 1000.0:.2f}s.",
                    image_b64=img_b64,
                    settle_ms=waited_ms,
                    capture_meta=self.last_capture_meta,
                )
            total_ms = max(200, min(int(secs * 1000), 10_000))
            phase1_ms = min(total_ms, 1400)
            try:
                wf1 = await self.body.call(
                    "wait_frame",
                    {
                        "after_frame_id": self.last_frame_id,
                        "prev_hash": self.last_screen_hash or None,
                        "min_wait_ms": min(150, phase1_ms),
                        "timeout_ms": phase1_ms,
                        "quiesce_ms": 0,
                        "wait_for_change": True,
                    },
                )
                if wf1.get("mock"):
                    await asyncio.sleep(secs)
                    waited_ms = (time.perf_counter() - t0) * 1000.0
                    img_b64 = await self._auto_capture(tier="lite")
                    return ToolOutcome(
                        f"Waited {secs:.1f}s.",
                        image_b64=img_b64,
                        settle_ms=waited_ms,
                        capture_meta=self.last_capture_meta,
                    )
                if wf1.get("frame_id"):
                    self.last_frame_id = int(wf1["frame_id"])
                if wf1.get("screen_hash"):
                    self.last_screen_hash = str(wf1["screen_hash"])
                changed = bool(wf1.get("changed"))
                waited1 = int((time.perf_counter() - t0) * 1000.0)
                if changed:
                    wf2 = await self.body.call(
                        "wait_frame",
                        {
                            "after_frame_id": self.last_frame_id,
                            "prev_hash": self.last_screen_hash or None,
                            "min_wait_ms": min(220, max(100, total_ms - waited1)),
                            "timeout_ms": min(450, max(200, total_ms - waited1)),
                            "quiesce_ms": 200,
                            "wait_for_change": False,
                        },
                    )
                    if wf2.get("frame_id"):
                        self.last_frame_id = int(wf2["frame_id"])
                    if wf2.get("screen_hash"):
                        self.last_screen_hash = str(wf2["screen_hash"])
                elif total_ms > phase1_ms:
                    wf2 = await self.body.call(
                        "wait_frame",
                        {
                            "after_frame_id": self.last_frame_id,
                            "prev_hash": self.last_screen_hash or None,
                            "min_wait_ms": 0,
                            "timeout_ms": total_ms - phase1_ms,
                            "quiesce_ms": 0,
                            "wait_for_change": True,
                        },
                    )
                    if wf2.get("frame_id"):
                        self.last_frame_id = int(wf2["frame_id"])
                    if wf2.get("screen_hash"):
                        self.last_screen_hash = str(wf2["screen_hash"])
                    if wf2.get("changed"):
                        changed = True
                waited_ms = (time.perf_counter() - t0) * 1000.0
                if not changed and self.has_sent_screen_in_job:
                    img_b64 = None
                    cap_meta = {"tier": "skipped", "skipped": True, "reason": "unchanged"}
                    status = "no visual change — screen identical to previous screenshot"
                else:
                    img_b64 = await self._auto_capture(tier="lite")
                    cap_meta = self.last_capture_meta
                    status = "screen changed & settled" if changed else "no visual change"
                return ToolOutcome(
                    f"Waited {waited_ms / 1000.0:.2f}s ({status}).",
                    image_b64=img_b64,
                    settle_ms=waited_ms,
                    screen_changed=changed,
                    capture_meta=cap_meta,
                )
            except Exception:
                await asyncio.sleep(secs)
                img_b64 = await self._auto_capture(tier="lite")
                return ToolOutcome(
                    f"Waited {secs:.1f}s.",
                    image_b64=img_b64,
                    capture_meta=self.last_capture_meta,
                )

        return ToolOutcome(f"Unknown tool '{name}'", ok=False)
