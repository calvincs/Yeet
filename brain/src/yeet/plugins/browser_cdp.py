"""Built-in plugin: `browser_cdp` (read-only Chrome DevTools Protocol `page_snapshot`)."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from yeet.plugin_api import ToolOutcome, ToolPlugin, fn_schema

_BROWSER_TITLE_SUFFIX_RE = re.compile(
    r"(?:\s*[-–—]\s*Profile\s+\d+)?\s*[-–—]\s*"
    r"(?:Google Chrome|Chromium|Brave|Mozilla Firefox|Microsoft Edge|Vivaldi|Epiphany)"
    r"(?:\s*\(Incognito\)|\s*[-–—]\s*Profile\s+\d+)*\s*$",
    re.I,
)
_BROWSER_APP_TOKENS = ("chrome", "chromium", "firefox", "brave", "edge", "vivaldi", "opera", "epiphany")
_IGNORED_BROWSER_TITLES = frozenset({
    "new tab",
    "google chrome",
    "chromium",
    "brave",
    "mozilla firefox",
    "microsoft edge",
    "vivaldi",
    "epiphany",
})


def _is_browser_app_id(app_id: str) -> bool:
    low = (app_id or "").strip().lower()
    return any(tok in low for tok in _BROWSER_APP_TOKENS)


class BrowserCdpPlugin(ToolPlugin):
    name = "browser_cdp"
    description = "Read-only browser DOM introspection via Chrome CDP (`page_snapshot`)"
    builtin = True

    def is_available(self, runtime: Any) -> bool:
        # O(1) check: skip CDP schema/hint when disabled, Firefox is active, no CDP port, or CDP probe failed
        web_cfg = getattr(getattr(runtime, "cfg", None), "web", None)
        if web_cfg is not None and not bool(getattr(web_cfg, "enabled", True)):
            return False
        if getattr(runtime, "active_browser", "") == "firefox":
            return False
        if getattr(runtime, "cdp_reachable", None) is False:
            return False
        cdp_port = getattr(runtime, "cdp_port", None)
        if cdp_port is None:
            if web_cfg is not None and getattr(web_cfg, "cdp_port", None) is not None:
                cfg_port = getattr(web_cfg, "cdp_port", 0)
                if not cfg_port:
                    return False
                cdp_obj = getattr(runtime, "cdp", None)
                cdp_port = getattr(cdp_obj, "port", cfg_port)
            else:
                cdp_obj = getattr(runtime, "cdp", None)
                cdp_port = getattr(cdp_obj, "port", 0)
        return bool(cdp_port)

    def prompt_hint(self) -> str:
        return (
            "Chrome CDP is active! Prefer `page_snapshot` on dense web pages (shopping carts, date pickers, forms) "
            "to click/type exact DOM element refs (`e1`, `e2`, ...) instead of guessing coordinates."
        )

    def schemas(self) -> list[dict[str, Any]]:
        return [
            fn_schema(
                "page_snapshot",
                "Read the active browser web page's numbered interactive controls (e1, e2, ...) and visible text via read-only CDP.",
                {"title_hint": {"type": "string", "description": "Optional substring of tab title or URL"}},
            )
        ]

    def classify_risk(self, name: str, args: dict[str, Any], runtime: Any) -> tuple[str, bool, str]:
        del runtime
        return ("read", True, f"{name}({json.dumps(args)[:80]})")

    async def execute(self, name: str, args: dict[str, Any], runtime: Any) -> ToolOutcome:
        del name
        foc_wid: int | None = None
        foc_app_id = ""
        foc_title = ""
        all_windows: list[dict[str, Any]] = []
        try:
            facts = await runtime.body.call("get_facts")
            if hasattr(runtime, "remember_windows"):
                runtime.remember_windows(facts)
            all_windows = list(facts.get("windows") or [])
            foc = next((w for w in all_windows if w.get("focused")), None)
            if foc:
                if "id" in foc:
                    foc_wid = int(foc["id"])
                foc_app_id = str(foc.get("app_id") or "").strip()
                foc_title = str(foc.get("title") or "").strip()
        except Exception:
            pass

        foc_is_browser = _is_browser_app_id(foc_app_id)
        title_hint = str(args.get("title_hint") or "").strip()
        if not title_hint and foc_title and foc_is_browser:
            cleaned = _BROWSER_TITLE_SUFFIX_RE.sub("", foc_title).strip()
            if cleaned and cleaned.lower() not in _IGNORED_BROWSER_TITLES:
                title_hint = cleaned

        snap = await runtime.cdp.snapshot(title_hint=title_hint)
        if not snap.get("ok"):
            runtime.cdp_reachable = False
            return ToolOutcome(f"CDP unavailable: {snap.get('error')}. Fall back to `see`.", ok=False)
        runtime.cdp_reachable = True

        snap_title = str(snap.get("title") or "").strip()
        meta_wid: int | None = None
        meta_app_id = ""
        meta_title = snap_title
        if foc_is_browser:
            meta_wid = foc_wid
            meta_app_id = foc_app_id
            meta_title = foc_title or snap_title
        else:
            # Focused window is NOT a browser (e.g. GIMP). Match a browser window in facts["windows"]
            # (preferring the snapped page title), or leave window_id=None, app_id="" so Chrome SoM
            # badges can NEVER be drawn onto a non-browser window!
            browser_wins = [w for w in all_windows if _is_browser_app_id(str(w.get("app_id") or ""))]
            matched_win: dict[str, Any] | None = None
            if snap_title and browser_wins:
                st_low = snap_title.lower()
                for w in browser_wins:
                    wt_clean = _BROWSER_TITLE_SUFFIX_RE.sub("", str(w.get("title") or "")).strip().lower()
                    if wt_clean and (st_low in wt_clean or wt_clean in st_low):
                        matched_win = w
                        break
            if matched_win is None and len(browser_wins) == 1:
                matched_win = browser_wins[0]
            if matched_win is not None:
                if "id" in matched_win:
                    meta_wid = int(matched_win["id"])
                meta_app_id = str(matched_win.get("app_id") or "").strip()
                meta_title = str(matched_win.get("title") or "").strip() or snap_title

        runtime.last_page_refs = {el["ref"]: el for el in snap["elements"]}
        runtime.has_page_snapshot_in_job = True
        runtime.last_ui_refs_clear_reason = ""
        runtime.last_page_meta = {
            "ws_url": snap.get("ws_url"),
            "viewport": snap.get("viewport"),
            "url": snap.get("url", ""),
            "window_id": meta_wid,
            "app_id": meta_app_id,
            "title": meta_title,
            "ts": time.monotonic(),
        }
        runtime.last_zoom_crop = None
        elements = snap["elements"]
        total_elements = len(elements)
        lines: list[str] = []
        if not foc_is_browser:
            win_tag = f" #{meta_wid}" if meta_wid is not None else ""
            lines.append(
                f"[NOTE: Browser window{win_tag} is NOT focused (focused: {foc_app_id or 'none'}). "
                "Focus it or click(ref=...) before browser shortcuts like Ctrl+T/Ctrl+L.]"
            )
        lines.extend([f"Page: {snap['title']} ({snap['url']})", "Elements:"])
        for el in elements[:80]:
            v = f" = {el['value']!r}" if el.get("value") else ""
            lines.append(f"  {el['ref']} [{el['role']}] {el['name']}{v}")
        if total_elements > 80:
            lines.append(f"[truncated: showing 80 of {total_elements} interactive elements]")
        if snap.get("text"):
            from yeet.tools import clip_text

            lines.append("\nVisible text:\n" + clip_text(str(snap["text"]), 3500))
        return ToolOutcome("\n".join(lines))


def register() -> ToolPlugin:
    return BrowserCdpPlugin()
