"""Lightweight AT-SPI control reader (via PyGObject gi.repository.Atspi when available).

Gracefully degrades to an empty control list when accessibility is disabled or unavailable.
Never reads values of `password text` controls.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from typing import Any

INTERACTIVE_AT_ROLES: frozenset[str] = frozenset({
    "push button", "toggle button", "check box", "radio button", "menu item",
    "check menu item", "radio menu item", "combo box", "text", "entry",
    "spin button", "slider", "page tab", "link", "list item", "tree item",
    "password text",
})

_SUBPROCESS_SCRIPT = r"""
import json, sys
try:
    import gi
    gi.require_version("Atspi", "2.0")
    from gi.repository import Atspi
except Exception as e:
    print(json.dumps({"ok": False, "controls": [], "reason": f"Atspi unavailable: {e}"}))
    sys.exit(0)
roles = {
    "push button", "toggle button", "check box", "radio button", "menu item",
    "check menu item", "radio menu item", "combo box", "text", "entry",
    "spin button", "slider", "page tab", "link", "list item", "tree item",
    "password text",
}
max_c = int(sys.argv[1]) if len(sys.argv) > 1 else 80
try:
    desktop = Atspi.get_desktop(0)
    if desktop is None:
        print(json.dumps({"ok": False, "controls": [], "reason": "no AT-SPI desktop"}))
        sys.exit(0)
    active_win = None
    active_app = ""
    for i in range(desktop.get_child_count()):
        app = desktop.get_child_at_index(i)
        if not app:
            continue
        for j in range(app.get_child_count()):
            win = app.get_child_at_index(j)
            if not win:
                continue
            st = win.get_state_set()
            if st and st.contains(Atspi.StateType.ACTIVE):
                active_win = win
                active_app = app.get_name() or ""
                break
        if active_win:
            break
    if not active_win:
        print(json.dumps({
            "ok": True,
            "app": "",
            "title": "",
            "controls": [],
            "visited_nodes": 0,
            "truncated": False,
            "truncation_note": "",
        }))
        sys.exit(0)
    controls = []
    queue = [active_win]
    visited = 0
    while queue and len(controls) < max_c and visited < 600:
        node = queue.pop(0)
        visited += 1
        role = (node.get_role_name() or "").lower()
        name = (node.get_name() or "").strip()
        if role in roles:
            is_pw = role == "password text"
            text_val = ""
            if not is_pw and role in ("text", "entry"):
                try:
                    ti = node.get_text_iface()
                    if ti:
                        text_val = ti.get_text(0, min(ti.get_character_count(), 120))
                except Exception:
                    pass
            rect = None
            try:
                ci = node.get_component_iface()
                if ci:
                    ext = ci.get_extents(Atspi.CoordType.SCREEN)
                    if ext.width > 0 and ext.height > 0 and -10000 < ext.x < 100000 and -10000 < ext.y < 100000:
                        rect = [ext.x, ext.y, ext.width, ext.height]
            except Exception:
                pass
            controls.append({
                "ref": f"c{len(controls) + 1}",
                "role": role,
                "name": name[:100],
                "value": "<redacted-password>" if is_pw else text_val,
                "is_password": is_pw,
                "rect": rect,
            })
        for k in range(min(node.get_child_count(), 64)):
            ch = node.get_child_at_index(k)
            if ch:
                queue.append(ch)
    trunc_note = ""
    if queue:
        if len(controls) >= max_c and visited >= 600:
            trunc_note = f"[truncated: stopped at {max_c} controls and 600 nodes]"
        elif len(controls) >= max_c:
            trunc_note = f"[truncated: stopped at {max_c} controls ({visited} nodes visited)]"
        elif visited >= 600:
            trunc_note = f"[truncated: stopped at 600 nodes ({len(controls)} controls found)]"
    print(json.dumps({
        "ok": True,
        "app": active_app,
        "title": active_win.get_name() or "",
        "controls": controls,
        "visited_nodes": visited,
        "truncated": bool(trunc_note),
        "truncation_note": trunc_note,
    }))
except Exception as e:
    print(json.dumps({"ok": False, "controls": [], "reason": str(e)}))
"""


def _read_via_system_python(max_controls: int, *, timeout_s: float = 2.0) -> dict[str, Any]:
    sys_py = "/usr/bin/python3"
    if not os.path.exists(sys_py):
        return {"ok": False, "controls": [], "reason": "Atspi not available (no gi in venv or /usr/bin/python3)"}
    try:
        r = subprocess.run(
            [sys_py, "-c", _SUBPROCESS_SCRIPT, str(max_controls)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if r.returncode == 0 and r.stdout.strip():
            return json.loads(r.stdout.strip().splitlines()[-1])
        return {"ok": False, "controls": [], "reason": (r.stderr or "AT-SPI helper failed").strip()[:160]}
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "controls": [],
            "reason": f"AT-SPI helper timed out after {timeout_s:.1f}s (busy desktop)",
        }
    except Exception as e:
        return {"ok": False, "controls": [], "reason": f"Atspi helper error: {e}"}


async def _read_via_system_python_async(max_controls: int, *, timeout_s: float = 2.0) -> dict[str, Any]:
    sys_py = "/usr/bin/python3"
    if not os.path.exists(sys_py):
        return {"ok": False, "controls": [], "reason": "Atspi not available (no gi in venv or /usr/bin/python3)"}
    proc: asyncio.subprocess.Process | None = None
    try:
        proc = await asyncio.create_subprocess_exec(
            sys_py,
            "-c",
            _SUBPROCESS_SCRIPT,
            str(max_controls),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        out_s = stdout.decode("utf-8", errors="replace").strip()
        err_s = stderr.decode("utf-8", errors="replace").strip()
        if proc.returncode == 0 and out_s:
            return json.loads(out_s.splitlines()[-1])
        return {"ok": False, "controls": [], "reason": (err_s or "AT-SPI helper failed")[:160]}
    except (asyncio.TimeoutError, TimeoutError):
        if proc is not None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            try:
                await proc.wait()
            except Exception:
                pass
        return {
            "ok": False,
            "controls": [],
            "reason": f"AT-SPI helper timed out after {timeout_s:.1f}s (busy desktop)",
        }
    except asyncio.CancelledError:
        if proc is not None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            try:
                await proc.wait()
            except Exception:
                pass
        raise
    except Exception as e:
        return {"ok": False, "controls": [], "reason": f"Atspi helper error: {e}"}


def _read_direct_gi(Atspi: Any, max_controls: int) -> dict[str, Any]:
    try:
        desktop = Atspi.get_desktop(0)
        if desktop is None:
            return {"ok": False, "controls": [], "reason": "no AT-SPI desktop"}

        # Find active window
        active_win = None
        active_app = ""
        for i in range(desktop.get_child_count()):
            app = desktop.get_child_at_index(i)
            if not app:
                continue
            for j in range(app.get_child_count()):
                win = app.get_child_at_index(j)
                if not win:
                    continue
                st = win.get_state_set()
                if st and st.contains(Atspi.StateType.ACTIVE):
                    active_win = win
                    active_app = app.get_name() or ""
                    break
            if active_win:
                break

        if not active_win:
            return _with_summary({
                "ok": True,
                "app": "",
                "title": "",
                "controls": [],
                "visited_nodes": 0,
                "truncated": False,
                "truncation_note": "",
            })

        controls: list[dict[str, Any]] = []
        queue = [active_win]
        visited = 0
        while queue and len(controls) < max_controls and visited < 600:
            node = queue.pop(0)
            visited += 1
            role = (node.get_role_name() or "").lower()
            name = (node.get_name() or "").strip()
            if role in INTERACTIVE_AT_ROLES:
                is_pw = role == "password text"
                text_val = ""
                if not is_pw and role in ("text", "entry"):
                    try:
                        ti = node.get_text_iface()
                        if ti:
                            text_val = ti.get_text(0, min(ti.get_character_count(), 120))
                    except Exception:
                        pass
                rect = None
                try:
                    ci = node.get_component_iface()
                    if ci:
                        ext = ci.get_extents(Atspi.CoordType.SCREEN)
                        if ext.width > 0 and ext.height > 0 and -10000 < ext.x < 100000 and -10000 < ext.y < 100000:
                            rect = [ext.x, ext.y, ext.width, ext.height]
                except Exception:
                    pass
                controls.append({
                    "ref": f"c{len(controls) + 1}",
                    "role": role,
                    "name": name[:100],
                    "value": "<redacted-password>" if is_pw else text_val,
                    "is_password": is_pw,
                    "rect": rect,
                })
            for k in range(min(node.get_child_count(), 64)):
                ch = node.get_child_at_index(k)
                if ch:
                    queue.append(ch)

        trunc_note = ""
        if queue:
            if len(controls) >= max_controls and visited >= 600:
                trunc_note = f"[truncated: stopped at {max_controls} controls and 600 nodes]"
            elif len(controls) >= max_controls:
                trunc_note = f"[truncated: stopped at {max_controls} controls ({visited} nodes visited)]"
            elif visited >= 600:
                trunc_note = f"[truncated: stopped at 600 nodes ({len(controls)} controls found)]"

        return _with_summary({
            "ok": True,
            "app": active_app,
            "title": active_win.get_name() or "",
            "controls": controls,
            "visited_nodes": visited,
            "truncated": bool(trunc_note),
            "truncation_note": trunc_note,
        })
    except Exception as e:
        return {"ok": False, "controls": [], "reason": str(e)}


def format_controls_summary(res: dict[str, Any]) -> str:
    """Format an AT-SPI controls snapshot into a text summary, including any truncation notice."""
    lines = [f"Window: {res.get('app')} — {res.get('title')}", "Controls:"]
    for c in res.get("controls") or []:
        v = f" = {c['value']!r}" if c.get("value") else ""
        lines.append(f"  {c['ref']} [{c['role']}] {c['name']}{v}")
    trunc_note = str(res.get("truncation_note") or "").strip()
    if trunc_note:
        lines.append(trunc_note)
    return "\n".join(lines)


def _with_summary(res: dict[str, Any]) -> dict[str, Any]:
    if res.get("ok"):
        res["summary"] = format_controls_summary(res)
    return res


def read_focused_controls(max_controls: int = 80) -> dict[str, Any]:
    try:
        import gi
        gi.require_version("Atspi", "2.0")
        from gi.repository import Atspi
    except Exception:
        return _with_summary(_read_via_system_python(max_controls))
    return _read_direct_gi(Atspi, max_controls)


async def snapshot_focused_window_async(timeout_s: float = 2.0, max_controls: int = 80) -> dict[str, Any]:
    """Non-blocking AT-SPI focused-window control snapshot with strict timeout and subprocess cleanup."""
    try:
        import gi
        gi.require_version("Atspi", "2.0")
        from gi.repository import Atspi
    except Exception:
        return _with_summary(await _read_via_system_python_async(max_controls, timeout_s=timeout_s))

    try:
        return await asyncio.wait_for(asyncio.to_thread(_read_direct_gi, Atspi, max_controls), timeout=timeout_s)
    except (asyncio.TimeoutError, TimeoutError):
        return {
            "ok": False,
            "controls": [],
            "reason": f"AT-SPI helper timed out after {timeout_s:.1f}s (busy desktop)",
        }
