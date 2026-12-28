"""Read-only Chrome DevTools Protocol (CDP) page channel.

Security invariant (strict read-only allowlist):
ONLY methods in ALLOWED_METHODS may be sent. Never allowed:
- Runtime.evaluate / script execution
- Network cookies / storage / response bodies
- Password manager / autofill
- Synthetic CDP input dispatch (all real input goes through Rust yeet-body + libei!)
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any

import httpx
import websockets

ALLOWED_METHODS: frozenset[str] = frozenset({
    "Page.enable",
    "Page.getFrameTree",
    "Page.getLayoutMetrics",
    "DOM.enable",
    "DOM.getDocument",
    "DOM.describeNode",
    "DOM.getContentQuads",
    "DOM.getBoxModel",
    "DOM.scrollIntoViewIfNeeded",
    "Accessibility.enable",
    "Accessibility.getFullAXTree",
})

INTERACTIVE_ROLES: frozenset[str] = frozenset({
    "button", "link", "textbox", "searchbox", "combobox", "listbox",
    "option", "checkbox", "radio", "switch", "tab", "menuitem",
    "menuitemcheckbox", "menuitemradio", "slider", "spinbutton",
})


@dataclass
class PageElem:
    ref: str
    backend_node_id: int
    role: str
    name: str
    value: str = ""
    is_password: bool = False
    x: float | None = None
    y: float | None = None
    w: float | None = None
    h: float | None = None


def map_viewport_to_monitor(
    css_rect: tuple[float, float, float, float],
    *,
    window_rect: dict[str, float],
    viewport_w: float,
    viewport_h: float,
    scale: float = 1.0,
    top_inset: float | None = None,
) -> tuple[float, float, float, float]:
    """Convert a CDP CSS viewport rectangle `(x, y, w, h)` into monitor pixel coordinates.

    Accounts for:
    - Non-fullscreen browser window origin (`window_rect.x`, `window_rect.y`)
    - HiDPI / page zoom scaling (`scale` or `window_rect.w / viewport_w`)
    - Browser top chrome height (tab bar + address bar + bookmarks bar), inferred from
      `window_rect.h - viewport_h * eff_scale` when plausible, else explicit `top_inset` or 88 px.
    """
    wx = float(window_rect.get("x", 0.0))
    wy = float(window_rect.get("y", 0.0))
    ww = float(window_rect.get("w", 0.0))
    wh = float(window_rect.get("h", 0.0))

    eff_scale = scale if scale > 0.1 else 1.0
    if ww > 0 and viewport_w > 0:
        inferred = ww / viewport_w
        scrollbar_gap = ww - (viewport_w * eff_scale)
        is_scrollbar_delta = 0.0 < scrollbar_gap <= 24.0 * eff_scale
        if 0.5 <= inferred <= 4.0 and abs(inferred - eff_scale) > 0.05 and not is_scrollbar_delta:
            eff_scale = inferred

    if top_inset is not None:
        chrome_top = top_inset
    elif wh > 0 and viewport_h > 0:
        delta = wh - (viewport_h * eff_scale)
        chrome_top = delta if 0.0 <= delta <= 320.0 else 88.0 * eff_scale
    else:
        chrome_top = 88.0 * eff_scale

    cx, cy, cw, ch = css_rect
    return (
        wx + cx * eff_scale,
        wy + chrome_top + cy * eff_scale,
        cw * eff_scale,
        ch * eff_scale,
    )


class ReadOnlyCdp:
    """Connects strictly to loopback CDP port and enforces ALLOWED_METHODS on every send."""

    def __init__(self, port: int = 9222) -> None:
        self.port = port
        self._msg_id = 1

    async def probe_reachable(self, timeout_s: float = 0.3) -> bool:
        """Fast loopback HTTP probe to check whether a browser is exposing CDP."""
        url = f"http://127.0.0.1:{self.port}/json/version"
        try:
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                r = await client.get(url)
                return r.status_code == 200
        except Exception:
            return False

    async def list_pages(self) -> list[dict[str, Any]]:
        url = f"http://127.0.0.1:{self.port}/json/list"
        async with httpx.AsyncClient(timeout=0.8) as client:
            r = await client.get(url)
            r.raise_for_status()
            return [t for t in r.json() if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]

    async def _send(self, ws: Any, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if method not in ALLOWED_METHODS:
            raise PermissionError(f"CDP method '{method}' is blocked by the read-only allowlist")
        mid = self._msg_id
        self._msg_id += 1
        await ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        while True:
            raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
            data = json.loads(raw)
            if data.get("id") == mid:
                if "error" in data:
                    raise RuntimeError(f"CDP {method} error: {data['error']}")
                return data.get("result") or {}

    async def _send_batch(
        self,
        ws: Any,
        calls: list[tuple[str, dict[str, Any]]],
        *,
        timeout: float = 2.5,
    ) -> list[dict[str, Any] | None]:
        """Pipeline read-only CDP calls over one WebSocket with a single ws.recv() loop."""
        if not calls:
            return []
        for method, _params in calls:
            if method not in ALLOWED_METHODS:
                raise PermissionError(f"CDP method '{method}' is blocked by the read-only allowlist")

        results: list[dict[str, Any] | None] = [None] * len(calls)
        pending: dict[int, int] = {}
        for idx, (method, params) in enumerate(calls):
            mid = self._msg_id
            self._msg_id += 1
            pending[mid] = idx
            await ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))

        deadline = asyncio.get_running_loop().time() + timeout
        while pending:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                break
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
            except (asyncio.TimeoutError, Exception):
                break
            try:
                data = json.loads(raw)
            except Exception:
                continue
            mid = data.get("id")
            if mid is None or mid not in pending:
                continue
            idx = pending.pop(mid)
            if "error" in data:
                results[idx] = None
            else:
                results[idx] = data.get("result") or {}
        return results

    @staticmethod
    def _pick_page(pages: list[dict[str, Any]], title_hint: str) -> dict[str, Any]:
        if title_hint:
            low = title_hint.lower()
            for p in pages:
                if low in (p.get("title") or "").lower() or low in (p.get("url") or "").lower():
                    return p
        # Prefer real http(s):// or file:// pages over internal chrome://, devtools://, about: tabs
        for p in pages:
            u = (p.get("url") or "").strip().lower()
            if u.startswith(("http://", "https://", "file://")):
                return p
        for p in pages:
            u = (p.get("url") or "").strip().lower()
            if not u.startswith(("chrome://", "devtools://", "about:", "chrome-extension://")):
                return p
        return pages[0]

    async def snapshot(self, title_hint: str = "", max_elems: int = 120) -> dict[str, Any]:
        try:
            pages = await self.list_pages()
        except Exception:
            return {
                "ok": False,
                "error": f"No browser exposing CDP on 127.0.0.1:{self.port}",
            }
        if not pages:
            return {"ok": False, "error": "no open browser page on CDP port"}
        page = self._pick_page(pages, title_hint)

        ws_url = page["webSocketDebuggerUrl"]
        vp_w, vp_h, vp_scale = 0.0, 0.0, 1.0
        async with websockets.connect(ws_url, max_size=16 * 1024 * 1024) as ws:
            await self._send(ws, "Page.enable")
            await self._send(ws, "Accessibility.enable")
            await self._send(ws, "DOM.enable")
            try:
                lm = await self._send(ws, "Page.getLayoutMetrics")
                vv = lm.get("cssVisualViewport") or lm.get("visualViewport") or {}
                vp_w = float(vv.get("clientWidth") or 0.0)
                vp_h = float(vv.get("clientHeight") or 0.0)
                vp_scale = float(vv.get("scale") or 1.0)
            except Exception:
                pass
            ax = await self._send(ws, "Accessibility.getFullAXTree")
            nodes = ax.get("nodes") or []

            primary_elems: list[PageElem] = []
            unnamed_buttons: list[PageElem] = []
            text_lines: list[str] = []
            for node in nodes:
                if node.get("ignored"):
                    continue
                role = str((node.get("role") or {}).get("value") or "").lower()
                name = str((node.get("name") or {}).get("value") or "").strip()
                val_raw = str((node.get("value") or {}).get("value") or "").strip()
                props = {p.get("name"): (p.get("value") or {}).get("value") for p in (node.get("properties") or [])}
                is_pw = role == "password" or bool(props.get("password")) or "password" in name.lower()
                # Privacy invariant: NEVER read password field values!
                val = "<redacted-password>" if is_pw else val_raw[:120]

                if role in ("statictext", "heading", "paragraph") and name and not is_pw:
                    if not text_lines or text_lines[-1] != name:
                        text_lines.append(name)

                bnid = node.get("backendDOMNodeId")
                if role in INTERACTIVE_ROLES and bnid:
                    # Drop unnamed/empty links before applying element cap so named buttons aren't pushed past e80
                    if role == "link" and not name and not val_raw:
                        continue
                    elem = PageElem(
                        ref="",
                        backend_node_id=int(bnid),
                        role=role,
                        name=name[:100],
                        value=val,
                        is_password=is_pw,
                    )
                    # Deprioritize unnamed buttons after named controls rather than dropping them
                    if role == "button" and not name and not val_raw:
                        unnamed_buttons.append(elem)
                    else:
                        primary_elems.append(elem)

            elems = (primary_elems + unnamed_buttons)[:max_elems]
            for idx, el in enumerate(elems, start=1):
                el.ref = f"e{idx}"

            # Resolve bounding boxes for interactive elements in one pipelined batch (best-effort)
            batch_elems = elems[:80]
            quad_calls = [("DOM.getContentQuads", {"backendNodeId": el.backend_node_id}) for el in batch_elems]
            quad_results = await self._send_batch(ws, quad_calls, timeout=2.5)
            for el, qres in zip(batch_elems, quad_results):
                if not qres:
                    continue
                quads = qres.get("quads") or []
                if quads and len(quads[0]) >= 8:
                    q = quads[0]
                    xs = q[0::2]
                    ys = q[1::2]
                    el.x, el.y = min(xs), min(ys)
                    el.w, el.h = max(xs) - el.x, max(ys) - el.y

        return {
            "ok": True,
            "title": page.get("title", ""),
            "url": page.get("url", ""),
            "ws_url": ws_url,
            "viewport": {"w": vp_w, "h": vp_h, "scale": vp_scale},
            "elements": [
                {
                    "ref": e.ref,
                    "backend_node_id": e.backend_node_id,
                    "role": e.role,
                    "name": e.name,
                    "value": e.value,
                    "is_password": e.is_password,
                    "rect": [round(e.x, 1), round(e.y, 1), round(e.w, 1), round(e.h, 1)]
                    if e.x is not None and e.y is not None and e.w is not None and e.h is not None
                    else None,
                }
                for e in elems
            ],
            "text": "\n".join(text_lines)[:8000],
        }

    async def scroll_and_locate(
        self, ws_url: str, backend_node_id: int
    ) -> tuple[tuple[float, float, float, float], dict[str, float]] | dict[str, bool] | None:
        """Scroll a DOM node into view (read-only allowed method) and fetch its live CSS rect + viewport metrics.

        Returns:
        - `((x, y, w, h), vp)` when the node has visible quads.
        - `{"gone": True}` when the node was removed/hidden (empty quads or `-32000` / "Could not find node").
        - `None` on CDP transport/connection failure.
        """
        vp = {"w": 0.0, "h": 0.0, "scale": 1.0}
        try:
            async with websockets.connect(ws_url, max_size=16 * 1024 * 1024) as ws:
                await self._send(ws, "DOM.enable")
                await self._send(ws, "Page.enable")
                try:
                    await self._send(ws, "DOM.scrollIntoViewIfNeeded", {"backendNodeId": backend_node_id})
                except Exception:
                    pass
                try:
                    lm = await self._send(ws, "Page.getLayoutMetrics")
                    vv = lm.get("cssVisualViewport") or lm.get("visualViewport") or {}
                    vp["w"] = float(vv.get("clientWidth") or 0.0)
                    vp["h"] = float(vv.get("clientHeight") or 0.0)
                    vp["scale"] = float(vv.get("scale") or 1.0)
                except Exception:
                    pass
                try:
                    qres = await self._send(ws, "DOM.getContentQuads", {"backendNodeId": backend_node_id})
                except RuntimeError as exc:
                    err_low = str(exc).lower()
                    if "-32000" in err_low or "could not find node" in err_low:
                        return {"gone": True}
                    return None
                quads = qres.get("quads") or []
                if quads and len(quads[0]) >= 8:
                    q = quads[0]
                    xs, ys = q[0::2], q[1::2]
                    return (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)), vp
                return {"gone": True}
        except PermissionError:
            raise
        except Exception:
            return None
