"""Async OpenAI-compatible VLM client tuned for local and self-hosted OpenAI-compatible servers.

Features:
- Auto-discovers served model id via GET /v1/models when model == "auto".
- Respects shared GPU concurrency limit (asyncio.Semaphore(max_parallel), default 2).
- Uses short keep-alive expiry (<4.5s) to avoid stale-socket errors on servers with 5s idle cutoffs.
- Supports native OpenAI `tools` PLUS raw-token segment recovery fallback if a model emits
  `<|start|>to=<tool><|message|>{...}` or `<atem:invoke ...>`.
- Optional on-demand GPU gateway wake/keepalive when `gateway_url` or `YEET_MODEL_GATEWAY` is configured.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from yeet.config import Config, ModelConfig, infer_model_preset


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ModelTurn:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: str = ""
    finish_reason: str = ""
    model_id: str = ""
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    recovered: bool = False


class ModelClient:
    def __init__(self, cfg: ModelConfig) -> None:
        self.cfg = cfg
        self.base_url = cfg.base_url.rstrip("/")
        self._model_id: str | None = None if cfg.model == "auto" else cfg.model
        self._sem = asyncio.Semaphore(max(1, min(cfg.max_parallel, 4)))
        self._bg_sem = asyncio.Semaphore(max(1, min(cfg.max_parallel, 4) - 1))
        self._last_gateway_keepalive: float = time.monotonic()
        self._keepalive_task: asyncio.Task[None] | None = None
        # Keep-alive below 5s idle cutoffs on reverse proxies / local VLM servers to avoid stale-socket errors.
        limits = httpx.Limits(max_connections=4, max_keepalive_connections=2, keepalive_expiry=4.0)
        timeout = httpx.Timeout(cfg.timeout_s, connect=5.0, pool=10.0)
        self._http = httpx.AsyncClient(timeout=timeout, limits=limits)

    async def close(self) -> None:
        if self._keepalive_task is not None and not self._keepalive_task.done():
            self._keepalive_task.cancel()
            try:
                await self._keepalive_task
            except asyncio.CancelledError:
                pass
        self._keepalive_task = None
        await self._http.aclose()

    async def probe_reachable(self, timeout_s: float = 4.0) -> tuple[bool, str]:
        """Fast bounded HTTP reachability probe on `{base_url}/models`."""
        try:
            r = await self._http.get(f"{self.base_url}/models", timeout=timeout_s)
        except (httpx.ConnectError, httpx.TimeoutException, OSError, httpx.HTTPError) as exc:
            return (False, str(exc))
        if r.status_code in (200, 401, 403, 404, 405):
            if r.status_code == 200 and self._model_id is None:
                try:
                    data = r.json().get("data") or []
                    if data and isinstance(data[0], dict) and data[0].get("id"):
                        self._model_id = str(data[0]["id"])
                        self.cfg.served_model_id = self._model_id
                except Exception:
                    pass
            return (True, "")
        return (False, f"HTTP {r.status_code}")

    async def discover_model(self) -> str:
        if self._model_id:
            return self._model_id
        r = await self._http.get(f"{self.base_url}/models")
        r.raise_for_status()
        data = r.json().get("data") or []
        if not data:
            raise RuntimeError(f"No models listed by {self.base_url}/models")
        self._model_id = str(data[0]["id"])
        self.cfg.served_model_id = self._model_id
        return self._model_id

    @property
    def primary_name(self) -> str:
        return self.cfg.primary or infer_model_preset(self.base_url, custom_presets=self.cfg.custom_presets)

    def routing_summary(self) -> str:
        return self._model_id or self.primary_name

    def _is_qwen4(self, mid: str) -> bool:
        return "qwen4" in mid.lower()

    def _is_glimmer(self, mid: str) -> bool:
        low = mid.lower()
        return "glimmer" in low or "muse" in low

    def _is_nemo(self, mid: str) -> bool:
        return "nemo" in mid.lower()

    def _image_limit(self, mid: str) -> int | None:
        return 2 if self._is_glimmer(mid) else None

    @property
    def max_images_per_prompt(self) -> int | None:
        if (self._model_id and self._is_glimmer(self._model_id)) or self._is_glimmer(self.cfg.primary):
            return 2
        return None

    def _gateway_url(self) -> str:
        env_gw = os.environ.get("YEET_MODEL_GATEWAY", "").strip().rstrip("/")
        if env_gw:
            return env_gw
        cfg_gw = (getattr(self.cfg, "gateway_url", "") or "").strip().rstrip("/")
        if cfg_gw:
            return cfg_gw
        return ""

    async def probe_health(self) -> dict[str, Any]:
        """Probe {root}/health safely (handles empty 200 bodies without JSONDecodeError)."""
        root = re.sub(r"/v1/?$", "", self.base_url)
        try:
            r = await self._http.get(f"{root}/health", timeout=3.0)
            if r.status_code != 200:
                return {"ok": False, "status_code": r.status_code, "error": f"HTTP {r.status_code}"}
            text = r.text.strip()
            if not text:
                return {"ok": True, "engine": "ready"}
            try:
                data = r.json()
            except Exception:
                return {"ok": True, "engine": "ready", "raw": text[:120]}
            if isinstance(data, dict):
                out = dict(data)
                out.setdefault("ok", True)
                return out
            return {"ok": True, "engine": "ready", "raw": str(data)[:120]}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    async def ensure_ready(self, *, on_status: Callable[[str], None] | None = None) -> str:
        """Discover model and wake an on-demand engine if currently sleeping/off, reporting progress."""
        mid = await self.discover_model()
        if self._is_qwen4(mid) or self._gateway_url():
            h = await self.probe_health()
            if h.get("ok") and h.get("engine") not in (None, "ready"):
                if on_status:
                    on_status(
                        f"[model] Waking {mid} (engine={h.get('engine')}, cold start)..."
                    )
                warmup_body = {
                    "model": mid,
                    "messages": [{"role": "user", "content": "OK"}],
                    "max_tokens": 1,
                    "reasoning_effort": "none",
                }
                async with self._sem:
                    r = await self._http.post(
                        f"{self.base_url}/chat/completions",
                        json=warmup_body,
                        timeout=max(float(self.cfg.timeout_s), 180.0),
                    )
                    _raise_for_status_with_body(r)
                if on_status:
                    on_status(f"[model] {mid} ready!")
        return mid

    async def ensure_awake(self) -> bool:
        """If an optional on-demand GPU gateway is configured and idle, wake it via /v1/jobs."""
        gw = self._gateway_url()
        if not gw:
            return True
        try:
            r = await self._http.get(f"{gw}/health", timeout=5.0)
            if r.status_code == 200 and (r.json() or {}).get("engine") == "ready":
                return True
            r2 = await self._http.post(
                f"{gw}/v1/jobs",
                json={"prompt": "OK", "max_tokens": 1, "effort": "none", "caller": "yeet"},
                timeout=20.0,
            )
            jid = (r2.json() or {}).get("id")
            if jid:
                await self._http.get(f"{gw}/v1/jobs/{jid}?wait=120", timeout=130.0)
            self._last_gateway_keepalive = time.monotonic()
            return True
        except Exception:
            return False

    def _schedule_keepalive_gateway(self) -> None:
        """Schedule a single non-blocking gateway keepalive task outside `self._sem`."""
        if not self._gateway_url():
            return
        now = time.monotonic()
        if now - self._last_gateway_keepalive < 420.0:
            return
        if self._keepalive_task is not None and not self._keepalive_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self._maybe_keepalive_gateway())

        def _clear(t: asyncio.Task[None]) -> None:
            if self._keepalive_task is t:
                self._keepalive_task = None
            if not t.cancelled():
                try:
                    t.exception()
                except Exception:
                    pass

        task.add_done_callback(_clear)
        self._keepalive_task = task

    async def _maybe_keepalive_gateway(self) -> None:
        """Reset an optional GPU gateway's idle unload timer while actively in use.

        Only fires once every 7 minutes right after a completed call (scheduled outside
        self._sem via `_keepalive_task` so it never blocks active slots, and never prevents
        the engine from idling out once the user stops sending requests).
        """
        gw = self._gateway_url()
        if not gw:
            return
        now = time.monotonic()
        if now - self._last_gateway_keepalive < 420.0:
            return
        self._last_gateway_keepalive = now
        try:
            r = await self._http.post(
                f"{gw}/v1/jobs",
                json={"prompt": "OK", "max_tokens": 1, "effort": "none", "caller": "yeet-keepalive"},
                timeout=10.0,
            )
            jid = (r.json() or {}).get("id")
            if jid:
                await self._http.get(f"{gw}/v1/jobs/{jid}?wait=15", timeout=20.0)
        except asyncio.CancelledError:
            return
        except Exception:
            pass

    def _apply_model_params(self, body: dict[str, Any], mid: str, eff: str | None) -> None:
        if self._is_qwen4(mid):
            eff_l = (eff or "none").lower().strip()
            if eff_l in ("", "none", "off"):
                q_eff = "none"
            elif eff_l in ("low", "auto", "medium"):
                q_eff = "low"
            elif eff_l in ("xhigh", "max"):
                q_eff = "xhigh"
            else:
                q_eff = "high"
            body["reasoning_effort"] = q_eff
            return

        if self._is_nemo(mid):
            # Vendor NemoChonk (Mistral 5 Nano 95B) sampling + llama.cpp thinking budget
            body["temperature"] = 1.0
            body["top_p"] = 1.0
            body["min_p"] = 0.005
            body["top_k"] = 0
            eff_l = (eff or "none").lower()
            budget_map = {"none": 0, "off": 0, "low": 512, "medium": 1024, "high": 1024, "max": 2048}
            budget = budget_map.get(eff_l, 0)
            tpl_eff = "low" if eff_l in ("none", "off", "low") else ("max" if eff_l == "max" else "high")
            body["chat_template_kwargs"] = {"reasoning_effort": tpl_eff}
            body["thinking_budget_tokens"] = budget
            if budget > 0:
                body["reasoning_budget_message"] = "\n\nTime is up: stop thinking and emit the tool call or answer now.\n"
            return

        # Glimmer / Muse vLLM servers reject reasoning_effort="none"/"minimal"/"off" with HTTP 400
        # (and omitting chat_template_kwargs defaults to higher reasoning), so "low" is its minimum floor.
        if self._is_glimmer(mid) and (eff is None or eff.strip().lower() in ("", "none", "off")):
            eff = "low"
        if eff and eff.strip().lower() != "off":
            body["chat_template_kwargs"] = {"reasoning_effort": eff}

    _RETRYABLE_STATUS: frozenset[int] = frozenset({502, 503, 504})
    _RETRYABLE_EXC: tuple[type[BaseException], ...] = (
        httpx.ConnectError,
        httpx.ConnectTimeout,
        httpx.WriteError,
        httpx.RemoteProtocolError,
    )

    async def _post_with_retry(self, url: str, *, json_body: dict[str, Any]) -> httpx.Response:
        """POST with a single 0.35s-backed-off retry on transient transport/5xx errors.

        NEVER retries on httpx.ReadTimeout (avoids duplicate generation after server-side work).
        Wakes optional configured GPU gateway on httpx.ConnectError.
        """
        for attempt in range(2):
            try:
                r = await self._http.post(url, json=json_body)
            except self._RETRYABLE_EXC as exc:
                if attempt == 0:
                    if isinstance(exc, httpx.ConnectError):
                        await self.ensure_awake()
                    await asyncio.sleep(0.35)
                    continue
                raise
            if r.status_code in self._RETRYABLE_STATUS and attempt == 0:
                await asyncio.sleep(0.35)
                continue
            return r
        raise RuntimeError("unreachable")  # pragma: no cover

    async def chat_tools(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int = 4096,
        reasoning_effort: str | None = None,
        role: str = "auto",
    ) -> ModelTurn:
        del role  # single-model client ignores role hint
        mid = await self.discover_model()
        eff = reasoning_effort or self.cfg.reasoning_effort
        if eff == "auto":
            eff = "low"
        send_msgs = _normalize_messages_for_mistral(messages) if self._is_nemo(mid) else messages
        if (img_lim := self._image_limit(mid)) is not None:
            send_msgs = _cap_messages_images(send_msgs, img_lim)

        body: dict[str, Any] = {
            "model": mid,
            "messages": send_msgs,
            "tools": tools,
            "max_tokens": max_tokens,
        }
        if self._is_glimmer(mid):
            body["logprobs"] = True
        self._apply_model_params(body, mid, eff)

        t0 = time.perf_counter()
        async with self._sem:
            r = await self._post_with_retry(f"{self.base_url}/chat/completions", json_body=body)
            if (
                ("chat_template_kwargs" in body or "reasoning_effort" in body)
                and _should_retry_without_reasoning(r)
            ):
                # Adapt gracefully for servers that reject chat_template_kwargs or reasoning_effort
                body.pop("chat_template_kwargs", None)
                body.pop("thinking_budget_tokens", None)
                body.pop("reasoning_budget_message", None)
                body.pop("reasoning_effort", None)
                r = await self._post_with_retry(f"{self.base_url}/chat/completions", json_body=body)
            _raise_for_status_with_body(r)
            raw = r.json()
            latency_ms = (time.perf_counter() - t0) * 1000.0
        self._schedule_keepalive_gateway()

        choice = raw["choices"][0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        finish = choice.get("finish_reason") or ""
        usage = raw.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        reasoning_tokens = int(
            (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        )

        calls: list[ToolCall] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except Exception:
                args = {"_raw": raw_args}
            calls.append(ToolCall(id=str(tc.get("id") or f"tc-{len(calls)+1}"), name=name, arguments=args))

        recovered_flag = False
        # Fallback 1: recover complete <atem:invoke ...> XML calls leaked into content
        if not calls and content and ("<atem:invoke" in content or "<|start|>" in content):
            recovered = _recover_from_content(content)
            if recovered:
                calls.extend(recovered)
                recovered_flag = True
                content = ""
        # Fallback 2: recover dropped custom segment calls from logprobs if server parser returned empty
        if not calls and not content.strip():
            recovered = _recover_from_logprobs(choice.get("logprobs"))
            if recovered:
                calls.extend(recovered)
                recovered_flag = True

        return ModelTurn(
            content=content,
            tool_calls=calls,
            reasoning=reasoning,
            finish_reason=finish,
            model_id=mid,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            recovered=recovered_flag,
        )

    async def chat_text_meta(
        self,
        *,
        messages: list[dict[str, Any]],
        max_tokens: int = 512,
        reasoning_effort: str | None = None,
        role: str = "fast",
        background: bool = False,
    ) -> tuple[str, str]:
        del role  # single-model client ignores role hint
        mid = await self.discover_model()
        send_msgs = _normalize_messages_for_mistral(messages) if self._is_nemo(mid) else messages
        if (img_lim := self._image_limit(mid)) is not None:
            send_msgs = _cap_messages_images(send_msgs, img_lim)
        eff = (
            "none"
            if (reasoning_effort is None and (self._is_qwen4(mid) or self._is_nemo(mid)))
            else (reasoning_effort or self.cfg.reasoning_effort)
        )
        body: dict[str, Any] = {
            "model": mid,
            "messages": send_msgs,
            "max_tokens": max_tokens,
        }
        self._apply_model_params(body, mid, eff)

        async def _send() -> dict[str, Any]:
            async with self._sem:
                r = await self._post_with_retry(f"{self.base_url}/chat/completions", json_body=body)
                if (
                    ("chat_template_kwargs" in body or "reasoning_effort" in body)
                    and _should_retry_without_reasoning(r)
                ):
                    body.pop("chat_template_kwargs", None)
                    body.pop("thinking_budget_tokens", None)
                    body.pop("reasoning_budget_message", None)
                    body.pop("reasoning_effort", None)
                    r = await self._post_with_retry(f"{self.base_url}/chat/completions", json_body=body)
                _raise_for_status_with_body(r)
                raw = r.json()
                return raw

        if background:
            async with self._bg_sem:
                raw = await _send()
        else:
            raw = await _send()
        self._schedule_keepalive_gateway()

        choice = raw["choices"][0]
        content = str((choice.get("message") or {}).get("content") or "")
        finish_reason = str(choice.get("finish_reason") or "")
        return content, finish_reason

    async def chat_text(
        self,
        *,
        messages: list[dict[str, Any]],
        max_tokens: int = 512,
        reasoning_effort: str | None = None,
        role: str = "fast",
    ) -> str:
        content, _ = await self.chat_text_meta(
            messages=messages,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            role=role,
            background=False,
        )
        return content


def build_model_client(cfg: Config, *, perf: Any = None) -> ModelClient:
    """Construct the active single ModelClient from Config."""
    del perf
    return ModelClient(cfg.model)


def _cap_messages_images(messages: list[dict[str, Any]], max_images: int) -> list[dict[str, Any]]:
    """Return a non-mutating copy of `messages` keeping only the newest `max_images` image_url blocks."""
    limit = max(0, int(max_images))
    locs: list[tuple[int, int]] = []
    for mi, m in enumerate(messages):
        content = m.get("content")
        if isinstance(content, list):
            for pi, part in enumerate(content):
                if isinstance(part, dict) and part.get("type") == "image_url":
                    locs.append((mi, pi))
    if len(locs) <= limit:
        return list(messages)
    drop_set = set(locs[: len(locs) - limit])
    drop_msgs = {mi for mi, _ in drop_set}
    out: list[dict[str, Any]] = []
    for mi, m in enumerate(messages):
        if mi in drop_msgs:
            nm = dict(m)
            nm["content"] = [
                {"type": "text", "text": "[earlier screenshot omitted]"} if (mi, pi) in drop_set else part
                for pi, part in enumerate(m["content"])
            ]
            out.append(nm)
        else:
            out.append(m)
    return out


def _should_retry_without_reasoning(r: httpx.Response) -> bool:
    """True only when HTTP 400 indicates a reasoning/template/parameter rejection (not image/context limits)."""
    if r.status_code != 400:
        return False
    txt = (r.text or "").lower()
    if any(bad in txt for bad in ("image", "context")):
        return False
    return any(k in txt for k in ("reasoning", "chat_template", "extra", "unexpected", "unknown"))


def _raise_for_status_with_body(r: httpx.Response) -> None:
    """Raise httpx.HTTPStatusError with the server's error message or body snippet included."""
    if not r.is_error:
        return
    detail = ""
    try:
        data = r.json()
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict) and err.get("message"):
                detail = str(err["message"])
            elif isinstance(err, str) and err:
                detail = err
            elif data.get("message"):
                detail = str(data["message"])
    except Exception:
        pass
    if not detail:
        detail = (r.text or "").strip()[:300]
    else:
        detail = detail.strip()[:300]
    raise httpx.HTTPStatusError(
        f"{r.status_code} {r.reason_phrase} for {r.request.url}: {detail}",
        request=r.request,
        response=r,
    )


def _merge_user_content(a: Any, b: Any) -> Any:
    """Merge two adjacent `role: user` contents (str or multimodal part lists) without losing images."""
    if isinstance(a, str) and isinstance(b, str):
        return f"{a}\n\n{b}"

    def _as_parts(x: Any) -> list[dict[str, Any]]:
        if isinstance(x, list):
            return list(x)
        return [{"type": "text", "text": str(x)}]

    return _as_parts(a) + _as_parts(b)


def _normalize_messages_for_mistral(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prepare OpenAI messages for Mistral/Nemo Jinja templates:
    1. Normalize all `tool_call_id`s to 9-char alphanumeric (`tc0000001`).
    2. Coalesce any adjacent `role: user` messages (Mistral rejects consecutive user turns with HTTP 400).
    """
    id_map: dict[str, str] = {}

    def _norm(raw_id: str) -> str:
        if raw_id not in id_map:
            # Deterministic 9-char alphanumeric ID so mid-job history compaction NEVER shifts surviving
            # tool_call_ids (preserves NemoChonk's KV cache prefix across turns!).
            id_map[raw_id] = "tc" + hashlib.md5(raw_id.encode("utf-8", errors="ignore")).hexdigest()[:7]
        return id_map[raw_id]

    out: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            nm = dict(m)
            tcs = []
            for tc in m["tool_calls"]:
                ntc = dict(tc)
                ntc["id"] = _norm(str(tc.get("id") or f"call{len(id_map)+1}"))
                tcs.append(ntc)
            nm["tool_calls"] = tcs
            out.append(nm)
        elif role == "tool" and m.get("tool_call_id"):
            nm = dict(m)
            nm["tool_call_id"] = _norm(str(m["tool_call_id"]))
            out.append(nm)
        elif role == "user" and out and out[-1].get("role") == "user":
            merged = dict(out[-1])
            merged["content"] = _merge_user_content(out[-1].get("content", ""), m.get("content", ""))
            out[-1] = merged
        else:
            out.append(m)
    return out


def _recover_from_content(content: str) -> list[ToolCall]:
    """Recover complete `<atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke>` blocks."""
    out: list[ToolCall] = []
    for m in re.finditer(r'<atem:invoke\s+name="([^"]+)">(.*?)</atem:invoke>', content, re.S):
        name = m.group(1).strip()
        inner = m.group(2)
        args: dict[str, Any] = {}
        for pm in re.finditer(r'<atem:parameter\s+name="([^"]+)">(.*?)</atem:parameter>', inner, re.S):
            k = pm.group(1).strip()
            v_raw = pm.group(2)
            # Try JSON decode for bools/numbers/lists/dicts; fall back to raw string
            v_strip = v_raw.strip()
            if v_strip in ("true", "false") or (v_strip[:1] in "[{") or re.fullmatch(r"-?\d+(?:\.\d+)?", v_strip):
                try:
                    args[k] = json.loads(v_strip)
                    continue
                except Exception:
                    pass
            args[k] = v_raw
        if name:
            out.append(ToolCall(id=f"rec-atem-{len(out)+1}", name=name, arguments=args))
    return out


def _recover_from_logprobs(logprobs: dict[str, Any] | None) -> list[ToolCall]:
    """Recover `<|start|>to=<tool><|message|>{...}<|eom|>` segments if vLLM's parser drops them."""
    if not logprobs or not isinstance(logprobs.get("content"), list):
        return []
    text = "".join(str(t.get("token") or "") for t in logprobs["content"])
    out: list[ToolCall] = []
    for m in re.finditer(r"<\|start\|>[^<]*?to=([a-zA-Z0-9_.-]+).*?<\|message\|>(.*?)(?:<\|eom\|>|<\|eot\|>|$)", text, re.S):
        name = m.group(1).strip()
        if name in ("self", "commentary", "user", "analysis"):
            continue
        body = m.group(2).strip()
        try:
            args = json.loads(body)
            if isinstance(args, dict):
                out.append(ToolCall(id=f"rec-{len(out)+1}", name=name, arguments=args))
        except Exception:
            continue
    return out
