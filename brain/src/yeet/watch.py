"""Real-time Visual Reflex Watcher (`watch_until`).

Moves continuous visual monitoring (watching a video for an object/event, waiting for a
download/build/render to complete, monitoring a progress bar or live feed) OUT of the
slow multi-thousand-token agent ReAct loop and into a dedicated tight-loop watcher:

- Captures cropped frames at ~2-3 checks/sec using the fast model (`chat_text`, ~400ms on Glimmer-30B)
- Skips VLM calls automatically when the watched region is static (local 32x18 pixel diff)
- Fires an instant reflex action (`on_match_key` or `on_match_click`) in <20ms the moment the
  condition is detected — BEFORE returning control to the main agent loop
- Immediately interruptible by spoken "stop", bar Stop button, or live mid-task voice guidance
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from PIL import Image

from yeet.perf import PerfLogger

_WATCH_SYSTEM_PROMPT = (
    "You are a fast, strict real-time visual detector watching a live screen or video.\n"
    "Reply ONLY with:\n"
    "  YES <short 2-5 word description of what matched>\n"
    "or:\n"
    "  NO <short 2-5 word description of current scene>\n"
    "Be strict: answer YES ONLY when the requested object/event/state is clearly visible RIGHT NOW "
    "in this frame (do NOT guess from titles, thumbnails, or expectations)."
)

_WATCH_MOTION_SYSTEM_PROMPT = (
    _WATCH_SYSTEM_PROMPT
    + "\nYou are given TWO consecutive frames — BEFORE (earlier) and AFTER (latest) — plus their "
    "measured pixel difference. Answer YES ONLY when the requested motion, animation, visual "
    "change, or cessation of motion is clearly true between BEFORE and AFTER."
)

_MOTION_CONDITION_RE = re.compile(
    r"\b(?:chang\w*|twinkl\w*|puls\w*|mov\w*|animat\w*|tick\w*|blink\w*|spin\w*|flicker\w*|shift\w*|grow\w*|shrink\w*)\b",
    re.I,
)

_TEXT_CONDITION_RE = re.compile(
    r"\b(?:text|word|say|says|saying|read|label|button|number|percent|%|done|complete|completed|finished|finish|"
    r"error|fail\w*|price|title|url|download\w*|install\w*|build\w*|ready|load\w*|message|dialog|popup|banner|toast|status)\b",
    re.I,
)


def is_motion_condition(condition: str) -> bool:
    """True when `condition` asks about temporal motion, animation, or visual change across frames."""
    return bool(_MOTION_CONDITION_RE.search(condition or ""))


def is_text_condition(condition: str) -> bool:
    """True when `condition` likely requires reading small UI text, labels, numbers, or status strings."""
    return bool(_TEXT_CONDITION_RE.search(condition or ""))


@dataclass
class WatchResult:
    matched: bool
    status: str  # "matched" | "timeout" | "stopped" | "interrupted"
    note: str
    elapsed_s: float
    frames_captured: int
    frames_checked: int
    skipped_static: int
    avg_check_ms: float
    reflex_fired: str = ""
    image_b64: str | None = None


def frame_diff_stats(b64_a: str, b64_b: str) -> tuple[float, int]:
    """Return `(mean_abs_diff, max_abs_diff)` on 32x18 grayscale thumbnails (~0.4ms).

    Using both mean and max diff catches tiny moving objects (like a small butterfly
    or progress spinner) while still skipping genuinely static/paused frames.
    """
    if not b64_a or not b64_b:
        return (255.0, 255)
    if b64_a == b64_b:
        return (0.0, 0)
    try:
        im_a = Image.open(io.BytesIO(base64.b64decode(b64_a))).convert("L").resize((32, 18))
        im_b = Image.open(io.BytesIO(base64.b64decode(b64_b))).convert("L").resize((32, 18))
        pa = im_a.tobytes()
        pb = im_b.tobytes()
        if len(pa) != len(pb) or not pa:
            return (255.0, 255)
        diffs = [abs(a - b) for a, b in zip(pa, pb)]
        return (sum(diffs) / float(len(diffs)), max(diffs))
    except Exception:
        return (255.0, 255)


def parse_watch_verdict(reply: str) -> tuple[bool, str]:
    """Parse a concise YES/NO detector reply into `(matched, note)`."""
    raw = (reply or "").strip()
    if not raw:
        return (False, "")
    # Handle JSON fallback just in case a model wraps it
    if raw.startswith("{"):
        try:
            d = json.loads(raw)
            if isinstance(d, dict) and "match" in d:
                v = d["match"]
                note = str(d.get("note") or "").strip()[:100]
                if isinstance(v, bool):
                    return (v, note)
                if isinstance(v, (int, float)):
                    return (bool(v), note)
                if isinstance(v, str):
                    sv = v.strip().lower()
                    if sv in ("true", "yes", "1"):
                        return (True, note)
                    if sv in ("false", "no", "0", ""):
                        return (False, note)
                    return (False, note)
                return (False, note)
        except Exception:
            pass
    first_line = raw.splitlines()[0].strip()
    cleaned = re.sub(r"^[\s*`\"'(-]+", "", first_line)
    m = re.match(r"^(YES|NO)\b[\s,:;—–-]*(.*)$", cleaned, re.I)
    if m:
        is_yes = m.group(1).upper() == "YES"
        note = m.group(2).strip()[:100]
        return (is_yes, note)
    low = cleaned.lower()
    if low.startswith("true"):
        return (True, cleaned[4:].strip()[:100])
    return (False, cleaned[:100])


def _region_to_crop(region: list[Any] | None, monitor_size: tuple[int, int]) -> dict[str, int] | None:
    if not region or len(region) != 4:
        return None
    mw, mh = monitor_size
    if mw <= 0 or mh <= 0:
        return None
    x0, y0, x1, y1 = [float(v) for v in region]
    px0 = int(max(0, min(mw - 2, round((x0 / 1000.0) * mw))))
    py0 = int(max(0, min(mh - 2, round((y0 / 1000.0) * mh))))
    px1 = int(max(px0 + 2, min(mw, round((x1 / 1000.0) * mw))))
    py1 = int(max(py0 + 2, min(mh, round((y1 / 1000.0) * mh))))
    return {"x": px0, "y": py0, "w": px1 - px0, "h": py1 - py0}


async def run_watch_until(
    *,
    body: Any,
    model: Any,
    condition: str,
    monitor_size: tuple[int, int],
    region: list[Any] | None = None,
    on_match_key: list[str] | None = None,
    on_match_click: dict[str, Any] | None = None,
    interval_ms: int = 350,
    timeout_s: float = 120.0,
    confirm_frames: int = 1,
    act_fn: Callable[[dict[str, Any]], Awaitable[Any]],
    should_abort: Callable[[], bool] | None = None,
    perf: PerfLogger | None = None,
    model_cfg: Any = None,
) -> WatchResult:
    """Continuously watch the screen (or cropped region) until `condition` matches or timeout/stop."""
    from yeet.config import MIN_UI_READING_WIDTH, resolve_capture_spec

    interval_s = max(0.15, min(2.0, interval_ms / 1000.0))
    deadline = time.monotonic() + max(0.1, min(600.0, timeout_s))
    t_start = time.monotonic()
    need_hits = max(1, min(3, int(confirm_frames)))

    motion_mode = is_motion_condition(condition)
    crop = _region_to_crop(region, monitor_size)
    watch_tier = "watch_coarse" if (motion_mode or not is_text_condition(condition)) else "watch_text"
    if model_cfg is not None:
        watch_max_w, watch_q = resolve_capture_spec(model_cfg, watch_tier, cropped=bool(crop))
    else:
        watch_max_w = MIN_UI_READING_WIDTH
        watch_q = 70 if watch_tier == "watch_coarse" else 72
    cap_params: dict[str, Any] = {
        "max_width": watch_max_w,
        "quality": watch_q,
    }
    if crop:
        cap_params["crop"] = crop

    frames_captured = 0
    frames_checked = 0
    skipped_static = 0
    check_ms_sum = 0.0
    hits = 0
    last_checked_b64 = ""
    prev_b64 = ""
    changing_frames = 0
    last_checked_was_static = False
    last_b64: str | None = None
    last_note = ""
    last_bar_ts = 0.0

    if perf:
        reg_str = f" region={region}" if region else ""
        perf.info(f"[watch] started: '{condition[:90]}'{reg_str} (timeout={timeout_s:.0f}s, interval={interval_ms}ms)")

    def _emit_end(status: str, note: str, reflex: str = "") -> WatchResult:
        elapsed = time.monotonic() - t_start
        avg_ms = (check_ms_sum / frames_checked) if frames_checked else 0.0
        if perf:
            perf.emit(
                "watch_end",
                console_msg=(
                    f"[watch:{status}] {elapsed:.1f}s ({frames_checked} VLM checks, "
                    f"{skipped_static} static skipped, avg {avg_ms:.0f}ms)"
                    + (f" reflex={reflex}" if reflex else "")
                    + (f" — {note}" if note else "")
                ),
                condition=condition[:160],
                status=status,
                elapsed_ms=round(elapsed * 1000.0, 1),
                frames_captured=frames_captured,
                frames_checked=frames_checked,
                skipped_static=skipped_static,
                avg_check_ms=round(avg_ms, 1),
                reflex=reflex,
                watch_tier=watch_tier,
                watch_max_width=watch_max_w,
            )
        return WatchResult(
            matched=(status == "matched"),
            status=status,
            note=note,
            elapsed_s=elapsed,
            frames_captured=frames_captured,
            frames_checked=frames_checked,
            skipped_static=skipped_static,
            avg_check_ms=avg_ms,
            reflex_fired=reflex,
            image_b64=last_b64,
        )

    while time.monotonic() < deadline:
        # 1. Instant stop / live voice guidance check
        rem = deadline - time.monotonic()
        if rem <= 0:
            break
        try:
            hs = await asyncio.wait_for(body.call("hands_state"), timeout=min(2.0, max(0.05, rem)))
        except asyncio.TimeoutError:
            break
        if hs.get("state") == "stopped":
            return _emit_end("stopped", "Stopped by user while watching.")
        if should_abort and should_abort():
            return _emit_end("interrupted", "Paused watch to follow new live user instruction.")

        tick_t0 = time.monotonic()

        # 2. Capture frame (cropped to video/target region if provided) bounded by remaining deadline
        rem = deadline - time.monotonic()
        if rem <= 0:
            break
        try:
            cap = await asyncio.wait_for(body.call("capture", cap_params), timeout=min(5.0, max(0.05, rem)))
        except asyncio.TimeoutError:
            break
        if time.monotonic() >= deadline:
            break
        b64 = str(cap.get("jpeg_b64") or "")
        if not b64:
            sleep_s = min(interval_s, max(0.0, deadline - time.monotonic()))
            if sleep_s <= 0:
                break
            await asyncio.sleep(sleep_s)
            continue
        frames_captured += 1
        last_b64 = b64

        # 3. For temporal motion/animation conditions, capture a baseline Frame 1 before asking VLM,
        #    and on Frame 2+ compute pixel delta against `prev_b64` and send BOTH BEFORE & AFTER frames.
        mean_d = 0.0
        max_d = 0
        is_static = False
        if motion_mode:
            if not prev_b64:
                prev_b64 = b64
                sleep_s = min(interval_s - (time.monotonic() - tick_t0), deadline - time.monotonic())
                if sleep_s > 0.01:
                    await asyncio.sleep(sleep_s)
                continue
            mean_d, max_d = frame_diff_stats(prev_b64, b64)
            is_static = mean_d < 0.35 and max_d < 10
            if not is_static:
                changing_frames += 1
            elif frames_checked > 0 and last_checked_was_static and hits == 0:
                skipped_static += 1
                now = time.monotonic()
                if now - last_bar_ts >= 1.5:
                    last_bar_ts = now
                    await body.call(
                        "set_bar",
                        {
                            "state": "acting",
                            "progress": f"Watching ({now - t_start:.0f}s · {frames_checked} checks)",
                            "text": f"Watching for: {condition[:95]}",
                        },
                    )
                sleep_s = min(interval_s, max(0.0, deadline - time.monotonic()))
                if sleep_s <= 0:
                    break
                await asyncio.sleep(sleep_s)
                continue
        elif frames_checked > 0 and hits == 0:
            # Skip unchanged frames after Frame #1 ONLY when hits == 0 so static/paused screens
            # waste zero GPU, while 0 < hits < need_hits still runs a timed confirmation re-check!
            mean_d, max_d = frame_diff_stats(last_checked_b64, b64)
            if mean_d < 0.35 and max_d < 10:
                skipped_static += 1
                now = time.monotonic()
                if now - last_bar_ts >= 1.5:
                    last_bar_ts = now
                    await body.call(
                        "set_bar",
                        {
                            "state": "acting",
                            "progress": f"Watching ({now - t_start:.0f}s · {frames_checked} checks)",
                            "text": f"Watching for: {condition[:95]}",
                        },
                    )
                sleep_s = min(interval_s, max(0.0, deadline - time.monotonic()))
                if sleep_s <= 0:
                    break
                await asyncio.sleep(sleep_s)
                continue

        # 4. Fast stateless visual check (always routes to fast Glimmer model in hybrid mode!)
        if motion_mode:
            messages = [
                {"role": "system", "content": _WATCH_MOTION_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"Condition to detect: {condition}\n"
                                f"Measured pixel delta (BEFORE -> AFTER): mean_d={mean_d:.2f}, max_d={max_d}, "
                                f"changing_frames={changing_frames}.\n"
                                "Frame 1 (BEFORE):"
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{prev_b64}"}},
                        {"type": "text", "text": "Frame 2 (AFTER):"},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                },
            ]
        else:
            messages = [
                {"role": "system", "content": _WATCH_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Condition to detect: {condition}"},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                },
            ]
        rem = deadline - time.monotonic()
        if rem <= 0:
            break
        t_vlm = time.perf_counter()
        try:
            try:
                reply = await asyncio.wait_for(
                    model.chat_text(messages=messages, max_tokens=256, reasoning_effort="none"),
                    timeout=max(0.05, rem),
                )
            except TypeError:
                rem2 = deadline - time.monotonic()
                if rem2 <= 0:
                    break
                reply = await asyncio.wait_for(
                    model.chat_text(messages=messages, max_tokens=256),
                    timeout=max(0.05, rem2),
                )
        except asyncio.TimeoutError:
            break
        vlm_ms = (time.perf_counter() - t_vlm) * 1000.0
        frames_checked += 1
        check_ms_sum += vlm_ms
        last_checked_b64 = b64
        if motion_mode:
            prev_b64 = b64
            last_checked_was_static = is_static

        if time.monotonic() >= deadline:
            break

        # Re-check stop/guidance right after VLM call before firing any reflex action
        rem = deadline - time.monotonic()
        if rem <= 0:
            break
        try:
            hs2 = await asyncio.wait_for(body.call("hands_state"), timeout=min(2.0, max(0.05, rem)))
        except asyncio.TimeoutError:
            break
        if hs2.get("state") == "stopped":
            return _emit_end("stopped", "Stopped by user while watching.")
        if should_abort and should_abort():
            return _emit_end("interrupted", "Paused watch to follow new live user instruction.")

        matched, note = parse_watch_verdict(reply)
        last_note = note or last_note
        if matched:
            hits += 1
        else:
            hits = 0

        if hits >= need_hits:
            if time.monotonic() >= deadline:
                break
            reflex_desc = ""
            if on_match_key:
                keys = [str(k) for k in on_match_key]
                await act_fn({"motor": {"op": "key_combo", "keys": keys}})
                reflex_desc = f"key({'+'.join(keys)})"
            elif on_match_click and on_match_click.get("x") is not None and on_match_click.get("y") is not None:
                mw, mh = monitor_size
                px = max(0.0, min(mw - 1.0, (float(on_match_click["x"]) / 1000.0) * mw))
                py = max(0.0, min(mh - 1.0, (float(on_match_click["y"]) / 1000.0) * mh))
                await act_fn({"motor": {"op": "click", "x": px, "y": py, "button": "left", "count": 1}})
                reflex_desc = f"click({on_match_click['x']},{on_match_click['y']})"

            if reflex_desc:
                await asyncio.sleep(0.12)
                try:
                    post_w = resolve_capture_spec(model_cfg, "standard")[0] if model_cfg is not None else 1024
                    full_cap = await body.call("capture", {"max_width": post_w, "quality": 78})
                    if full_cap.get("jpeg_b64"):
                        last_b64 = str(full_cap["jpeg_b64"])
                except Exception:
                    pass
            return _emit_end("matched", note or "Condition matched.", reflex=reflex_desc)

        # 5. Live bar progress update every ~1.5s
        now = time.monotonic()
        if now - last_bar_ts >= 1.5:
            last_bar_ts = now
            seen_hint = f" ({note})" if note else ""
            await body.call(
                "set_bar",
                {
                    "state": "acting",
                    "progress": f"Watching ({now - t_start:.0f}s · {frames_checked} checks)",
                    "text": f"Looking for: {condition[:70]}{seen_hint}"[:115],
                },
            )

        # Pace to interval_s (if VLM already took >= interval_s, immediately grab the next frame!)
        rem = min(interval_s - (time.monotonic() - tick_t0), deadline - time.monotonic())
        if rem > 0.01:
            await asyncio.sleep(rem)

    return _emit_end("timeout", f"Timed out after {timeout_s:.0f}s (last seen: {last_note or 'no match'}).")
