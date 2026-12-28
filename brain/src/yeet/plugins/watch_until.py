"""Built-in plugin: `watch_until` (real-time ~2-3 fps visual reflex watcher)."""

from __future__ import annotations

from typing import Any

from yeet.plugin_api import ToolOutcome, ToolPlugin, fn_schema
from yeet.watch import run_watch_until


class WatchUntilPlugin(ToolPlugin):
    name = "watch_until"
    description = "Real-time visual reflex watcher (~2-3 checks/sec) for videos, downloads, builds, and live UI events"
    builtin = True

    def is_available(self, runtime: Any) -> bool:
        return getattr(runtime, "model", None) is not None

    def schemas(self) -> list[dict[str, Any]]:
        return [
            fn_schema(
                "watch_until",
                "Real-time visual reflex watcher (~2-3 checks/sec) for monitoring a playing video, download/build progress, live feed, or changing UI until a visual condition appears. Runs in ONE turn and can fire an instant reflex key (e.g. ['k'] or ['space'] to pause video) or click in <20ms the moment it matches!",
                {
                    "condition": {
                        "type": "string",
                        "description": "Clear visual condition to detect right now (e.g. 'a butterfly is visible in the video', 'the download finished', 'a flying squirrel appears')",
                    },
                    "region": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "Optional normalized 0-1000 bounding box [x0, y0, x1, y1] cropped to the video player or focus UI area for higher accuracy and speed",
                    },
                    "on_match_key": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional instant reflex key combo fired in <20ms on match (e.g. ['k'] or ['space'] to pause a video player)",
                    },
                    "on_match_click": {
                        "type": "object",
                        "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
                        "required": ["x", "y"],
                        "description": "Optional instant reflex click (0-1000 normalized x, y) fired on match",
                    },
                    "interval_ms": {"type": "integer", "description": "Check cadence in ms (default 350, min 150)"},
                    "timeout_s": {"type": "number", "description": "Max seconds to watch (default 120, max 600)"},
                    "confirm_frames": {"type": "integer", "description": "Consecutive matching frames required (default 1; use 2 to reduce false triggers)"},
                },
                ["condition"],
            )
        ]

    def prompt_hint(self) -> str:
        return (
            "Real-Time Watching (`watch_until`): Whenever watching a video to pause on an event or waiting for a "
            "download/build/render, NEVER loop `wait(5)` — call `watch_until` ONCE with `condition`, optional `region`, and `on_match_key`/`on_match_click`."
        )

    def classify_risk(self, name: str, args: dict[str, Any], runtime: Any) -> tuple[str, bool, str]:
        del name, runtime
        cond = str(args.get("condition", ""))[:70]
        has_reflex = bool(args.get("on_match_key") or args.get("on_match_click"))
        return ("none" if has_reflex else "read", True, f"watch until '{cond}'")

    async def execute(self, name: str, args: dict[str, Any], runtime: Any) -> ToolOutcome:
        del name
        if runtime.model is None:
            return ToolOutcome("watch_until unavailable: no model attached to ToolRuntime.", ok=False)
        cond = str(args.get("condition") or "").strip()
        if not cond:
            return ToolOutcome("watch_until requires a non-empty `condition`.", ok=False)
        wres = await run_watch_until(
            body=runtime.body,
            model=runtime.model,
            condition=cond,
            monitor_size=runtime.monitor_size,
            region=args.get("region"),
            on_match_key=args.get("on_match_key"),
            on_match_click=args.get("on_match_click"),
            interval_ms=int(args.get("interval_ms", 350)),
            timeout_s=float(args.get("timeout_s", 120.0)),
            confirm_frames=int(args.get("confirm_frames", 1)),
            act_fn=runtime._act,
            should_abort=runtime.watch_should_abort,
            perf=runtime.perf,
            model_cfg=runtime.cfg.model,
        )
        cap_meta: dict[str, Any] | None = None
        region_note = ""
        if wres.image_b64:
            runtime.last_zoom_crop = None
            runtime.has_sent_screen_in_job = True
            runtime.last_capture_tier = "watch"
            cap_meta = {
                "tier": "watch",
                "kb": round((len(wres.image_b64) * 0.75) / 1024.0, 1),
            }
            runtime.last_capture_meta = cap_meta
            if args.get("region") and not wres.reflex_fired:
                region_note = (
                    f" [Attached watch frame is cropped to region={args.get('region')}, "
                    "not full-screen 0..1000 — call see() if you need full-screen coordinates.]"
                )
        if wres.matched:
            reflex_msg = f" Instant reflex fired: {wres.reflex_fired}." if wres.reflex_fired else ""
            return ToolOutcome(
                f"WATCH MATCHED after {wres.elapsed_s:.1f}s ({wres.frames_checked} frames checked, "
                f"avg {wres.avg_check_ms:.0f}ms): {wres.note}.{reflex_msg}{region_note}",
                ok=True,
                image_b64=wres.image_b64,
                capture_meta=cap_meta,
            )
        return ToolOutcome(
            f"Watch ended ({wres.status}) after {wres.elapsed_s:.1f}s ({wres.frames_checked} checks): {wres.note}{region_note}",
            ok=(wres.status == "interrupted"),
            image_b64=wres.image_b64,
            capture_meta=cap_meta,
        )


def register() -> ToolPlugin:
    return WatchUntilPlugin()
