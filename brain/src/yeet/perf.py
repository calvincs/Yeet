"""Structured 3-tier performance, diagnostic, and visual trace telemetry
(`~/.local/state/yeet/logs/perf.jsonl`) plus live timestamped console output,
`yeet report`, and `yeet triage` post-test analyzers.

Logging tiers (`normal` | `debug` | `trace`):
- normal: lean operational telemetry (session manifest, voice/VAD/intent with transcripts,
          model latency/tokens, compact tool args & outcomes, approvals, guards, errors).
- debug : adds interim streaming STT peeks, verbose tool args/results in trace JSONL,
          Rust `RUST_LOG=debug`, sandbox system logs on exit, and key-frame JPEG snapshots
          on job start, errors, stuck clicks, approvals, and turn-limit checkpoints.
- trace : adds every turn's screenshot frame, full model prompt tails & reasoning/content
          in per-job trace JSONL, and low-level VAD transitions.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import statistics
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

LOG_LEVELS: dict[str, int] = {"normal": 0, "debug": 1, "trace": 2}


def normalize_log_level(level: str | None) -> str:
    lv = (level or "normal").strip().lower()
    return lv if lv in LOG_LEVELS else "normal"


def clear_session_logs(logs_dir: Path, traces_dir: Path | None = None) -> int:
    """Clear prior perf/body/sandbox logs, saved frames, and job traces (never touches undo or config)."""
    removed = 0
    if logs_dir.exists():
        for pat in ("perf.jsonl*", "body.log"):
            for p in logs_dir.glob(pat):
                try:
                    p.unlink(missing_ok=True)
                    removed += 1
                except OSError:
                    pass
        for sub in ("sessions", "sandbox-last"):
            d = logs_dir / sub
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
                removed += 1
    if traces_dir and traces_dir.exists():
        for p in traces_dir.glob("*.jsonl"):
            try:
                p.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
    return removed


def sanitize_tool_args(tool_name: str, args: dict[str, Any], *, max_str: int = 120) -> dict[str, Any]:
    """Return a compact, secret-safe copy of tool arguments suitable for structured logs."""
    out: dict[str, Any] = {}
    is_secret = tool_name == "type_text" and bool(args.get("secret"))
    for k, v in (args or {}).items():
        if is_secret and k == "text":
            out[k] = f"<REDACTED len={len(str(v))}>"
        elif isinstance(v, str):
            out[k] = v if len(v) <= max_str else (v[: max_str - 3] + "...")
        elif isinstance(v, (int, float, bool)) or v is None:
            out[k] = v
        elif isinstance(v, list):
            if len(v) <= 6:
                out[k] = [x[:40] + "..." if isinstance(x, str) and len(x) > 40 else x for x in v]
            else:
                out[k] = f"<list len={len(v)}>"
        elif isinstance(v, dict):
            out[k] = f"<dict keys={list(v.keys())[:5]}>"
        else:
            out[k] = str(v)[:max_str]
    return out


class PerfLogger:
    """Append-only JSONL telemetry with session IDs, 3-tier filtering, frame snapshots, and rotation."""

    MAX_BYTES = 10 * 1024 * 1024
    KEEP_FILES = 5
    MAX_FRAME_BYTES = 150 * 1024 * 1024
    KEEP_SESSIONS = 10

    def __init__(
        self,
        log_path: Path,
        *,
        echo_console: bool = True,
        level: str | None = None,
        session_id: str | None = None,
    ) -> None:
        self.log_path = log_path
        self.echo_console = echo_console
        env_lv = os.environ.get("YEET_LOG_LEVEL")
        self.level = normalize_log_level(level if level is not None else env_lv)
        self.session_id = session_id or f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        self._frame_writes_since_prune: int = 0
        self._approx_session_bytes: int = 0
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(self.log_path.parent, 0o700)

    @property
    def level_num(self) -> int:
        return LOG_LEVELS[self.level]

    @property
    def is_debug(self) -> bool:
        return self.level_num >= 1

    @property
    def is_trace(self) -> bool:
        return self.level_num >= 2

    def set_level(self, level: str) -> str:
        self.level = normalize_log_level(level)
        return self.level

    @property
    def session_dir(self) -> Path:
        return self.log_path.parent / "sessions" / self.session_id

    @property
    def frames_dir(self) -> Path:
        return self.session_dir / "frames"

    def emit(
        self,
        event: str,
        console_msg: str | None = None,
        *,
        min_level: str = "normal",
        **fields: Any,
    ) -> None:
        req = LOG_LEVELS.get(min_level, 0)
        if self.level_num < req:
            return
        rec: dict[str, Any] = {
            "ts": round(time.time(), 3),
            "session": self.session_id,
            "event": event,
            **fields,
        }
        self._rotate_if_needed()
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        try:
            os.chmod(self.log_path, 0o600)
        except OSError:
            pass
        if self.echo_console and console_msg:
            ts = time.strftime("%H:%M:%S")
            print(f"[{ts}] {console_msg}", flush=True)

    def info(self, msg: str, *, event: str = "info", min_level: str = "normal", **fields: Any) -> None:
        """Print a timestamped status line AND persist it to perf.jsonl so troubleshooting never loses context."""
        self.emit(event, console_msg=msg, min_level=min_level, msg=msg, **fields)

    def save_frame(
        self,
        jpeg_b64: str | None,
        *,
        job_id: str,
        turn: int,
        tag: str,
        withheld: bool = False,
        trace_only: bool = False,
    ) -> str | None:
        """Persist an already-encoded JPEG screenshot for visual post-mortem debugging.

        - In `normal` mode: returns None immediately (zero disk I/O).
        - In `debug` mode: saves key frames (`job_start`, `error`, `stuck`, `approval`, `checkpoint`, `job_end`).
        - In `trace` mode: saves every frame (including per-turn `turn` snapshots).
        - Respects privacy withholding (`withheld=True` never writes pixels to disk).
        """
        if not jpeg_b64 or withheld:
            return None
        if trace_only and not self.is_trace:
            return None
        if not self.is_debug:
            return None
        try:
            raw = base64.b64decode(jpeg_b64, validate=False)
            if len(raw) < 32:
                return None
            fdir = self.frames_dir
            fdir.mkdir(parents=True, exist_ok=True)
            os.chmod(self.session_dir, 0o700)
            os.chmod(fdir, 0o700)
            safe_tag = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in tag)[:32] or "frame"
            fname = f"{job_id}_t{turn:03d}_{safe_tag}.jpg"
            out = fdir / fname
            out.write_bytes(raw)
            os.chmod(out, 0o600)
            self._frame_writes_since_prune += 1
            self._approx_session_bytes += len(raw)
            if (
                self._frame_writes_since_prune >= 20
                or self._approx_session_bytes > self.MAX_FRAME_BYTES // 4
            ):
                self._prune_sessions()
                self._frame_writes_since_prune = 0
                self._approx_session_bytes = 0
            return str(out)
        except Exception:
            return None

    def _prune_active_session_frames(self, max_bytes: int) -> int:
        """Evict oldest frames inside the active session directory until total bytes <= max_bytes."""
        if not self.session_dir.exists():
            return 0
        non_frame_bytes = 0
        frame_entries: list[tuple[float, str, Path, int]] = []
        fdir = self.frames_dir
        for f in self.session_dir.rglob("*"):
            if not f.is_file():
                continue
            try:
                st = f.stat()
            except OSError:
                continue
            if fdir in f.parents:
                frame_entries.append((st.st_mtime, f.name, f, st.st_size))
            else:
                non_frame_bytes += st.st_size
        total = non_frame_bytes + sum(sz for _, _, _, sz in frame_entries)
        if total <= max_bytes:
            return total
        frame_entries.sort(key=lambda item: (item[0], item[1]))
        for _, _, fp, sz in frame_entries:
            if total <= max_bytes:
                break
            try:
                fp.unlink(missing_ok=True)
                total -= sz
            except OSError:
                pass
        return max(0, total)

    def _prune_sessions(self) -> None:
        sessions_root = self.log_path.parent / "sessions"
        if not sessions_root.exists():
            return
        try:
            dirs = sorted(
                (d for d in sessions_root.iterdir() if d.is_dir()),
                key=lambda d: d.stat().st_mtime,
                reverse=True,
            )
            # Keep at most KEEP_SESSIONS recent session directories
            for old in dirs[self.KEEP_SESSIONS :]:
                if old != self.session_dir:
                    shutil.rmtree(old, ignore_errors=True)
            # Enforce total byte cap across remaining session directories,
            # bounding the active session itself so a single long session cannot grow unboundedly.
            kept_dirs = [d for d in dirs[: self.KEEP_SESSIONS] if d.exists()]
            if self.session_dir.exists():
                if self.session_dir in kept_dirs:
                    kept_dirs.remove(self.session_dir)
                kept_dirs.insert(0, self.session_dir)
            total = 0
            for d in kept_dirs:
                if d == self.session_dir:
                    total += self._prune_active_session_frames(self.MAX_FRAME_BYTES)
                else:
                    d_bytes = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
                    if total + d_bytes > self.MAX_FRAME_BYTES:
                        shutil.rmtree(d, ignore_errors=True)
                    else:
                        total += d_bytes
        except OSError:
            pass

    def _rotate_if_needed(self) -> None:
        try:
            if not self.log_path.exists() or self.log_path.stat().st_size < self.MAX_BYTES:
                return
            for i in range(self.KEEP_FILES - 1, 0, -1):
                src = self.log_path.with_suffix(f".jsonl.{i}")
                dst = self.log_path.with_suffix(f".jsonl.{i + 1}")
                if src.exists():
                    src.replace(dst)
            self.log_path.replace(self.log_path.with_suffix(".jsonl.1"))
        except OSError:
            pass


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def _load_events(log_path: Path) -> list[dict[str, Any]]:
    if not log_path.exists():
        return []
    events: list[dict[str, Any]] = []
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except Exception:
            continue
    return events


def _filter_by_session(events: list[dict[str, Any]], session: str | None) -> tuple[list[dict[str, Any]], str]:
    """Slice events to a specific session ID, the latest session ('last'), or all ('all'/None)."""
    if not session or session == "all":
        return events, "all"
    if session == "last":
        last_sid = ""
        for e in reversed(events):
            sid = str(e.get("session") or "").strip()
            if sid:
                last_sid = sid
                break
        if not last_sid:
            return events, "all"
        return [e for e in events if e.get("session") == last_sid], last_sid
    matched = [e for e in events if str(e.get("session") or "").startswith(session)]
    label = str(matched[0].get("session")) if matched else session
    return matched, label


def format_report(log_path: Path, last_n: int = 30, *, session: str | None = None) -> str:
    """Summarize `perf.jsonl` for post-test performance & error troubleshooting."""
    if not log_path.exists():
        return f"No performance log yet at {log_path}."

    all_events = _load_events(log_path)
    if not all_events:
        return f"Performance log is empty ({log_path})."

    events, sess_label = _filter_by_session(all_events, session)
    if not events:
        return f"No events matched session={session!r} in {log_path}."

    manifest = next((e for e in events if e.get("event") == "session_start"), None)
    jobs = [e for e in events if e.get("event") == "job_end"][-last_n:]
    models = [e for e in events if e.get("event") == "model_call"]
    tools = [e for e in events if e.get("event") == "tool_exec"]
    judges = [e for e in events if e.get("event") == "judge_call"]
    stts = [e for e in events if e.get("event") == "voice_stt"]
    ttss = [e for e in events if e.get("event") == "voice_tts"]
    intents = [e for e in events if e.get("event") == "voice_intent"]
    guards = [e for e in events if e.get("event") == "guard"]
    checkpoints = [e for e in events if e.get("event") == "turn_limit_checkpoint"]

    lines = [
        f"Yeet Performance Report ({log_path})",
        f"Session    : {sess_label} | Events: {len(events)} | Jobs shown: {len(jobs)} (last {last_n})",
    ]
    if manifest:
        rt_part = f" | routing={manifest.get('routing_mode')}" if manifest.get("routing_mode") else ""
        lines.append(
            f"Config     : mode={manifest.get('mode')} | level={manifest.get('log_level')} | "
            f"model={manifest.get('model')}{rt_part} | "
            f"open_mic={manifest.get('open_mic')} | speak={manifest.get('speak_mode')} | "
            f"git={manifest.get('git_sha', '?')}"
        )
    lines.append("")

    if jobs:
        statuses = Counter(j.get("status", "unknown") for j in jobs)
        totals = [float(j.get("total_ms", 0)) for j in jobs]
        m_sum = sum(float(j.get("model_ms", 0)) for j in jobs)
        j_sum = sum(float(j.get("judge_ms", 0)) for j in jobs)
        t_sum = sum(float(j.get("tool_ms", 0)) for j in jobs)
        s_sum = sum(float(j.get("settle_ms", 0)) for j in jobs)
        all_sum = max(1.0, sum(totals))
        st_txt = ", ".join(f"{k}={v}" for k, v in statuses.most_common())
        lines.append(f"Jobs       : {st_txt}")
        lines.append(
            f"Wall time  : median {statistics.median(totals)/1000:.2f}s | p95 {_pct(totals, 95)/1000:.2f}s | max {max(totals)/1000:.2f}s"
        )
        lines.append(
            "Time split : "
            f"model {100*m_sum/all_sum:.0f}% ({m_sum/1000:.1f}s) | "
            f"judge {100*j_sum/all_sum:.0f}% ({j_sum/1000:.1f}s) | "
            f"tools {100*t_sum/all_sum:.0f}% ({t_sum/1000:.1f}s) | "
            f"settle {100*s_sum/all_sum:.0f}% ({s_sum/1000:.1f}s)"
        )

    if models:
        m_lat = [float(m.get("model_ms", 0)) for m in models]
        ptok = sum(int(m.get("prompt_tokens", 0)) for m in models)
        ctok = sum(int(m.get("completion_tokens", 0)) for m in models)
        rtok = sum(int(m.get("reasoning_tokens") or m.get("est_reasoning_tokens") or 0) for m in models)
        rchars = sum(int(m.get("reasoning_chars", 0)) for m in models)
        rec = sum(1 for m in models if m.get("recovered"))
        r_note = ""
        if rtok > 0:
            r_note = f" (think≈{rtok:,}" + (f", {rchars:,}ch" if rchars else "") + ")"
        elif rchars > 0:
            r_note = f" (think={rchars:,}ch)"
        lines.append(
            f"Model calls: {len(models)} | median {statistics.median(m_lat):.0f}ms | p95 {_pct(m_lat, 95):.0f}ms "
            f"| tokens in={ptok:,} out={ctok:,}{r_note}" + (f" | logprob-recovered={rec}" if rec else "")
        )

    if judges:
        j_lat = [float(j.get("judge_ms", 0)) for j in judges]
        decs = Counter(j.get("decision", "?") for j in judges)
        lines.append(
            f"Safety judge: {len(judges)} calls | median {statistics.median(j_lat):.0f}ms | "
            + ", ".join(f"{k}={v}" for k, v in decs.most_common())
        )

    if stts or ttss or intents:
        parts = []
        if stts:
            sl = [float(x.get("stt_ms", 0)) for x in stts]
            parts.append(f"STT {len(stts)} calls (median {statistics.median(sl):.0f}ms)")
        if ttss:
            tl = [float(x.get("tts_ms", 0)) for x in ttss]
            parts.append(f"TTS {len(ttss)} calls (median {statistics.median(tl):.0f}ms)")
        if intents:
            ic = Counter(str(x.get("kind", "?")) for x in intents)
            parts.append("intents: " + ", ".join(f"{k}={v}" for k, v in ic.most_common(5)))
        lines.append("Voice      : " + " | ".join(parts))

    if guards or checkpoints:
        parts = []
        if guards:
            gc = Counter(str(g.get("guard", "?")) for g in guards)
            parts.append("guards: " + ", ".join(f"{k}={v}" for k, v in gc.most_common()))
        if checkpoints:
            cont = sum(1 for c in checkpoints if c.get("continued"))
            parts.append(f"turn-limit checkpoints: {len(checkpoints)} (continued={cont})")
        lines.append("Controls   : " + " | ".join(parts))

    if jobs:
        lines.append("\nSlowest recent jobs:")
        for j in sorted(jobs, key=lambda x: float(x.get("total_ms", 0)), reverse=True)[:5]:
            req = str(j.get("request", ""))[:60]
            lines.append(
                f"  - {float(j.get('total_ms', 0))/1000:5.2f}s [{j.get('status')}, {j.get('turns')}t, id={j.get('job_id', '?')}] {req!r}"
            )

    failed_tools = [t for t in tools if not t.get("ok", True)]
    if failed_tools:
        lines.append(f"\nTool errors / firewall blocks ({len(failed_tools)}):")
        errs = Counter(f"{t.get('tool')}: {str(t.get('error', ''))[:80]}" for t in failed_tools)
        for msg, cnt in errs.most_common(8):
            lines.append(f"  - ({cnt}x) {msg}")

    return "\n".join(lines)


def format_triage(
    log_path: Path,
    *,
    session: str = "last",
    job_id: str | None = None,
    max_events: int = 200,
) -> str:
    """Render a compact chronological timeline (voice -> intent -> model -> tools/args/frames -> errors)."""
    if not log_path.exists():
        return f"No performance log yet at {log_path}."

    all_events = _load_events(log_path)
    if not all_events:
        return f"Performance log is empty ({log_path})."

    events, sess_label = _filter_by_session(all_events, session)
    if job_id:
        events = [e for e in events if e.get("event") == "session_start" or str(e.get("job_id") or "").startswith(job_id)]
    if not events:
        return f"No events found for session={session!r}" + (f" job={job_id!r}" if job_id else "") + "."

    lines = [f"=== Yeet Triage Timeline (session={sess_label}, events={len(events)}) ==="]
    shown = events[-max_events:]
    if len(events) > max_events:
        lines.append(f"... (showing last {max_events} of {len(events)} events; pass --limit N for more)")

    for e in shown:
        ts_val = float(e.get("ts") or 0)
        t_str = time.strftime("%H:%M:%S", time.localtime(ts_val)) if ts_val else "??:??:??"
        ev = str(e.get("event") or "?")

        if ev == "session_start":
            rt_part = f" routing={e.get('routing_mode')}" if e.get("routing_mode") else ""
            lines.append(
                f"[{t_str}] SESSION mode={e.get('mode')} level={e.get('log_level')} model={e.get('model')}"
                f"{rt_part} open_mic={e.get('open_mic')} speak={e.get('speak_mode')} git={e.get('git_sha')}"
            )
        elif ev == "vad_start":
            lines.append(
                f"[{t_str}] VAD {'BARGE-IN' if e.get('barge_in') else 'SPEECH'} "
                f"(rms={e.get('rms')}, floor={e.get('floor')})"
            )
        elif ev in ("vad_abort", "vad_echo"):
            lines.append(f"[{t_str}] {ev.upper()} {e.get('reason') or e.get('text', '')}")
        elif ev == "voice_stt":
            lines.append(
                f"[{t_str}] STT {e.get('stt_ms', 0):.0f}ms ({float(e.get('audio_ms', 0))/1000:.1f}s) -> {e.get('text', '')!r}"
            )
        elif ev == "voice_stt_interim":
            lines.append(
                f"[{t_str}] STT:interim {e.get('stt_ms', 0):.0f}ms -> {e.get('text', '')!r}"
            )
        elif ev == "voice_intent":
            g = f" guide={e.get('guidance')!r}" if e.get("guidance") else ""
            lines.append(
                f"[{t_str}] INTENT kind={e.get('kind')} wake={e.get('addressed_by_wake')} "
                f"appr={e.get('awaiting_approval')} active={e.get('active_task')} -> {e.get('text') or e.get('raw_text', '')!r}{g}"
            )
        elif ev in ("stream_start", "stream_update", "stream_final", "stream_skip"):
            lines.append(f"[{t_str}] {ev.upper()} {e.get('reason', '')} {(e.get('delta') or e.get('text') or '')!r}")
        elif ev == "job_start":
            lines.append(f"[{t_str}] === JOB {e.get('job_id')} START: {e.get('request')!r}")
        elif ev == "model_call":
            r_tok = int(e.get("reasoning_tokens") or 0)
            est_rtok = int(e.get("est_reasoning_tokens") or 0)
            r_ch = int(e.get("reasoning_chars") or 0)
            think_s = ""
            if r_tok > 0:
                think_s = f" think={r_tok}"
            elif est_rtok > 0:
                think_s = f" think≈{est_rtok}({r_ch}ch)"
            elif r_ch > 0:
                think_s = f" think={r_ch}ch"
            lines.append(
                f"[{t_str}]   T{e.get('turn')} MODEL[{e.get('tier', '?')}:{e.get('model_id', '?')}] "
                f"{e.get('model_ms', 0):.0f}ms in={e.get('prompt_tokens')} out={e.get('completion_tokens')}{think_s} "
                f"calls={e.get('tool_calls')} fin={e.get('finish_reason')}"
            )
        elif ev == "tool_exec":
            st = "OK" if e.get("ok") else "ERR"
            args_s = f" args={json.dumps(e['args'], ensure_ascii=False)}" if e.get("args") else ""
            res_s = f" -> {e.get('result') or e.get('error', '')}" if (e.get("result") or e.get("error")) else ""
            fr_s = f" [frame: {e['frame']}]" if e.get("frame") else ""
            lines.append(f"[{t_str}]   T{e.get('turn')} TOOL:{st} {e.get('tool')} ({e.get('tool_ms', 0):.0f}ms){args_s}{res_s}{fr_s}")
        elif ev == "judge_call":
            lines.append(
                f"[{t_str}]   T{e.get('turn')} JUDGE {e.get('tool')} ({e.get('effect')}) -> {e.get('decision')} "
                f"({e.get('judge_ms', 0):.0f}ms: {e.get('reason')})"
            )
        elif ev in ("approval_prompt", "approval", "turn_limit_checkpoint"):
            fr_s = f" [frame: {e['frame']}]" if e.get("frame") else ""
            lines.append(f"[{t_str}]   {ev.upper()} {json.dumps({k: v for k, v in e.items() if k not in ('ts', 'session', 'event', 'frame')}, ensure_ascii=False)}{fr_s}")
        elif ev in ("guard", "user_guidance", "escalate", "user_stop", "error"):
            lines.append(f"[{t_str}]   {ev.upper()} {json.dumps({k: v for k, v in e.items() if k not in ('ts', 'session', 'event')}, ensure_ascii=False)}")
        elif ev == "job_end":
            lines.append(
                f"[{t_str}] === JOB {e.get('job_id')} END [{e.get('status')}] "
                f"{float(e.get('total_ms', 0))/1000:.2f}s ({e.get('turns')}t)"
            )
        elif ev == "voice_tts":
            lines.append(f"[{t_str}] TTS {e.get('tts_ms', 0):.0f}ms -> {e.get('text', '')!r}")
        elif ev == "info":
            lines.append(f"[{t_str}] INFO {e.get('msg', '')}")
        else:
            lines.append(f"[{t_str}] {ev.upper()} {json.dumps({k: v for k, v in e.items() if k not in ('ts', 'session', 'event')}, ensure_ascii=False)}")

    # Mention saved visual frames folder if present for this session
    if sess_label and sess_label != "all":
        fdir = log_path.parent / "sessions" / sess_label / "frames"
        if fdir.exists():
            frames = sorted(fdir.glob("*.jpg"))
            if frames:
                lines.append(f"\nSaved visual frames ({len(frames)}): {fdir}")
    return "\n".join(lines)
