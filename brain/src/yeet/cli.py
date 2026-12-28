"""Yeet CLI (`yeet`).

Commands:
  yeet test [--mode portal|mock] [--voice]            Zero-restart interactive test launcher (no GNOME plugin needed!)
  yeet start [--mode portal|private|mock] [--voice]   Headless daemon supervisor (spawns yeet-body + SessionDaemon)
  yeet say "REQUEST" [--mock|--standalone] [--yes]    Send request to running daemon (or run standalone)
  yeet report [--last N]                              Summarize perf.jsonl latency, tokens, and errors
  yeet stop | continue | status                       Control the running session daemon
  yeet undo [N | --job [JOB_ID]]                      Undo the last N recorded changes or an entire job
  yeet doctor                                         Check model, voice, yeet-body, and daemon status (read-only)
  yeet export-training --out FILE                     Export verified traces to LoRA JSONL
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

from yeet.agent import UnifiedAgent
from yeet.body_client import BodyClient, MockBodyClient
from yeet.cdp import ReadOnlyCdp
from yeet.config import DEFAULT_MODEL_PRESET, MODEL_PRESETS, Config, ModelConfig, apply_model_selection
from yeet.daemon import SessionDaemon, is_brain_socket_live, send_brain_cmd
from yeet.model import ModelClient, build_model_client
from yeet.perf import PerfLogger, clear_session_logs, format_report, format_triage, normalize_log_level
from yeet.plugins import build_plugin_registry
from yeet.tools import ToolRuntime
from yeet.trace import TraceRecorder, export_training_jsonl
from yeet.undo import UndoLedger
from yeet.viewer import DesktopViewer
from yeet.voice import VoiceClient


def _find_body_binary(repo_root: Path | None = None) -> Path | None:
    root = repo_root or Path(__file__).resolve().parents[3]
    for candidate in (
        root / "body" / "target" / "release" / "yeet-body",
        root / "body" / "target" / "debug" / "yeet-body",
        Path.home() / ".local" / "bin" / "yeet-body",
    ):
        if candidate.exists() and candidate.is_file():
            return candidate
    w = shutil.which("yeet-body")
    return Path(w) if w else None


def _open_body_log() -> tuple[Path, Any]:
    log_path = Config.body_log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(log_path.parent, 0o700)
    f = log_path.open("a", encoding="utf-8")
    try:
        os.chmod(log_path, 0o600)
    except OSError:
        pass
    return log_path, f


def _build_model_client(cfg: Config, *, perf: PerfLogger | None = None) -> ModelClient:
    return build_model_client(cfg, perf=perf)


def _format_health_status(health: dict[str, Any] | None) -> str:
    if not isinstance(health, dict) or not health:
        return "reachable"
    engine = str(health.get("engine") or "").strip().lower()
    if engine == "ready":
        return "engine=ready"
    if engine in ("off", "sleeping", "idle", "stopped", "cold"):
        return f"engine={engine} (wakes on first request)"
    if engine:
        return f"engine={engine}"
    if health.get("ok") is True:
        return "ready"
    if health.get("ok") is False:
        err = str(health.get("error") or "unhealthy")
        return f"unhealthy ({err})"
    return "reachable"


async def _cmd_doctor(cfg: Config) -> int:
    print("Yeet doctor (read-only)\n")
    ok_all = True

    primary_name = str(getattr(cfg.model, "primary", DEFAULT_MODEL_PRESET) or DEFAULT_MODEL_PRESET)

    # Strictly read-only: NEVER call ensure_ready() or wake a sleeping engine!
    primary_mc = ModelClient(cfg.model)
    try:
        mid = await asyncio.wait_for(primary_mc.discover_model(), timeout=5.0)
        health = await primary_mc.probe_health()
        print(f"  [ok]   active ({primary_name:8s}) : {cfg.model.base_url} -> {mid} [{_format_health_status(health)}]")
    except Exception as e:
        print(f"  [FIX]  active ({primary_name:8s}) : {cfg.model.base_url} ({e})")
        ok_all = False
    finally:
        await primary_mc.close()

    # Quick read-only check of other configured presets (built-in + custom)
    checked_urls = {cfg.model.base_url.rstrip("/")}
    all_presets = cfg.model.all_presets() if hasattr(cfg.model, "all_presets") else MODEL_PRESETS
    for pname, pinfo in all_presets.items():
        purl = str(pinfo.get("base_url") or "").rstrip("/")
        if not purl or purl in checked_urls:
            continue
        checked_urls.add(purl)
        pmc = ModelClient(
            ModelConfig(
                primary=pname,
                base_url=purl,
                model=str(pinfo.get("model") or "auto"),
                timeout_s=4.0,
                custom_presets=cfg.model.custom_presets,
            )
        )
        try:
            pmid = await asyncio.wait_for(pmc.discover_model(), timeout=4.0)
            phealth = await pmc.probe_health()
            print(f"  [ok]   preset ({pname:8s}) : {purl} -> {pmid} [{_format_health_status(phealth)}]")
        except Exception as e:
            print(f"  [note] preset ({pname:8s}) : {purl} ({e})")
        finally:
            await pmc.close()

    vc = VoiceClient(cfg.voice)
    try:
        vh = await vc.health()
        print(f"  [{'ok' if vh['tts'] else 'note'}]  TTS server       : {cfg.voice.tts_url} ({'up' if vh['tts'] else 'sleeping/off'})")
        print(f"  [{'ok' if vh['stt'] else 'note'}]  STT server       : {cfg.voice.stt_url} ({'up' if vh['stt'] else 'sleeping/off'})")
    finally:
        await vc.close()

    sock = Config.runtime_socket()
    if sock.exists():
        bc = BodyClient(sock)
        try:
            await bc.connect()
            ping = await bc.call("ping")
            print(
                f"  [ok]   yeet-body        : connected ({ping.get('connector')}, "
                f"hands={ping.get('hands')}, shell_connected={ping.get('shell_connected')})"
            )
        except Exception as e:
            print(f"  [note] yeet-body        : socket exists but unreachable ({e})")
        finally:
            await bc.close()
    else:
        print(f"  [note] yeet-body        : not running ({sock})")

    bsock = Config.brain_socket()
    if bsock.exists():
        try:
            st = await send_brain_cmd(bsock, {"cmd": "status"}, timeout=3.0)
            m_info = ""
            if st.get("model") or st.get("primary_model"):
                m_info = f", model={st.get('model') or st.get('primary_model')}"
            print(
                f"  [ok]   yeet daemon      : running (hands={st.get('hands')}, "
                f"listening={st.get('listening')}, care={st.get('care')}{m_info})"
            )
        except Exception as e:
            print(f"  [note] yeet daemon      : unreachable ({e})")
    else:
        print(f"  [note] yeet daemon      : not running ({bsock})")

    print(f"  [note] perf log        : {Config.perf_log_path()}")
    print(f"  [note] body log        : {Config.body_log_path()}")
    prefs = Config.preferences_path()
    print(f"  [note] preferences     : {prefs} ({'loaded' if prefs.exists() else 'not created yet'})")
    hpath = Config.hints_path()
    print(f"  [note] hints store     : {hpath} ({'present' if hpath.exists() else 'not created yet'})")
    return 0 if ok_all else 1


def _format_daemon_error(bsock: Path, exc: Exception) -> str:
    if isinstance(exc, FileNotFoundError) or not bsock.exists():
        return "Error: yeet daemon is not running (start it with: yeet start)"
    if isinstance(exc, ConnectionRefusedError):
        return f"Error: yeet daemon is not running (stale socket at {bsock}; start it with: yeet start)"
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return f"Error: yeet daemon timed out on {bsock}"
    return f"Error: yeet daemon communication failed on {bsock} ({exc})"


async def _is_body_socket_live(sock: Path, timeout: float = 0.5) -> bool:
    if not sock.exists():
        return False
    bc = BodyClient(sock)
    try:
        await asyncio.wait_for(bc.connect(), timeout=timeout)
        await asyncio.wait_for(bc.call("ping"), timeout=timeout)
        return True
    except Exception:
        return False
    finally:
        try:
            await bc.close()
        except Exception:
            pass


def _is_shell_extension_available() -> bool:
    """Return True if GNOME Shell extension `yeet@local` owns `org.yeet.Shell` on session D-Bus."""
    if shutil.which("gdbus"):
        try:
            res = subprocess.run(
                [
                    "gdbus",
                    "call",
                    "--session",
                    "--dest",
                    "org.freedesktop.DBus",
                    "--object-path",
                    "/org/freedesktop/DBus",
                    "--method",
                    "org.freedesktop.DBus.NameHasOwner",
                    "org.yeet.Shell",
                ],
                capture_output=True,
                text=True,
                timeout=1.5,
            )
            if res.returncode == 0:
                low = (res.stdout or "").lower()
                if "true" in low:
                    return True
                if "false" in low:
                    return False
        except Exception:
            pass
    if shutil.which("busctl"):
        try:
            res = subprocess.run(
                ["busctl", "--user", "status", "org.yeet.Shell"],
                capture_output=True,
                text=True,
                timeout=1.5,
            )
            if res.returncode == 0:
                return True
        except Exception:
            pass
    if shutil.which("gnome-extensions"):
        try:
            res = subprocess.run(
                ["gnome-extensions", "info", "yeet@local"],
                capture_output=True,
                text=True,
                timeout=1.5,
            )
            if res.returncode == 0:
                out = res.stdout or ""
                if re.search(r"(?im)^\s*state\s*:\s*(?:enabled|active)\b", out):
                    return True
        except Exception:
            pass
    return False


def _git_short_sha() -> str:
    try:
        repo_root = Path(__file__).resolve().parents[3]
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=1.5,
        )
        return out.decode("utf-8", errors="ignore").strip() or "unknown"
    except Exception:
        return "unknown"


async def _run_supervised(
    cfg: Config,
    *,
    mode: str,
    voice_on: bool,
    interactive: bool,
    body_sock: Path | None,
    brain_sock: Path | None,
    view_port: int = 0,
    log_level: str = "normal",
    flush_logs: bool = False,
) -> int:
    body_bin = _find_body_binary()
    if not body_bin:
        print("Error: yeet-body binary not found. Build it first with: ./tools/test-all.sh", file=sys.stderr)
        return 1

    sock = body_sock or Config.runtime_socket()
    bsock = brain_sock or Config.brain_socket()
    size_str = f"{cfg.monitor.width}x{cfg.monitor.height}"
    pos_str = f"{cfg.monitor.x},{cfg.monitor.y}"

    # Guard against clobbering an already-running daemon before unlinking sockets or launching yeet-body
    if bsock.exists() and await is_brain_socket_live(bsock, timeout=0.5):
        print(f"Error: yeet daemon is already running on {bsock}", file=sys.stderr)
        return 1
    if sock.exists() and await _is_body_socket_live(sock, timeout=0.5):
        print(f"Error: yeet daemon is already running on {sock}", file=sys.stderr)
        return 1

    lv = normalize_log_level(log_level)
    cleared_n = 0
    should_clear = (lv == "trace") or flush_logs
    if should_clear:
        cleared_n = clear_session_logs(Config.logs_dir(), Config.state_dir() / "traces")
    perf = PerfLogger(Config.perf_log_path(), echo_console=True, level=lv)
    body_log_path, body_log_file = _open_body_log()

    if should_clear:
        why = "--flush" if flush_logs else "--trace"
        perf.info(f"[boot] {why}: cleared prior logs/frames/traces ({cleared_n} items) for a clean capture")
    perf.info(
        f"[boot] session={perf.session_id} | level={lv} | mode={mode} | body={body_bin.parent.name}/{body_bin.name} | "
        f"perf={perf.log_path} | body_log={body_log_path}"
    )
    if body_bin.parent.name == "debug":
        perf.info(
            "[boot:WARN] Running unoptimized debug/yeet-body (~60x slower capture)! "
            "Build release with: cargo build --release --features mutter-direct --manifest-path body/Cargo.toml"
        )
    elif body_bin.parent.name == "release":
        try:
            bin_mtime = body_bin.stat().st_mtime
            body_src = Path(__file__).resolve().parents[3] / "body" / "src"
            if body_src.is_dir() and any(p.stat().st_mtime > bin_mtime for p in body_src.rglob("*.rs")):
                perf.info(
                    "[boot:note] release/yeet-body is older than body/src/*.rs; "
                    "rebuild with: cargo build --release --features mutter-direct --manifest-path body/Cargo.toml"
                )
        except OSError:
            pass
    if lv in ("debug", "trace"):
        perf.info(f"[boot] visual frames dir: {perf.frames_dir}")
    no_extension = False
    if mode == "portal":
        perf.info(
            f"[boot] XDG Portal mode: select your controlled monitor ({cfg.monitor.connector}) in the GNOME prompt if shown."
        )
        if not _is_shell_extension_available():
            no_extension = True
            perf.info(
                "[boot:WARN] GNOME Shell extension yeet@local is not active — running with --no-extension "
                "(focus, lock-screen, modal, and touch-to-stop guards are OFF)."
            )
    elif mode == "private":
        perf.info(f"[boot] Virtual Desktop Sandbox mode ({cfg.monitor.connector} {size_str}) — 100% isolated from live desktop!")

    # Clean up stale socket from an earlier crashed/killed run (never race with old sock.exists())
    if sock.exists():
        try:
            sock.unlink()
        except OSError:
            pass

    env = dict(os.environ)
    env["RUST_LOG"] = "debug" if lv in ("debug", "trace") else env.get("RUST_LOG", "info")
    body_cmd = [
        str(body_bin),
        "--mode",
        mode,
        "--socket",
        str(sock),
        "--connector",
        cfg.monitor.connector,
        "--size",
        size_str,
        "--pos",
        pos_str,
    ]
    if no_extension:
        body_cmd.append("--no-extension")
    body_proc = subprocess.Popen(
        body_cmd,
        stdout=body_log_file,
        stderr=subprocess.STDOUT,
        env=env,
    )

    stop_ev = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop_ev.set)

    try:
        daemon_ref: list[SessionDaemon] = []
        body = BodyClient(sock, on_event=lambda ev: daemon_ref[0].handle_body_event(ev) if daemon_ref else None)
        connected = False
        wait_timeout_s = 90.0 if mode == "portal" else 15.0
        max_polls = int(wait_timeout_s / 0.1)
        portal_hint_printed = False
        for poll_i in range(max_polls):
            if body_proc.poll() is not None:
                print(f"yeet-body exited early (code {body_proc.returncode}). Check {body_log_path}", file=sys.stderr)
                return 1
            if mode == "portal" and not portal_hint_printed and poll_i >= 30:
                portal_hint_printed = True
                perf.info(
                    f"[boot] Waiting for Wayland RemoteDesktop/ScreenCast portal consent "
                    f"(monitor {cfg.monitor.connector}, up to {int(wait_timeout_s)}s)..."
                )
            if sock.exists():
                try:
                    await body.connect()
                    connected = True
                    break
                except (ConnectionRefusedError, FileNotFoundError):
                    pass
            await asyncio.sleep(0.1)
        if not connected:
            print(
                f"Timed out after {int(wait_timeout_s)}s waiting for yeet-body socket ({sock}). Check {body_log_path}",
                file=sys.stderr,
            )
            return 1
        model = _build_model_client(cfg, perf=perf)
        mid = await model.ensure_ready(on_status=perf.info)
        voice = VoiceClient(cfg.voice, perf=perf)
        if cfg.voice.speak and cfg.voice.speak_mode != "off":
            asyncio.create_task(voice.warmup_tts())
            voice.start_tts_keepalive()
        if voice_on or cfg.voice.enabled:
            asyncio.create_task(voice.warmup_stt())
        daemon = SessionDaemon(cfg=cfg, body=body, model=model, voice=voice, perf=perf, brain_socket=bsock)
        daemon_ref.append(daemon)
        try:
            await daemon.start_control_server()
        except RuntimeError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        enabled_plugins = [p["name"] for p in (daemon.runtime.plugins.list_plugins() if daemon.runtime.plugins else []) if p["enabled"]]
        primary_name = str(getattr(cfg.model, "primary", DEFAULT_MODEL_PRESET) or DEFAULT_MODEL_PRESET)
        perf.emit(
            "session_start",
            console_msg=(
                f"[ready] model={mid} | preset={primary_name} | "
                f"think={cfg.model.reasoning_effort} | log={lv} | control={bsock}"
            ),
            mode=mode,
            log_level=lv,
            model=mid,
            primary=primary_name,
            reasoning=cfg.model.reasoning_effort,
            max_turns=cfg.model.max_turns,
            voice_on=bool(voice_on or cfg.voice.enabled),
            open_mic=cfg.voice.open_mic,
            wake_word=cfg.voice.wake_word,
            speak_mode=cfg.voice.speak_mode,
            connector=cfg.monitor.connector,
            size=size_str,
            git_sha=_git_short_sha(),
            plugins=enabled_plugins,
        )
        viewer: DesktopViewer | None = None
        if view_port > 0:
            viewer = DesktopViewer(daemon, port=view_port)
            bound = await viewer.start()
            perf.info(f"[viewer] Live desktop stream: http://127.0.0.1:{bound}/")
        if voice_on or cfg.voice.enabled:
            ok = await daemon.set_listening(True)
            if not ok:
                perf.info("[mic] WARNING: could not open PipeWire mic (is pw-record working?)")
        else:
            perf.info("[mic] off (pass --voice or type /voice to enable microphone)")

        if interactive:
            await _interactive_repl(daemon, perf, stop_ev, body_log_path)
        else:
            perf.info("Daemon running. Send requests via `yeet say \"...\"` or voice. Ctrl+C to stop.")
            await stop_ev.wait()

        if viewer:
            await asyncio.wait_for(viewer.stop(), timeout=2.0)
        await asyncio.wait_for(daemon.stop(), timeout=3.0)
        await asyncio.wait_for(voice.close(), timeout=1.5)
        if daemon.model is not None and hasattr(daemon.model, "close"):
            await asyncio.wait_for(daemon.model.close(), timeout=1.5)
        await asyncio.wait_for(body.close(), timeout=1.5)
        print("\n" + format_report(perf.log_path, last_n=20, session=perf.session_id), flush=True)
        print(f"\nTip: run `uv run --project brain yeet triage` for a full step-by-step timeline of session {perf.session_id}.", flush=True)
        return 0
    finally:
        if body_proc.poll() is None:
            body_proc.terminate()
            try:
                body_proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                body_proc.kill()
        body_log_file.close()


async def _interactive_repl(
    daemon: SessionDaemon,
    perf: PerfLogger,
    stop_ev: asyncio.Event,
    body_log_path: Path,
) -> None:
    preset_names = "|".join(daemon.cfg.model.all_presets().keys())
    print(
        "\n--- Yeet Interactive Launcher ---\n"
        "Type any request and press Enter (or speak if mic is on).\n"
        "Commands: /voice  /wake  /tts [off|questions|all]  /log [normal|debug|trace]\n"
        f"          /model [{preset_names}|URL]  /hints [list|rm <q>|clear]  /plugins [list|enable|disable|reload]\n"
        "          /stop  /continue  /undo  /report [last|all]  /triage [job_id]  /logs  /quit\n"
        "When an approval prompt appears, type y or n (or click Yes/No in the viewer, or say yes/no/continue).\n",
        flush=True,
    )
    active_job: asyncio.Task[Any] | None = None
    loop = asyncio.get_running_loop()
    line_q: asyncio.Queue[str | None] = asyncio.Queue()
    stdin_fd: int | None = None
    buf = bytearray()

    def _on_stdin_readable() -> None:
        assert stdin_fd is not None
        try:
            chunk = os.read(stdin_fd, 4096)
        except OSError:
            chunk = b""
        if not chunk:
            if buf:
                line_q.put_nowait(buf.decode("utf-8", errors="replace"))
                buf.clear()
            line_q.put_nowait(None)
            try:
                loop.remove_reader(stdin_fd)
            except Exception:
                pass
            return
        buf.extend(chunk)
        while b"\n" in buf:
            idx = buf.index(b"\n")
            line = bytes(buf[: idx + 1]).decode("utf-8", errors="replace")
            del buf[: idx + 1]
            line_q.put_nowait(line)

    try:
        stdin_fd = sys.stdin.fileno()
        os.set_blocking(stdin_fd, False)
        loop.add_reader(stdin_fd, _on_stdin_readable)
    except Exception:
        stdin_fd = None

    try:
        while not stop_ev.is_set():
            if stdin_fd is None:
                await stop_ev.wait()
                break
            get_line = asyncio.create_task(line_q.get())
            wait_stop = asyncio.create_task(stop_ev.wait())
            done, pending = await asyncio.wait({get_line, wait_stop}, return_when=asyncio.FIRST_COMPLETED)
            for p in pending:
                p.cancel()
            if stop_ev.is_set():
                break
            raw = get_line.result()
            if raw is None:  # EOF
                break
            # Strip stray terminal arrow/navigation ANSI escape codes (e.g. \x1b[D) if user pressed arrow keys in REPL
            text = re.sub(r"\x1b\[[0-9;]*[A-Za-z~]", "", raw).strip()
            if not text:
                continue

            # Answer pending approval inline with y/n OR free-text guidance!
            if daemon._pending_approvals and not text.startswith("/"):
                tl = text.lower()
                if tl in ("y", "yes", "n", "no"):
                    daemon.resolve_approval_by_words(tl in ("y", "yes"))
                else:
                    daemon.resolve_approval_by_words(False, guidance=text)
                continue

            low = text.lower()
            if low in ("/quit", "/exit", "quit", "exit"):
                stop_ev.set()
                break
            if low == "/stop":
                await daemon.stop_all("Stopped by user.")
                if active_job and not active_job.done():
                    active_job.cancel()
                continue
            if low == "/continue":
                await daemon.user_continue(source="cli")
                continue
            if low == "/voice":
                want = not daemon._listening
                await daemon.set_listening(want)
                continue
            if low == "/wake":
                daemon.set_open_mic(not daemon.cfg.voice.open_mic)
                continue
            if low.startswith("/tts"):
                parts = low.split()
                if len(parts) > 1 and parts[1] in ("off", "questions", "all"):
                    daemon.set_speak_mode(parts[1])
                else:
                    order = ["questions", "off", "all"]
                    cur = daemon.cfg.voice.speak_mode
                    daemon.set_speak_mode(order[(order.index(cur) + 1) % len(order)] if cur in order else "questions")
                continue
            if low in ("/model", "/primary") or low.startswith(("/model ", "/primary ")):
                # Parse from original `text` (NOT lowercased `low`) so custom URL paths preserve case
                parts = text.split(maxsplit=1)
                if len(parts) < 2 or not parts[1].strip():
                    st = daemon.status_dict()
                    p_usage = "|".join(daemon.cfg.model.all_presets().keys())
                    perf.info(
                        f"[model] active={st.get('model', getattr(daemon.cfg.model, 'primary', DEFAULT_MODEL_PRESET))} "
                        f"({st.get('model_id') or daemon.cfg.model.model}) "
                        f"(usage: /model {p_usage}|http://...)"
                    )
                    continue
                res = await daemon.set_model(model=parts[1].strip())
                if res.get("ok"):
                    mid_txt = f" ({res['model_id']})" if res.get("model_id") else ""
                    perf.info(f"[model] active={res.get('model')}{mid_txt}")
                else:
                    perf.info(f"[model:error] {res.get('error', 'Failed to switch model')}")
                continue
            if low == "/hints" or low.startswith("/hints "):
                parts = text.split(maxsplit=2)
                subcmd = parts[1].lower() if len(parts) > 1 else "list"
                hstore = daemon.runtime.hints
                if subcmd in ("rm", "remove", "del", "delete", "forget") and len(parts) > 2:
                    q = parts[2].strip()
                    removed = hstore.remove(q)
                    if removed:
                        perf.info(f"[hints] removed {len(removed)} hint(s): " + "; ".join(f"[{e.id}] ({e.scope})" for e in removed))
                    else:
                        perf.info(f"[hints] no saved hints matched {q!r}")
                elif subcmd == "clear":
                    n = hstore.clear()
                    perf.info(f"[hints] cleared {n} saved hint(s)")
                else:
                    scope_f = parts[2].strip() if (subcmd == "list" and len(parts) > 2) else ""
                    items = hstore.list_hints(scope_f)
                    if not items:
                        print("  (no saved hints yet)", flush=True)
                    else:
                        for e in items:
                            print(f"  [{e.id}] ({e.scope}) {e.hint}", flush=True)
                continue
            if low.startswith("/plugins"):
                parts = text.split()
                reg = daemon.runtime.plugins
                assert reg is not None
                subcmd = parts[1].lower() if len(parts) > 1 else "list"
                if subcmd == "reload":
                    reg = daemon.runtime.reload_plugins()
                    perf.info(f"[plugins] reloaded {len(reg.list_plugins())} plugins (errors={len(reg.load_errors)})")
                elif subcmd in ("enable", "disable") and len(parts) > 2:
                    pname = parts[2]
                    ok = reg.set_enabled(pname, subcmd == "enable")
                    perf.info(f"[plugins] {subcmd} '{pname}' -> {'ok' if ok else 'not found'}")
                else:
                    for p in reg.list_plugins():
                        st = "ON " if p["enabled"] else "OFF"
                        kind = "builtin" if p["builtin"] else p["source"]
                        print(f"  [{st}] {p['name']:14s} tools={','.join(p['tools'])} ({kind})", flush=True)
                    if reg.load_errors:
                        print("  load errors:", "; ".join(reg.load_errors), flush=True)
                continue
            if low.startswith("/log ") or low == "/log":
                parts = low.split()
                if len(parts) > 1 and parts[1] in ("normal", "debug", "trace"):
                    daemon.set_log_level(parts[1])
                else:
                    order = ["normal", "debug", "trace"]
                    cur = perf.level
                    daemon.set_log_level(order[(order.index(cur) + 1) % len(order)] if cur in order else "debug")
                continue
            if low == "/undo" or low.startswith("/undo "):
                parts = low.split()
                req_txt = "undo last job" if (len(parts) > 1 and parts[1] in ("job", "--job")) else "undo that"
                res = await daemon.run_request(req_txt)
                perf.info(f"[undo] {res.summary}")
                continue
            if low.startswith("/report"):
                parts = low.split()
                sess = parts[1] if len(parts) > 1 else perf.session_id
                print("\n" + format_report(perf.log_path, last_n=25, session=sess) + "\n", flush=True)
                continue
            if low.startswith("/triage"):
                parts = text.split()
                jid = parts[1] if len(parts) > 1 else None
                print("\n" + format_triage(perf.log_path, session=perf.session_id, job_id=jid, max_events=120) + "\n", flush=True)
                continue
            if low == "/logs":
                print(
                    f"  session  : {perf.session_id} (level={perf.level})\n"
                    f"  perf log : {perf.log_path}\n"
                    f"  body log : {body_log_path}\n"
                    f"  frames   : {perf.frames_dir}\n"
                    f"  sandbox  : {perf.log_path.parent / 'sandbox-last'}\n"
                    f"  traces   : {Config.state_dir() / 'traces'}\n"
                    f"  undo     : {Config.state_dir() / 'undo' / 'list.jsonl'}\n"
                    f"  hints    : {Config.hints_path()}\n",
                    flush=True,
                )
                continue

            # If a previous job is still running and user typed a new command, steer it cleanly:
            if daemon._active_task and not daemon._active_task.done():
                daemon.agent.inject_user_guidance(text)
                perf.info(f"[repl:guidance] mid-task override -> {text!r}")
                continue

            # Run via unified foreground owner so STOP button, CLI stop, & voice 'stop' cancel typed jobs cleanly!
            active_job = daemon.start_foreground(text, source="repl")

            def _on_repl_done(t: asyncio.Task[Any]) -> None:
                if t.cancelled():
                    return
                exc = t.exception()
                if exc is not None:
                    perf.info(f"[repl:ERR] {exc}")
                    return
                res = t.result()
                if res is not None and res.status != "stopped":
                    is_q = res.status == "asked"
                    if daemon._should_speak(is_question=is_q) and daemon.voice and res.summary:
                        asyncio.create_task(daemon.voice.speak(res.summary[:240]))

            active_job.add_done_callback(_on_repl_done)
    finally:
        if stdin_fd is not None:
            try:
                loop.remove_reader(stdin_fd)
            except Exception:
                pass
            try:
                os.set_blocking(stdin_fd, True)
            except OSError:
                pass
        if active_job and not active_job.done():
            active_job.cancel()


async def _cmd_say(
    cfg: Config,
    text: str,
    *,
    use_mock: bool,
    standalone: bool,
    auto_yes: bool,
    socket: Path | None,
    brain_socket: Path | None,
    model_flags_passed: bool = False,
) -> int:
    bsock = brain_socket or Config.brain_socket()
    if not use_mock and not standalone and bsock.exists():
        if model_flags_passed:
            print(
                "[note] Sending to running daemon — live daemon model selection is controlled via "
                "/model or the viewer UI (or use --standalone to apply CLI model flags).",
                file=sys.stderr,
            )
        try:
            resp = await send_brain_cmd(bsock, {"cmd": "say", "text": text})
        except (FileNotFoundError, ConnectionRefusedError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            print(_format_daemon_error(bsock, exc), file=sys.stderr)
            return 1
        if not resp.get("ok") and resp.get("error"):
            print(f"[failed] {resp['error']}", file=sys.stderr)
            return 1
        default_status = "done" if resp.get("ok") else "failed"
        status = resp.get("status") or default_status
        summary = resp.get("summary") or resp.get("error") or ""
        print(f"[{status}] ({resp.get('turns', 0)} turns) {summary}")
        if resp.get("evidence_ids"):
            print(f"  evidence: {', '.join(resp['evidence_ids'])}")
        return 0 if resp.get("ok") else 1

    body = MockBodyClient() if use_mock else BodyClient(socket or Config.runtime_socket())
    await body.connect()
    model = _build_model_client(cfg)
    state = Config.state_dir()
    perf = PerfLogger(Config.perf_log_path(), echo_console=True)
    undo = UndoLedger(state / "undo", max_bytes=int(cfg.storage.undo_max_gb * (1 << 30)), keep_days=cfg.storage.undo_keep_days)
    trace = TraceRecorder(
        state / "traces",
        enabled=cfg.storage.keep_traces,
        max_days=cfg.storage.traces_keep_days,
        max_gb=cfg.storage.traces_max_gb,
    )
    rt = ToolRuntime(cfg=cfg, body=body, undo=undo, cdp=ReadOnlyCdp(cfg.web.cdp_port))

    async def prompt_approval(_aid: str, q: str, reason: str, yes_lbl: str, no_lbl: str) -> bool:
        if auto_yes:
            print(f"[auto-approved] {q} ({reason})")
            return True
        ans = input(f"\nAPPROVAL NEEDED: {q}\n  Reason: {reason}\n  [{yes_lbl}=y / {no_lbl}=n]: ").strip().lower()
        return ans in ("y", "yes", yes_lbl.lower())

    agent = UnifiedAgent(cfg=cfg, model=model, runtime=rt, trace=trace, perf=perf, prompt_user_approval=prompt_approval)
    try:
        res = await agent.run(text)
        print(f"[{res.status}] ({res.turns} turns) {res.summary}")
        if res.evidence_ids:
            print(f"  evidence: {', '.join(res.evidence_ids)}")
        return 0 if res.status in ("done", "partial") else 1
    finally:
        await model.close()
        await body.close()


def main() -> None:
    _log_guide = (
        "LOGGING LEVELS (which one should you choose?):\n"
        "  (default)  Normal  — Zero overhead. Everyday use. Saves session manifest, voice/VAD\n"
        "                       transcripts & intents, model timings, compact tool args/results,\n"
        "                       approvals, guards, and errors.\n"
        "  --debug    Debug   — <1 ms/turn overhead. Best for testing & bug hunting! Adds interim\n"
        "                       streaming STT peeks, rich tool I/O in trace JSONL, Rust debug logs,\n"
        "                       sandbox system logs on exit, and key-frame JPEG snapshots on job\n"
        "                       start, failures, stuck clicks, approvals, and turn checkpoints.\n"
        "  --trace    Trace   — ~2-4 ms/turn overhead. Best for deep visual/prompt triage! Auto-clears\n"
        "                       prior logs/frames/traces on startup for a spotless capture, and saves\n"
        "                       EVERY turn's screenshot (with red click crosshair) plus prompt tails\n"
        "                       and full per-turn trace context (passwords/modals still withheld).\n"
        "\n"
        "  You can also switch verbosity live mid-session with `/log normal|debug|trace`.\n"
        "\n"
        "EXAMPLES:\n"
        "  yeet test --mode mock --voice                         # Safe quick test (normal logs)\n"
        "  yeet test --mode private --voice --open-mic --debug   # Recommended dev/test run\n"
        "  yeet test --mode private --voice --trace              # Full visual & prompt capture\n"
        "  yeet report                                           # Summarize latest session\n"
        "  yeet triage                                           # Full timeline of latest session\n"
        "  yeet triage --job 1c44f4fb                            # Inspect one specific job\n"
    )
    parser = argparse.ArgumentParser(
        prog="yeet",
        description="Yeet — voice-controlled Linux desktop co-pilot",
        epilog=_log_guide,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to custom config.toml")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def _add_model_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--model",
            "--primary",
            dest="model",
            type=str,
            default=None,
            help="Active model preset (local, ollama, lmstudio, or custom preset in config.toml) or http(s):// URL",
        )
        p.add_argument(
            "--think",
            choices=["none", "off", "low", "high"],
            default=None,
            help="Reasoning effort (default: preset default; none, off, low, or high)",
        )

    p_doc = sub.add_parser("doctor", help="Check model, voice, yeet-body, and daemon health (read-only)")
    _add_model_flags(p_doc)

    def _add_runtime_flags(p: argparse.ArgumentParser, default_mode: str) -> None:
        p.add_argument("--mode", choices=["portal", "private", "mock"], default=default_mode,
                       help=f"Desktop backend: private=virtual sandbox, portal=live XDG monitor, mock=no desktop (default: {default_mode})")
        _add_model_flags(p)
        p.add_argument("--voice", action="store_true", help="Enable live PipeWire microphone VAD + streaming STT")
        p.add_argument("--open-mic", action="store_true",
                       help="Listen without requiring the wake word ('computer') — best in a quiet room; omit if people talk nearby")
        p.add_argument("--speak-mode", choices=["off", "questions", "all"], default=None,
                       help="TTS voice output: questions=only ask/confirm aloud (default), off=silent text bar, all=read summaries too")
        p.add_argument("--stt-url", type=str, default=None,
                       help="Override STT server URL (e.g. http://127.0.0.1:8881 or http://127.0.0.1:8882/v1/audio/transcriptions)")
        p.add_argument("--mic", type=str, default=None,
                       help="Override PipeWire microphone target for pw-record (source name or ID from `wpctl status`)")
        p.add_argument("--debug", action="store_true",
                       help="Debug logging: interim STT peeks, Rust debug logs, sandbox logs, and key-frame screenshots on errors/stuck/approvals")
        p.add_argument("--trace", action="store_true",
                       help="Full trace logging: auto-clears prior logs/frames/traces on startup, plus everything in --debug and every turn's screenshot + prompt tails")
        p.add_argument("--flush", action="store_true",
                       help="Clear prior logs, frames, and traces on startup before starting this session (works with normal, --debug, or --trace)")
        p.add_argument("--max-turns", type=int, default=None, help="Turns before asking to continue at checkpoint (default: 1000)")
        p.add_argument("--connector", type=str, default=None, help="Override controlled monitor connector (e.g. Meta-0, HDMI-1)")
        p.add_argument("--size", type=str, default=None, help="Override monitor size WxH (e.g. 1920x1080)")
        p.add_argument("--view-port", type=int, default=0, help="Serve live loopback browser viewer on 127.0.0.1:PORT")
        p.add_argument("--socket", type=Path, default=None, help="Explicit yeet-body Unix socket path")
        p.add_argument("--brain-socket", type=Path, default=None, help="Explicit yeet daemon control socket path")

    p_test = sub.add_parser(
        "test",
        help="Interactive launcher (supports mock, portal, or private virtual desktop)",
        epilog=_log_guide,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_runtime_flags(p_test, default_mode="mock")

    p_start = sub.add_parser(
        "start",
        help="Launch headless yeet-body + persistent SessionDaemon",
        epilog=_log_guide,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_runtime_flags(p_start, default_mode="portal")

    p_say = sub.add_parser("say", help="Send a request to the running daemon (or standalone)")
    p_say.add_argument("text", help="Request text")
    _add_model_flags(p_say)
    p_say.add_argument("--mock", action="store_true", help="Use in-process mock body (no desktop)")
    p_say.add_argument("--standalone", action="store_true", help="Bypass running daemon and run standalone")
    p_say.add_argument("--yes", action="store_true", help="Auto-approve Layer-2 questions (for tests)")
    p_say.add_argument("--socket", type=Path, default=None, help="Explicit yeet-body Unix socket path")
    p_say.add_argument("--brain-socket", type=Path, default=None, help="Explicit yeet daemon socket path")

    p_rep = sub.add_parser(
        "report",
        help="Summarize performance timings, tokens, voice stats, and errors from perf.jsonl",
        epilog="Examples:\n  yeet report                 # Latest session only\n  yeet report --all           # All recorded sessions\n  yeet report --session 2026  # Filter by session ID prefix\n",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_rep.add_argument("--last", type=int, default=30, help="Number of recent jobs to summarize (default 30)")
    p_rep.add_argument("--session", type=str, default="last", help="Session ID prefix, 'last' (default), or 'all'")
    p_rep.add_argument("--all", action="store_true", help="Shortcut for --session all")

    p_tri = sub.add_parser(
        "triage",
        help="Print a chronological debug timeline (voice -> intent -> model -> tool args/results/frames -> errors)",
        epilog=(
            "Examples:\n"
            "  yeet triage                     # Latest session timeline (last 200 events)\n"
            "  yeet triage --job 1c44f4fb      # Only events for job ID prefix 1c44f4fb\n"
            "  yeet triage --limit 500         # Show more events from latest session\n"
            "  yeet triage --session all       # Across all sessions in perf.jsonl\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_tri.add_argument("--session", type=str, default="last", help="Session ID prefix, 'last' (default), or 'all'")
    p_tri.add_argument("--job", type=str, default=None, help="Optional job ID prefix filter")
    p_tri.add_argument("--limit", type=int, default=200, help="Max events to print (default 200)")

    sub.add_parser("stop", help="Halt the running daemon immediately")
    sub.add_parser("continue", help="Resume hands after a stop")
    sub.add_parser("status", help="Query running daemon status")

    p_undo = sub.add_parser("undo", help="Undo the last N recorded changes (or an entire job with --job)")
    p_undo.add_argument("count", type=int, nargs="?", default=1)
    p_undo.add_argument(
        "--job",
        nargs="?",
        const="last",
        default=None,
        metavar="JOB_ID",
        help="Roll back all changes from the last job (or a specific JOB_ID)",
    )

    p_exp = sub.add_parser("export-training", help="Export verified traces to LoRA JSONL")
    p_exp.add_argument("--out", type=Path, required=True)
    p_exp.add_argument("--all", action="store_true", help="Include incomplete/failed jobs")

    p_plug = sub.add_parser("plugins", help="List built-in and user drop-in tool plugins")
    p_plug.add_argument("action", nargs="?", choices=["list"], default="list")

    args = parser.parse_args()
    cfg = Config.load(args.config)

    model_flags_passed = any(
        getattr(args, attr, None) is not None for attr in ("model", "think")
    )
    if model_flags_passed:
        try:
            apply_model_selection(
                cfg,
                model=getattr(args, "model", None),
                think=getattr(args, "think", None),
            )
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(2)

    if args.cmd == "doctor":
        sys.exit(asyncio.run(_cmd_doctor(cfg)))
    elif args.cmd in ("test", "start"):
        if args.open_mic:
            cfg.voice.open_mic = True
        if args.speak_mode:
            cfg.voice.speak_mode = args.speak_mode
            cfg.voice.speak = args.speak_mode != "off"
        if args.stt_url:
            cfg.voice.stt_url = args.stt_url.strip()
        if args.mic:
            cfg.voice.mic_target = args.mic.strip()
        if args.max_turns:
            cfg.model.max_turns = max(1, int(args.max_turns))
        if args.connector:
            cfg.monitor.connector = args.connector
        if args.size and "x" in args.size:
            w_s, h_s = args.size.lower().split("x", 1)
            cfg.monitor.width, cfg.monitor.height = int(w_s), int(h_s)
            cfg.monitor.x, cfg.monitor.y = 0, 0
        lv = "trace" if args.trace else ("debug" if args.debug else os.environ.get("YEET_LOG_LEVEL", "normal"))
        sys.exit(
            asyncio.run(
                _run_supervised(
                    cfg,
                    mode=args.mode,
                    voice_on=args.voice,
                    interactive=(args.cmd == "test"),
                    body_sock=args.socket,
                    brain_sock=args.brain_socket,
                    view_port=args.view_port,
                    log_level=lv,
                    flush_logs=bool(args.flush),
                )
            )
        )
    elif args.cmd == "report":
        sess = "all" if args.all else args.session
        print(format_report(Config.perf_log_path(), last_n=args.last, session=sess))
    elif args.cmd == "triage":
        print(format_triage(Config.perf_log_path(), session=args.session, job_id=args.job, max_events=args.limit))
    elif args.cmd == "say":
        sys.exit(
            asyncio.run(
                _cmd_say(
                    cfg,
                    args.text,
                    use_mock=args.mock,
                    standalone=args.standalone,
                    auto_yes=args.yes,
                    socket=args.socket,
                    brain_socket=args.brain_socket,
                    model_flags_passed=model_flags_passed,
                )
            )
        )
    elif args.cmd in ("stop", "continue", "status"):
        bsock = Config.brain_socket()
        try:
            resp = asyncio.run(send_brain_cmd(bsock, {"cmd": args.cmd}, timeout=5.0))
        except (FileNotFoundError, ConnectionRefusedError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            print(_format_daemon_error(bsock, exc), file=sys.stderr)
            sys.exit(1)
        print(resp)
    elif args.cmd == "undo":
        undo = UndoLedger(
            Config.state_dir() / "undo",
            max_bytes=int(cfg.storage.undo_max_gb * (1 << 30)),
            keep_days=cfg.storage.undo_keep_days,
        )
        if args.job is not None:
            target_job = None if args.job == "last" else args.job
            res = undo.undo_job(target_job)
        else:
            res = undo.undo_last(args.count)
        print("\n".join(res) if res else "Nothing to undo.")
    elif args.cmd == "export-training":
        n = export_training_jsonl(Config.state_dir() / "traces", args.out, only_done=not args.all)
        print(f"Exported {n} trace(s) to {args.out}")
    elif args.cmd == "plugins":
        reg = build_plugin_registry(cfg)
        print(f"Yeet tool plugins (user drop-in folder: {Config.user_plugins_dir()}):\n")
        for p in reg.list_plugins():
            st = "ON " if p["enabled"] else "OFF"
            kind = "builtin" if p["builtin"] else p["source"]
            print(f"  [{st}] {p['name']:14s} tools=[{', '.join(p['tools'])}] — {p['description']} ({kind})")
        if reg.load_errors:
            print("\nLoad errors:")
            for err in reg.load_errors:
                print(f"  ! {err}")
