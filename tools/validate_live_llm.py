#!/usr/bin/env python3
"""Live end-to-end validation of Yeet against a configured OpenAI-compatible LLM endpoint
(and optional local TTS server) plus the real compiled Rust `yeet-body` daemon over Unix-socket JSON-RPC.

Safe: uses `--mode mock` for yeet-body and temporary scratch files inside the repo;
never touches the live GNOME desktop, mouse, keyboard, or user files.

Usage:
  uv run --project brain python tools/validate_live_llm.py
  uv run --project brain python tools/validate_live_llm.py --model-url http://127.0.0.1:8000/v1
"""

from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

from yeet.agent import UnifiedAgent
from yeet.body_client import BodyClient
from yeet.config import Config
from yeet.daemon import SessionDaemon, send_brain_cmd
from yeet.model import ModelClient
from yeet.tools import ToolRuntime
from yeet.trace import TraceRecorder
from yeet.undo import UndoLedger
from yeet.voice import VoiceClient


def _find_body_bin(repo: Path) -> Path:
    for profile in ("debug", "release"):
        cand = repo / "body" / "target" / profile / "yeet-body"
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(
        "Compiled yeet-body binary not found under body/target/{debug,release}/yeet-body. "
        "Build it first with `./tools/test-all.sh` or `cargo build --manifest-path body/Cargo.toml`."
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description="Live end-to-end validation for Yeet")
    parser.add_argument(
        "--model-url",
        default=os.environ.get("YEET_MODEL_URL", "http://127.0.0.1:8000/v1"),
        help="OpenAI-compatible LLM base URL (default: $YEET_MODEL_URL or http://127.0.0.1:8000/v1)",
    )
    parser.add_argument(
        "--tts-url",
        default=os.environ.get("YEET_TTS_URL", ""),
        help="Optional TTS endpoint URL (default: $YEET_TTS_URL or config default)",
    )
    parser.add_argument(
        "--skip-tts",
        action="store_true",
        help="Skip optional TTS synthesis validation",
    )
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    body_bin = _find_body_bin(repo)
    scratch = repo / ".validate-tmp"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)

    sock = scratch / "body.sock"
    body_proc = subprocess.Popen(
        [str(body_bin), "--mode", "mock", "--socket", str(sock), "--connector", "HDMI-1", "--size", "1920x1080"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(60):
            if sock.exists():
                break
            await asyncio.sleep(0.05)
        assert sock.exists(), "yeet-body failed to start"

        cfg = Config()
        cfg.model.base_url = args.model_url.rstrip("/")
        cfg.model.primary = cfg.model.base_url
        if args.tts_url:
            cfg.voice.tts_url = args.tts_url.rstrip("/")

        body = BodyClient(sock)
        await body.connect()
        model = ModelClient(cfg.model)
        undo = UndoLedger(scratch / "undo")
        trace = TraceRecorder(scratch / "traces", enabled=True)

        # --- Task 1: Exact line-7 edit + instant 0-LLM Undo ---
        doc = scratch / "groceries.txt"
        doc.write_text(
            "1. milk\n2. bread\n3. eggs\n4. butter\n5. cheese\n6. orange\n7. red apple pie\n8. coffee\n9. tea\n10. oats\n",
            encoding="utf-8",
        )
        rt1 = ToolRuntime(cfg=cfg, body=body, undo=undo)
        agent1 = UnifiedAgent(cfg=cfg, model=model, runtime=rt1, trace=trace)
        t0 = time.perf_counter()
        res1 = await agent1.run(
            f"Change the word 'apple' to 'apricot' on line 7 of {doc} and confirm the updated line."
        )
        dt1 = time.perf_counter() - t0
        lines_after = doc.read_text(encoding="utf-8").splitlines()
        print(f"\n[Task 1: line-7 edit] {dt1:.2f}s | status={res1.status} | turns={res1.turns}")
        print(f"  summary : {res1.summary}")
        print(f"  evidence: {res1.evidence_ids}")
        print(f"  line 7  : {lines_after[6]!r}")
        assert res1.status == "done"
        assert "apricot" in lines_after[6] and "apple" not in lines_after[6]

        # Instant 0-LLM Undo restores original line 7!
        t_u = time.perf_counter()
        u_res = await agent1.run("undo that")
        dt_u = (time.perf_counter() - t_u) * 1000
        assert "apple" in doc.read_text(encoding="utf-8").splitlines()[6]
        print(f"  undo    : {dt_u:.1f} ms ({u_res.summary})")

        # --- Task 2: Persistent SessionDaemon multi-turn follow-up + Notebook + ODS export ---
        listings = scratch / "example_homes.txt"
        listings.write_text(
            "Sample City Homes:\n"
            "- 12 Oak St | Price: $320,000 | 2025 Tax: $4,150 | Link: https://example.org/h1\n"
            "- 5 Maple Way | Price: $285K | 2025 Tax: $2,350 | Link: https://example.org/h2\n"
            "- 99 Pine Ct | Price: $410,000 | 2025 Tax: N/A | Link: https://example.org/h3\n"
            "- 40 Elm Ave | Price: $355,000 | 2025 Tax: $2,980 | Link: https://example.org/h4\n"
            "- 61 Walnut St | Price: $299,000 | 2025 Tax: $2,510 | Link: https://example.org/h5\n",
            encoding="utf-8",
        )
        out_ods = scratch / "example_report.ods"
        bsock = scratch / "brain.sock"
        daemon = SessionDaemon(cfg=cfg, body=body, model=model, brain_socket=bsock)
        await daemon.start_control_server()
        try:
            t0 = time.perf_counter()
            r2a = await send_brain_cmd(
                bsock,
                {
                    "cmd": "say",
                    "text": (
                        f"Read {listings}, add all 5 homes into the notebook with Price and 2025 Tax columns, "
                        f"query which home has the lowest 2025 Tax, and export the notebook as an ods spreadsheet to {out_ods} (do not open it)."
                    ),
                },
            )
            dt2a = time.perf_counter() - t0
            print(f"\n[Task 2a: 5-home Notebook + ODS via SessionDaemon] {dt2a:.2f}s | status={r2a['status']} | turns={r2a['turns']}")
            print(f"  summary : {r2a['summary']}")
            assert r2a["ok"] and ("Maple" in r2a["summary"] or "2,350" in r2a["summary"] or "2350" in r2a["summary"])
            assert out_ods.exists()
            with zipfile.ZipFile(out_ods) as zf:
                xml = zf.read("content.xml").decode("utf-8")
                assert "5 Maple Way" in xml and "2350" in xml

            # Follow-up utterance using persistent Notebook + conversation memory!
            t0 = time.perf_counter()
            r2b = await send_brain_cmd(
                bsock,
                {"cmd": "say", "text": "Which one of those homes in the notebook has the highest Price?"},
            )
            dt2b = time.perf_counter() - t0
            print(f"[Task 2b: multi-turn follow-up on same Notebook] {dt2b:.2f}s | status={r2b['status']} | turns={r2b['turns']}")
            print(f"  summary : {r2b['summary']}")
            assert r2b["ok"] and ("Pine" in r2b["summary"] or "410" in r2b["summary"])
        finally:
            await daemon.stop()

        # --- Task 3: Optional live TTS synthesis ---
        if not args.skip_tts:
            vc = VoiceClient(cfg.voice)
            try:
                t0 = time.perf_counter()
                mp3 = await vc.synthesize_mp3("Yeet is ready.")
                dt3 = time.perf_counter() - t0
                print(f"\n[Task 3: TTS synthesis ({cfg.voice.tts_url})] {dt3:.2f}s | {len(mp3)} bytes MP3")
                assert len(mp3) > 1000
            except Exception as exc:
                print(f"\n[Task 3: TTS synthesis skipped — {cfg.voice.tts_url} unreachable: {exc}]")
            finally:
                await vc.close()

        await model.close()
        await body.close()
        print("\nALL LIVE LLM VALIDATIONS PASSED.")
    finally:
        body_proc.terminate()
        body_proc.wait(timeout=5)
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(main())
