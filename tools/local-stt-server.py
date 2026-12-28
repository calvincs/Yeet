#!/usr/bin/env python3
"""Standalone optional local GPU STT server for Yeet (faster-whisper).

Designed for a local NVIDIA GPU (large-v3-turbo, float16, ~120-200ms)
with automatic CPU fallback and native hotwords + initial_prompt context biasing.

Exposes:
  GET  /health                     -> {"ok": true, "backend": "whisper", "model": ..., "device": ...}
  POST /transcribe                 -> raw 16kHz s16le mono PCM + X-Yeet-Hotwords / X-Yeet-Prompt headers
  POST /v1/audio/transcriptions    -> OpenAI-compatible multipart WAV + model / prompt / hotwords

Quick start:
  uv run --with faster-whisper python tools/local-stt-server.py
  # Then launch Yeet with:
  ./tools/sandbox-test.sh --voice --open-mic --stt-url http://127.0.0.1:8882
  # Optional failover to another STT endpoint if the local server stops:
  YEET_STT_FALLBACK_URL=http://127.0.0.1:8881 ./tools/sandbox-test.sh --voice --open-mic --stt-url http://127.0.0.1:8882
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import threading
import time
import wave
from email.parser import BytesParser
from email.policy import default as email_default_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def _pcm16_to_float32(pcm: bytes) -> Any:
    import numpy as np

    even = len(pcm) & ~1
    if even == 0:
        return np.zeros((0,), dtype=np.float32)
    return np.frombuffer(pcm[:even], dtype=np.int16).astype(np.float32) / 32768.0


def _wav_to_float32(wav_bytes: bytes) -> Any:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    if framerate != 16000:
        raise ValueError(f"Unsupported WAV sample rate: {framerate} Hz (expected 16000 Hz)")
    if channels < 1:
        raise ValueError(f"Invalid WAV channel count: {channels}")
    if sampwidth != 2:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes (expected 16-bit PCM)")
    import numpy as np

    frame_size = channels * sampwidth
    aligned = len(frames) - (len(frames) % frame_size)
    if aligned == 0:
        return np.zeros((0,), dtype=np.float32)
    arr = np.frombuffer(frames[:aligned], dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        arr = arr.reshape(-1, channels).mean(axis=1)
    return arr


def _parse_multipart(content_type: str, body: bytes) -> tuple[bytes, dict[str, str]]:
    """Parse multipart/form-data using stdlib email.parser (Python 3.13+ safe)."""
    header_bytes = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
    msg = BytesParser(policy=email_default_policy).parsebytes(header_bytes + body)
    file_bytes = b""
    fields: dict[str, str] = {}
    if msg.is_multipart():
        for part in msg.iter_parts():
            disp = part.get("Content-Disposition", "")
            name = part.get_param("name", header="content-disposition") or ""
            filename = part.get_filename()
            payload = part.get_payload(decode=True) or b""
            if filename or name == "file":
                file_bytes = payload
            elif name:
                fields[str(name)] = payload.decode("utf-8", errors="replace").strip()
            elif "filename=" in disp:
                file_bytes = payload
    return file_bytes, fields


class WhisperEngine:
    def __init__(self, model_name: str, device: str, compute_type: str | None, language: str | None) -> None:
        from faster_whisper import WhisperModel

        self.model_name = model_name
        self.language = language or None
        self._lock = threading.Lock()

        chosen_device = device
        if compute_type:
            chosen_compute = compute_type
        elif chosen_device == "cpu":
            chosen_compute = "int8"
        elif chosen_device == "cuda":
            chosen_compute = "float16"
        else:
            chosen_compute = "default"
        try:
            self._model = WhisperModel(model_name, device=chosen_device, compute_type=chosen_compute)
        except Exception as exc:
            if chosen_device in ("cuda", "auto"):
                print(
                    f"[local-stt] {chosen_device.upper()} load failed ({exc}); falling back to CPU int8...",
                    file=sys.stderr,
                    flush=True,
                )
                chosen_device = "cpu"
                chosen_compute = "int8"
                self._model = WhisperModel(model_name, device=chosen_device, compute_type=chosen_compute)
            else:
                raise
        self.device = chosen_device
        self.compute_type = chosen_compute

    def transcribe(
        self,
        audio_f32: Any,
        *,
        prompt: str = "",
        hotwords: str = "",
        language: str | None = None,
    ) -> tuple[str, float]:
        if len(audio_f32) == 0:
            return ("", 0.0)
        t0 = time.perf_counter()
        kw: dict[str, Any] = {
            "beam_size": 1,
            "vad_filter": False,
            "condition_on_previous_text": False,
        }
        lang = (language or self.language or "").strip()
        if lang:
            kw["language"] = lang
        if prompt.strip():
            kw["initial_prompt"] = prompt.strip()[:300]
        if hotwords.strip():
            kw["hotwords"] = hotwords.strip()[:240]

        with self._lock:
            segments, _info = self._model.transcribe(audio_f32, **kw)
            text = " ".join(seg.text.strip() for seg in segments if seg.text and seg.text.strip()).strip()
        ms = (time.perf_counter() - t0) * 1000.0
        return (text, ms)


def make_handler(engine: WhisperEngine) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            # Keep stdout crisp; log only transcription lines & errors
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _read_body(self, max_bytes: int = 16 * 1024 * 1024) -> tuple[bytes | None, int]:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                return (b"", 0)
            try:
                length = int(raw_len)
            except ValueError:
                return (None, 400)
            if length < 0:
                return (None, 400)
            if length > max_bytes:
                return (None, 413)
            if length == 0:
                return (b"", 0)
            return (self.rfile.read(length), 0)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "backend": "whisper",
                        "model": engine.model_name,
                        "device": engine.device,
                        "compute_type": engine.compute_type,
                    },
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            body, err_status = self._read_body()
            if err_status == 413:
                self._send_json(413, {"error": "request body too large"})
                return
            if err_status or body is None:
                self._send_json(err_status or 400, {"error": "invalid Content-Length"})
                return
            try:
                if path == "/transcribe":
                    audio = _pcm16_to_float32(body)
                    prompt = (self.headers.get("X-Yeet-Prompt") or "").strip()
                    hotwords = (self.headers.get("X-Yeet-Hotwords") or "").strip()
                    text, ms = engine.transcribe(audio, prompt=prompt, hotwords=hotwords)
                    self._send_json(200, {"text": text, "ms": round(ms, 1)})
                    return

                if path == "/v1/audio/transcriptions":
                    ctype = self.headers.get("Content-Type") or ""
                    if "multipart/form-data" not in ctype.lower():
                        self._send_json(400, {"error": "expected multipart/form-data"})
                        return
                    wav_bytes, fields = _parse_multipart(ctype, body)
                    if not wav_bytes:
                        self._send_json(400, {"error": "missing audio file"})
                        return
                    audio = _wav_to_float32(wav_bytes)
                    prompt = fields.get("prompt", "")
                    hotwords = fields.get("hotwords", "")
                    language = fields.get("language") or None
                    text, ms = engine.transcribe(audio, prompt=prompt, hotwords=hotwords, language=language)
                    self._send_json(200, {"text": text, "ms": round(ms, 1)})
                    return

                self._send_json(404, {"error": "not found"})
            except (wave.Error, ValueError) as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Yeet optional local GPU faster-whisper STT server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8882, help="Bind port (default: 8882)")
    parser.add_argument("--model", default="large-v3-turbo", help="faster-whisper model (default: large-v3-turbo)")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu", "auto"], help="Device (default: cuda)")
    parser.add_argument(
        "--compute-type",
        default=None,
        help="Compute type (default: float16 on cuda, int8 on cpu, default on auto)",
    )
    parser.add_argument("--language", default="en", help="Language code or '' for auto-detect (default: en)")
    args = parser.parse_args()

    compute_disp = (
        args.compute_type
        or ("int8" if args.device == "cpu" else ("float16" if args.device == "cuda" else "default"))
    )
    print(
        f"[local-stt] Loading faster-whisper model={args.model!r} device={args.device!r} compute={compute_disp!r}...",
        flush=True,
    )
    engine = WhisperEngine(args.model, args.device, args.compute_type, args.language or None)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(
        f"[local-stt] Ready on http://{args.host}:{args.port} "
        f"(device={engine.device}, compute={engine.compute_type}, endpoints=/health, /transcribe, /v1/audio/transcriptions)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[local-stt] Shutting down.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
