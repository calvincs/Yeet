#!/usr/bin/env bash
# Zero-restart quick-test launcher for Yeet.
# Works in your current desktop session WITHOUT logging out or installing the GNOME extension.
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
source "$repo/tools/env.sh"
mode="mock"
extra=()

show_help() {
  cat <<'EOF'
Yeet — Zero-Restart Quick-Test Launcher
Runs Yeet in your current session without rebooting or installing the GNOME extension.
(For a 100% isolated virtual desktop with a live browser viewer, use `./tools/sandbox-test.sh` instead.)

Usage:
  ./tools/quick-test.sh [mock|portal] [OPTIONS]

MODES (which one should I choose?):
  mock        Safe in-process desktop stub (files, Notebook, model, voice) — no real clicks/keys.
              Choose this to quickly test voice, models, or file tools without touching your screen.
  portal      Live XDG Portal ScreenCast + libei mouse/keyboard on your configured monitor.
              Choose this to test directly on a real monitor.

LOGGING LEVELS (which one should I choose?):
  (default)   Normal — Zero overhead. Everyday telemetry (transcripts, intents, tool args/results).
  --debug     Debug  — <1 ms/turn overhead. Adds interim STT peeks, Rust debug logs, and key-frame
                       screenshots on job start, errors, stuck clicks, approvals, and checkpoints.
  --trace     Trace  — ~2-4 ms/turn overhead. Auto-clears prior logs/frames/traces on startup,
                       plus everything in --debug AND every turn's screenshot + prompt tails.

VOICE & OTHER OPTIONS:
  --model SPEC         Model preset (`local`, `ollama`, `lmstudio`, custom preset) or http(s):// URL
  --voice              Enable live PipeWire microphone VAD + streaming STT
  --open-mic           Listen without wake word ('computer') — best solo in a quiet room
  --speak-mode MODE    TTS mode: questions (default), off, or all
  --max-turns N        Turns before interactive continue checkpoint (default: 100)
  -h, --help           Show this help message and exit

EXAMPLES:
  ./tools/quick-test.sh                          # Safe mock mode, text REPL, normal logs
  ./tools/quick-test.sh --voice --debug          # Safe mock mode + live voice + debug logs
  ./tools/quick-test.sh portal --voice --debug   # Real monitor + voice + debug logs
  ./tools/quick-test.sh portal --voice --trace   # Real monitor + full per-turn screenshots

POST-RUN INSPECTION:
  uv run --project brain yeet report             # Summarize latest session performance & errors
  uv run --project brain yeet triage             # Full chronological timeline & saved frame paths
EOF
}

for arg in "$@"; do
  case "$arg" in
    mock|portal) mode="$arg" ;;
    -h|--help) show_help; exit 0 ;;
    *) extra+=("$arg") ;;
  esac
done

# Auto-build yeet-body if not built yet
if [[ ! -x "$repo/body/target/release/yeet-body" && ! -x "$repo/body/target/debug/yeet-body" ]]; then
  echo "Building yeet-body..."
  cargo build --manifest-path "$repo/body/Cargo.toml"
fi

exec uv run --project "$repo/brain" yeet test --mode "$mode" "${extra[@]}"
