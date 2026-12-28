#!/usr/bin/env bash
# Isolated Virtual Desktop Test Sandbox for Yeet.
#
# Boots a 100% isolated headless GNOME Shell 50 virtual desktop for safe interactive testing:
#   - Boots an isolated headless GNOME Shell 50 virtual desktop (1920x1080 Meta-0)
#   - Pre-installs & enables yeet@local GNOME Shell extension INSIDE the sandbox
#     (real window facts, real floating bar, real approvals — zero live desktop changes!)
#   - Keeps every app window, click, keystroke, and browser profile 100% contained
#   - Connects mic (pw-record) & TTS (pw-play/ffplay) to your REAL host audio so voice works live
#   - Serves a live browser viewer at http://127.0.0.1:8765 so you can watch it work!
#
# Usage:
#   ./tools/sandbox-test.sh [OPTIONS]   (run with --help for full guide & examples)
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
source "$repo/tools/env.sh"

voice_flag=()
open_mic_flag=()
log_flags=()
flush_flag=()
log_level="normal"
speak_flag=()
stt_url_flag=()
mic_flag=()
view_port="8765"
size="1920x1080"
selected_model="${YEET_MODEL:-}"
think_level="${YEET_REASONING:-}"

show_help() {
  cat <<'EOF'
Yeet — Isolated Virtual Desktop Sandbox Launcher
Boots a 100% isolated headless GNOME Shell 50 desktop + live browser viewer (http://127.0.0.1:8765)
with host microphone/TTS audio and zero impact on your live desktop.

Usage:
  ./tools/sandbox-test.sh [OPTIONS]

VOICE OPTIONS:
  --voice, -v              Enable live PipeWire microphone + streaming STT + TTS.
  --open-mic               Listen without requiring the wake word ("computer").
  --speak-mode MODE        TTS speech policy: questions (default, only speak questions/approvals),
                           off (silent text bar only), or all (speak task summaries too).
  --stt-url URL            Override STT endpoint URL (e.g. http://127.0.0.1:8882 for local GPU
                           Whisper via tools/local-stt-server.py, or http://127.0.0.1:8881).
  --mic TARGET             Override PipeWire mic source name/ID for pw-record (see `wpctl status`).

  -> Which voice mode should I choose?
     * Default (--voice only): Best if others are talking in the room or TV/audio is playing;
       say "Hey computer, ..." to address it (stays open 18s for follow-ups).
     * --voice --open-mic    : Best when working solo in a quiet room — talk naturally with no
       wake word.

MODEL OPTIONS:
  --model SPEC             Model preset (`local`, `ollama`, `lmstudio`, custom preset from
                           ~/.config/yeet/config.toml) or any OpenAI-compatible http(s):// URL
                           (--primary alias accepted). Defaults to your config's `[model].primary`.
  --think LEVEL            Reasoning effort: none, off, low, medium, high.

  Tip: You can also hot-swap models live anytime via `/model <preset|URL>` or the viewer UI dropdown.

LOGGING & DEBUGGING OPTIONS:
  (default)                Normal — Zero overhead. Logs session manifest, voice/VAD transcripts &
                           intents, model timings, compact tool args/results, approvals, and errors.
  --debug                  Debug  — <1 ms/turn overhead. Adds interim streaming STT peeks, rich tool I/O
                           in traces, Rust debug logs, preserved sandbox logs (shell/atspi/pw), and
                           key-frame JPEG snapshots on job start, errors, stuck clicks, & approvals.
  --trace                  Trace  — ~2-4 ms/turn overhead. Auto-clears prior logs/frames/traces on
                           startup for a spotless capture, plus everything in --debug AND every turn's
                           screenshot (with red click crosshair) and model prompt tails.
  --flush                  Auto-delete prior logs, frames, and traces on startup for a clean capture
                           (can be combined with default, --debug, or --trace).

  -> Which logging level should I choose?
     * Default  : Normal daily use when you want fast runs and clean perf summaries.
     * --debug  : Best choice for most test sessions & bug hunting (captures why something failed +
                  key screenshots without saving every single frame).
     * --trace  : Use when reproducing a tricky visual click miss, looping bug, or prompt issue so
                  every turn's exact screen and prompt history are saved.
     Tip: You can also toggle verbosity live mid-session with `/log normal|debug|trace`.

DISPLAY OPTIONS:
  --port PORT              Loopback browser viewer port (default: 8765).
  --size WxH               Virtual monitor resolution (default: 1920x1080).
  -h, --help               Show this help message and exit.

EXAMPLES:
  # 1. Text-only sandbox with your configured model
  ./tools/sandbox-test.sh

  # 2. Everyday solo voice testing (open mic + normal logs)
  ./tools/sandbox-test.sh --voice --open-mic

  # 3. Dev/testing with debug logs & key screenshots (clean log flush)
  ./tools/sandbox-test.sh --voice --open-mic --debug --flush

  # 4. Point directly at Ollama, LM Studio, or any OpenAI-compatible server
  ./tools/sandbox-test.sh --model ollama --debug
  ./tools/sandbox-test.sh --model http://127.0.0.1:8000/v1 --debug

  # 5. Deep visual/prompt triage (every turn's screenshot + prompt)
  ./tools/sandbox-test.sh --voice --open-mic --trace

  # 6. Local GPU Whisper STT + explicit mic source (run tools/local-stt-server.py first)
  ./tools/sandbox-test.sh --voice --open-mic --stt-url http://127.0.0.1:8882 --mic "USB Microphone"

  # 7. Inspect logs right after a session
  uv run --project brain yeet report              # Performance & error summary of last session
  uv run --project brain yeet triage              # Full chronological timeline + frame paths
  uv run --project brain yeet triage --job ID     # Inspect a single job by ID prefix
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --voice|-v) voice_flag=(--voice); shift ;;
    --open-mic) open_mic_flag=(--open-mic); shift ;;
    --speak-mode) speak_flag=(--speak-mode "$2"); shift 2 ;;
    --stt-url) stt_url_flag=(--stt-url "$2"); shift 2 ;;
    --mic) mic_flag=(--mic "$2"); shift 2 ;;
    --debug) log_flags=(--debug); log_level="debug"; shift ;;
    --trace) log_flags=(--trace); log_level="trace"; shift ;;
    --flush) flush_flag=(--flush); shift ;;
    --model|--primary) selected_model="${2:?--model requires a model name or URL}"; shift 2 ;;
    --think) think_level="${2:?--think requires none|off|low|medium|high}"; shift 2 ;;
    --port) view_port="$2"; shift 2 ;;
    --size) size="$2"; shift 2 ;;
    -h|--help) show_help; exit 0 ;;
    *) echo "Unknown option: $1 (run with --help for usage)" >&2; exit 2 ;;
  esac
done

real_home="$HOME"
real_uid="$(id -u)"
real_runtime="${XDG_RUNTIME_DIR:-/run/user/$real_uid}"
real_config_home="${XDG_CONFIG_HOME:-$real_home/.config}"

# Preserve the user's Yeet config (including custom [model.presets.*]) before isolating XDG_CONFIG_HOME!
if [[ -z "${YEET_CONFIG:-}" ]]; then
  if [[ -f "$real_config_home/yeet/config.toml" ]]; then
    export YEET_CONFIG="$real_config_home/yeet/config.toml"
  elif [[ -f "$real_home/.config/yeet/config.toml" ]]; then
    export YEET_CONFIG="$real_home/.config/yeet/config.toml"
  fi
fi

# Short path under ~/.cache (Unix socket path limit is 108 bytes; never /tmp)
work="$real_home/.cache/yeet-sb-$$"
mkdir -p "$work"/{run,config/glib-2.0/settings,config/wireplumber/wireplumber.conf.d,data/gnome-shell/extensions/yeet@local,profiles,logs}
chmod 700 "$work/run"

pids=()
yeet_pid=""
cleaned=0
cleanup() {
  [[ "$cleaned" == 1 ]] && return
  cleaned=1
  trap - EXIT INT TERM
  touch "$work/stopping" 2>/dev/null || true
  echo ""
  echo "[sandbox] Shutting down virtual desktop and all sandbox apps..."
  if [[ -n "$yeet_pid" ]] && kill -0 "$yeet_pid" 2>/dev/null; then
    kill -TERM "$yeet_pid" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$yeet_pid" 2>/dev/null || break
      sleep 0.1
    done
    kill -9 "$yeet_pid" 2>/dev/null || true
  fi
  # Kill any process still referencing this sandbox's unique work dir (firefox, chrome, yeet-body, etc.)
  pkill -TERM -f "$work" 2>/dev/null || true
  for p in "${pids[@]:-}"; do
    kill -TERM "$p" 2>/dev/null || true
  done
  sleep 0.35
  pkill -9 -f "$work" 2>/dev/null || true
  for p in "${pids[@]:-}"; do
    kill -9 "$p" 2>/dev/null || true
  done
  if [[ "$log_level" != "normal" && -d "$work/logs" ]]; then
    local sb_save="$real_home/.local/state/yeet/logs/sandbox-last"
    mkdir -p "$sb_save"
    chmod 700 "$sb_save" 2>/dev/null || true
    cp -f "$work/logs/"*.log "$sb_save/" 2>/dev/null || true
    chmod 600 "$sb_save/"*.log 2>/dev/null || true
    echo "[sandbox] Saved sandbox logs -> $sb_save"
  fi
  rm -rf "$work"
  echo "[sandbox] Clean exit."
}
trap cleanup EXIT
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

# Copy and compile yeet@local GNOME Shell 50 extension inside sandbox ONLY
cp -r "$repo/extension/metadata.json" "$repo/extension/extension.js" "$repo/extension/stylesheet.css" \
      "$repo/extension/lib" "$repo/extension/schemas" \
      "$work/data/gnome-shell/extensions/yeet@local/"
glib-compile-schemas "$work/data/gnome-shell/extensions/yeet@local/schemas"

cat > "$work/config/glib-2.0/settings/keyfile" <<'KF'
[org/gnome/shell]
enabled-extensions=['yeet@local']
disable-user-extensions=false
welcome-dialog-last-shown-version='999'

[org/gnome/desktop/interface]
enable-animations=false
enable-hot-corners=false
toolkit-accessibility=true

[org/gnome/shell/extensions/yeet]
controlled-connector='Meta-0'
KF

# Disable hardware ALSA/Bluetooth/V4L2 in private WirePlumber (host audio stays on host PipeWire!)
cat > "$work/config/wireplumber/wireplumber.conf.d/90-no-hw.conf" <<'WP'
wireplumber.profiles = {
  main = {
    monitor.alsa = disabled
    monitor.bluez = disabled
    monitor.v4l2 = disabled
    monitor.libcamera = disabled
  }
}
WP

# Private D-Bus session bus + private system bus (prevents touching host logind/GDM/polkit)
cat > "$work/dbus-session.conf" <<CONF
<!DOCTYPE busconfig PUBLIC "-//freedesktop//DTD D-Bus Bus Configuration 1.0//EN"
 "http://www.freedesktop.org/standards/dbus/1.0/busconfig.dtd">
<busconfig>
  <type>session</type>
  <listen>unix:path=$work/run/bus</listen>
  <auth>EXTERNAL</auth>
  <policy context="default">
    <allow send_destination="*" eavesdrop="true"/>
    <allow eavesdrop="true"/>
    <allow own="*"/>
  </policy>
</busconfig>
CONF

cat > "$work/dbus-system.conf" <<CONF
<!DOCTYPE busconfig PUBLIC "-//freedesktop//DTD D-Bus Bus Configuration 1.0//EN"
 "http://www.freedesktop.org/standards/dbus/1.0/busconfig.dtd">
<busconfig>
  <type>system</type>
  <listen>unix:path=$work/run/sysbus</listen>
  <auth>EXTERNAL</auth>
  <policy context="default">
    <allow send_destination="*" eavesdrop="true"/>
    <allow eavesdrop="true"/>
    <allow own="*"/>
  </policy>
</busconfig>
CONF

dbus-daemon --nofork --config-file="$work/dbus-system.conf" >"$work/logs/sysbus.log" 2>&1 </dev/null &
pids+=($!)
dbus-daemon --nofork --config-file="$work/dbus-session.conf" >"$work/logs/bus.log" 2>&1 </dev/null &
pids+=($!)
for _ in $(seq 1 40); do [[ -S "$work/run/bus" && -S "$work/run/sysbus" ]] && break; sleep 0.05; done

# Export isolated virtual desktop environment (keep HOME=$real_home so uv/snaps/cache work, isolate XDG + Wayland + D-Bus)
export YEET_PRIVATE_SESSION=1
export YEET_SANDBOX_DIR="$work"
export YEET_AUDIO_RUNTIME_DIR="$real_runtime"
export YEET_LOG_DIR="$real_home/.local/state/yeet/logs"
export YEET_CDP_PORT="${YEET_CDP_PORT:-9229}"
export YEET_FILES_DIR="${YEET_FILES_DIR:-$real_home/Yeet-files}"
export XDG_RUNTIME_DIR="$work/run"
export XDG_CONFIG_HOME="$work/config"
export XDG_DATA_HOME="$work/data"

# Prefer Chrome/Chromium inside the sandbox when installed so Tier-2 CDP (YEET_CDP_PORT) is active!
if command -v google-chrome >/dev/null 2>&1; then
  cat >"$work/config/mimeapps.list" <<'MIME'
[Default Applications]
x-scheme-handler/http=google-chrome.desktop
x-scheme-handler/https=google-chrome.desktop
text/html=google-chrome.desktop
MIME
elif command -v chromium >/dev/null 2>&1 || command -v chromium-browser >/dev/null 2>&1; then
  cat >"$work/config/mimeapps.list" <<'MIME'
[Default Applications]
x-scheme-handler/http=chromium.desktop
x-scheme-handler/https=chromium.desktop
text/html=chromium.desktop
MIME
fi

export DBUS_SESSION_BUS_ADDRESS="unix:path=$work/run/bus"
export DBUS_SYSTEM_BUS_ADDRESS="unix:path=$work/run/sysbus"
export GSETTINGS_BACKEND=keyfile
export WAYLAND_DISPLAY="yeet-sb-$$"
export XDG_CURRENT_DESKTOP=GNOME
export XDG_SESSION_TYPE=wayland
export GNOME_ACCESSIBILITY=1
export NO_AT_BRIDGE=0
unset DISPLAY XAUTHORITY SESSION_MANAGER XDG_SESSION_ID XDG_SEAT XDG_VTNR GNOME_SETUP_DISPLAY

# Safety guard
case "$XDG_RUNTIME_DIR" in /run/user/*) echo "ABORT: live XDG_RUNTIME_DIR!" >&2; exit 3;; esac

# Start private AT-SPI accessibility bus so Tier-2 `ui_controls` works inside the sandbox!
if [[ -x /usr/libexec/at-spi-bus-launcher ]]; then
  /usr/libexec/at-spi-bus-launcher --launch-immediately >"$work/logs/atspi.log" 2>&1 </dev/null &
  pids+=($!)
  sleep 0.25
fi

echo "[sandbox] Booting private GNOME Shell 50 ($size virtual desktop Meta-0 + yeet@local)..."
pipewire >"$work/logs/pw.log" 2>&1 </dev/null &
pids+=($!)
sleep 0.35
wireplumber >"$work/logs/wp.log" 2>&1 </dev/null &
pids+=($!)
sleep 0.35

gnome-shell --headless --wayland --virtual-monitor "$size" --wayland-display "$WAYLAND_DISPLAY" \
  >"$work/logs/shell.log" 2>&1 </dev/null &
shell_pid=$!
pids+=("$shell_pid")

ready=0
for _ in $(seq 1 50); do
  if gdbus call --session --dest org.freedesktop.DBus --object-path /org/freedesktop/DBus \
       --method org.freedesktop.DBus.NameHasOwner org.yeet.Shell 2>/dev/null | grep -q true; then
    ready=1; break
  fi
  sleep 0.2
done
if [[ "$ready" != 1 ]]; then
  echo "[sandbox] ERROR: virtual GNOME Shell did not start. Log tail:" >&2
  tail -n 30 "$work/logs/shell.log" >&2
  exit 1
fi

(
  while sleep 1; do
    [[ -f "$work/stopping" ]] && exit 0
    if ! kill -0 "$shell_pid" 2>/dev/null; then
      [[ -f "$work/stopping" ]] && exit 0
      echo "[sandbox] ERROR: headless gnome-shell crashed! Check $work/logs/shell.log (restart sandbox-test.sh to recover)" >&2
      exit 0
    fi
  done
) &
pids+=($!)

model_flags=()
if [[ -n "$selected_model" ]]; then
  export YEET_MODEL="$selected_model"
  model_flags+=(--model "$selected_model")
fi
if [[ -n "$think_level" ]]; then
  export YEET_REASONING="$think_level"
  model_flags+=(--think "$think_level")
fi

echo "[sandbox] Model: ${selected_model:-from config (default: local)}${think_level:+ | think=${think_level}}"
if [[ -n "${YEET_CONFIG:-}" ]]; then
  echo "[sandbox] Config: $YEET_CONFIG"
fi

# Keep saved test files in a dedicated workspace folder instead of dirtying the git repo root
sandbox_files="$YEET_FILES_DIR"
mkdir -p "$sandbox_files"
echo "[sandbox] Virtual desktop ready! Open http://127.0.0.1:${view_port}/ in your browser to watch live."
echo "[sandbox] Saved files: $sandbox_files | Logs: $YEET_LOG_DIR | Chrome CDP port: $YEET_CDP_PORT"

(
  cd "$sandbox_files"
  exec uv run --project "$repo/brain" yeet test \
    --mode private \
    --connector Meta-0 \
    --size "$size" \
    --view-port "$view_port" \
    "${model_flags[@]}" \
    "${open_mic_flag[@]}" \
    "${speak_flag[@]}" \
    "${stt_url_flag[@]}" \
    "${mic_flag[@]}" \
    "${log_flags[@]}" \
    "${flush_flag[@]}" \
    "${voice_flag[@]}"
) <&0 &
yeet_pid=$!
wait "$yeet_pid" || true
