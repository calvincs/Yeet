#!/usr/bin/env bash
# Isolated private headless GNOME Shell 50 smoke test for Yeet.
# Proves:
#   1. yeet@local extension loads cleanly inside headless GNOME Shell 50
#   2. yeet-body --mode private connects to Mutter ScreenCast + RemoteDesktop/libei + PipeWire + D-Bus extension
#   3. Python BodyClient receives real ScreenCast JPEG frames, live ShellFacts, and runs a smooth reflex pointer click
#   4. Zero contact with the live desktop session (private bus, private XDG_RUNTIME_DIR, private PipeWire/WirePlumber).
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
source "$repo/tools/env.sh"

body_bin=""
if [[ -x "$repo/body/target/debug/yeet-body" ]]; then
  body_bin="$repo/body/target/debug/yeet-body"
elif [[ -x "$repo/body/target/release/yeet-body" ]]; then
  body_bin="$repo/body/target/release/yeet-body"
else
  echo "Build yeet-body first: ./tools/test-all.sh" >&2
  exit 1
fi

# Short path under ~/.cache (Unix socket path limit is 108 bytes; never /tmp)
work="$HOME/.cache/yeet-priv-$$"
mkdir -p "$work"/{run,config/glib-2.0/settings,config/wireplumber/wireplumber.conf.d,data/gnome-shell/extensions/yeet@local,home,logs}
chmod 700 "$work/run"

pids=()
cleanup() {
  for p in "${pids[@]:-}"; do
    kill "$p" 2>/dev/null || true
  done
  sleep 0.3
  for p in "${pids[@]:-}"; do
    kill -9 "$p" 2>/dev/null || true
  done
  rm -rf "$work"
}
trap cleanup EXIT

# Install private copy of yeet@local extension
cp -r "$repo/extension/metadata.json" "$repo/extension/extension.js" "$repo/extension/stylesheet.css" "$repo/extension/lib" "$repo/extension/schemas" \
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

[org/gnome/shell/extensions/yeet]
controlled-connector='Meta-0'
KF

# Disable hardware ALSA in private WirePlumber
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

# Start private D-Bus session bus
bus_addr="$(dbus-daemon --session --fork --print-address --address="unix:path=$work/run/bus")"
bus_pid="$(pgrep -f "unix:path=$work/run/bus" | head -1 || true)"
[[ -n "$bus_pid" ]] && pids+=("$bus_pid")

export YEET_PRIVATE_SESSION=1
export XDG_RUNTIME_DIR="$work/run"
export XDG_CONFIG_HOME="$work/config"
export XDG_DATA_HOME="$work/data"
export HOME="$work/home"
export DBUS_SESSION_BUS_ADDRESS="$bus_addr"
export GSETTINGS_BACKEND=keyfile
export WAYLAND_DISPLAY="yeet-priv-$$"
unset DISPLAY XAUTHORITY

# Double-check isolation guard before starting anything
case "$XDG_RUNTIME_DIR" in /run/user/*) echo "ABORT: live runtime dir!" >&2; exit 3;; esac

# Start private PipeWire + WirePlumber
pipewire >"$work/logs/pw.log" 2>&1 </dev/null &
pids+=($!)
sleep 0.4
wireplumber >"$work/logs/wp.log" 2>&1 </dev/null &
pids+=($!)
sleep 0.4

# Start private headless GNOME Shell 50 (1920x1080 virtual monitor Meta-0)
gnome-shell --headless --virtual-monitor 1920x1080 --wayland-display "$WAYLAND_DISPLAY" \
  >"$work/logs/shell.log" 2>&1 </dev/null &
pids+=($!)

# Wait for org.yeet.Shell on our private bus
ready=0
for _ in $(seq 1 40); do
  if gdbus call --session --dest org.freedesktop.DBus --object-path /org/freedesktop/DBus \
       --method org.freedesktop.DBus.NameHasOwner org.yeet.Shell 2>/dev/null | grep -q true; then
    ready=1; break
  fi
  sleep 0.25
done
if [[ "$ready" != 1 ]]; then
  echo "FAIL: org.yeet.Shell did not appear on private bus. Shell log:" >&2
  tail -n 30 "$work/logs/shell.log" >&2
  exit 1
fi
echo "[ok] Private headless GNOME Shell 50 + yeet@local extension ready"

# Start yeet-body --mode private
sock="$work/run/body.sock"
"$body_bin" --mode private --socket "$sock" --connector Meta-0 --size 1920x1080 --pos 0,0 \
  >"$work/logs/body.log" 2>&1 </dev/null &
pids+=($!)

for _ in $(seq 1 40); do
  [[ -S "$sock" ]] && break
  sleep 0.25
done
if [[ ! -S "$sock" ]]; then
  echo "FAIL: yeet-body did not bind socket. Body log:" >&2
  tail -n 30 "$work/logs/body.log" >&2
  exit 1
fi
echo "[ok] yeet-body connected to private Mutter ScreenCast + libei + PipeWire + extension"

# Drive a real capture + facts + smooth reflex click from Python BodyClient
uv run --project "$repo/brain" python - "$sock" <<'PY'
import asyncio, base64, sys, time
from pathlib import Path
from yeet.body_client import BodyClient

async def main():
    c = BodyClient(Path(sys.argv[1]))
    await c.connect()
    try:
        ping = await c.call("ping")
        print(f"[ok] ping: hands={ping['hands']} connector={ping['connector']}")
        facts = await c.call("get_facts")
        print(f"[ok] get_facts: locked={facts['locked']} monitors={[m[0] for m in facts['monitors']]}")
        # Trigger a repaint so PipeWire emits a frame cleanly in headless GNOME
        await c.call("repaint")
        await asyncio.sleep(0.3)
        cap = await c.call("capture", {"max_width": 960})
        jpg = base64.b64decode(cap["jpeg_b64"])
        assert jpg[:2] == b"\xff\xd8" and len(jpg) > 500
        print(f"[ok] real ScreenCast capture: frame #{cap['frame_id']} {cap['monitor_w']}x{cap['monitor_h']} -> JPEG {cap['width']}x{cap['height']} ({len(jpg)} bytes)")
        # Set bar with live progress & waiting badge, draw temporary overlay badge
        await c.call("set_bar", {"state": "acting", "progress": "Step 1 of 2 · Smoke test", "waiting": "Checking", "text": "Private GNOME 50 smoke test"})
        await c.call("draw", {"connector": "Meta-0", "shapes": [{"kind": "badge", "x": 100, "y": 100, "text": "e1"}], "ttl_ms": 2000})
        # Execute real libei smooth pointer move + click + adaptive wait_frame
        act = await c.call("act", {"motor": {"op": "click", "x": 960, "y": 540, "button": "left", "count": 1}})
        assert act["end"] == "completed"
        wf = await c.call("wait_frame", {"after_frame_id": cap["frame_id"], "timeout_ms": 300})
        print(f"[ok] real libei smooth click + wait_frame completed: act={act} wait_frame={wf}")
        # Execute short libei glide + concurrent stop_glide on the SAME socket (must stop in <0.8s, not 3s!)
        t_gl = time.perf_counter()
        async def stop_soon():
            await asyncio.sleep(0.08)
            await c.call("stop_glide")
        st_task = asyncio.create_task(stop_soon())
        gl = await c.call("act", {"motor": {"op": "glide", "dx_px_s": 120.0, "dy_px_s": 0.0, "max_ms": 3000}})
        await st_task
        dt_gl = time.perf_counter() - t_gl
        assert gl["end"] == "completed" and dt_gl < 0.8, f"glide took {dt_gl:.2f}s (head-of-line blocked?)"
        print(f"[ok] real libei glide + concurrent stop_glide stopped in {dt_gl*1000:.0f} ms: {gl}")
        await c.call("clear_drawings")
    finally:
        await c.close()

asyncio.run(main())
PY
echo "PRIVATE HEADLESS GNOME 50 SMOKE TEST PASSED."
