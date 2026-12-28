#!/usr/bin/env bash
# Read-only preflight check for Yeet. Touches nothing in your live desktop session.
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
source "$repo/tools/env.sh"

echo "Yeet preflight (read-only)"
echo

pass_count=0
warn_count=0
fail_count=0

report() {
  local status="$1" label="$2" msg="$3"
  case "$status" in
    PASS) pass_count=$((pass_count + 1)); printf '  [PASS] %-24s %s\n' "$label" "$msg" ;;
    WARN) warn_count=$((warn_count + 1)); printf '  [WARN] %-24s %s\n' "$label" "$msg" ;;
    FAIL) fail_count=$((fail_count + 1)); printf '  [FAIL] %-24s %s\n' "$label" "$msg" ;;
  esac
}

# 1. Session / GNOME Shell
if [[ "${XDG_SESSION_TYPE:-}" == "wayland" ]]; then
  report PASS "Wayland session" "${XDG_SESSION_TYPE}"
else
  report WARN "Wayland session" "${XDG_SESSION_TYPE:-unset} (Wayland required for live/portal mode; sandbox & mock still work)"
fi

if command -v gnome-shell >/dev/null 2>&1; then
  gs_ver="$(gnome-shell --version 2>/dev/null || echo unknown)"
  gs_major="$(printf '%s' "$gs_ver" | sed -n 's/.* \([0-9][0-9]*\)\..*/\1/p' | head -n 1)"
  if [[ -n "$gs_major" && "$gs_major" -ge 50 ]]; then
    report PASS "gnome-shell" "$gs_ver"
  else
    report WARN "gnome-shell" "$gs_ver (GNOME Shell 50+ recommended for extension/sandbox)"
  fi
else
  report FAIL "gnome-shell" "missing (install gnome-shell for extension and sandbox desktop)"
fi

# 2. Rust toolchain
if command -v rustc >/dev/null 2>&1 && command -v cargo >/dev/null 2>&1; then
  report PASS "rustc / cargo" "$(rustc --version 2>/dev/null)"
else
  report FAIL "rustc / cargo" "missing (install via https://rustup.rs)"
fi

# 3. uv & Python >= 3.12
if command -v uv >/dev/null 2>&1; then
  report PASS "uv" "$(uv --version 2>/dev/null)"
else
  report FAIL "uv" "missing (install via https://docs.astral.sh/uv/)"
fi

if command -v python3 >/dev/null 2>&1; then
  py_ver="$(python3 --version 2>/dev/null || echo unknown)"
  if python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' 2>/dev/null; then
    report PASS "python3 (>= 3.12)" "$py_ver"
  else
    report FAIL "python3 (>= 3.12)" "$py_ver (Python 3.12+ required)"
  fi
else
  report FAIL "python3 (>= 3.12)" "missing"
fi

# 4. GNOME Shell extension tooling
if command -v gjs >/dev/null 2>&1; then
  report PASS "gjs" "$(gjs --version 2>/dev/null || echo present)"
else
  report FAIL "gjs" "missing (needed to run GNOME Shell extension unit tests)"
fi

if command -v glib-compile-schemas >/dev/null 2>&1; then
  report PASS "glib-compile-schemas" "$(command -v glib-compile-schemas)"
else
  report FAIL "glib-compile-schemas" "missing (install libglib2.0-dev-bin / glib2)"
fi

# 5. Native build dependencies for yeet-body
if command -v pkg-config >/dev/null 2>&1; then
  if pkg-config --exists libpipewire-0.3 2>/dev/null; then
    report PASS "pkg-config libpipewire" "libpipewire-0.3 $(pkg-config --modversion libpipewire-0.3 2>/dev/null || true)"
  else
    report FAIL "pkg-config libpipewire" "libpipewire-0.3 not found (install libpipewire-0.3-dev)"
  fi
  if pkg-config --exists libei-1.0 2>/dev/null; then
    report PASS "pkg-config libei" "libei-1.0 $(pkg-config --modversion libei-1.0 2>/dev/null || true)"
  else
    report WARN "pkg-config libei" "libei-1.0 not found (optional if building without native libei headers)"
  fi
else
  report FAIL "pkg-config" "missing (install pkg-config)"
fi

# 6. Optional voice tools (PipeWire)
if command -v pw-record >/dev/null 2>&1 && command -v pw-play >/dev/null 2>&1; then
  report PASS "PipeWire audio (opt)" "pw-record and pw-play available"
else
  report WARN "PipeWire audio (opt)" "pw-record/pw-play missing (only needed for --voice)"
fi

# 7. Optional Chromium / Google Chrome for CDP web mode
chrome_bin=""
for cand in google-chrome chromium chromium-browser; do
  if command -v "$cand" >/dev/null 2>&1; then
    chrome_bin="$cand"
    break
  fi
done
if [[ -n "$chrome_bin" ]]; then
  report PASS "Chrome/Chromium (opt)" "$("$chrome_bin" --version 2>/dev/null || echo "$chrome_bin")"
else
  report WARN "Chrome/Chromium (opt)" "not found (optional; enables CDP browser automation)"
fi

# 8. Configured LLM endpoint check (/models)
resolve_llm_url() {
  if [[ -n "${YEET_MODEL_URL:-}" ]]; then
    printf '%s' "$YEET_MODEL_URL"
    return
  fi
  local cfg_path="${YEET_CONFIG:-${XDG_CONFIG_HOME:-$HOME/.config}/yeet/config.toml}"
  if [[ -f "$cfg_path" ]] && command -v python3 >/dev/null 2>&1; then
    python3 - "$cfg_path" <<'PY' 2>/dev/null || true
import sys, tomllib
from pathlib import Path

builtins = {
    "local": "http://127.0.0.1:8000/v1",
    "ollama": "http://127.0.0.1:11434/v1",
    "lmstudio": "http://127.0.0.1:1234/v1",
}
try:
    data = tomllib.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
except Exception:
    sys.exit(0)

m = data.get("model") or {}
if isinstance(m.get("base_url"), str) and m["base_url"].strip():
    print(m["base_url"].strip())
    sys.exit(0)
primary = str(m.get("primary") or "local").strip()
presets = m.get("presets") or {}
if isinstance(presets, dict) and primary in presets and isinstance(presets[primary], dict):
    bu = str(presets[primary].get("base_url") or "").strip()
    if bu:
        print(bu)
        sys.exit(0)
if primary.startswith(("http://", "https://")):
    print(primary)
elif primary.lower() in builtins:
    print(builtins[primary.lower()])
PY
    return
  fi
  printf '%s' "http://127.0.0.1:8000/v1"
}

llm_url="$(resolve_llm_url)"
llm_url="${llm_url:-http://127.0.0.1:8000/v1}"
models_url="${llm_url%/}/models"

llm_ok=0
llm_detail=""
if command -v curl >/dev/null 2>&1; then
  resp="$(curl -sf --max-time 3 "$models_url" 2>/dev/null || true)"
  if [[ -n "$resp" ]]; then
    llm_ok=1
    first_id="$(printf '%s' "$resp" | sed -n 's/.*"id"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
    llm_detail="$models_url${first_id:+ (model: $first_id)}"
  fi
elif command -v python3 >/dev/null 2>&1; then
  first_id="$(python3 - "$models_url" <<'PY' 2>/dev/null || true
import json, sys, urllib.request
try:
    with urllib.request.urlopen(sys.argv[1], timeout=3) as r:
        data = json.loads(r.read().decode("utf-8", errors="replace"))
    items = data.get("data") or []
    print(items[0].get("id", "ok") if items and isinstance(items[0], dict) else "ok")
except Exception:
    pass
PY
)"
  if [[ -n "$first_id" ]]; then
    llm_ok=1
    llm_detail="$models_url (model: $first_id)"
  fi
fi

if [[ "$llm_ok" == 1 ]]; then
  report PASS "LLM endpoint" "$llm_detail"
else
  report WARN "LLM endpoint" "$models_url unreachable (start your OpenAI-compatible model server or set YEET_MODEL_URL)"
fi

echo
printf 'Summary: %d passed, %d warnings, %d failed\n' "$pass_count" "$warn_count" "$fail_count"
if [[ "$fail_count" -gt 0 ]]; then
  exit 1
fi
