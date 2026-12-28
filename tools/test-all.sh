#!/usr/bin/env bash
# Run all Yeet offline & integration tests (Rust + Extension JS + Python).
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
source "$repo/tools/env.sh"

echo "=== 1. Rust yeet-body build, unit tests, and clippy ==="
(
  cd "$repo/body"
  if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists libpipewire-0.3 2>/dev/null; then
    cargo build --features mutter-direct
    cargo test --features mutter-direct
    if cargo clippy --version >/dev/null 2>&1; then
      cargo clippy --features mutter-direct --all-targets -- -D warnings
    fi
  else
    echo "Note: libpipewire-0.3 not found via pkg-config; running headless/no-default-features checks."
    cargo build --no-default-features
    cargo test --no-default-features
    if cargo clippy --version >/dev/null 2>&1; then
      cargo clippy --no-default-features --all-targets -- -D warnings
    fi
  fi
)

echo
echo "=== 2. GNOME Shell 50 extension schema & JS unit tests ==="
glib-compile-schemas --dry-run "$repo/extension/schemas"
gjs -m "$repo/extension/tests/unit.js"

echo
echo "=== 3. Python yeet brain unit & IPC tests ==="
(cd "$repo/brain" && uv run --extra dev pytest -q)

echo
echo "ALL YEET TESTS PASSED."
