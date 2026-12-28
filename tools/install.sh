#!/usr/bin/env bash
# Install Yeet (`yeet-body`, GNOME Shell extension `yeet@local`, `yeet` CLI, and default config).
# Safe by default: does NOT enable the GNOME Shell extension in your live session unless --enable is passed.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
features="mutter-direct"
enable_ext=0

show_help() {
  cat <<'EOF'
Yeet Installer

Usage:
  ./tools/install.sh [OPTIONS]

Options:
  --portal      Build yeet-body with `--features portal` instead of `mutter-direct`
  --enable      Run `gnome-extensions enable yeet@local` after installing (opt-in)
  -h, --help    Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --portal) features="portal"; shift ;;
    --enable) enable_ext=1; shift ;;
    -h|--help) show_help; exit 0 ;;
    *) echo "Unknown option: $1 (run with --help for usage)" >&2; exit 2 ;;
  esac
done

source "$ROOT/tools/env.sh"

echo "1. Building release yeet-body (--features $features)..."
if ! cargo build --release --features "$features" --manifest-path "$ROOT/body/Cargo.toml"; then
  if [[ "$features" == "mutter-direct" ]]; then
    echo "   mutter-direct build failed; retrying with --features portal..."
    features="portal"
    cargo build --release --features portal --manifest-path "$ROOT/body/Cargo.toml"
  else
    exit 1
  fi
fi

mkdir -p "$HOME/.local/bin"
install -m 755 "$ROOT/body/target/release/yeet-body" "$HOME/.local/bin/yeet-body"
echo "   Installed yeet-body -> $HOME/.local/bin/yeet-body"

echo "2. Compiling schemas and installing GNOME Shell extension (yeet@local)..."
ext_dest="${XDG_DATA_HOME:-$HOME/.local/share}/gnome-shell/extensions/yeet@local"
rm -rf "$ext_dest"
mkdir -p "$ext_dest"
cp -r "$ROOT/extension/metadata.json" "$ROOT/extension/extension.js" "$ROOT/extension/stylesheet.css" \
      "$ROOT/extension/lib" "$ROOT/extension/schemas" "$ext_dest/"
glib-compile-schemas "$ext_dest/schemas"
echo "   Installed extension -> $ext_dest"

if [[ "$enable_ext" == 1 ]]; then
  if command -v gnome-extensions >/dev/null 2>&1; then
    gnome-extensions enable yeet@local || echo "   Note: log out and back in first, then run: gnome-extensions enable yeet@local"
  else
    echo "   Note: gnome-extensions CLI not found; enable yeet@local manually after logging back in."
  fi
fi

echo "3. Syncing Python brain environment and linking yeet CLI..."
(cd "$ROOT/brain" && uv sync)
ln -sf "$ROOT/brain/.venv/bin/yeet" "$HOME/.local/bin/yeet"
echo "   Linked yeet -> $HOME/.local/bin/yeet"

echo "4. Checking user configuration..."
cfg_dir="${XDG_CONFIG_HOME:-$HOME/.config}/yeet"
cfg_file="$cfg_dir/config.toml"
if [[ ! -f "$cfg_file" ]]; then
  mkdir -p "$cfg_dir"
  cp "$ROOT/config.example.toml" "$cfg_file"
  echo "   Created default config -> $cfg_file"
else
  echo "   Keeping existing config -> $cfg_file"
fi

echo
echo "Yeet installation complete!"
echo
echo "Next steps:"
echo "  1. Check prerequisites & model endpoint:  ./tools/preflight.sh"
echo "  2. Try the isolated virtual desktop:      ./tools/sandbox-test.sh"
echo "  3. Verify setup with the CLI doctor:      yeet doctor"
if [[ "$enable_ext" == 0 ]]; then
  echo "  4. (Optional, for live desktop control) Log out and back in, then run:"
  echo "     gnome-extensions enable yeet@local"
fi
