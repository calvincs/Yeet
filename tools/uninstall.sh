#!/usr/bin/env bash
# Cleanly remove Yeet installed binaries and GNOME Shell extension.
# Preserves ~/.config/yeet and ~/.local/state/yeet unless --purge is passed.
set -euo pipefail

dry_run=0
purge=0

show_help() {
  cat <<'EOF'
Yeet Uninstaller

Usage:
  ./tools/uninstall.sh [OPTIONS]

Options:
  --dry-run     Print what would be removed without deleting anything
  --purge       Also delete ~/.config/yeet and ~/.local/state/yeet
  -h, --help    Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) dry_run=1; shift ;;
    --purge) purge=1; shift ;;
    -h|--help) show_help; exit 0 ;;
    *) echo "Unknown option: $1 (run with --help for usage)" >&2; exit 2 ;;
  esac
done

ext_dir="${XDG_DATA_HOME:-$HOME/.local/share}/gnome-shell/extensions/yeet@local"
cfg_dir="${XDG_CONFIG_HOME:-$HOME/.config}/yeet"
state_dir="${XDG_STATE_HOME:-$HOME/.local/state}/yeet"

targets=(
  "$HOME/.local/bin/yeet-body"
  "$HOME/.local/bin/yeet"
  "$ext_dir"
)

if [[ "$purge" == 1 ]]; then
  targets+=("$cfg_dir" "$state_dir")
fi

if [[ "$dry_run" == 1 ]]; then
  echo "Yeet uninstall (dry-run; nothing will be deleted):"
else
  echo "Yeet uninstall:"
fi

removed_any=0
for t in "${targets[@]}"; do
  if [[ -e "$t" || -L "$t" ]]; then
    removed_any=1
    if [[ "$dry_run" == 1 ]]; then
      echo "  [would remove] $t"
    else
      rm -rf "$t"
      echo "  [removed] $t"
    fi
  fi
done

if [[ "$removed_any" == 0 ]]; then
  echo "  Nothing to remove."
fi

echo
if [[ "$purge" == 0 ]]; then
  echo "Note: User config and state directories were preserved:"
  echo "  - $cfg_dir"
  echo "  - $state_dir"
  echo "Remove them manually or re-run with --purge if you want a full cleanup."
fi
echo "If you enabled the GNOME Shell extension in your live session, you can also run:"
echo "  gnome-extensions disable yeet@local"
