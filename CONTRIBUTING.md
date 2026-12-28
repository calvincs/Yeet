# Contributing to Yeet

Contributions are welcome! Yeet is structured across three focused layers:

- `body/` — Rust motor, capture, and Kernel Safety Firewall (`yeet-body`)
- `extension/` — Thin GNOME Shell 50 GJS bridge (`yeet@local`)
- `brain/` — Python ReAct agent, dynamic plugins, voice pipeline, and viewer (`yeet`)

## Development Workflow

1. **Check prerequisites:**
   ```bash
   ./tools/preflight.sh
   ```
2. **Run the full offline & IPC test suite before and after changes:**
   ```bash
   ./tools/test-all.sh
   ```
   This runs Rust `cargo build` + `cargo test` + `cargo clippy --all-targets -- -D warnings`, `glib-compile-schemas --dry-run` + `gjs -m extension/tests/unit.js`, and `cd brain && uv run --extra dev pytest -q`.
3. **Test desktop interactions safely in the isolated sandbox:**
   ```bash
   ./tools/sandbox-test.sh
   ```
   Never write automated tests that send synthetic pointer/keyboard input to a developer's live GNOME desktop session.

## Code Guidelines

- **No hardcoded sites, hosts, or user-specific values in core code:** Put user/machine preferences in `~/.config/yeet/config.toml` (`[model.presets.<name>]`, `[voice] hotwords`, etc.), `~/.config/yeet/preferences.md`, or drop-in plugins.
- **Keep plugins dynamic & capability-gated:** Add new optional capabilities as plugins under `brain/src/yeet/plugins/` (or user drop-ins in `~/.config/yeet/plugins/`) implementing `is_available(runtime)` so machines without optional binaries/libraries degrade cleanly. See [docs/PLUGINS.md](docs/PLUGINS.md).
- **Preserve safety invariants:** Any change touching input injection, approvals, shell/file execution, CDP, or persistent memory must include unit tests covering the failure/refusal path. See [docs/SAFETY.md](docs/SAFETY.md).
- **Never commit personal configs:** Keep `config.toml`, `preferences.md`, and `.env` untracked (they are ignored by `.gitignore`); update `config.example.toml` when adding new config keys.
