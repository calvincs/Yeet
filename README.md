# Yeet

**A local-first Linux Wayland desktop co-pilot with vision, voice, and OS-enforced safety.**

Yeet pairs a vision-and-tool-calling LLM with a process-isolated Rust motor/firewall daemon and a thin GNOME Shell 50 bridge. It can read files, run safe read-only shell commands, inspect browsers via read-only Chrome DevTools Protocol (CDP) and desktop UI via AT-SPI, see and operate any graphical app on Wayland, delegate parallel background coding edits, and converse hands-free over PipeWire voice—while keeping every mouse click and keystroke behind deterministic, Rust-enforced safety invariants.

---

## Feature Highlights

- **Process-Isolated Kernel Safety Firewall (`yeet-body`):** Monitor bounds clamping, own-UI exclusion, lock-screen and auth-modal blocking, focus-monitor keyboard guarding, Luhn payment-card blocking, and single-use screen-state-bound approval tokens are enforced in Rust—completely outside the LLM process.
- **Hardware-First Instant Takeover:** Moving a physical mouse or pressing a physical key immediately stops synthetic input inside `yeet-body` and releases all held keys and buttons—no round-trip through Python.
- **3-Tier Tool Hierarchy + Drop-In Plugins:** Prefers fast direct OS/file/notebook tools (Tier 1) and structured read-only CDP/AT-SPI inspection (Tier 2) before falling back to vision and 120Hz+ minimum-jerk pointer/keyboard control (Tier 3). Extensible via built-in and user plugins in `~/.config/yeet/plugins/`.
- **Observation-ID Grounded Agent Loop:** Every tool output receives a sequential Observation ID (`o1`, `o2`, …); completion claims must cite valid IDs from the active job.
- **Adaptive Vision Resolution:** Automatically selects `high`, `standard`, `lite`, `watch_coarse`, or `watch_text` capture tiers with a hard `768px` UI readability floor and automatic high-resolution flooring for fixed-budget vision encoders (such as Qwen4 or custom presets).
- **Parallel Background Coding Worker:** Delegates multi-file code edits concurrently alongside foreground desktop control, protected by atomic file checkout leases (`file_locks.py`), SHA-256 conflict checks, and cross-app `UndoLedger` rollback (`yeet undo`).
- **Hands-Free PipeWire Voice:** Optional continuous `pw-record` VAD, streaming STT peeks, wake-word (`"computer"`) or `--open-mic` mode, TTS barge-in, and spoken approvals.
- **Isolated Headless Virtual Desktop Sandbox:** `./tools/sandbox-test.sh` boots a private headless GNOME Shell 50 desktop (`Meta-0`) with a live browser viewer at `http://127.0.0.1:8765/` and zero impact on your live desktop session.

---

## 3-Layer Architecture

| Layer | Directory | Runtime / Tech | Role |
| --- | --- | --- | --- |
| **Body** | `body/` | Rust (`yeet-body`) | Real-time 120Hz+ reflex motor thread, lock-free atomic `Hands` epoch, Layer-1 Kernel Safety Firewall, PipeWire ScreenCast + XDG RemoteDesktop / `libei`, Unix JSON-RPC server (`$XDG_RUNTIME_DIR/yeet/body.sock`). |
| **Extension** | `extension/` | GJS (`yeet@local`) | Thin GNOME Shell 50 bridge exposing `org.yeet.Shell` on session D-Bus: hardware vs. virtual EIS input discrimination, live window & modal facts, floating status bar, hardware-guarded approval prompt, and temporary overlays. |
| **Brain** | `brain/` | Python >= 3.12 (`yeet`) | Unified ReAct agent loop, OpenAI-compatible vision+tool model client, 3-tier tool runtime, dynamic `pkgutil` plugin registry, Layer-2 consequence judge, `UndoLedger`, background coding worker, scoped hint memory, voice pipeline, and loopback web viewer. |

---

## For Coding Agents: Automated Linux Setup & Verification

> **Instructions for AI coding agents** asked to *"Install and verify Yeet on my Linux machine"*: follow this deterministic sequence in order. Do not skip preflight or safety rules.

### 1. Prerequisites

- **OS & Desktop:** Linux on Wayland. GNOME Shell 50+ is required for the `yeet@local` companion extension and `./tools/sandbox-test.sh` (headless virtual desktop); other Wayland desktops / earlier GNOME versions can run portal mode without the extension (`yeet start --mode portal --no-extension`), and offline tests / `--mode mock` work on any Linux host.
- **Toolchains:** Rust (`rustc` + `cargo` via `rustup`), `uv`, and Python >= 3.12.
- **Native Libraries & GNOME Tooling:** `libpipewire-0.3` dev headers, `libei-1.0` dev headers, `libclang` / `clang` (required by `pipewire-rs` bindgen), `pkg-config`, `gjs`, and `glib-compile-schemas`.
- **Optional Runtime Tools:** `pipewire` (`pw-record` / `pw-play`) for `--voice`; `google-chrome` or `chromium` for Tier-2 CDP browser automation.

### 2. Install System Packages (Pick One Distro)

**Ubuntu / Debian:**
```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential pkg-config clang libclang-dev \
  libpipewire-0.3-dev libei-dev \
  gjs libglib2.0-bin pipewire-utils
```

**Fedora:**
```bash
sudo dnf install -y \
  gcc pkgconf-pkg-config clang clang-devel \
  pipewire-devel libei-devel \
  gjs glib2 pipewire-utils
```

**Arch Linux:**
```bash
sudo pacman -S --needed \
  base-devel pkgconf clang \
  pipewire libei \
  gjs glib2
```

Install Rust and `uv` if not already present:
```bash
command -v cargo >/dev/null || curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
```

### 3. Non-Destructive Install & Verification Sequence

Run these exact steps from the repository root:

```bash
# 1. Read-only environment check (touches nothing in the live session)
./tools/preflight.sh

# 2. Build yeet-body, install extension files (DISABLED by default), sync Python venv, seed ~/.config/yeet/config.toml
./tools/install.sh

# 3. Run full offline & IPC test suite (Rust build/tests/clippy + GNOME schema/GJS unit tests + Python pytest)
./tools/test-all.sh

# 4. Read-only health check (models, optional voice endpoints, sockets, config paths)
#    Note: exits non-zero if no local LLM server is currently running at the configured endpoint;
#    that is expected until the user starts or configures a model server.
yeet doctor

# 5. Optional: interactive isolated headless GNOME Shell 50 sandbox (zero live desktop impact)
#    Only launch if GNOME Shell 50+ is installed and an LLM endpoint is configured/running.
./tools/sandbox-test.sh
```

### 4. Agent Safety Rules (Mandatory)

1. **Never enable the GNOME Shell extension in a live session without explicit user confirmation.** Do **not** pass `--enable` to `./tools/install.sh` and do **not** run `gnome-extensions enable yeet@local` unless the user explicitly asks to enable live desktop control.
2. **Never send synthetic input to the user's live desktop without explicit confirmation.** Do **not** run `yeet start --mode portal` or `yeet test --mode portal` during automated setup/verification.
3. **Always verify offline or inside the isolated sandbox first.** Use `./tools/test-all.sh`, `yeet doctor`, `yeet test --mode mock`, or `./tools/sandbox-test.sh` (which requires `YEET_PRIVATE_SESSION=1` and isolated `XDG_RUNTIME_DIR` / `DBUS_SESSION_BUS_ADDRESS`).
4. **Never commit or overwrite user secrets/config.** `./tools/install.sh` preserves any existing `~/.config/yeet/config.toml`; do not overwrite it without asking.

---

## Quick Start (Humans)

### 1. Safe Sandbox Mode (Recommended First Run)

Boot a completely isolated headless GNOME Shell 50 virtual desktop (`1920x1080`, `Meta-0`) with `yeet@local` pre-enabled inside the sandbox only:

```bash
./tools/sandbox-test.sh
```

Open **`http://127.0.0.1:8765/`** in your browser for the live HTTP/MJPEG virtual desktop stream and control HUD (model selector, voice/TTS toggles, Stop/Continue, approval prompts, and background-task controls). Type requests in the terminal that started Yeet — or speak if `--voice` is enabled (the viewer is a live stream + HUD, not a browser chat composer).

`sandbox-test.sh` isolates a disposable headless GNOME Wayland desktop, app windows, browser profiles, and sandbox config/runtime directories (cleaned up on exit), while saved files in `~/Yeet-files` (`YEET_FILES_DIR`), logs in `~/.local/state/yeet/logs` (`YEET_LOG_DIR`), and normal file paths in `$HOME` persist on disk.

### 2. Connecting an OpenAI-Compatible Vision + Tools LLM

Yeet works with any OpenAI-compatible vision + function-calling server (vLLM, `llama.cpp` server, SGLang, Ollama, LM Studio, or a remote LAN GPU box). Built-in presets:

| Preset | Default URL |
| --- | --- |
| `local` (default) | `http://127.0.0.1:8000/v1` |
| `ollama` | `http://127.0.0.1:11434/v1` |
| `lmstudio` | `http://127.0.0.1:1234/v1` |

Select a preset or direct URL via `--model`, or define reusable named presets in `~/.config/yeet/config.toml`:

```bash
./tools/sandbox-test.sh --model ollama
./tools/sandbox-test.sh --model lmstudio
./tools/sandbox-test.sh --model http://127.0.0.1:8000/v1
```

Or add a custom preset in `~/.config/yeet/config.toml`:

```toml
[model]
primary = "remote"

[model.presets.remote]
base_url = "http://my-gpu-box.local:8000/v1"
label = "Remote GPU Server"
default_reasoning = "low"
max_parallel = 2
timeout_s = 120
```

You can also hot-swap models mid-session using `/model <preset|URL>` or the web viewer dropdown.

### 3. Optional Hands-Free Voice Mode

Add `--voice` (wake word `"computer"`) or `--voice --open-mic` (no wake word, ideal in a quiet room):

```bash
./tools/sandbox-test.sh --voice --open-mic
```

See [Installation — Optional Voice Pipeline](docs/INSTALLATION.md#optional-voice-pipeline-tts--stt) for Kokoro TTS (`:8880`) and Whisper/Parakeet STT (`:8881` / `tools/local-stt-server.py`).

### 4. Live Desktop Control (Portal Mode)

Once you are comfortable with sandbox testing and want Yeet on your real Wayland monitor:

```bash
# Optional: enable the GNOME Shell 50 companion extension (log out and back in first if freshly installed)
gnome-extensions enable yeet@local

# Start the supervised headless daemon on your live XDG RemoteDesktop/ScreenCast portal
yeet start --mode portal
```

Send requests or control a running daemon from any terminal:

```bash
yeet say "Summarize the open PDF in ~/Documents"
yeet status
yeet stop
yeet continue
yeet undo
yeet report
yeet triage
```

---

## Documentation

- **[Installation Guide](docs/INSTALLATION.md)** — Distro packages, Rust/`uv` setup, `./tools/install.sh` flags, LLM backends, optional voice services, verification, uninstall, and troubleshooting.
- **[Architecture Guide](docs/ARCHITECTURE.md)** — 3-layer system design, Unix JSON-RPC & D-Bus boundaries, Observation-ID ReAct loop, adaptive vision tiers, 3-tier tool & plugin architecture, parallel background coder, hint memory, voice pipeline, and private sandbox isolation.
- **[Configuration Reference](docs/CONFIGURATION.md)** — Full `~/.config/yeet/config.toml` schema, custom model presets, environment variables, and `~/.config/yeet/preferences.md`.
- **[Safety Model](docs/SAFETY.md)** — Layer-1 Rust Kernel Firewall invariants, hardware takeover, Layer-2 consequence judge, read-only shell/CDP guards, and `UndoLedger`.
- **[Plugins Guide](docs/PLUGINS.md)** — Built-in tool plugins and authoring drop-in Python plugins in `~/.config/yeet/plugins/`.
- **[Contributing](CONTRIBUTING.md)** & **[Security Policy](SECURITY.md)** — Development workflow, test expectations, and responsible disclosure.

---

## License

MIT — see [LICENSE](LICENSE).
