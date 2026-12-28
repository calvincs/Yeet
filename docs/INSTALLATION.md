# Installation Guide

This guide covers installing Yeet on Linux, configuring an OpenAI-compatible vision+tool LLM backend, setting up the optional PipeWire voice pipeline, verifying everything safely, and uninstalling cleanly.

---

## Supported Environments

| Mode | Requirements | Use Case |
| --- | --- | --- |
| **Isolated Sandbox (`./tools/sandbox-test.sh`)** | Linux, GNOME Shell 50+, PipeWire, `libpipewire-0.3`, `libei-1.0`, Rust, `uv`, Python >= 3.12 | Safe interactive desktop testing in a private headless virtual desktop (`Meta-0`) with a live web viewer (`http://127.0.0.1:8765/`). |
| **Live Desktop (`yeet start --mode portal`)** | Linux Wayland + XDG Desktop Portal (`RemoteDesktop` + `ScreenCast`). GNOME Shell 50+ recommended for `yeet@local` window/modal facts, floating bar, and hardware takeover. | Live co-pilot control of a real monitor. |
| **Mock / CI (`yeet test --mode mock`, `./tools/test-all.sh`)** | Any Linux host with Rust, `uv`, Python >= 3.12, `gjs`, `glib-compile-schemas` | Offline unit/IPC tests and prompt/tool verification without a live Wayland desktop. |

---

## 1. System Packages

`yeet-body` links against PipeWire (`libpipewire-0.3`) and `libei` (`libei-1.0`), and uses `pipewire-rs` which invokes `bindgen` via `libclang`. The GNOME Shell extension needs `glib-compile-schemas` to compile GSettings schemas and `gjs` to run JS unit tests.

### Ubuntu / Debian

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential pkg-config clang libclang-dev \
  libpipewire-0.3-dev libei-dev \
  gjs libglib2.0-bin \
  pipewire pipewire-utils
```

Optional browser for Tier-2 read-only Chrome DevTools Protocol (CDP) automation:
```bash
# Install Chromium (or install Google Chrome from Google's apt repository)
sudo apt-get install -y chromium || sudo apt-get install -y chromium-browser
```

### Fedora

```bash
sudo dnf install -y \
  gcc pkgconf-pkg-config clang clang-devel \
  pipewire-devel libei-devel \
  gjs glib2 \
  pipewire pipewire-utils
```

Optional browser for Tier-2 CDP:
```bash
sudo dnf install -y chromium
```

### Arch Linux

```bash
sudo pacman -S --needed \
  base-devel pkgconf clang \
  pipewire libei \
  gjs glib2
```

Optional browser for Tier-2 CDP:
```bash
sudo pacman -S --needed chromium
```

> **Note:** For sandbox AT-SPI accessibility inspection (`ui_controls`), ensure your distro's AT-SPI bus launcher is installed (typically `at-spi2-core`, providing `/usr/libexec/at-spi-bus-launcher`, which is already present on standard GNOME installs).

---

## 2. Install Rust (`rustup`) and `uv`

Yeet's `body/` uses Rust Edition 2024, and `brain/` requires Python >= 3.12 managed by `uv`.

```bash
# Rust toolchain
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"

# uv (Python package & environment manager)
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Ensure `~/.cargo/bin` and `~/.local/bin` are on your `PATH` (add to `~/.bashrc` or `~/.zshrc`):

```bash
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
```

---

## 3. Run the Installer (`./tools/install.sh`)

Clone the repository and run `./tools/install.sh`:

```bash
./tools/install.sh
```

### What `./tools/install.sh` Does

1. **Builds `yeet-body` in release mode** (`--features mutter-direct` by default, automatically falling back to `--features portal` if `mutter-direct` build fails) and installs it to `~/.local/bin/yeet-body`.
2. **Compiles GSettings schemas and installs the GNOME Shell extension** `yeet@local` into `~/.local/share/gnome-shell/extensions/yeet@local`. By default, it does **not** enable the extension in your live desktop session.
3. **Syncs the Python virtual environment** in `brain/` via `uv sync` and symlinks `brain/.venv/bin/yeet` to `~/.local/bin/yeet`.
4. **Seeds default configuration** by copying `config.example.toml` to `~/.config/yeet/config.toml` if it does not already exist (existing configs are never overwritten).

### Installer Options

| Flag | Effect |
| --- | --- |
| *(none)* | Builds `yeet-body` with `--features mutter-direct` (supports `portal`, `private` sandbox, and `mock` modes). Leaves `yeet@local` disabled in live GNOME. |
| `--portal` | Builds `yeet-body` with `--features portal` only (XDG Portal + `mock`; omits private headless `mutter-direct` mode). |
| `--enable` | Opt-in: runs `gnome-extensions enable yeet@local` after installation. On a fresh install, GNOME Shell requires logging out and back in before a newly installed extension can be enabled. |
| `-h`, `--help` | Show usage help. |

### Building Against a Custom Sysroot (`$YEET_SYSROOT`)

If `libpipewire-0.3` or `libei-1.0` development headers are staged in a non-system sysroot (for example, on an immutable host or unprivileged build environment), `tools/env.sh` automatically detects `$YEET_SYSROOT` (or `<repo>/.sysroot` if present) and configures `PKG_CONFIG_PATH`, `LIBRARY_PATH`, `LD_LIBRARY_PATH`, and `PKG_CONFIG_SYSROOT_DIR`:

```bash
YEET_SYSROOT=/path/to/sysroot ./tools/install.sh
```

---

## 4. Configure a Vision + Tool-Calling LLM Backend

Yeet talks to any **OpenAI-compatible `/v1/chat/completions` + `/v1/models` server** that supports **image inputs (vision)** and **function/tool calling**.

### Built-In Local Presets

| Preset | Base URL | Typical Server |
| --- | --- | --- |
| `local` *(default)* | `http://127.0.0.1:8000/v1` | vLLM, SGLang, `llama-server` (`llama.cpp`) |
| `ollama` | `http://127.0.0.1:11434/v1` | Ollama (`ollama serve`) |
| `lmstudio` | `http://127.0.0.1:1234/v1` | LM Studio local server |

By default, Yeet sets `model = "auto"` and discovers the active model ID from `GET <base_url>/models`.

### Example Local Servers

- **vLLM:**
  ```bash
  vllm serve <vision-tool-model-id> --host 127.0.0.1 --port 8000 --enable-auto-tool-choice --tool-call-parser hermes
  ```
- **llama.cpp (`llama-server`):**
  ```bash
  llama-server -m /path/to/model.gguf --mmproj /path/to/mmproj.gguf --host 127.0.0.1 --port 8000 --jinja
  ```
- **SGLang:**
  ```bash
  python3 -m sglang.launch_server --model-path <vision-tool-model-id> --host 127.0.0.1 --port 8000
  ```
- **Ollama:**
  ```bash
  ollama pull <vision-tool-model>
  yeet test --model ollama
  ```
- **LM Studio:** Enable the Local Server on port `1234` with a vision+tools model loaded, then run `yeet test --model lmstudio`.

### Remote LAN GPU Server (Custom Named Preset)

Edit `~/.config/yeet/config.toml` to define named presets under `[model.presets.<name>]`:

```toml
[model]
primary = "remote"
reasoning_effort = "low"      # none | low | medium | high
max_parallel = 2
timeout_s = 120

[model.presets.remote]
base_url = "http://my-gpu-box.local:8000/v1"
label = "Remote GPU Server"
model = "auto"
default_reasoning = "low"
max_parallel = 2
timeout_s = 120
# Optional: set if your model's vision encoder has a minimum effective width (e.g. 1280 for Qwen4)
# vision_floor_width = 1280
```

You can also point Yeet at any endpoint on the fly with `--model http://host:port/v1` or `YEET_MODEL_URL=http://host:port/v1`.

---

## 5. Optional Voice Pipeline (TTS & STT)

Voice mode is optional and off by default. When enabled (`--voice`), Yeet captures microphone audio via PipeWire (`pw-record`), streams audio to an STT endpoint, and plays spoken prompts/replies via TTS (`pw-play` / `ffplay`).

Default endpoints in `~/.config/yeet/config.toml`:

```toml
[voice]
enabled = false
speak = true
earcons = true
wake_word = "computer"
tts_url = "http://127.0.0.1:8880"   # Kokoro-FastAPI (OpenAI /v1/audio/speech)
tts_voice = "af_heart"
tts_speed = 1.0
stt_url = "http://127.0.0.1:8881"   # Parakeet or Whisper STT (/transcribe or /v1/audio/transcriptions)
hotwords = []
```

### Text-to-Speech (Kokoro on `:8880`)

Run any Kokoro-FastAPI or OpenAI-compatible `/v1/audio/speech` server on `http://127.0.0.1:8880` (or override with `YEET_TTS_URL` / `[voice].tts_url`).

### Speech-to-Text (Local Whisper or Parakeet)

Yeet includes an optional standalone `faster-whisper` server in `tools/local-stt-server.py` (GPU `large-v3-turbo` `float16` with automatic CPU `int8` fallback, exposing `/health`, `/transcribe`, and OpenAI-compatible `/v1/audio/transcriptions`):

```bash
# Run on default port 8882 (or pass --port 8881 to match config.toml default)
uv run --with faster-whisper python tools/local-stt-server.py --port 8881
```

Or run it on `:8882` and pass `--stt-url`:

```bash
uv run --with faster-whisper python tools/local-stt-server.py
./tools/sandbox-test.sh --voice --open-mic --stt-url http://127.0.0.1:8882
```

You can also point `stt_url` at a Parakeet or remote Whisper server on `:8881`, and optionally configure automatic failover with `YEET_STT_FALLBACK_URL=http://127.0.0.1:8881`.

### Verify Your PipeWire Microphone

List PipeWire audio sources and test recording:

```bash
wpctl status
pw-record --rate 16000 --channels 1 --format s16 /tmp/yeet-mic-test.wav &
PID=$!; sleep 2; kill $PID
pw-play /tmp/yeet-mic-test.wav
rm -f /tmp/yeet-mic-test.wav
```

If you want to pin a specific microphone instead of the default source, pass `--mic "<source name or ID>"` or set `YEET_MIC_TARGET` / `[voice].mic_target`.

---

## 6. Verification

Run the full verification pipeline in order:

```bash
# 1. Read-only prerequisite & LLM endpoint check
./tools/preflight.sh

# 2. Full offline + IPC test suite:
#    - Rust cargo build, cargo test, cargo clippy (--features mutter-direct)
#    - GNOME Shell extension schema validation + GJS unit tests
#    - Python pytest suite
./tools/test-all.sh

# 3. Read-only Yeet runtime/model/voice diagnostics
yeet doctor

# 4. Interactive isolated headless GNOME Shell 50 sandbox
./tools/sandbox-test.sh
```

In sandbox mode, open `http://127.0.0.1:8765/` in your browser to see the virtual desktop and interact with Yeet safely.

---

## 7. Uninstalling

Remove the installed binaries (`~/.local/bin/yeet-body`, `~/.local/bin/yeet`) and GNOME Shell extension (`~/.local/share/gnome-shell/extensions/yeet@local`) while preserving your config and state:

```bash
# Preview what will be removed
./tools/uninstall.sh --dry-run

# Remove binaries & extension (keeps ~/.config/yeet and ~/.local/state/yeet)
./tools/uninstall.sh

# Full cleanup including config, logs, traces, hints, and undo ledger
./tools/uninstall.sh --purge
```

If you previously enabled the extension in your live desktop session, disable it too:

```bash
gnome-extensions disable yeet@local
```

---

## Troubleshooting

### `Unable to find libclang` during `cargo build`
`pipewire-rs` uses `bindgen`, which requires `libclang`. Install `clang` and `libclang-dev` (Ubuntu/Debian), `clang-devel` (Fedora), or `clang` (Arch). If `libclang.so` is in a non-standard directory, export `LIBCLANG_PATH=/path/to/dir`.

### `libpipewire-0.3` not found by `pkg-config`
Install `libpipewire-0.3-dev` (Ubuntu/Debian), `pipewire-devel` (Fedora), or `pipewire` (Arch). If building from a custom sysroot, set `YEET_SYSROOT=/path/to/sysroot`.

### `yeet: command not found` after `./tools/install.sh`
Ensure `~/.local/bin` is on your `PATH`:
```bash
export PATH="$HOME/.local/bin:$PATH"
```

### `gnome-extensions enable yeet@local` says extension not found
GNOME Shell discovers newly installed user extensions on session start. Log out of your Wayland session and log back in, then run `gnome-extensions enable yeet@local`.

### `yeet-body --mode private` refuses to start
By design, `yeet-body --mode private` refuses to run unless `YEET_PRIVATE_SESSION=1` is set and both `XDG_RUNTIME_DIR` and `DBUS_SESSION_BUS_ADDRESS` point outside `/run/user/*`. Always launch private headless mode through `./tools/sandbox-test.sh`.

### `yeet doctor` reports `[FIX] active (local): http://127.0.0.1:8000/v1`
No OpenAI-compatible model server is listening at the configured URL. Start your local server (vLLM, `llama-server`, Ollama, LM Studio) or point Yeet at another server via `--model ollama`, `--model http://host:port/v1`, or `~/.config/yeet/config.toml`.

### Sandbox starts, but Chrome CDP tools are unavailable
Install `google-chrome` or `chromium`. `./tools/sandbox-test.sh` automatically configures Chrome/Chromium as the default sandbox browser with `YEET_CDP_PORT=9229` so Tier-2 read-only CDP tools work out of the box.

### Voice mode picks the wrong microphone or fails to record
Run `wpctl status` to confirm PipeWire audio is active and identify the desired input source name or node ID, then launch with `--voice --mic "<name-or-id>"`. Note that inside `./tools/sandbox-test.sh`, Yeet automatically routes mic capture and TTS playback to your **host** PipeWire via `YEET_AUDIO_RUNTIME_DIR` while keeping virtual desktop audio isolated.
