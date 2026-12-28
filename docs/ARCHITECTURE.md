# Yeet Architecture

Yeet separates **reasoning**, **real-time motor execution & OS safety**, and **compositor telemetry** across three isolated processes. Even if the LLM is prompt-injected, hallucinates, or crashes, the Rust body enforces hard physical and security boundaries before any input reaches Wayland.

---

## System Overview

```text
                       Voice (PipeWire) / CLI / Web Viewer
                                       │
                                       ▼
 ┌──────────────────────────────────────────────────────────────────────────┐
 │  brain/  (Python >= 3.12 — Unified ReAct Agent & Session Daemon)         │
 │  • UnifiedAgent loop + Observation-ID grounding (o1, o2, … -> done)      │
 │  • OpenAI-compatible vision+tools ModelClient + adaptive vision tiers    │
 │  • 3-tier tool hierarchy + dynamic pkgutil PluginRegistry                │
 │  • Parallel background coder (bg_tasks.py + file_locks.py + UndoLedger)  │
 │  • Scoped persistent hint memory (hints.py) & Layer-2 consequence judge  │
 │  • PipeWire VoiceClient (Kokoro TTS + streaming Whisper/Parakeet STT)    │
 │  • Loopback live web viewer (127.0.0.1:8765)                             │
 └─────────────────────────────────────┬────────────────────────────────────┘
                                       │  Unix Socket ($XDG_RUNTIME_DIR/yeet/body.sock)
                                       │  0600 permissions, newline-delimited JSON-RPC
                                       ▼
 ┌──────────────────────────────────────────────────────────────────────────┐
 │  body/  (Rust — Real-Time Motor Daemon & Layer-1 Kernel Firewall)        │
 │  • Lock-free atomic Hands epoch (Free / Frozen / Stopped)                │
 │  • Kernel Safety Firewall: lock screen, auth modals, monitor clamping,   │
 │    own-UI exclusion, focus-monitor keys guard, Luhn card blocking,       │
 │    single-use screen-state-bound approval tokens                         │
 │  • 120Hz+ minimum-jerk Reflex motor thread (auto-release on halt/drop)   │
 │  • PipeWire ScreenCast + XDG RemoteDesktop / libei (or mutter-direct)    │
 └─────────────────────────────────────┬────────────────────────────────────┘
                                       │  Session D-Bus (org.yeet.Shell)
                                       ▼
 ┌──────────────────────────────────────────────────────────────────────────┐
 │  extension/  (GJS — Thin GNOME Shell 50 Bridge: yeet@local)              │
 │  • Hardware vs. virtual EIS input discrimination (Mutter input watch)    │
 │  • Live window geometry, focus, stack order, & Shell/polkit modal facts  │
 │  • Floating status bar + hardware-guarded approval prompt                │
 │  • Temporary visual overlay (badges, highlights, auto-fade)              │
 └──────────────────────────────────────────────────────────────────────────┘
```

Control IPC for CLI commands (`yeet say`, `yeet status`, `yeet stop`, `yeet continue`) uses a separate user-private Unix socket at `$XDG_RUNTIME_DIR/yeet/brain.sock`.

---

## Layer-by-Layer Breakdown

### 1. `body/` — Rust Motor Daemon & Layer-1 Kernel Firewall (`yeet-body`)

`yeet-body` is a single compiled Rust binary (`body/src/`) with zero Python or LLM dependencies:

- **`hands.rs` (Atomic Hands Epoch):** Lock-free state machine (`Free`, `Frozen`, `Stopped`) paired with a monotonically increasing epoch counter. Every synthetic input event checks `Hands::may_act(epoch)` before emission.
- **`firewall.rs` (Layer-1 Kernel Safety Firewall):** Deterministic, unbypassable checks enforced in Rust before any pointer or keyboard event is dispatched:
  - Hands must be `Free` at the expected epoch.
  - Screen must not be locked, and no GNOME Shell auth/keyring/polkit modal may be active.
  - Pointer coordinates are strictly clamped to the controlled monitor and blocked inside Yeet's own floating UI rects.
  - Keyboard input requires known window focus on the controlled monitor and rejects auth/password windows.
  - Payment card numbers (Luhn-valid 13–19 digit sequences, even typed across chunks or obfuscated with invisible/fullwidth characters) are blocked.
  - Hard-risk actions require a single-use approval token bound to the current screen state.
- **`reflex.rs` & `keymap.rs` (120Hz+ Minimum-Jerk Reflex Thread):** Dedicated OS thread driving smooth minimum-jerk pointer trajectories (`MoveTo`, `Click`, `DragPath`, `Scroll`, `Glide`) and key input (`Type`, `KeyCombo`, `KeySequence`). Tracks every pressed button and key and automatically releases all held inputs on halt, cancel, socket disconnect, panic, or `SIGINT`/`SIGTERM`.
- **`portal.rs` & `screen.rs` (Wayland Capture & Virtual Input):** Supports three backends:
  - `--mode portal`: XDG Desktop Portal `ScreenCast` + `RemoteDesktop` with `libei` (`reis`) and PipeWire frame capture (persisting restore tokens in `~/.local/state/yeet/portal-restore-token`).
  - `--mode private` (`--features mutter-direct`): Direct Mutter screen/input session exclusively inside an isolated headless GNOME Shell 50 sandbox.
  - `--mode mock`: In-process `MockSink` + synthetic frames for deterministic offline tests.
- **`shell.rs` (D-Bus Link to `yeet@local`):** Subscribes to `org.yeet.Shell` for live `ShellFacts`, device claiming (to distinguish Yeet's own virtual EIS devices from physical hardware), approval responses, and immediate hardware-input halt signals.
- **`server.rs` (JSON-RPC Server):** Serves `$XDG_RUNTIME_DIR/yeet/body.sock` (`0600`) with frame capture, resizing (`fast_image_resize` + `jpeg-encoder`), motor ops, firewall state, and broadcast events.

### 2. `extension/` — Thin GNOME Shell 50 Bridge (`yeet@local`)

The GNOME Shell extension (`extension/`) intentionally contains no AI logic and exports `org.yeet.Shell` on the session D-Bus:

- **`lib/inputWatch.js` & `lib/inputPolicy.js` (Hardware vs. EIS Discrimination):** Distinguishes physical libinput mouse/keyboard activity from Yeet's claimed virtual EIS devices. Any physical user input immediately signals `yeet-body` to halt `Hands` without waiting for Python.
- **`lib/facts.js` (Live Window & Modal Facts):** Publishes authoritative window lists (`id`, `app_id`, `title`, `monitor`, `focused`, `rect`, `pid`, `minimized`, `stack`), monitor geometry, lock-screen status, and active Shell/polkit/keyring modals.
- **`lib/ui.js` (Floating Bar, Approvals, & Overlays):** Renders the floating status bar, hardware-guarded approval prompts (which reject synthetic clicks inside their own rect), and auto-fading visual overlays.

### 3. `brain/` — Python ReAct Agent & Session Daemon (`yeet`)

The Python layer (`brain/src/yeet/`) orchestrates reasoning, tool routing, safety review, background coding, voice, and observability:

- **`agent.py`:** `UnifiedAgent` ReAct loop, context hygiene, Observation-ID verification, continuous play handling, and mid-task guidance injection.
- **`daemon.py` & `cli.py`:** `SessionDaemon` supervisor, Unix control socket (`brain.sock`), slash commands (`/model`, `/log`, etc.), interactive `yeet test`, headless `yeet start`, `yeet say`, `yeet doctor`, `yeet report`, `yeet triage`, `yeet undo`, and `yeet plugins`.
- **`model.py` & `config.py`:** Typed TOML config (`~/.config/yeet/config.toml`), built-in (`local`, `ollama`, `lmstudio`) and custom `[model.presets.<name>]` resolution, OpenAI-compatible vision+tool client, and adaptive vision tier resolution.
- **`safety.py` & `undo.py`:** Layer-2 consequence judge (`normal` vs. `careful` care modes) and persistent `UndoLedger` (`~/.local/state/yeet/undo`) supporting single-step or full-job rollback (`yeet undo --job`).
- **`viewer.py`:** Loopback HTTP/MJPEG live desktop stream and control HUD (`http://127.0.0.1:8765/`) with a live model selector, voice/TTS toggles, Stop/Continue controls, approval buttons, and background-task Apply/Discard/Undo controls (requests are typed in the terminal that started Yeet or spoken via voice, not in a browser chat composer).
- **`perf.py` & `trace.py`:** Structured telemetry (`~/.local/state/yeet/logs/perf.jsonl`), debug/trace key-frame capture, `yeet report` / `yeet triage`, and optional `yeet export-training` JSONL export (redacting excluded sensitive apps).

---

## Key Subsystems

### Unified ReAct Loop & Observation-ID Grounding

Every tool execution produces a sequential **Observation ID** (`[o1]`, `[o2]`, `[o3]`, …) scoped to the current job. When `UnifiedAgent` finishes a task and calls the `done` tool, it **must cite valid Observation IDs** from the current job proving completion. Claims that omit valid IDs or reference nonexistent IDs are rejected by the agent loop, preventing ungrounded "hallucinated success" completions.

### Adaptive Vision Resolution Tiers

Rather than sending full 1080p screenshots on every turn, `resolve_capture_spec()` in `brain/src/yeet/config.py` selects `(max_width, jpeg_quality)` per capture tier while enforcing a hard **`MIN_UI_READING_WIDTH = 768`** floor (ensuring small UI controls and text remain legible):

| Tier | Purpose | Width Policy | JPEG Quality |
| --- | --- | --- | --- |
| `high` | Dense UI, fine text, small targets, or zoom verification | `max(1600, standard)` when `standard >= 1280`, else `max(1280, standard)` | `80` |
| `standard` | Default overview captures | `overview_width` (default `1024`, auto-raised to `vision_floor_width` when unset) | `76` |
| `lite` | Fast post-action verification | `lite_width` if configured, else `min(standard, max(768, vision_floor_width))` | `74` |
| `watch_coarse` | Polling screen changes (`watch_until`) | `watch_coarse_width` if configured, else `768` (or `960` cropped / floor uncropped on floor models) | `70` |
| `watch_text` | Text-sensitive `watch_until` checks | `768` on scaling models, `960` cropped / floor uncropped on floor models | `72` |

**Automatic Vision Floor:** Models with fixed-token or high-minimum-resolution vision encoders (auto-detected for Qwen4 model IDs at `1280px`, or explicitly configured via `vision_floor_width` in `[model.presets.<name>]`) automatically raise the effective capture floor so resolution is never wasted below the encoder's sweet spot.

### 3-Tier Tool Hierarchy & Dynamic `pkgutil` Plugin Registry

Yeet organizes tools into three tiers so the agent uses the fastest, most reliable interface available:

1. **Tier 1 — Direct OS, Files, Shell & Notebook:** Direct file read/write/search (`file_search.py`), tokenized read-only shell (`shlex` allowlist preventing command injection, process substitution, and overwrite flags), GSettings queries, image operations (`image_ops.py`), and structured scratchpad (`notebook.py`).
2. **Tier 2 — Structured UI & Web Inspection:**
   - **Read-Only CDP (`cdp.py`):** Strict allowlist of read-only Accessibility, DOM, and Page inspection calls against Chrome/Chromium (with password field redaction). All actual clicks and typing still go through `yeet-body` + `libei`.
   - **Desktop AT-SPI (`a11y.py`):** Structured accessibility tree inspection (`ui_controls`) for native GTK/Qt/Electron apps.
3. **Tier 3 — Vision & 120Hz+ Reflex Motor:** Screen capture + Set-of-Mark (`som.py`) + smooth minimum-jerk pointer and keyboard execution via `yeet-body`, plus visual polling (`watch.py`).

**Plugin Architecture (`plugin_api.py` & `plugins/__init__.py`):**
- Built-in plugins under `brain/src/yeet/plugins/` (`browser_cdp`, `code_delegate`, `desktop_a11y`, `file_search`, `gsettings`, `hints`, `image_edit`, `notebook`, `watch_until`) are dynamically discovered once at startup via `pkgutil.iter_modules()` in `<2ms`.
- User drop-in Python plugins in `~/.config/yeet/plugins/` (plus `YEET_PLUGINS_DIR` or `[plugins].extra_dirs`) use the exact same `ToolPlugin` interface.
- Tool dispatch (`classify_risk` and `execute`) uses O(1) dictionary routing. Disabled or unavailable plugins are omitted from both tool schemas and system prompt hints, saving tokens on every turn. Broken plugins are isolated into `load_errors` and never crash startup.

### Parallel Background Coding Worker (`bg_tasks.py` & `file_locks.py`)

Long or multi-file coding edits can be delegated to a background worker (`code_delegate` plugin -> `bg_tasks.py`) while the foreground desktop agent continues interacting with the user:

- **Atomic File Checkout Mutex (`file_locks.py`):** `FileLockRegistry.checkout()` acquires all-or-nothing canonical-path leases before a background task runs, preventing foreground tools and concurrent background workers (up to `MAX_ACTIVE_TASKS = 2`) from clobbering the same file.
- **Optimistic SHA-256 CAS Conflict Detection:** Before writing changes, each target file's SHA-256 hash is verified against its checkout snapshot. External edits trigger a clean `conflict` state rather than silent overwrites.
- **Atomic Writes & Rollback:** Edits are written via sibling temp files + `fsync` + `os.replace`, and recorded in the `UndoLedger` so a background coding job can be rolled back cleanly with `yeet undo`.
- **Optional Dedicated Coder Model:** Defaults to the active primary model, or can target a separate preset/URL via `[model].coder` (`YEET_CODER`).

### Continuous Interactive Play & Scoped Persistent Hint Memory

- **Continuous Interactive Play (`agent.py`):** For ongoing interactive activities (such as games or multi-step live sessions), the agent detects continuous-play intent, holds premature `done` calls while the activity is still in progress (allowing user guidance or pivot commands to redirect or stop play at any turn), and relaxes single-turn strike thresholds appropriately.
- **Scoped Persistent Hint Memory (`hints.py`):** User coaching rules and site/app playbooks are stored in `~/.local/state/yeet/hints.json` (scoped to `"global"` or a normalized domain/app identifier such as `"example-store.com"` or `"image-editor"`):
  - Reloads cleanly across processes when `(st_mtime_ns, st_size)` changes.
  - Enforces strict caps (`MAX_STORED_HINTS = 60`, `MAX_HINT_CHARS = 240`, up to `8` global + `8` scoped injected per turn) to prevent prompt bloat.
  - Rejects prompt-injection, safety-bypass, credential, and exfiltration patterns before saving.
  - Performs token-based context retrieval so only relevant playbooks enter the prompt.

### PipeWire Voice & Streaming STT Pipeline (`voice.py`)

When `--voice` is enabled, `VoiceClient` and `MicVadLoop` provide low-latency conversational control:

- **Capture & Adaptive VAD:** Streams 16kHz mono s16le PCM from PipeWire `pw-record` with speech-aware adaptive VAD and early empty-noise abort so room hum never stalls capture.
- **Streaming STT Peeks:** Sends incremental rolling peeks (~200ms cadence) to Whisper or Parakeet STT (`:8881` by default, or `tools/local-stt-server.py` on `:8882`) with optional custom `hotwords` and automatic `YEET_STT_FALLBACK_URL` failover.
- **Addressed-Speech Gating & Open Mic:** In default wake-word mode (`"computer"`), mid-sentence wake extraction ignores side chatter and opens a conversational follow-up window; `--open-mic` listens continuously without a wake word for quiet solo rooms.
- **TTS with Instant Barge-In:** Synthesizes speech via Kokoro TTS (`:8880`) and supports immediate `hush()`, in-flight synthesis abort, echo-overlap tracking, subtle earcon chimes, and natural spoken approvals, stops, pivots, and resumes.

### Private Headless GNOME Shell 50 Sandbox

`./tools/sandbox-test.sh` creates a fully isolated desktop environment under `~/.cache/yeet-sb-<pid>` (kept short for the 108-byte Unix socket path limit, never `/tmp`):

1. Spawns private **session** and **system** `dbus-daemon` instances so host `logind`, GDM, and polkit are untouched.
2. Starts a private **PipeWire + WirePlumber** instance with hardware ALSA/Bluetooth/V4L2 monitors disabled (while passing `YEET_AUDIO_RUNTIME_DIR` pointing to the host runtime directory so host mic and TTS audio work live).
3. Installs and enables `yeet@local` inside the sandbox's private `XDG_DATA_HOME` and keyfile GSettings backend only, plus a private AT-SPI bus for Tier-2 `ui_controls`.
4. Boots `gnome-shell --headless --wayland --virtual-monitor 1920x1080` on a dedicated `WAYLAND_DISPLAY`.
5. Exports `YEET_PRIVATE_SESSION=1` and runs `yeet test --mode private --connector Meta-0 --size 1920x1080 --view-port 8765`.

**Isolation vs. Persistence:** The disposable virtual GNOME Wayland desktop, app windows, browser profiles, and sandbox `XDG_CONFIG_HOME`/`XDG_DATA_HOME`/`XDG_RUNTIME_DIR` under `~/.cache/yeet-sb-<pid>` are cleaned up on exit. Saved files in `~/Yeet-files` (`YEET_FILES_DIR`), logs in `~/.local/state/yeet/logs` (`YEET_LOG_DIR`), and normal file paths accessed under `$HOME` persist on disk.

**Hard Refusal Guard:** Inside `body/src/portal.rs`, `open_mutter_private()` explicitly refuses to run unless `YEET_PRIVATE_SESSION=1` **and** neither `XDG_RUNTIME_DIR` nor `DBUS_SESSION_BUS_ADDRESS` points at `/run/user/*`. This makes it structurally impossible for `private` mode to attach to a live user desktop session.
