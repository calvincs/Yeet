# Yeet Configuration & CLI Reference

Yeet is designed to work out of the box with sensible local-first defaults. Every setting in `config.toml` is optional — override only what you need.

---

## Configuration & State File Locations

Yeet follows the XDG Base Directory specification:

| File / Directory | Default Path | Override Env Var | Purpose |
| :--- | :--- | :--- | :--- |
| Main configuration | `~/.config/yeet/config.toml` | `YEET_CONFIG` (or `XDG_CONFIG_HOME`) | Typed TOML configuration for monitor, models, voice, safety, web CDP, plugins, and storage |
| User preferences | `~/.config/yeet/preferences.md` | Resolved next to `config.toml` | Plain-text standing preferences injected into the system prompt (up to 2,000 characters) |
| User drop-in plugins | `~/.config/yeet/plugins/` | `YEET_PLUGINS_DIR`, `[plugins].extra_dirs` | Custom `*.py` or `<pkg>/plugin.py` tool plugins |
| Persistent state root | `~/.local/state/yeet/` | `XDG_STATE_HOME` | Parent directory for logs, traces, undo backups, and persistent hints |
| Performance & event log | `~/.local/state/yeet/logs/perf.jsonl` | `YEET_LOG_DIR` | Structured JSONL session manifest, timings, tool calls, voice events, and errors |
| Rust body daemon log | `~/.local/state/yeet/logs/body.log` | `YEET_LOG_DIR` | Stdout/stderr output from `yeet-body` (mode `0600`) |
| Debug/trace screenshots | `~/.local/state/yeet/logs/frames/` | `YEET_LOG_DIR` | Key-frame or per-turn JPEG captures saved under `--debug` / `--trace` |
| Session traces | `~/.local/state/yeet/traces/` | `XDG_STATE_HOME` | Recorded episode traces (exportable via `yeet export-training`) |
| Undo ledger & backups | `~/.local/state/yeet/undo/` | `XDG_STATE_HOME` | `list.jsonl` and `kept/` pre-write backups (mode `0700`/`0600`) |
| Scoped persistent hints | `~/.local/state/yeet/hints.json` | `XDG_STATE_HOME` | Dynamically retrieved site/app operating hints (mode `0600`) |
| Body Unix socket | `$XDG_RUNTIME_DIR/yeet/body.sock` | `--socket` | JSON-RPC bridge between Python brain and Rust `yeet-body` (mode `0600`) |
| Daemon control socket | `$XDG_RUNTIME_DIR/yeet/brain.sock` | `--brain-socket` | Control socket used by `yeet say`, `stop`, `continue`, and `status` (mode `0600`) |

### Configuration Precedence

Settings are resolved in strict order of precedence (highest to lowest):

1. **CLI flags** (for example `--model`, `--think`, `--voice`, `--connector`, `--size`)
2. **`YEET_*` environment variables**
3. **`~/.config/yeet/config.toml`**
4. **Built-in defaults**

Start from the provided templates in the repository root:

```bash
mkdir -p ~/.config/yeet
cp config.example.toml ~/.config/yeet/config.toml
cp preferences.example.md ~/.config/yeet/preferences.md
```

---

## `config.toml` Section-by-Section Reference

### `[monitor]`

Defines the single controlled display that `yeet-body` captures and restricts pointer/keyboard input to.

```toml
[monitor]
connector = "HDMI-1"
x = 0
y = 0
width = 1920
height = 1080
```

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `connector` | string | `"HDMI-1"` | Wayland/Mutter monitor connector name (e.g. `"HDMI-1"`, `"DP-1"`, `"Meta-0"` in private sandbox mode). |
| `x` | integer | `0` | Monitor X origin in global desktop coordinates. |
| `y` | integer | `0` | Monitor Y origin in global desktop coordinates. |
| `width` | integer | `1920` | Controlled monitor width in pixels. |
| `height` | integer | `1080` | Controlled monitor height in pixels. |

---

### `[model]`

Configures the active OpenAI-compatible vision-language model server, screenshot capture resolution tiers, and optional background coding worker.

Yeet ships with three built-in local-first presets:

| Preset ID | Base URL | Default Reasoning | Description |
| :--- | :--- | :--- | :--- |
| `local` | `http://127.0.0.1:8000/v1` | `"low"` | Default local OpenAI-compatible server (e.g. vLLM, llama.cpp, SGLang) |
| `ollama` | `http://127.0.0.1:11434/v1` | `"none"` | Local Ollama OpenAI-compatible endpoint |
| `lmstudio` | `http://127.0.0.1:1234/v1` | `"none"` | Local LM Studio OpenAI-compatible endpoint |

```toml
[model]
primary = "local"
model = "auto"
reasoning_effort = "low"
max_parallel = 2
timeout_s = 90
overview_width = 1024
# lite_width = 0
# watch_coarse_width = 0
# gateway_url = ""
# max_turns = 1000

# Optional background coding worker overrides
coder = ""
coder_reasoning = "low"
coder_max_tokens = 8192
```

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `primary` | string | `"local"` | Preset name (built-in or custom under `[model.presets.<name>]`) or a direct `http(s)://...` OpenAI-compatible URL. If a bare origin like `http://host:8000` is given, `/v1` is appended automatically. |
| `base_url` | string | *(from preset)* | Explicit OpenAI-compatible base URL override. If set without `primary`, Yeet infers a matching preset if one exists. |
| `model` | string | `"auto"` | Model ID to send in requests. `"auto"` queries `/v1/models` to auto-discover the served model ID. |
| `reasoning_effort` | string | *(preset default)* | Thinking/reasoning budget: `"none"`, `"low"`, `"medium"`, or `"high"`. |
| `max_parallel` | integer | `2` | Maximum concurrent requests shared across foreground turns and background coding tasks. |
| `timeout_s` | float | `120.0` (preset) | Per-request HTTP timeout in seconds (`config.example.toml` sets `90`). |
| `overview_width` | integer | `1024` | Standard screenshot capture width in pixels. Enforced minimum is `768` (`MIN_UI_READING_WIDTH`) to preserve UI text legibility. Auto-bumped to `vision_floor_width` when unset. |
| `lite_width` | integer | `0` | Optional width override for the `lite` capture tier (`0` = automatic, floored at `768`). |
| `watch_coarse_width` | integer | `0` | Optional width override for `watch_until` coarse frames (`0` = automatic, floored at `768`). |
| `vision_floor_width` | integer | `0` | Optional minimum effective vision width for models whose vision encoder has a fixed token floor (e.g. `1280`). |
| `gateway_url` | string | `""` | Optional lifecycle/health gateway base URL (for example an on-demand GPU wake/sleep proxy). Used by `yeet doctor` and `ensure_ready()`. |
| `max_turns` | integer | `1000` | Maximum agent turns before pausing to ask the user whether to continue. |
| `coder` | string | `""` | Optional dedicated preset name or `http(s)://` URL for the `code_delegate` background coding worker. Empty means reuse the active primary model. |
| `coder_reasoning` | string | `"low"` | Reasoning effort for background coding worker requests (`"none"`, `"low"`, `"medium"`, `"high"`). |
| `coder_max_tokens` | integer | `8192` | Maximum output tokens per background coding worker request. |

#### Custom Named Presets: `[model.presets.<name>]`

You can define any number of named presets under `[model.presets.<name>]`. Custom presets take precedence over built-in presets if they share a name or base URL.

Example configuring a remote LAN GPU server:

```toml
[model]
primary = "remote"

[model.presets.remote]
base_url = "http://my-gpu-box.local:8000/v1"
label = "Remote GPU Server"
model = "auto"
default_reasoning = "low"
max_parallel = 2
timeout_s = 120
vision_floor_width = 1280
gateway_url = "http://my-gpu-box.local:8001"
aliases = ["gpu", "lan"]
```

| Preset Key | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `base_url` | **Yes** | — | OpenAI-compatible API base URL (`/v1` appended automatically if path is empty). |
| `label` | No | preset `<name>` | Human-readable display label shown in the live viewer dropdown and status output. |
| `model` | No | `"auto"` | Explicit served model ID or `"auto"` for `/v1/models` discovery. |
| `default_reasoning` | No | `"none"` | Default `reasoning_effort` applied when switching to this preset without `--think`. |
| `max_parallel` | No | `2` | Default parallel request limit for this endpoint. |
| `timeout_s` | No | `120.0` | Default request timeout in seconds. |
| `vision_floor_width` | No | `0` | Minimum screenshot width for models with a vision token floor (e.g. `1280`). |
| `gateway_url` | No | `""` | Optional wake/health gateway URL associated with this server. |
| `aliases` | No | `[]` | Optional list of lowercase shorthand aliases accepted by `--model` and `/model`. |

Once defined in `config.toml`, custom presets **automatically appear everywhere** without code changes:

- **CLI**: `yeet start --model remote` or `yeet test --model gpu`
- **Interactive REPL**: `/model remote` (and listed in `/model` usage help)
- **Live loopback viewer** (`--view-port 8765`): dynamically populates the model selector dropdown using `label` and `id`
- **Health checks**: `yeet doctor` checks all configured presets (read-only)

---

### `[voice]`

Configures PipeWire microphone capture, wake-word / open-mic listening, speech-to-text (STT), text-to-speech (TTS), and subtle audio earcons.

```toml
[voice]
enabled = false
speak = true
speak_mode = "questions"
earcons = true
open_mic = false
wake_word = "computer"
tts_url = "http://127.0.0.1:8880"
tts_voice = "af_heart"
tts_speed = 1.0
stt_url = "http://127.0.0.1:8881"
stt_backend = "auto"
stt_fallback_url = ""
stt_model = "large-v3-turbo"
mic_target = ""
hotwords = []
```

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `enabled` | boolean | `false` | Start with the PipeWire microphone VAD + STT loop enabled automatically. |
| `speak` | boolean | `true` | Master toggle for TTS voice output. |
| `speak_mode` | string | `"questions"` | When to speak aloud: `"off"` (silent), `"questions"` (only approvals/questions), or `"all"` (also read task summaries). |
| `earcons` | boolean | `true` | Subtle audio chimes for wake, accepted, done, and error states. |
| `open_mic` | boolean | `false` | If `true`, accept spoken commands without requiring `wake_word` whenever the mic is active. |
| `wake_word` | string | `"computer"` | Wake word phrase required before commands when `open_mic = false`. |
| `tts_url` | string | `"http://127.0.0.1:8880"` | Local or LAN TTS server base URL (e.g. Kokoro-FastAPI). |
| `tts_voice` | string | `"af_heart"` | Voice ID requested from the TTS server. |
| `tts_speed` | float | `1.0` | TTS playback speed multiplier. |
| `stt_url` | string | `"http://127.0.0.1:8881"` | Primary STT server URL (streaming or HTTP transcription endpoint). |
| `stt_backend` | string | `"auto"` | STT protocol selection: `"auto"`, `"parakeet"`, or `"whisper"`. |
| `stt_fallback_url` | string | `""` | Optional fallback STT endpoint if the primary STT server is unreachable. |
| `stt_model` | string | `"large-v3-turbo"` | Model identifier sent to Whisper-compatible STT endpoints. |
| `mic_target` | string | `""` | PipeWire source name or numeric ID passed to `pw-record` (check `wpctl status`). Empty uses the default source. |
| `hotwords` | list of strings | `[]` | Custom STT vocabulary hints (app names, technical terms, domain names). |

---

### `[safety]`

Controls Layer 2 confirmation strictness and host allowlisting. (Layer 1 Rust kernel firewall invariants are always active and cannot be disabled here — see [SAFETY.md](SAFETY.md).)

```toml
[safety]
care = "normal"
allowed_hosts = ["127.0.0.1", "localhost"]
```

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `care` | string | `"normal"` | `"normal"`: reversible local actions auto-allow (with Undo backups) while irreversible/external/hard-risk acts are judged or asked. `"careful"`: ask before every hard or non-reversible mutating action. |
| `allowed_hosts` | list of strings | `["127.0.0.1", "localhost"]` | Hostnames permitted by `validate_allowed_host()`. |

---

### `[web]`

Configures read-only Chrome DevTools Protocol (CDP) DOM introspection (`browser_cdp` plugin).

```toml
[web]
enabled = true
cdp_port = 9222
```

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `enabled` | boolean | `true` | Enable read-only loopback CDP probing and the `page_snapshot` tool. |
| `cdp_port` | integer | `9222` | Loopback `127.0.0.1` port where Chromium/Chrome exposes `--remote-debugging-port`. |

---

### `[plugins]`

Controls built-in and user drop-in tool plugin loading. See [PLUGINS.md](PLUGINS.md) for the full plugin architecture and authoring guide.

```toml
[plugins]
enabled = []
disabled = []
load_user_plugins = true
extra_dirs = []
```

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `enabled` | list of strings | `[]` | Optional allowlist of plugin names. When empty, all discovered plugins are enabled unless listed in `disabled`. |
| `disabled` | list of strings | `[]` | Plugin names to disable at startup (takes precedence over `enabled`). |
| `load_user_plugins` | boolean | `true` | Load user drop-in plugins from `~/.config/yeet/plugins/`, `YEET_PLUGINS_DIR`, and `extra_dirs`. |
| `extra_dirs` | list of strings | `[]` | Additional directories to scan for drop-in plugins (`~` is expanded). |

---

### `[storage]`

Controls trace retention, Undo ledger disk caps, and privacy exclusions.

```toml
[storage]
keep_traces = true
traces_max_gb = 2.0
traces_keep_days = 30
undo_max_gb = 1.0
undo_keep_days = 7
trace_exclude_apps = [
  "keepassxc", "bitwarden", "1password", "seahorse", "gnome-keyring",
  "bank", "checkout", "paypal", "tax",
]
```

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `keep_traces` | boolean | `true` | Record episode traces under `~/.local/state/yeet/traces/`. |
| `traces_max_gb` | float | `2.0` | Maximum trace storage budget in GiB. |
| `traces_keep_days` | integer | `30` | Maximum age of stored traces in days. |
| `undo_max_gb` | float | `1.0` | Maximum Undo backup disk usage in GiB before oldest non-active backups are pruned. |
| `undo_keep_days` | integer | `7` | Maximum age of Undo ledger backups in days. |
| `trace_exclude_apps` | list of strings | *(sensitive apps list above)* | App/window substrings excluded from trace capture to protect password managers and financial windows. |

---

## Environment Variables (`YEET_*`)

Environment variables override values in `config.toml` (except when explicitly overridden by CLI flags).

| Variable | Overrides / Controls | Example |
| :--- | :--- | :--- |
| `YEET_CONFIG` | Path to `config.toml` (also sets parent dir for `preferences.md` and `plugins/`) | `~/.config/yeet/work.toml` |
| `YEET_MODEL` | `[model].primary` (preset ID or `http(s)://` URL; resets preset-derived fields from `config.toml`) | `ollama` or `http://127.0.0.1:8000/v1` |
| `YEET_PRIMARY` | Alias for `YEET_MODEL` (used if `YEET_MODEL` is unset) | `local` |
| `YEET_MODEL_URL` | `[model].base_url` direct OpenAI-compatible URL override | `http://my-gpu-box.local:8000/v1` |
| `YEET_REASONING` | `[model].reasoning_effort` (`none`, `low`, `medium`, `high`) | `low` |
| `YEET_MAX_PARALLEL` | `[model].max_parallel` | `2` |
| `YEET_MODEL_GATEWAY` | `[model].gateway_url` | `http://my-gpu-box.local:8001` |
| `YEET_OVERVIEW_WIDTH` | `[model].overview_width` (px, min `768`) | `1280` |
| `YEET_LITE_WIDTH` | `[model].lite_width` (px, min `768`) | `896` |
| `YEET_WATCH_COARSE_WIDTH` | `[model].watch_coarse_width` (px, min `768`) | `768` |
| `YEET_CODER` | `[model].coder` (dedicated background coding worker preset or URL) | `remote` |
| `YEET_CODER_REASONING` | `[model].coder_reasoning` | `medium` |
| `YEET_CODER_MAX_TOKENS` | `[model].coder_max_tokens` | `8192` |
| `YEET_EARCONS` | `[voice].earcons` (`1`/`true`/`on`/`yes` or `0`/`false`/`off`/`no`) | `0` |
| `YEET_TTS_URL` | `[voice].tts_url` | `http://127.0.0.1:8880` |
| `YEET_STT_URL` | `[voice].stt_url` | `http://127.0.0.1:8881` |
| `YEET_STT_BACKEND` | `[voice].stt_backend` (`auto`, `parakeet`, `whisper`) | `whisper` |
| `YEET_STT_FALLBACK_URL` | `[voice].stt_fallback_url` | `http://127.0.0.1:8882/v1/audio/transcriptions` |
| `YEET_STT_MODEL` | `[voice].stt_model` | `large-v3-turbo` |
| `YEET_MIC_TARGET` | `[voice].mic_target` (PipeWire source name or ID) | `alsa_input.usb-00.mono` |
| `YEET_AUDIO_RUNTIME_DIR` | Alternate PipeWire runtime dir for voice I/O when running inside an isolated sandbox | `/run/user/1000` |
| `YEET_CDP_PORT` | `[web].cdp_port` | `9222` |
| `YEET_PLUGINS_DIR` | Extra drop-in plugin directories (`:`-separated on Linux) | `~/my-yeet-plugins:/opt/yeet-plugins` |
| `YEET_LOG_DIR` | Directory for `perf.jsonl`, `body.log`, and `frames/` | `/tmp/yeet-logs` |
| `YEET_LOG_LEVEL` | Default log verbosity (`normal`, `debug`, `trace`) | `debug` |
| `YEET_PRIVATE_SESSION` | Must be `1` (with `XDG_RUNTIME_DIR` and `DBUS_SESSION_BUS_ADDRESS` outside `/run/user/*`) to allow `yeet-body --mode private` | `1` |
| `YEET_SANDBOX_DIR` | Working sandbox directory attached to `ToolRuntime` in isolated test sessions | `/tmp/yeet-sandbox` |

---

## CLI Commands

Global option accepted before any subcommand:

- `--config PATH` — load configuration from a custom TOML file.

### Daemon & Interactive Session Commands

| Command | Description |
| :--- | :--- |
| `yeet start [FLAGS]` | Launch the headless supervisor (`yeet-body` + persistent `SessionDaemon`). Default `--mode portal`. |
| `yeet test [FLAGS]` | Launch the interactive REPL supervisor (`yeet-body` + `SessionDaemon` + slash commands). Default `--mode mock`. |
| `yeet say "REQUEST" [FLAGS]` | Send a request to the running daemon over `brain.sock`, or run standalone with `--standalone` / `--mock`. Supports `--yes` (auto-approve Layer 2 prompts in tests), `--model`, `--think`, `--socket`, `--brain-socket`. |
| `yeet stop` | Halt the running daemon immediately (triggers `Hands::stop()`, cancels active jobs/approvals, and releases held keys/buttons). |
| `yeet continue` | Resume hands after a stop. |
| `yeet status` | Print live daemon status JSON (hands state, active model, care mode, voice state, presets). |

Common runtime flags for `yeet start` and `yeet test`:

| Flag | Description |
| :--- | :--- |
| `--mode {portal,private,mock}` | Desktop backend: `portal` (live XDG RemoteDesktop/ScreenCast), `private` (isolated headless GNOME sandbox), or `mock` (no desktop). |
| `--model`, `--primary SPEC` | Active preset name (built-in or custom) or direct `http(s)://` URL. |
| `--think {none,off,low,high}` | Override model reasoning effort. |
| `--voice` | Enable live PipeWire microphone VAD + streaming STT. |
| `--open-mic` | Listen without requiring the wake word. |
| `--speak-mode {off,questions,all}` | Override TTS voice output policy. |
| `--stt-url URL` | Override STT server URL. |
| `--mic TARGET` | Override PipeWire microphone source name or ID. |
| `--debug` | Enable debug logging (Rust debug logs, interim STT peeks, key-frame screenshots). |
| `--trace` | Enable full trace logging (auto-clears prior logs/frames/traces on startup; saves every turn's screenshot + prompt tails). |
| `--flush` | Clear prior logs, frames, and traces on startup before launching. |
| `--max-turns N` | Turns before pausing at a continuation checkpoint (default `1000`). |
| `--connector NAME` | Override controlled monitor connector (e.g. `HDMI-1`, `Meta-0`). |
| `--size WxH` | Override monitor dimensions (e.g. `1920x1080`). |
| `--view-port PORT` | Start the loopback live desktop viewer + control UI on `http://127.0.0.1:PORT/`. |
| `--socket PATH` | Explicit `yeet-body` Unix socket path. |
| `--brain-socket PATH` | Explicit `SessionDaemon` control socket path. |

### Diagnostics, Inspection, Undo & Maintenance Commands

| Command | Description |
| :--- | :--- |
| `yeet doctor [--model SPEC] [--think LEVEL]` | Strictly **read-only** health check for the active model, all configured presets, TTS/STT servers, `yeet-body`, daemon socket, logs, preferences, and hints store. Never wakes a sleeping inference engine. |
| `yeet undo [N]` | Roll back the last `N` entries in the Cross-App Undo Ledger (default `1`). |
| `yeet undo --job [JOB_ID]` | Roll back all changes recorded under the last job, or a specific `JOB_ID`. |
| `yeet plugins [list]` | List all discovered built-in and user drop-in plugins, their tools, enabled state, source path, and any load errors. |
| `yeet report [--last N] [--session ID\|last\|all] [--all]` | Summarize timings, token usage, voice statistics, and errors from `perf.jsonl`. |
| `yeet triage [--session ID\|last\|all] [--job JOB_ID] [--limit N]` | Print a chronological step-by-step timeline (voice → intent → model → tool args/results/frames → errors). |
| `yeet export-training --out FILE [--all]` | Export verified session traces to LoRA-compatible JSONL (`--all` includes incomplete/failed jobs). |

---

## Interactive Slash Commands (`yeet test`)

When running `yeet test`, type plain text to run a task (or steer an in-flight task with mid-task guidance), respond `y` / `n` (or free-text redirection) to approval prompts, or use slash commands:

| Slash Command | Description |
| :--- | :--- |
| `/model [preset\|URL]` | Show the active model or switch live to any built-in preset, custom `[model.presets.*]` preset, or `http(s)://` URL (alias: `/primary`). |
| `/voice` | Toggle PipeWire microphone listening ON / OFF. |
| `/wake` | Toggle between wake-word mode and open-mic mode. |
| `/tts [off\|questions\|all]` | Set TTS speak mode (omit argument to cycle `questions` → `off` → `all`). |
| `/plugins [list\|enable <name>\|disable <name>\|reload]` | List plugins, toggle a plugin on/off live, or reload user drop-in plugins from disk. |
| `/hints [list [scope]\|rm <query_or_id>\|clear]` | Inspect saved persistent hints (optionally filtered by scope), remove matching hint(s) by ID/text/scope, or clear all hints. |
| `/log [normal\|debug\|trace]` | Change logging verbosity live (omit argument to cycle). |
| `/logs` | Print current session ID and paths to `perf.jsonl`, `body.log`, `frames/`, `traces/`, `undo/`, and `hints.json`. |
| `/stop` | Immediately halt hands, cancel the active job, and clear pending approvals. |
| `/continue` | Resume hands after a stop. |
| `/undo [job]` | Undo the last recorded change (`/undo`) or roll back the entire last job (`/undo job` or `/undo --job`). |
| `/report [last\|all\|session]` | Print a performance summary inline. |
| `/triage [job_id]` | Print a chronological debug timeline inline. |
| `/quit` | Gracefully stop `yeet-body`, flush logs, print session report, and exit (aliases: `/exit`, `quit`, `exit`). |

---

## `preferences.md` vs. Scoped Persistent Hints (`/hints`)

Yeet supports two complementary layers of durable user personalization:

| Aspect | `~/.config/yeet/preferences.md` | Scoped Persistent Hints (`~/.local/state/yeet/hints.json`) |
| :--- | :--- | :--- |
| **Best for** | Broad, always-on personal preferences (preferred apps, reply tone, general guardrails) | Site-specific or app-specific UI playbooks and rules coached during real use |
| **How it is edited** | Hand-edited Markdown/plain text file | Coached conversationally via voice/chat (`save_hint`, `list_hints`, `forget_hint`) and managed via `/hints` |
| **Prompt injection behavior** | Always injected in full into every system prompt (truncated to 2,000 chars) | Context-retrieved via token matching: up to 8 `global` + 8 matching scoped hints injected only when the active request, open windows, or URL match the scope |
| **Storage bounds** | 1 file, up to 2,000 chars loaded | Up to 60 hints, max 240 chars each, automatic near-duplicate merging, atomic `0600` JSON |
| **Security controls** | Local user-edited config file | Trusted-channel coaching gate (untrusted web/screen text cannot silently write hints) + prompt-injection/exfiltration sanitizer |

### When to Use Which

- Put **universal habits** in `~/.config/yeet/preferences.md`:
  ```markdown
  - Prefer LibreOffice Calc (.ods) for spreadsheets and GNOME Text Editor for quick notes.
  - Keep spoken replies concise (1-2 sentences).
  - Never click sponsored ads in search results.
  - Ask before sending emails, submitting forms, or deleting files outside the working folder.
  ```
- Let **per-app and per-site tips** live in scoped persistent hints (managed via `/hints` or natural coaching like *"Remember that on `example-store.com`, always sort by price low-to-high"*):
  - Scopes are normalized automatically (e.g. `https://www.example-store.com/cart` → `example-store.com`, `org.gimp.GIMP.desktop` → `org.gimp.gimp`, or `global`).
  - Because scoped hints are only injected when relevant, you can accumulate dozens of app/site playbooks with zero prompt bloat on unrelated tasks.
  - Inspect or prune them anytime in `yeet test` with `/hints list`, `/hints list example-store.com`, `/hints rm <id-or-text>`, or `/hints clear`.
