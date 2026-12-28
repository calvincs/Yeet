# Yeet Safety & Security Architecture

Desktop automation carries real-world risk: an agent can type into the wrong window, click a payment button, run a destructive shell command, or be tricked by prompt injection on a web page.

Yeet does **not** rely on prompt instructions alone to stay safe. Instead, it enforces a **two-layer defense-in-depth architecture** backed by process isolation, strict tool containment, a cross-app Undo ledger, and hard sandbox guards.

```text
                  Voice / CLI / Typed Request
                               │
                               ▼
 ┌──────────────────────────────────────────────────────────────┐
 │  Layer 2 — Python Brain (brain/src/yeet/)                    │
 │  • Semantic Consequence Judge (normal vs. careful care)      │
 │  • shlex-tokenized read-only shell_read allowlist            │
 │  • Strict read-only Chrome CDP allowlist (no JS/cookies)     │
 │  • Trusted-channel prompt-injection defense on hints         │
 │  • Cross-App Undo Ledger (files, GSettings, Trash backups)   │
 └─────────────────────────────┬────────────────────────────────┘
                               │  Unix socket (0600, JSON-RPC)
                               ▼
 ┌──────────────────────────────────────────────────────────────┐
 │  Layer 1 — Rust Kernel Firewall (body/src/)                  │
 │  • Lock-free Atomic Hands Epoch (Free / Frozen / Stopped)    │
 │  • Hardware-first libinput takeover (bypasses Python)        │
 │  • Monitor bounds, Own-UI exclusion, Lock & Modal blocking   │
 │  • Focus-monitor & auth-dialog key guard                     │
 │  • Luhn payment-card blocker & checkout Hard-risk escalation │
 │  • Single-use, screen-state-bound Approval tokens            │
 │  • Auto-release of all held keys/buttons on halt/disconnect  │
 └─────────────────────────────┬────────────────────────────────┘
                               │  Session D-Bus (org.yeet.Shell)
                               ▼
 ┌──────────────────────────────────────────────────────────────┐
 │  GNOME Shell Extension (yeet@local)                          │
 │  • Mutter idle-monitor physical vs. virtual device watch     │
 │  • Live window, focus, lock-screen & modal facts             │
 │  • Floating status bar & hardware-guarded Approval prompt    │
 └──────────────────────────────────────────────────────────────┘
```

---

## Layer 1: Process-Isolated Rust Kernel Firewall

All desktop input injection (`libei`) runs inside a separate Rust binary (`yeet-body`), isolated across a `0600` Unix domain socket from the Python LLM brain. Even if the LLM is prompt-injected, hallucinates, or crashes, it **cannot bypass** the invariants enforced in `body/src/firewall.rs`, `body/src/hands.rs`, `body/src/reflex.rs`, `body/src/shell.rs`, and `body/src/server.rs`.

### 1. Lock-Free Atomic `Hands` Epoch (`body/src/hands.rs`)

`Hands` maintains two `SeqCst` atomics:
- **`HandsState`**: `Free` (`0`), `Frozen` (`1`), or `Stopped` (`2`)
- **`epoch` (`AtomicU64`)**: monotonically incremented on every `freeze()` or `stop()`

Before emitting **every single input event**, the reflex motor thread checks `hands.may_act(expected_epoch)`:
- **`freeze()`** transitions `Free → Frozen` (e.g. when the user starts speaking) and increments `epoch`. It can never weaken `Stopped`.
- **`stop()`** transitions directly to `Stopped` and increments `epoch`. `Stopped` is **sticky** — `unfreeze()` is a no-op, and hands stay halted until an explicit `user_continue` (or a new user request).
- Any in-flight action planned before a freeze or stop carries an older `epoch` and is immediately rejected (`CheckError::Halted`).

### 2. Hardware-First Physical `libinput` Takeover

When you physically touch your mouse or keyboard, you win immediately — never waiting on the LLM or Python event loop:

- The GNOME Shell extension (`yeet@local`, `org.yeet.Shell`) uses Mutter's idle monitor and device discrimination to distinguish physical `libinput` hardware input from Yeet's own virtual `libei` events.
- Physical user input emits a D-Bus `UserInput` signal, which `body/src/shell.rs` intercepts directly inside Rust to call `hands.stop()` immediately.
- Pressing **Escape twice** (configurable via extension setting `double-escape-stop`) emits `StopPressed`, immediately halting hands and cancelling active jobs/approvals.

### 3. Monitor Bounds Clamping & Own-UI Exclusion

Before any pointer movement, click, drag, or scroll (`Firewall::check_point`):
- **Monitor bounds**: Coordinates must be finite and strictly inside `[0, monitor.w) × [0, monitor.h)` of the single configured controlled monitor (`CheckError::OutsideMonitor`).
- **Yeet own-UI exclusion**: Any pointer coordinate falling inside Yeet's floating bar rectangle (`facts.bar_rect`) is rejected (`CheckError::OnOwnUi`). Keyboard input is likewise blocked whenever a Yeet window (`is_own_app`) has focus. The agent can never click its own approval buttons or modify its own controls.

### 4. Lock-Screen & System Modal Blocking

Before any action (`Firewall::check_common`):
- If GNOME reports the session is locked (`facts.locked == true`), all input is blocked (`CheckError::Locked`).
- If a GNOME Shell modal dialog is open (`facts.modal.is_some()`, such as a keyring or system authentication prompt), all input is blocked (`CheckError::ShellModal`).

### 5. Focus-Monitor & Auth-Window Key Guarding

Before any keyboard typing or shortcut (`Firewall::check_keys` and per-key-down `keys_guard` on the reflex thread):
- A focused window must exist on the controlled monitor (`w.monitor == connector`).
- Focus must not be on Yeet's own UI (`is_own_app`).
- Focus must not be an authentication/privilege dialog (`is_auth_window`), blocking app IDs matching `polkit`, `gcr-prompter`, `pinentry`, `gnome-keyring`, `ssh-askpass`, `kdesu`, `pkexec`, `seahorse`, and `xdg-desktop-portal`, as well as window titles such as `"authentication required"`, `"unlock keyring"`, `"enter password"`, `"administrator password"`, and `"polkit"` (`CheckError::KeysFocusUnsafe`).

### 6. Luhn Payment-Card Blocking & Checkout Escalation

- **Card number detection (`contains_card_number`)**: Before typing text, `yeet-body` normalizes input with `fold()` — stripping zero-width/invisible Unicode characters, converting fullwidth digits (`０`–`９`) to ASCII, and normalizing dashes/whitespace — and scans for 13–19 digit Luhn-valid payment card numbers (with or without separators like spaces, hyphens, dots, or bullets).
- **Split-chunk detection**: `Firewall` maintains a rolling 64-byte `recent_typed` buffer so card numbers split across multiple sequential `type_text` calls are still caught and rejected (`CheckError::CardNumber`).
- **Independent payment-window escalation (`is_money_window`)**: Even if a compromised Brain sends `Risk::None`, Rust independently checks the focused window title for checkout, payment, billing, order confirmation, wallet, or banking keywords and upgrades mutating actions to `Risk::Hard`, refusing execution without a valid approval token.

### 7. Password Field Redaction & Blocking

- **Rust firewall**: Typing into a known password field is unconditionally blocked (`CheckError::PasswordField`).
- **CDP & AT-SPI**: Read-only page and accessibility snapshots redact password field values to `<redacted-password>` so credentials never enter the LLM context or logs.
- **Trace exclusions**: By default, `[storage].trace_exclude_apps` excludes password managers and sensitive financial windows (`keepassxc`, `bitwarden`, `1password`, `seahorse`, `gnome-keyring`, `bank`, `checkout`, `paypal`, `tax`).

### 8. Single-Use, Screen-State-Bound Approval Tokens

Hard-risk actions require a token minted and verified inside `yeet-body` (`Approvals` in `body/src/firewall.rs`):

1. When approval is requested, `yeet-body` records an entry (`yeet-appr-<n>`) bound to the exact `action_digest` and the current `focus_context_hash` (hash of lock state, open modal, and focused window ID, app ID, and title — stable across clock ticks and Yeet's own approval banner).
2. The user has `ask_ttl = 120s` to grant or deny the request.
3. Once granted, the token is valid for `use_ttl = 20s` and is **consumed on first check** (`take()`).
4. If the token was not granted, expired, is replayed, is used for a different action, or if the focused window/title/lock/modal state changed in the meantime, `yeet-body` burns the token and rejects the action (`ApprovalError::{Unknown, NotGranted, Expired, ActionMismatch, ScreenChanged}`).

### 9. Automatic Release of Held Keys & Buttons

`body/src/reflex.rs` tracks every currently held mouse button and keyboard keycode on the dedicated reflex motor thread:
- On `freeze`, `stop`, cancellation, thread drop, or panic (`catch_unwind`), `Reflex::release_all()` immediately emits key-up and button-up events so no modifier or mouse button can ever get stuck.
- In `body/src/server.rs`, if a Unix socket client that has issued motor RPCs disconnects or crashes, `yeet-body` immediately calls `hands.stop()` and `reflex.release_all()`. (Read-only diagnostic clients such as `yeet doctor` do not halt a running session when they disconnect.)

---

## Layer 2: Semantic Consequence Judge

Layer 2 (`brain/src/yeet/safety.py`) evaluates every tool call before execution using the `(effect, reversible, summary)` tuple returned by `classify_risk()`.

### Care Modes (`[safety].care`)

- **`normal` (default — "the request is the permission")**:
  - Read-only and navigation actions (`none`, `read`, `navigate` when reversible) auto-allow.
  - Reversible local mutations (e.g. editing a file with an Undo backup, changing a GSetting with an Undo record) auto-allow.
  - Hard-risk effects (`HARD_RISK_EFFECTS`: `send`, `buy`, `pay`, `delete`, `delete_permanent`, `overwrite`, `publish`, `install`, `terminal_write`, `terminal_destructive`, `security`) or non-reversible actions go to the Consequence Judge.
- **`careful`**:
  - Always prompts the user for explicit confirmation before every hard-risk or non-reversible mutating action.
  - Can be configured in `config.toml` or toggled live from the GNOME status bar (`CareToggled`).

### Always-Ask vs. Semantic Authorization

Even in `normal` mode:
- **Always-ask effects** — `buy`, `pay`, `security`, `terminal_destructive`, and `delete_permanent` — **always** require explicit human confirmation and are never auto-approved by the judge.
- **Judged effects** (such as `send`, `publish`, `delete`, `overwrite`, `install`) invoke a fast semantic judge (`judge_consequence`) to verify whether the user's explicit request unambiguously authorized that exact outcome with no unintended extra scope, cost, recipients, or data loss.
- **Fail-closed**: If the judge model is unavailable, times out, or returns malformed JSON, Layer 2 fails closed to `ask`.
- **Positive polarity**: Confirmation questions are enforced to use positive polarity (`Yes` = perform the action, `No` = do not perform it) so users are never confused by double negatives.
- **Bounded reversible cart exception**: Removing or decrementing an item in a browser shopping cart (`is_reversible_cart_remove`) is treated as reversible only when the **focused** window is a browser on a `cart`/`bag`/`basket` page (explicitly excluding checkout, payment, mail, drive, git, account, and settings pages) and the target button label matches a strict cart-item allowlist with no deny-listed terms.

### Multi-Surface Approval Flow

When Layer 2 (or Layer 1) requires confirmation, the user can answer through any active surface:

1. **GNOME Shell floating bar (hardware-guarded)**: Click Yes/No with a physical mouse or press Escape to deny. Because Layer 1 blocks Yeet's own virtual pointer from entering `bar_rect`, the agent cannot self-approve.
2. **Terminal REPL (`yeet test`)**: Type `y`/`yes`, `n`/`no`, or type free-text redirection guidance (which declines the pending action and steers the agent).
3. **Live loopback viewer (`--view-port`)**: Click the approval banner buttons in the browser UI.
4. **Voice**: Say `"yes"` / `"no"` (or speak redirection guidance) while the approval prompt is open.

---

## Tool-Level Containment

### 1. `shlex`-Tokenized Read-Only `shell_read`

`validate_readonly_command()` in `brain/src/yeet/safety.py` ensures `shell_read` can never mutate files or execute arbitrary commands:

- **Forbidden shell constructs**: Rejects embedded newlines (`\n`), carriage returns (`\r`), command substitution (`$(...)` and backticks), process substitution (`<(...)`, `>(...)`), backgrounding (`&`), and output redirection (`>`, permitting only harmless stderr redirections `2>&1` and `2>/dev/null`).
- **Real tokenization**: Parses pipelines (`|`, `||`, `&&`, `;`) with `shlex.shlex(..., posix=True, punctuation_chars="|;&")` instead of brittle regexes.
- **Strict binary allowlist (`READONLY_PROGRAMS`)**: Only explicitly read-only inspection binaries are allowed (`ls`, `cat`, `head`, `tail`, `wc`, `grep`/`rg`, `find`/`fd`, `stat`, `file`, `du`, `df`, `diff`, `jq`, `git`, `pdfinfo`, `pdftotext`, `pdfgrep`, `ps`, `sed`, `awk`, `xargs`, etc.). Mutating binaries (`rm`, `mv`, `cp`, `mkdir`, `touch`, `chmod`, `tee`, `dd`, `gzip`, `zip`, `curl`, `wget`, `python`, etc.) are excluded — file modifications must go through audited file tools with Undo backups.
- **Per-program flag auditing**:
  - `sed`: blocks `-i` / `--in-place` and GNU execute/write (`e`, `w`) commands.
  - `awk`: blocks `system()`, `getline`, output redirection (`>`), and pipes (`|`).
  - `rg`: blocks `--pre`.
  - `fd` / `fdfind`: blocks `-x`, `-X`, `--exec`, `--exec-batch`.
  - `find`: blocks `-exec`, `-execdir`, `-ok`, `-okdir`, `-delete`, `-fprint*`, `-fls`.
  - `sort` & `tree`: block `-o` / `--output`.
  - `uniq`: blocks two positional file arguments (writing to an output file).
  - `git`: blocks `-c` / `--config-env`, allows only read-only subcommands (`status`, `log`, `diff`, `show`, `branch`, `rev-parse`, `ls-files`, `tag`), and blocks `--output` plus mutating `branch`/`tag` flags (`-d`, `-D`, `-m`, `-M`, `-c`, `-C`, `-a`, `-s`, `-u`, `-f`).
  - `localsearch`: allows only `search`, `status`, `info`, `tag`.
  - `pdftotext`: requires `-` (stdout) as the second positional argument so it never creates `.txt` files.
  - `xargs`: recursively validates the target command (up to depth 2), allowing `xargs grep` while blocking `xargs rm`.

### 2. Strict Read-Only Chrome CDP Allowlist

`ReadOnlyCdp` in `brain/src/yeet/cdp.py` connects strictly to `127.0.0.1:<cdp_port>` and enforces a frozen 12-method allowlist (`ALLOWED_METHODS`) on every single WebSocket send and batch:

- **Allowed**: `Page.enable`, `Page.getFrameTree`, `Page.getLayoutMetrics`, `DOM.enable`, `DOM.getDocument`, `DOM.describeNode`, `DOM.getContentQuads`, `DOM.getBoxModel`, `DOM.scrollIntoViewIfNeeded`, `Accessibility.enable`, `Accessibility.getFullAXTree`.
- **Blocked (`PermissionError`)**: Everything else — zero `Runtime.evaluate` / JavaScript execution, zero cookie/storage/network response inspection, zero password-manager/autofill access, and zero synthetic CDP input dispatch.
- **Real input path**: CDP is used strictly to read accessible controls and viewport geometry; all actual clicks and keystrokes still travel through Rust `yeet-body` + `libei` and pass every Layer 1 firewall check.

### 3. Prompt-Injection Defense on Persistent Hint Memory

Because persistent hints (`~/.local/state/yeet/hints.json`) are injected into future tasks, Yeet protects them against indirect prompt injection from web pages, emails, or documents via three layers:

1. **Trusted-channel gating (`brain/src/yeet/agent.py`)**: `save_hint` and `forget_hint` only auto-allow when the **user's own request or live mid-task guidance** explicitly expresses coaching or forget intent. If the model invokes `save_hint` or `forget_hint` without an explicit user cue (e.g. triggered by untrusted text on a web page), Yeet forces a Layer 2 user confirmation prompt (`effect="hint_write"`, `reversible=False`).
2. **Per-job rate limit**: At most 3 `save_hint` writes are allowed per job.
3. **Content sanitizer (`sanitize_hint_text` in `brain/src/yeet/hints.py`)**: Strips control characters, enforces 5–240 character length bounds, and rejects payloads matching instruction-override, jailbreak, auto-approve/firewall-bypass, URL (`http(s)://`), exfiltration (`bcc`, `forward all`, `send all files to`), credential/card (`password`, `api key`, `cvv`, `credit card`), payment (`place order`, `submit payment`), or shell execution (`rm -rf`, `sudo`, `curl`, `wget`, `eval(`, `exec(`) patterns.

---

## Cross-App Undo Ledger

Reversible file and system setting mutations are logged in `~/.local/state/yeet/undo/` (`list.jsonl` + `kept/`, permissions `0700`/`0600`) by `UndoLedger` (`brain/src/yeet/undo.py`):

- **Modified files (`file_modified`)**: Before writing, Yeet copies the original file to `kept/<id>_<name>` (`0600`) and records the post-write SHA-256 hash after the write finishes. On undo, Yeet restores the original backup — and if you edited the file yourself afterward (detected via SHA-256 mismatch), Yeet preserves your later edits in `kept/<id>_post_<name>` before restoring.
- **Created files (`file_created`)**: Undo moves the newly created file to your desktop Trash via `gio trash` (falling back to `kept/<id>_<name>` if `gio` is unavailable) — Yeet never performs a raw `unlink` on undo.
- **GNOME settings (`gsetting`)**: `gsettings_op(action="set")` records the previous value before applying the change; undo restores the exact previous value via `gsettings set`.
- **In-app undo**: For GUI edits inside desktop applications that do not touch tracked files or GSettings, standard application undo shortcuts (such as `Ctrl+Z`) remain available.
- **How to roll back**:
  - CLI: `yeet undo` (last change), `yeet undo 3` (last 3 changes), `yeet undo --job` (entire last job), or `yeet undo --job <JOB_ID>`
  - Interactive REPL: `/undo` or `/undo job`
  - Voice / GNOME bar: say `"undo that"` / `"undo last job"`, or click the **Undo** button on the floating bar.
- **Bounded retention**: Automatically pruned according to `[storage].undo_max_gb` (default `1.0` GiB) and `[storage].undo_keep_days` (default `7` days), while never pruning entries belonging to the currently executing job.

---

## Private Sandbox Isolation (`YEET_PRIVATE_SESSION=1`)

For automated testing and development without ever touching your live desktop, `yeet-body` supports `--mode private` (Mutter-direct headless session, compiled with `--features mutter-direct`).

`open_mutter_private()` in `body/src/portal.rs` enforces two hard startup guards and **refuses to run** if either fails:

1. `YEET_PRIVATE_SESSION` must be set to `"1"`.
2. Neither `XDG_RUNTIME_DIR` nor `DBUS_SESSION_BUS_ADDRESS` may point into `/run/user/*` (the live desktop session runtime directory).

If either check fails, `yeet-body` exits immediately before connecting to D-Bus or creating any virtual display or input session.
