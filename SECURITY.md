# Security Policy

Yeet controls a live Linux desktop through Wayland RemoteDesktop/ScreenCast portals, `libei`, and an optional GNOME Shell extension. Security boundaries are a core part of the architecture — see [docs/SAFETY.md](docs/SAFETY.md) for the full defense-in-depth design.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities (especially firewall bypasses, prompt-injection escapes, sandbox breakouts, or unintended live-desktop input injection).

Instead, report vulnerabilities privately via **GitHub Security Advisories** ("Report a vulnerability" under the repository's **Security** tab).

Please include:
- A clear description of the vulnerability and the affected layer (`body/`, `extension/`, or `brain/`).
- Minimal reproduction steps (ideally runnable in `--mode mock` or `--mode private`).
- Potential impact and any suggested mitigation.

## Scope Highlights

Security-critical boundaries we treat as high priority:
- **Layer 1 (`body/src/firewall.rs`):** Monitor bounds clamping, own-UI exclusion, lock screen / auth modal blocking, focus-monitor key guarding, Luhn card blocking, password field redaction, single-use screen-state-bound approval tokens, and automatic key/button release on disconnect or halt.
- **Hardware Takeover (`extension/` + `body/src/hands.rs`):** Physical libinput devices must immediately halt injected input without round-tripping through Python.
- **Tool Containment (`brain/`):** Read-only `shell_read` tokenization/allowlist, read-only Chrome CDP allowlist, and trusted-channel gating on persistent hint memory (`hints.py`).
- **Private Sandbox Isolation (`body/src/portal.rs` + `tools/sandbox-test.sh`):** `--mode private` must never attach to a live `/run/user/*` Wayland or D-Bus session.
