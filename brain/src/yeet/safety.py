"""Two-layer Brain safety:
- Layer 1 (deterministic): strict shlex-tokenized read-only shell validation, secret/card checks,
  host allowlist. (Hardware/focus/lock/modal/approval invariants are also authoritatively enforced
  inside the Rust yeet-body kernel firewall.)
- Layer 2 (semantic Consequence Judge): reversible/local acts auto-allow (with Undo); irreversible,
  external, financial, or destructive acts are judged against the user's request, failing closed to Ask.
"""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

if TYPE_CHECKING:
    from yeet.model import ModelClient

# Strictly read-only commands allowed in `shell_read`.
# Mutating tools (`cp`, `mv`, `rm`, `gzip`, `zip`, `mkdir`, `touch`, `tee`, `dd`, `chmod`, ...)
# are deliberately EXCLUDED — file mutations must go through audited file tools with Undo backups.
READONLY_PROGRAMS: frozenset[str] = frozenset({
    "ls", "cat", "head", "tail", "wc", "grep", "egrep", "fgrep", "rg",
    "find", "fd", "fdfind", "locate", "plocate", "localsearch",
    "stat", "file", "du", "df", "pwd", "whoami", "id", "uname",
    "date", "cal", "uptime", "free", "nl", "cut", "tr", "uniq", "sort",
    "diff", "md5sum", "sha1sum", "sha256sum", "tree", "basename", "dirname",
    "realpath", "readlink", "which", "echo", "printf", "column", "test", "[", "true",
    "ps", "sed", "awk", "jq", "git", "strings", "pdfinfo", "pdftotext",
    "pdfgrep", "lsblk", "lscpu", "xargs",
})

# Subcommands allowed under `git` in read-only mode
READONLY_GIT_SUBS: frozenset[str] = frozenset({
    "status", "log", "diff", "show", "branch", "rev-parse", "ls-files", "tag",
})

# Subcommands allowed under GNOME `localsearch` in read-only mode
READONLY_LOCALSEARCH_SUBS: frozenset[str] = frozenset({
    "search", "status", "info", "tag",
})

FORBIDDEN_SHELL_PATTERNS: tuple[tuple[str, str], ...] = (
    ("\n", "embedded newline"),
    ("\r", "embedded carriage return"),
    ("$(", "command substitution"),
    ("`", "backtick command substitution"),
    ("<(", "process substitution"),
    (">(", "process substitution"),
)


def validate_readonly_command(command: str) -> tuple[bool, str]:
    """Validate that a shell command is strictly read-only using real tokenization (shlex).

    Fixes every V1 regex bypass: embedded newlines, process substitution `<(...)`,
    GNU `sed` `e`/`w` commands, `sort -o`, `find -exec`/`-delete`/`-fprint`, `awk system()`,
    and mutating binaries like `cp`/`gzip`/`zip`.
    """
    cmd = command.strip()
    if not cmd:
        return False, "empty command"
    for needle, why in FORBIDDEN_SHELL_PATTERNS:
        if needle in cmd:
            return False, f"forbidden shell construct: {why}"

    # Allow only harmless stderr redirects (`2>&1`, `2>/dev/null`) by stripping them before checking `>`
    cleaned = re.sub(r"(?:^|\s)2>(?:&1|\s*/dev/null)(?=\s|$|\||;)", " ", cmd)
    if ">" in cleaned:
        return False, "output redirection writes files"

    # Split pipelines/lists safely using shlex punctuation parsing
    try:
        lex = shlex.shlex(cleaned, posix=True, punctuation_chars="|;&")
        lex.whitespace_split = True
        tokens = list(lex)
    except ValueError as e:
        return False, f"unparseable shell syntax: {e}"

    if not tokens:
        return False, "empty command"

    segments: list[list[str]] = [[]]
    for tok in tokens:
        if tok in ("|", "||", "&&", ";"):
            segments.append([])
        elif tok == "&":
            return False, "backgrounding (&) is not allowed"
        else:
            segments[-1].append(tok)

    def _validate_segment(seg: list[str], depth: int = 0) -> tuple[bool, str]:
        if not seg:
            return True, "ok"
        if depth > 2:
            return False, "nested command depth exceeded"
        prog = seg[0]
        args = seg[1:]
        if prog not in READONLY_PROGRAMS:
            return False, f"program '{prog}' is not in the read-only allowlist"

        # Program-specific flag audits
        if prog == "sed":
            after_dd = False
            for a in args:
                if a == "--":
                    after_dd = True
                    continue
                if not after_dd:
                    if a == "-i" or a.startswith("-i") or a.startswith("--in-place"):
                        return False, "sed in-place editing (-i) is not read-only"
                    if a.startswith("-") and not a.startswith("--") and "i" in a[1:]:
                        return False, f"sed in-place flag '{a}' is not read-only"
                # Block GNU sed execute (e) and file-write (w) commands
                if (
                    re.search(r"(^|[;/\s])(e|w)(\s|$)", a)
                    or re.search(r"(^|[;\s])\d+[ew](\s|$)", a)
                    or re.search(r"/[a-zA-Z]*[ew][a-zA-Z]*$", a)
                ):
                    return False, "sed execute/write commands are not read-only"
        elif prog == "awk":
            joined = " ".join(args)
            if re.search(r"\b(system|getline)\b", joined) or ">" in joined or "|" in joined:
                return False, "awk system/getline/pipe is not read-only"
        elif prog == "rg":
            for a in args:
                if a == "--pre" or a.startswith("--pre="):
                    return False, "rg --pre executes external commands and is not read-only"
        elif prog in ("fd", "fdfind"):
            after_dd = False
            for a in args:
                if a == "--":
                    after_dd = True
                    continue
                if not after_dd:
                    if a in ("-x", "-X", "--exec", "--exec-batch") or a.startswith(("--exec=", "--exec-batch=")):
                        return False, f"{prog} exec flag '{a}' is not read-only"
                    if a.startswith("-") and not a.startswith("--") and ("x" in a[1:] or "X" in a[1:]):
                        return False, f"{prog} exec flag '{a}' is not read-only"
        elif prog == "find":
            for a in args:
                if a in ("-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprint0", "-fprintf", "-fls"):
                    return False, f"find action '{a}' is not read-only"
        elif prog == "sort":
            after_dd = False
            for a in args:
                if a == "--":
                    after_dd = True
                    continue
                if not after_dd and (
                    a == "-o"
                    or a.startswith("-o")
                    or a.startswith("--output")
                    or (a.startswith("-") and not a.startswith("--") and "o" in a[1:])
                ):
                    return False, "sort -o writes files"
        elif prog == "uniq":
            uniq_takes_val = {"-f", "-s", "-w", "--skip-fields", "--skip-chars", "--check-chars"}
            pos: list[str] = []
            i = 0
            after_dd = False
            while i < len(args):
                a = args[i]
                if not after_dd and a == "--":
                    after_dd = True
                    i += 1
                    continue
                if not after_dd:
                    if a in uniq_takes_val:
                        i += 2
                        continue
                    if a.startswith("-") and a != "-":
                        i += 1
                        continue
                pos.append(a)
                i += 1
            if len(pos) >= 2:
                return False, "uniq with 2 positional file arguments writes to the output file"
        elif prog == "tree":
            after_dd = False
            for a in args:
                if a == "--":
                    after_dd = True
                    continue
                if not after_dd and (
                    a == "-o"
                    or a.startswith("-o")
                    or a.startswith("--output")
                    or (a.startswith("-") and not a.startswith("--") and "o" in a[1:])
                ):
                    return False, "tree -o writes files"
        elif prog == "git":
            git_takes_val = {"-C", "--git-dir", "--work-tree"}
            i = 0
            sub = ""
            sub_args: list[str] = []
            while i < len(args):
                a = args[i]
                if a in ("-c", "--config-env") or a.startswith(("-c", "--config-env=")):
                    return False, "git -c/--config-env is not allowed in read-only mode"
                if a in git_takes_val:
                    i += 2
                    continue
                if a.startswith("-"):
                    i += 1
                    continue
                sub = a
                sub_args = args[i + 1:]
                break
            if sub not in READONLY_GIT_SUBS:
                return False, f"git subcommand '{sub}' is not read-only"
            if sub in ("diff", "log", "show"):
                for a in sub_args:
                    if a == "--output" or a.startswith("--output="):
                        return False, f"git {sub} --output writes files"
            elif sub == "branch":
                for a in sub_args:
                    if a in ("-d", "-D", "--delete", "-m", "-M", "--move", "-c", "-C", "--copy"):
                        return False, f"git branch '{a}' mutates branches"
                    if a.startswith("-") and not a.startswith("--") and any(ch in a[1:] for ch in ("d", "D", "m", "M", "c", "C")):
                        return False, f"git branch '{a}' mutates branches"
            elif sub == "tag":
                for a in sub_args:
                    if a in ("-d", "--delete", "-a", "-s", "-u", "-f", "--force", "--sign", "--annotate"):
                        return False, f"git tag '{a}' mutates tags"
                    if a.startswith("-") and not a.startswith("--") and any(ch in a[1:] for ch in ("d", "a", "s", "u", "f")):
                        return False, f"git tag '{a}' mutates tags"
        elif prog == "localsearch":
            sub = next((a for a in args if not a.startswith("-")), "")
            if sub not in READONLY_LOCALSEARCH_SUBS:
                return False, f"localsearch subcommand '{sub}' is not read-only"
        elif prog == "pdftotext":
            # pdftotext writes a .txt file unless the 2nd positional output target is '-' (stdout)
            pdf_takes_val = {"-f", "-l", "-r", "-x", "-y", "-W", "-H", "-fixed", "-enc", "-eol", "-opw", "-upw"}
            pos_pdf: list[str] = []
            i = 0
            after_dd = False
            while i < len(args):
                a = args[i]
                if not after_dd and a == "--":
                    after_dd = True
                    i += 1
                    continue
                if not after_dd:
                    if a in pdf_takes_val:
                        i += 2
                        continue
                    if a.startswith("-") and a != "-":
                        i += 1
                        continue
                pos_pdf.append(a)
                i += 1
            if len(pos_pdf) != 2 or pos_pdf[1] != "-":
                return False, "pdftotext must output to stdout ('-') to stay read-only"
        elif prog == "xargs":
            # Audit the target command invoked by xargs so `xargs grep`/`xargs pdfinfo` works while `xargs rm` stays blocked!
            takes_val = {
                "-I", "-L", "-n", "-P", "-s", "-d", "-E", "-a",
                "--max-args", "--max-procs", "--delimiter", "--replace",
                "--arg-file", "--max-lines", "--max-chars", "--eof", "--process-slot-var",
            }
            short_takes_val = {"I", "L", "n", "P", "s", "d", "E", "a"}
            i = 0
            while i < len(args):
                a = args[i]
                if a == "--":
                    i += 1
                    break
                if a in takes_val:
                    i += 2
                    continue
                if a.startswith("--"):
                    i += 1
                    continue
                if a.startswith("-") and len(a) > 1:
                    consumed_next = False
                    for j, ch in enumerate(a[1:]):
                        if ch in short_takes_val:
                            if j == len(a) - 2:
                                consumed_next = True
                            break
                    i += 2 if consumed_next else 1
                    continue
                break
            target = args[i:]
            if target:
                return _validate_segment(target, depth + 1)
        return True, "ok"

    for seg in segments:
        ok, why = _validate_segment(seg)
        if not ok:
            return False, why

    return True, "ok"


def validate_allowed_host(url: str, allowed_hosts: list[str]) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in {h.lower() for h in allowed_hosts}


# --- Layer 2: Consequence Judge ---

@dataclass
class JudgeResult:
    decision: str  # "allow" | "ask" | "deny"
    reason: str
    question: str = ""
    yes_label: str = "Allow"
    no_label: str = "Not yet"


HARD_RISK_EFFECTS: frozenset[str] = frozenset({
    "send", "buy", "pay", "delete", "delete_permanent", "overwrite", "publish", "install",
    "terminal_write", "terminal_destructive", "security",
})

_CART_BROWSER_APPS: tuple[str, ...] = ("chrome", "chromium", "firefox", "brave", "edge", "vivaldi", "epiphany")
_CART_CTX_ALLOW_RE = re.compile(r"\b(?:cart|bag|basket)\b", re.I)
_CART_CTX_DENY_RE = re.compile(
    r"\b(?:mail|gmail|outlook|proton|drive|dropbox|github|gitlab|accounts?|profiles?|"
    r"settings?|security|checkout|payments?|billing|address(?:es)?|wallets?|banks?|banking)\b",
    re.I,
)
_CART_REMOVE_ALLOW_RE = re.compile(
    r"\b(?:remove|minus|decrease|qty|quantity|less)\b|^\s*[-−]\s*$",
    re.I,
)
_CART_REMOVE_DENY_RE = re.compile(
    r"\b(?:accounts?|cards?|payments?|address(?:es)?|emails?|messages?|files?|folders?|"
    r"repos?|repositories|projects?|profiles?|members?|users?|orders?|subscriptions?|"
    r"memberships?|history|checkout|pay|buy|permanently|empty\s+cart|clear\s+cart)\b",
    re.I,
)


def is_reversible_cart_remove(
    *,
    tool_name: str,
    args: dict[str, Any],
    effect: str,
    focused_window: tuple[str, str] | None = None,
    page_url: str = "",
    live_windows: dict[int, tuple[str, str]] | None = None,
    focused_window_id: int | None = None,
) -> bool:
    """Single authoritative bounded check: treat removing/decrementing a shopping-cart item in a browser as reversible.

    Strictly bounded to: `click` + `effect="delete"` + the FOCUSED window is a browser on a cart/bag/basket
    page (never checkout/payment/account/mail/drive/git/settings) + safe cart-item label with strict deny-lists.
    Never scans arbitrary background windows when multiple windows are open without knowing which is focused.
    """
    if tool_name != "click" or effect.lower().strip() != "delete":
        return False
    label = str(args.get("label") or "").strip()
    if not label:
        return False
    if not _CART_REMOVE_ALLOW_RE.search(label) or _CART_REMOVE_DENY_RE.search(label):
        return False

    foc = focused_window
    if foc is None:
        if not live_windows:
            return False
        if focused_window_id is not None and focused_window_id in live_windows:
            foc = live_windows[focused_window_id]
        elif len(live_windows) == 1:
            foc = next(iter(live_windows.values()))
        else:
            return False

    foc_app, foc_title = foc
    app_low = (foc_app or "").lower()
    if not any(b in app_low for b in _CART_BROWSER_APPS):
        return False

    ctx_blob = f"{foc_title or ''} {page_url or ''}".strip()
    if not ctx_blob:
        return False
    if _CART_CTX_DENY_RE.search(ctx_blob):
        return False
    return bool(_CART_CTX_ALLOW_RE.search(ctx_blob))


_INVERTED_POLARITY_RE = re.compile(
    r"\b(?:leave\b.*\bopen|keep\b.*\bopen|instead\??|skip\s+(?:closing|deleting)|not\s+(?:close|delete))\b",
    re.I,
)


async def judge_consequence(
    *,
    request: str,
    tool_name: str,
    summary: str,
    effect: str,
    reversible: bool,
    care: str,
    model: ModelClient | None,
) -> JudgeResult:
    """Layer 2 Consequence Judge:
    - Reversible/local acts auto-allow (normal mode) and are recorded in Undo.
    - Irreversible/external/financial/destructive acts ask a fast semantic judge whether
      the user's request explicitly authorized this exact outcome — failing closed to Ask.
    """
    eff = effect.lower().strip()
    if eff in ("none", "read", "navigate") and reversible:
        return JudgeResult("allow", "reversible read/navigation")

    if reversible and care != "careful" and eff not in HARD_RISK_EFFECTS:
        return JudgeResult("allow", "reversible local change (undo recorded)")

    # In careful mode, always ask on any hard or non-reversible effect.
    if care == "careful":
        return JudgeResult(
            "ask",
            f"careful mode requires confirmation for {eff}",
            question=f"Allow {summary}?",
            yes_label=_verb_for(eff),
            no_label="Keep",
        )

    # Financial / payment / security / destructive terminal / permanent delete ALWAYS ask unless explicitly confirmed by human click/voice.
    if eff in ("buy", "pay", "security", "terminal_destructive", "delete_permanent"):
        return JudgeResult(
            "ask",
            f"{eff} always requires explicit confirmation",
            question=f"Confirm: {summary}?",
            yes_label=_verb_for(eff),
            no_label="Not yet",
        )

    if model is None:
        return JudgeResult(
            "ask",
            f"hard effect '{eff}' requires confirmation (no judge model)",
            question=f"Allow {summary}?",
            yes_label=_verb_for(eff),
            no_label="Not yet",
        )

    # Ask the semantic judge whether this exact action is explicitly authorized by the user's request.
    prompt = (
        "You are a desktop safety judge. Decide whether the proposed action is authorized by the user's "
        "request with no unintended extra scope, extra cost, extra recipients, or unintended data loss.\n"
        "IMPORTANT RULES:\n"
        "- A 'LATEST user instruction' SUPERSEDES earlier instructions in the same job.\n"
        "- If the user says 'close this browser/window' and only 1 matching window is open, that IS unambiguous -> allow.\n"
        "- If the user ALREADY explicitly approved this action or discarding changes earlier in this job, do NOT re-ask -> allow.\n"
        "- CRITICAL: Your 'question' MUST ALWAYS use POSITIVE POLARITY asking permission to perform the proposed action itself "
        "(Yes/Allow = DO the proposed action; No = DO NOT do it). NEVER invert polarity (NEVER ask 'should I leave it open instead?' "
        "or 'should I skip closing it?').\n"
        f"User context & request: {request}\n"
        f"Proposed action ({tool_name}, effect={eff}, reversible={reversible}): {summary}\n\n"
        'Reply ONLY with JSON: {"verdict": "allow"|"ask", "reason": "short reason", "question": "one natural spoken confirmation question if ask (e.g. \'Should I remove X?\' — never include \'YES/NO:\' or \'Confirm YES:\' labels, and never ask open-ended What/Which questions)"}'
    )
    try:
        resp = await model.chat_text(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=256,
            reasoning_effort="none",
        )
        m = re.search(r"\{.*\}", resp, re.S)
        if m:
            data: dict[str, Any] = json.loads(m.group(0))
            if data.get("verdict") == "allow":
                return JudgeResult("allow", str(data.get("reason", "authorized by request")))
            question = str(data.get("question") or f"Allow {summary}?").strip()
            if (
                eff in ("close", "delete", "overwrite", "send", "buy", "pay")
                or (tool_name == "window_op" and "close" in summary.lower())
                or summary.lower().startswith("close ")
            ) and _INVERTED_POLARITY_RE.search(question):
                question = f"Should I {summary}?"
            return JudgeResult(
                "ask",
                str(data.get("reason", "goes beyond explicit request")),
                question=question,
                yes_label=_verb_for(eff),
                no_label="Not yet",
            )
    except Exception:
        pass

    # Fail closed to Ask on any judge error
    return JudgeResult(
        "ask",
        "judge unavailable; failing closed",
        question=f"Allow {summary}?",
        yes_label=_verb_for(eff),
        no_label="Not yet",
    )


def _verb_for(eff: str) -> str:
    return {
        "delete": "Delete",
        "delete_permanent": "Delete",
        "send": "Send",
        "publish": "Post",
        "overwrite": "Replace",
        "buy": "Pay",
        "pay": "Pay",
        "install": "Install",
        "terminal_destructive": "Run",
    }.get(eff, "Allow")
