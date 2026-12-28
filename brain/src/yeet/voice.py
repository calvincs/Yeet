"""Voice pipeline:
- Kokoro TTS (:8880) with instant hush(), in-flight synthesis abort, and echo-overlap tracking
- Parakeet / Whisper STT (:8881) with fast rolling incremental peeks (~200ms) for acting while speaking
- Continuous PipeWire `pw-record` capture + speech-aware adaptive VAD (early empty-noise abort so
  room hum NEVER stalls for 14s, instant TTS barge-in, and zero blind Hands freezing)
- Addressed-speech gating (mid-sentence wake extraction so talking to someone else in the room is
  cleanly ignored, plus side-chatter filtering and conversational follow-up window)
- Natural voice approvals, denials, pivots, stop, stop-and-replace, and continue-with-context
"""

from __future__ import annotations

import asyncio
import inspect
import io
import math
import os
import re
import shutil
import struct
import subprocess
import time
import unicodedata
import wave
from collections import deque
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

import httpx

from yeet.config import VoiceConfig
from yeet.perf import PerfLogger


def _audio_env() -> dict[str, str]:
    """Environment for mic capture (`pw-record`) and TTS playback (`ffplay`)."""
    env = dict(os.environ)
    audio_rt = env.get("YEET_AUDIO_RUNTIME_DIR", "").strip()
    if audio_rt:
        env["XDG_RUNTIME_DIR"] = audio_rt
        env["PIPEWIRE_RUNTIME_DIR"] = audio_rt
        env["PULSE_SERVER"] = f"unix:{audio_rt}/pulse/native"
    return env


STOP_WORDS = frozenset({"stop", "abort", "cancel", "halt", "freeze", "nevermind", "never mind"})
STOP_PHRASES = frozenset({
    "stop it", "stop now", "stop please", "please stop", "hey stop", "okay stop", "ok stop",
    "stop doing that", "stop everything", "cancel everything", "abort everything",
    "stop that", "stop working", "stop trying",
    "you can stop", "you can stop now", "you can stop doing that", "you can stop that",
    "alright stop", "all right stop", "ok you can stop", "okay you can stop",
    "cancel that", "abort that", "hold on", "wait stop", "shut up", "be quiet", "quiet",
})
_MEDIA_STOP_OBJECTS = frozenset({
    "video", "music", "song", "audio", "playback", "movie", "recording", "timer", "alarm", "stream",
})
CONTINUE_PREFIXES = ("continue", "resume", "keep going", "go on")
CONTINUE_WORDS = frozenset(CONTINUE_PREFIXES)

APPROVE_YES_WORDS = frozenset({
    "yes", "yeah", "yep", "yup", "ye", "allow", "go ahead", "do it", "do that", "replace", "delete",
    "send", "pay", "confirm", "sure", "ok", "okay", "fine", "approved", "please do", "all good",
    "sounds good", "of course", "go for it", "that's fine", "thats fine", "ye guess",
    "it's ok", "it's okay", "its ok", "its okay", "that's ok", "that's okay", "thats ok", "thats okay",
    "it's fine", "its fine", "continue", "keep going", "go on", "resume", "proceed", "carry on",
})
APPROVE_YES_STARTERS = (
    "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "go ahead", "that's fine", "thats fine",
    "it's ok", "it's okay", "its ok", "its okay", "that's ok", "that's okay", "thats ok", "thats okay",
    "it's fine", "its fine", "fine", "do it", "do that", "please", "you can", "allow", "approve",
    "confirm", "ye guess", "of course", "go for it", "sounds good", "all good",
    "continue", "keep going", "go on", "resume", "proceed", "carry on",
)
APPROVE_YES_PHRASES = (
    "ok to continue", "okay to continue", "ok to keep going", "okay to keep going",
    "ok to do", "okay to do", "fine to continue", "fine to do", "alright to continue",
    "all right to continue", "you can continue", "you can keep going", "you can close",
    "you can print", "you can do", "keep going", "carry on",
)
_BARE_APPROVAL_TOKENS = frozenset({
    "yes", "yeah", "yep", "yup", "ye", "sure", "ok", "okay", "fine", "alright", "all", "right",
    "good", "please", "do", "it", "that", "this", "ahead", "go", "on", "for", "of", "course",
    "allow", "approve", "approved", "confirm", "continue", "resume", "proceed", "keep", "going",
    "carry", "you", "can", "to", "its", "it's", "thats", "that's", "that'd", "thatd", "be",
    "computer", "computers", "hey", "and", "the", "a", "an", "close", "print", "send", "click",
    "add", "delete", "replace", "action", "now", "onward", "working", "don't", "dont", "have",
    "ask", "me", "again", "no", "need", "stop", "asking", "them", "always",
    "window", "file", "tab", "tabs", "app", "browser",
})
APPROVE_ALWAYS_MARKERS = (
    "don't have to ask", "dont have to ask", "no need to ask", "stop asking",
    "approve all", "yes to all", "allow all", "always allow", "all of them",
)
APPROVE_NO_WORDS = frozenset({
    "no", "nope", "nah", "deny", "not yet", "keep", "keep it", "cancel", "don't", "do not", "skip",
})
APPROVE_NO_STARTERS = ("no", "nope", "nah", "don't", "do not", "not yet", "never", "deny", "cancel", "keep it", "keep that", "keep the", "skip")
APPROVE_PIVOT_MARKERS = ("instead", "rather", "actually", "but ", "except")

WAKE_PREFIXES = ("hey", "okay", "ok", "hi", "alright", "all right")

OPEN_MIC_FILLERS = frozenset({
    "yeah", "yep", "yes", "no", "nope", "uh", "um", "hmm", "hm", "huh", "oh", "ah",
    "ok", "okay", "hey", "hi", "hello", "thanks", "thank you", "alright", "all right", "right",
    "and", "so", "well", "but", "like", "you know", "i see", "got it", "cool", "nice",
    "awesome", "great", "interesting", "very cool", "all good", "one second", "hold on a second",
    "it's okay", "its okay", "it's okay it's okay", "its okay its okay", "that's fine",
    "that's cool", "that's great", "open up", "never mind",
    "okay google", "ok google", "hey google", "okay google or", "ok google or",
    "okay computer", "ok computer", "hey computer", "computer", "hello computer",
})

# Universal OS/desktop/editing STT hotwords (user-specific terms come from VoiceConfig.hotwords,
# open window titles, and saved hints — never hardcode website or app brand names here).
_BASE_HOTWORDS: tuple[str, ...] = (
    "window", "browser", "terminal", "settings", "files", "screenshot",
    "spreadsheet", "document", "folder", "download", "upload", "clipboard",
    "scroll", "click", "undo", "stop", "continue", "pause", "resume", "pdf",
)

# Action words that distinguish real short desktop commands from side chatter
_COMMAND_VERBS = frozenset({
    "open", "close", "click", "scroll", "type", "press", "search", "find", "show", "go",
    "pause", "play", "zoom", "minimize", "maximize", "resize", "move", "copy", "paste",
    "save", "print", "delete", "remove", "draw", "edit", "recolor", "crop", "watch",
    "wait", "undo", "redo", "back", "forward", "refresh", "reload", "switch", "tab",
    "full", "fullscreen", "screen", "left", "right", "up", "down", "more", "less",
    "again", "there", "page", "filter", "sort", "compare", "check", "read", "tell",
    "what", "how", "where", "which", "who", "put", "add", "make", "set", "turn",
    "start", "launch", "quit", "exit", "hide", "focus", "select", "highlight", "try", "use",
    "window", "browser", "terminal", "settings", "files", "spreadsheet", "document",
    "folder", "video", "music", "website", "pdf",
})


_US_STATES: dict[str, str] = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "DC": "D C", "FL": "Florida",
    "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana",
    "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine",
    "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi",
    "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire",
    "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York", "NC": "North Carolina", "ND": "North Dakota",
    "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island",
    "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah",
    "VT": "Vermont", "VA": "Virginia", "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin",
    "WY": "Wyoming",
}
_MONTH_ABBR: dict[str, str] = {
    "jan": "January", "feb": "February", "mar": "March", "apr": "April", "may": "May",
    "jun": "June", "jul": "July", "aug": "August", "sep": "September", "sept": "September",
    "oct": "October", "nov": "November", "dec": "December",
}
_WEEKDAY_ABBR: dict[str, str] = {
    "mon": "Monday", "tue": "Tuesday", "tues": "Tuesday", "wed": "Wednesday",
    "thu": "Thursday", "thur": "Thursday", "thurs": "Thursday", "fri": "Friday",
    "sat": "Saturday", "sun": "Sunday",
}


def _ordinal(n: int) -> str:
    if 11 <= (n % 100) <= 13:
        suf = "th"
    else:
        suf = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def format_for_speech(text: str) -> str:
    """Normalize times, durations, prices, dates, states, and symbols so Kokoro TTS reads them naturally.

    Examples:
      '07:15 pm' -> '7 15 PM'          '07:05 am' -> '7 oh 5 AM'       '7:00 pm' -> '7 PM'
      '7h15m'    -> '7 hours and 15 minutes'
      '$62.98'   -> '62 dollars and 98 cents'
      'Dec 24'   -> 'December 24th'    'Madison, WI → Saint Cloud, MN' -> 'Madison, Wisconsin to Saint Cloud, Minnesota'
    """
    s = sanitize_spoken_text(text)
    if not s:
        return ""

    # 1. Strip robotic approval prefixes/suffixes ("YES/NO:", "Confirm YES:", "? YES or NO")
    s = re.sub(r"(?i)^(?:confirm\s+yes\s*(?:to\s+|:\s*)|yes\s*/\s*no\s*:\s*)", "", s)
    s = re.sub(r"(?i)\?\s*yes\s+(?:or|/)\s+no\.?$", "?", s)

    # 2. Arrows, dashes, and ampersands
    s = re.sub(r"\s*(?:→|⇒|->)\s*", " to ", s)
    s = re.sub(r"\s*[—–]\s*", ", ", s)
    s = re.sub(r"\s*&\s*", " and ", s)

    # 3. Times with AM/PM: '07:15 pm' -> '7 15 PM', '07:05 am' -> '7 oh 5 AM', '7:00 pm' -> '7 PM'
    def _fmt_time_ampm(m: re.Match[str]) -> str:
        h = int(m.group(1))
        mins = int(m.group(2))
        ap = "AM" if m.group(3).lower().startswith("a") else "PM"
        if mins == 0:
            return f"{h} {ap}"
        if mins < 10:
            return f"{h} oh {mins} {ap}"
        return f"{h} {mins} {ap}"

    s = re.sub(r"\b0?(\d{1,2}):(\d{2})\s*(a\.?m\.?|p\.?m\.?)\b", _fmt_time_ampm, s, flags=re.I)

    # Bare prepositional times like 'at 07:15' -> 'at 7 15'
    def _fmt_time_bare(m: re.Match[str]) -> str:
        prep = m.group(1)
        h = int(m.group(2))
        mins = int(m.group(3))
        if h > 23 or mins > 59:
            return m.group(0)
        if mins == 0:
            return f"{prep} {h}"
        if mins < 10:
            return f"{prep} {h} oh {mins}"
        return f"{prep} {h} {mins}"

    s = re.sub(r"\b(at|by|from|until|around)\s+0?(\d{1,2}):(\d{2})\b", _fmt_time_bare, s, flags=re.I)

    # 4. Durations: '7h15m', '1h 05m', '2h', '45m'
    def _fmt_hm(m: re.Match[str]) -> str:
        h, mins = int(m.group(1)), int(m.group(2))
        h_part = f"{h} {'hour' if h == 1 else 'hours'}"
        if mins == 0:
            return h_part
        m_part = f"{mins} {'minute' if mins == 1 else 'minutes'}"
        return f"{h_part} and {m_part}"

    s = re.sub(r"\b(\d+)\s*h\s*0?(\d{1,2})\s*m\b", _fmt_hm, s, flags=re.I)
    s = re.sub(r"(?<![A-Za-z0-9$])(\d+)h\b", lambda m: f"{m.group(1)} {'hour' if int(m.group(1)) == 1 else 'hours'}", s)
    s = re.sub(r"(?<![A-Za-z0-9$])(\d+)\s*mins?\b", lambda m: f"{m.group(1)} {'minute' if int(m.group(1)) == 1 else 'minutes'}", s, flags=re.I)

    # 5. Prices: '$62.98' -> '62 dollars and 98 cents', '$62' -> '62 dollars'
    def _fmt_price(m: re.Match[str]) -> str:
        d_raw = m.group(1)
        d_val = int(d_raw.replace(",", ""))
        c_raw = m.group(2)
        d_word = "dollar" if d_val == 1 else "dollars"
        if c_raw is not None:
            c_val = int(c_raw)
            if c_val > 0:
                c_word = "cent" if c_val == 1 else "cents"
                return f"{d_raw} {d_word} and {c_val} {c_word}"
        return f"{d_raw} {d_word}"

    s = re.sub(r"\$(\d{1,3}(?:,\d{3})*|\d+)(?:\.(\d{2}))?\b", _fmt_price, s)

    # 6. Weekday & Month-Day abbreviations: 'Thu Dec 24' -> 'Thursday December 24th'
    s = re.sub(
        r"\b(Mon|Tue|Tues|Wed|Thu|Thur|Thurs|Fri|Sat|Sun)\.?(?=\s+(?:[A-Z][a-z]{2,8}\b|\d)|,)",
        lambda m: _WEEKDAY_ABBR[m.group(1).lower()],
        s,
    )
    s = re.sub(
        r"\b(Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s+0?(\d{1,2})(?:st|nd|rd|th)?\b",
        lambda m: f"{_MONTH_ABBR[m.group(1).lower()]} {_ordinal(int(m.group(2)))}",
        s,
    )

    # 7. Uppercase US state codes strictly after a comma: 'Madison, WI' -> 'Madison, Wisconsin'
    s = re.sub(
        r",\s+([A-Z]{2})\b",
        lambda m: f", {_US_STATES[m.group(1)]}" if m.group(1) in _US_STATES else m.group(0),
        s,
    )

    # 8. Common shopping units: '12 ct', '8 oz', '5 lb', '5 lbs'
    s = re.sub(r"\b(\d+)\s*ct\b", r"\1 count", s, flags=re.I)
    s = re.sub(r"\b(\d+(?:\.\d+)?)\s*oz\b", lambda m: f"{m.group(1)} {'ounce' if m.group(1) == '1' else 'ounces'}", s, flags=re.I)
    s = re.sub(r"\b(\d+(?:\.\d+)?)\s*lbs?\b", lambda m: f"{m.group(1)} {'pound' if m.group(1) == '1' else 'pounds'}", s, flags=re.I)

    # 9. Humanize underscored filenames ('1132_Tab5_Schematics_PDF_p1.png' -> '1132 Tab5 Schematics PDF page 1')
    def _fmt_filename(m: re.Match[str]) -> str:
        stem = m.group(1).replace("_", " ")
        stem = re.sub(r"\bp(\d+)\b", r"page \1", stem, flags=re.I)
        return stem

    s = re.sub(r"\b([A-Za-z0-9]+(?:_[A-Za-z0-9]+)+)\.(?:png|jpe?g|webp|pdf|svg|txt|md|ods|csv|docx)\b", _fmt_filename, s, flags=re.I)

    return " ".join(s.split()).strip()


def sanitize_spoken_text(text: str) -> str:
    """Never let raw model control tokens, XML tool markup, or '(Not done: ...)' error dumps be spoken aloud."""
    if not text:
        return ""
    if "<|start|>" in text or "<atem:" in text or "<|message|>" in text:
        m = re.search(r"<\|start\|>[^<]*?commentary<\|message\|>(.*?)(?:<\|eom\|>|<\|start\|>|$)", text, re.S)
        if m and m.group(1).strip():
            return m.group(1).strip()[:200]
        return ""
    cleaned = re.sub(r"<\|[^|]+\|>", " ", text)
    cleaned = re.sub(r"<[^>]{1,80}>", " ", cleaned)
    # Don't read verbose "(Not done: ...)" diagnostic tails aloud (still shown on status bar!)
    cleaned = re.sub(r"\s*\(Not done:.*$", "", cleaned, flags=re.I | re.S)
    return " ".join(cleaned.split()).strip()


def strip_tts_echo(transcript: str, last_spoken: str, age_s: float) -> str:
    """Remove Kokoro TTS self-echo substrings from a mic transcript within 14s of TTS playback.

    Prevents speaker bleed (e.g. 'Not done. Window was not enlarged to full screen...') from
    corrupting user commands while still allowing low-threshold talk-over barge-in!
    """
    if not transcript or not last_spoken or age_s > 14.0:
        return transcript
    t_words = re.findall(r"[a-z0-9']+", transcript.lower())
    s_words = re.findall(r"[a-z0-9']+", last_spoken.lower())
    if len(s_words) < 3 or len(t_words) < 3:
        return transcript

    # Build 3-gram set from last_spoken to detect contiguous echoed spans
    s_trigrams = {tuple(s_words[i : i + 3]) for i in range(len(s_words) - 2)}
    matched_idx: set[int] = set()
    for i in range(len(t_words) - 2):
        if tuple(t_words[i : i + 3]) in s_trigrams:
            matched_idx.update((i, i + 1, i + 2))
    if not matched_idx:
        # Also check overall word overlap for short 3-5 word TTS replies
        overlap = sum(1 for w in t_words if w in set(s_words)) / max(1, len(t_words))
        if overlap >= 0.75 and len(t_words) <= len(s_words) + 2:
            return ""
        return transcript

    if len(matched_idx) / len(t_words) >= 0.65:
        return ""

    # Preserve non-echo tokens from original transcript using word-span mapping
    spans = list(re.finditer(r"[A-Za-z0-9']+", transcript))
    if len(spans) != len(t_words):
        return transcript
    first_echo = min(matched_idx)
    last_echo = max(matched_idx)
    before = transcript[: spans[first_echo].start()].strip(" ,.;:-")
    after = transcript[spans[last_echo].end() :].strip(" ,.;:-")
    combined = " ".join(p for p in (before, after) if p).strip()
    return combined


def _strip_wake_prefix(words: list[str], wake_word: str = "", stop_wake_word: str = "computer") -> list[str]:
    trimmed = list(words)
    if len(trimmed) >= 2 and f"{trimmed[0]} {trimmed[1]}" == "all right":
        trimmed = trimmed[2:]
    elif trimmed and trimmed[0] in WAKE_PREFIXES:
        trimmed = trimmed[1:]
    for candidate_ww in (wake_word, stop_wake_word):
        ww_parts = " ".join(candidate_ww.lower().split()).split()
        if ww_parts and trimmed[: len(ww_parts)] == ww_parts:
            trimmed = trimmed[len(ww_parts) :]
            break
        if len(ww_parts) == 1 and trimmed and trimmed[0] == ww_parts[0] + "s":
            trimmed = trimmed[1:]
            break
    if trimmed and trimmed[0] in WAKE_PREFIXES:
        trimmed = trimmed[1:]
    return trimmed


def _extract_mid_sentence_wake(raw_text: str, wake_word: str) -> tuple[bool, str]:
    """Find an addressed `wake_word` anywhere in `raw_text`, discarding prior side-talk.

    Matches:
      - Start of utterance/sentence: 'Computer, open the browser', '...notes. Computer, close tabs'
      - Explicit greeting anywhere:  '...cool what it can do. Hey computer, close all windows'
    Rejects non-addressed mentions:  'My computer is slow', 'the computer crashed', 'a computer'
    """
    ww = wake_word.strip()
    if not ww:
        return (False, raw_text.strip())
    # 1. Explicit greeting/lead-in + wake word anywhere ('Hey computer', 'Yes, computer, ...', 'Okay computer')
    m = re.search(
        rf"(?i)\b(?:hey|okay|ok|hi|yo|alright|all\s+right|yes|yeah|no|sure|thanks|wait|actually|well|and|so|now|please)[\s,]+{re.escape(ww)}s?\b[\s,.:;-]*(.*)$",
        raw_text.strip(),
    )
    if m:
        return (True, m.group(1).strip())
    # 2. Vocative comma before wake word ('I have one last request for you, computer. Open the browser...')
    m_voc = re.search(
        rf"(?i),\s*{re.escape(ww)}s?(?:[,.:;!?]\s*|\s*$)(.*)$",
        raw_text.strip(),
    )
    if m_voc:
        after = m_voc.group(1).strip()
        before = raw_text.strip()[: m_voc.start()].strip(" ,.;:-")
        return (True, after if after else before)
    # 3. Bare wake word at start of utterance or right after sentence/clause boundary (. ! ? ;)
    m2 = re.search(
        rf"(?i)(?:^|[.!?;]\s+){re.escape(ww)}s?\b[\s,.:;-]*(.*)$",
        raw_text.strip(),
    )
    if m2:
        return (True, m2.group(1).strip())
    return (False, "")


def _is_media_stop_command(words: list[str]) -> bool:
    return any(w in _MEDIA_STOP_OBJECTS for w in words)


_NEGATED_STOP_RE = re.compile(
    r"\b(?:not|didn't|didnt|don't|dont|do\s+not|did\s+not|never)\s+"
    r"(?:(?:want|need|tell|told)\s+you\s+to\s+(?:please\s+|just\s+)?)?"
    r"(?:stop|abort|cancel|halt)\b",
    re.I,
)
_POLITE_STOP_RE = re.compile(
    r"\b(?:i\s+(?:want|need|told)\s+you\s+to|(?:can|could|would)\s+you)\s+"
    r"(?:please\s+|just\s+)?(?:stop|abort|cancel|halt)"
    r"(?:\s+(?:now|please|that|it|doing\s+that|everything))?$",
    re.I,
)
_STOP_EVERYTHING_RE = re.compile(
    r"\b(?:stop|cancel|abort|halt)\s+(?:everything|all(?:\s+(?:tasks|jobs|background))?)\b",
    re.I,
)


def is_stop_everything(raw_text: str) -> bool:
    """Return True when the user explicitly asked to stop/cancel everything (including background tasks)."""
    cleaned = re.sub(r"[^\w\s'-]", " ", raw_text or "").strip()
    low = " ".join(cleaned.lower().split())
    if not low or _is_media_stop_command(low.split()):
        return False
    if _NEGATED_STOP_RE.search(low):
        return False
    return bool(_STOP_EVERYTHING_RE.search(low))


def is_stop_command(
    raw_text: str,
    *,
    wake_word: str = "",
    stop_wake_word: str = "computer",
) -> bool:
    """Return True when `raw_text` is an explicit stop/halt/cancel command (including mid-sentence wake)."""
    if is_stop_everything(raw_text):
        return True
    cleaned = re.sub(r"[^\w\s'-]", " ", raw_text or "").strip()
    low = " ".join(cleaned.lower().split())
    if not low:
        return False
    if _is_stop_utterance(low, wake_word=wake_word, stop_wake_word=stop_wake_word):
        return True
    cfg_ww = (wake_word or stop_wake_word).strip()
    if cfg_ww:
        found_w, after_w = _extract_mid_sentence_wake(raw_text, cfg_ww)
        if found_w and after_w:
            after_clean = re.sub(r"[^\w\s'-]", " ", after_w).strip().lower()
            after_low = " ".join(after_clean.split())
            if after_low and _is_stop_utterance(after_low, wake_word="", stop_wake_word=cfg_ww):
                return True
    return False


def _is_stop_utterance(low: str, wake_word: str = "", stop_wake_word: str = "computer") -> bool:
    if _is_media_stop_command(low.split()):
        return False
    if low in STOP_WORDS or low in STOP_PHRASES:
        return True
    trimmed = _strip_wake_prefix(low.split(), wake_word=wake_word, stop_wake_word=stop_wake_word)
    joined = " ".join(trimmed)
    if joined in STOP_WORDS or joined in STOP_PHRASES:
        return True
    if trimmed and len(trimmed) <= 4 and trimmed[0] in ("stop", "abort", "cancel", "halt"):
        return True
    if trimmed and len(trimmed) <= 4 and trimmed[-1] in ("stop", "abort", "cancel", "halt"):
        if trimmed[0] in ("you", "please", "just", "now", "we", "go", "can"):
            return True
        if len(trimmed) <= 2:
            return True
    # Catch short trailing stop commands AND polite multi-word stops ('it's okay, you can stop. ...',
    # 'I want you to stop', 'could you please stop doing that')
    # while never hijacking a stop-and-replace ('stop and close all windows') or negated stop ('I did not stop you')!
    if (
        not _NEGATED_STOP_RE.search(joined)
        and not _extract_replace_request(low, wake_word=wake_word, stop_wake_word=stop_wake_word)
    ):
        if len(trimmed) <= 7 and re.search(r"\b(?:now\s+stop|stop\s+now|ok\s+stop|okay\s+stop)$", joined):
            return True
        if _POLITE_STOP_RE.search(joined):
            return True
        if _APPROVAL_STOP_RE.search(joined):
            return True
    return False


def _extract_replace_request(
    raw_text: str,
    *,
    wake_word: str = "",
    stop_wake_word: str = "computer",
) -> str | None:
    """Detect stop-and-pivot in one breath (e.g. 'Stop trying to zoom in. Find the charging circuit...')."""
    text = raw_text.strip()
    if not text or _is_media_stop_command(re.findall(r"[a-z]+", text.lower())):
        return None
    ww = re.escape((wake_word or stop_wake_word or "computer").strip())
    rest = re.sub(rf"(?i)^(?:(?:hey|okay|ok|hi|all\s+right|alright)[\s,]+)?(?:{ww}s?[\s,.:;-]+)?", "", text).strip()
    # Pattern 1: Stop clause followed by sentence break (". ", "! ", "; ") and a new task
    m = re.match(
        r"(?i)^(?:(?:actually|please|wait)[\s,]+)?(?:(?:i\s+want\s+you\s+to|you\s+can|please)\s+)?(?:stop|cancel|abort|never\s*mind|forget)(?:\s+(?:trying\s+to|doing|this|that|all|working|it|everything|all\s+of\s+that|zooming)[^.!?;]{0,45})?[.!?;]+\s+(.+)$",
        rest,
    )
    if m and len(m.group(1).strip().split()) >= 2:
        return m.group(1).strip()
    # Pattern 2: Stop clause followed by ", and ..." / " and ..." / ", <new task>"
    # Also catches "I want you to stop and close all windows" and "stop this task and close the browsers"
    m2 = re.match(
        r"(?i)^(?:(?:actually|please|wait)[\s,]+)?(?:(?:i\s+want\s+you\s+to|you\s+can|please)\s+)?(?:stop(?:\s+(?:this\s+(?:work|task|job)|all\s+this|working|doing\s+(?:that|this)|trying\s+to\s+\w+(?:\s+\w+)?|that|it|now))?|never\s*mind(?:\s+that)?|forget\s+(?:that|it)|cancel\s+(?:that|this))[^,;]{0,45}(?:,?\s+and\s+|,\s+)(.+)$",
        rest,
    )
    if m2 and len(m2.group(1).strip().split()) >= 2:
        return m2.group(1).strip()
    return None


def _extract_continue(
    raw_text: str,
    low: str,
    *,
    wake_word: str = "",
    stop_wake_word: str = "computer",
) -> tuple[bool, str]:
    trimmed = _strip_wake_prefix(low.split(), wake_word=wake_word, stop_wake_word=stop_wake_word)
    joined = " ".join(trimmed)
    for pref in CONTINUE_PREFIXES:
        if joined == pref:
            return (True, "")
        if joined.startswith(pref + " "):
            m = re.search(rf"(?i)\b{re.escape(pref)}\b[\s,.:;-]*(.+)$", raw_text.strip())
            extra = m.group(1).strip() if m else joined[len(pref) :].strip()
            return (True, extra)
    return (False, "")


_APPROVAL_INTENT_KEYWORDS = frozenset({
    "discard", "unsaved", "save", "overwrite", "replace", "delete", "remove", "permanently",
    "skip", "without", "instead", "except", "only",
})


def _extract_approval_guidance(effective_raw: str, eff_low: str, *, wants_always: bool) -> str:
    """Return extra user direction spoken alongside an affirmative approval, or '' if bare confirmation."""
    if wants_always:
        return ""
    tokens = eff_low.split()
    substantive = [w for w in tokens if w not in _BARE_APPROVAL_TOKENS]
    if len(substantive) >= 2 or any(w in _APPROVAL_INTENT_KEYWORDS for w in tokens):
        return effective_raw.strip()
    return ""


_APPROVAL_STOP_RE = re.compile(
    r"(?:\b(?:you\s+can\s+stop|stop\s+now|stop\s+here|let'?s\s+stop|please\s+stop|just\s+stop|"
    r"don'?t\s+continue|do\s+not\s+continue|no\s+need\s+to\s+continue|stop\s+trying|we\s+can\s+stop|"
    r"stop\s+everything|cancel\s+everything)\b|"
    r"\b(?:i\s+(?:want|need|told)\s+you\s+to|(?:can|could|would)\s+you)\s+(?:please\s+|just\s+)?"
    r"(?:stop|abort|cancel|halt)(?:\s+(?:now|please|that|it|doing\s+that|everything))?$)",
    re.I,
)
_APPROVAL_AFFIRM_IDIOMS_RE = re.compile(
    r"\b(?:"
    r"(?:don'?t|do\s+not)\s+(?:have\s+to\s+ask|need\s+to\s+ask|ask|save)"
    r"|no\s+need\s+to\s+ask"
    r"|stop\s+asking"
    r"|(?:continue|keep\s+going|go\s+on|proceed)\s+and\s+skip\s+(?:the\s+)?(?!(?:it|that|this|now|step|action)\b)\w+"
    r")\b",
    re.I,
)
_APPROVAL_NEGATION_RE = re.compile(
    r"\b(?:no|not|dont|don't|do\s+not|never|nope|nah|cancel|stop|deny|skip|wait|hold)\b",
    re.I,
)
_TRAILING_AFFIRM_BLOCKER_RE = re.compile(
    r"\b(?:no|not|dont|don't|never|nope|nah|cancel|stop|deny|skip|wait|hold|"
    r"actually|instead|only|except|but|first|before|check|save|keep|just|without|minimize)\b",
    re.I,
)
_TRAILING_AFFIRM_RE = re.compile(
    r"(?:^|\s)(?:yes|yeah|yep|yup|allow|approve|approved|go\s+ahead|do\s+it|do\s+that|confirm|confirmed)\s*$",
    re.I,
)


def _strip_approval_wake(raw_text: str, wake_word: str) -> str:
    """Strip neutral greeting + wake word or vocative wake word without dropping yes/no/negation."""
    text = raw_text.strip()
    ww = wake_word.strip()
    if not text or not ww:
        return text
    ww_pat = rf"{re.escape(ww)}s?"
    # 1. Strip ONLY neutral greetings + wake word at start ("Hey computer, ...", "Okay computer, ...", "Computer, ...")
    m_lead = re.match(
        rf"(?i)^(?:(?:hey|okay|ok|hi|yo|alright|all\s+right)[\s,]+)?{ww_pat}\b[\s,.:;-]*(.*)$",
        text,
    )
    if m_lead and m_lead.group(1).strip():
        return m_lead.group(1).strip()
    # 2. Strip vocative wake word right after affirmative/negative/deferral lead-ins while PRESERVING the lead-in:
    #    "No, computer, do it later" -> "No, do it later"
    #    "Yes, computer, close it"   -> "Yes, close it"
    m_voc_lead = re.match(
        rf"(?i)^((?:yes|yeah|yep|yup|no|nope|nah|sure|please|wait|actually|stop)\b[\s,]+){ww_pat}\b[\s,.:;-]*(.*)$",
        text,
    )
    if m_voc_lead:
        lead = m_voc_lead.group(1).strip()
        tail = m_voc_lead.group(2).strip()
        return f"{lead} {tail}".strip() if tail else lead
    # 3. Strip mid-sentence vocative ", computer" (before punctuation) or trailing vocative "computer"
    stripped = re.sub(rf"(?i),\s*{ww_pat}\b\s*(?=[,.:;!?]|$)", "", text)
    stripped = re.sub(rf"(?i)[\s,]+{ww_pat}\b(?=[\s.!?,;]*$)", "", stripped).strip(" ,;:-")
    return " ".join(stripped.split()) if stripped else text


def is_explicit_approval_pivot(
    raw_text: str,
    *,
    wake_word: str = "",
    stop_wake_word: str = "computer",
) -> bool:
    """Return True when `raw_text` carries explicit denial/pivot markers rather than unrelated pre-approval speech."""
    effective_raw = (raw_text or "").strip()
    for candidate_ww in dict.fromkeys(w.strip() for w in (wake_word, stop_wake_word, "computer") if w.strip()):
        stripped = _strip_approval_wake(effective_raw, candidate_ww)
        if stripped != effective_raw:
            effective_raw = stripped
            break
    eff_clean = re.sub(r"[^\w\s'-]", " ", effective_raw).strip()
    eff_low = " ".join(eff_clean.lower().split())
    if not eff_low:
        return False
    if any(mk in eff_low for mk in APPROVE_PIVOT_MARKERS):
        return True
    return any(eff_low == s or eff_low.startswith(s + " ") for s in APPROVE_NO_STARTERS)


def _classify_approval_utterance(
    raw_text: str,
    low: str,
    *,
    wake_word: str = "",
    stop_wake_word: str = "computer",
) -> UtteranceIntent:
    """Classify a spoken response while an approval prompt is open: approve_yes | approve_no | approve_pivot."""
    # Strip optional neutral greeting + wake word OR vocative wake word while preserving yes/no/negation!
    ww = wake_word.strip() or stop_wake_word.strip() or "computer"
    effective_raw = raw_text.strip()
    for candidate_ww in dict.fromkeys(w.strip() for w in (wake_word, stop_wake_word, "computer") if w.strip()):
        stripped = _strip_approval_wake(effective_raw, candidate_ww)
        if stripped != effective_raw:
            effective_raw = stripped
            break
    eff_clean = re.sub(r"[^\w\s'-]", " ", effective_raw).strip()
    eff_low = " ".join(eff_clean.lower().split())
    if not eff_low:
        eff_low = low

    is_question = effective_raw.rstrip().endswith("?")
    eff_for_neg = _APPROVAL_AFFIRM_IDIOMS_RE.sub(" ", eff_low)
    has_negation = bool(_APPROVAL_NEGATION_RE.search(eff_for_neg))

    has_pivot_marker = any(mk in eff_low for mk in APPROVE_PIVOT_MARKERS)
    wants_always = (
        not is_question
        and not has_negation
        and any(mk in eff_low for mk in APPROVE_ALWAYS_MARKERS)
    )

    # Check polite stop/halt phrases FIRST ("it's okay, you can stop", "okay stop now", "I want you to stop") —
    # never let a polite leading "it's okay" override an explicit stop!
    if (
        not wants_always
        and not _is_media_stop_command(eff_low.split())
        and not _NEGATED_STOP_RE.search(eff_low)
        and (_APPROVAL_STOP_RE.search(eff_low) or eff_low.endswith(" stop"))
    ):
        return UtteranceIntent("approve_no", eff_low)

    # Check explicit denial vs deny-and-pivot ("no, minimize it instead")
    starts_no = any(eff_low == s or eff_low.startswith(s + " ") for s in APPROVE_NO_STARTERS)
    if eff_low in APPROVE_NO_WORDS:
        return UtteranceIntent("approve_no", eff_low)
    if starts_no and not wants_always:
        words = eff_low.split()
        if has_pivot_marker or len(words) >= 5:
            return UtteranceIntent("approve_pivot", effective_raw)
        return UtteranceIntent("approve_no", eff_low)

    # Check natural affirmative approvals of ANY length ("Yes, computer, you can close it.",
    # "It's ok to continue", "Keep going and skip the butter", "I want you to close all windows. Yes.")
    if not has_pivot_marker and not is_question:
        words_no_ww = [w for w in eff_low.split() if w != ww.lower()]
        joined_no_ww = " ".join(words_no_ww)
        trailing_yes = (
            not has_negation
            and not _TRAILING_AFFIRM_BLOCKER_RE.search(eff_for_neg)
            and bool(_TRAILING_AFFIRM_RE.search(eff_low) or _TRAILING_AFFIRM_RE.search(joined_no_ww))
        )
        is_yes = (
            eff_low in APPROVE_YES_WORDS
            or joined_no_ww in APPROVE_YES_WORDS
            or (
                not has_negation
                and any(
                    joined_no_ww == st or joined_no_ww.startswith(st + " ") or eff_low.startswith(st + " ")
                    for st in APPROVE_YES_STARTERS
                )
            )
            or wants_always
            or (
                not has_negation
                and not _TRAILING_AFFIRM_BLOCKER_RE.search(eff_for_neg)
                and any(ph in eff_low for ph in APPROVE_YES_PHRASES)
            )
            or trailing_yes
        )
        if is_yes:
            extra_guide = _extract_approval_guidance(effective_raw, eff_low, wants_always=wants_always)
            return UtteranceIntent("approve_yes", "always" if wants_always else eff_low, guidance=extra_guide)

    # Spoken instruction/redirection instead of yes/no (e.g. "use the filter options on the page instead")
    return UtteranceIntent("approve_pivot", effective_raw)


_CLOSING_ACKNOWLEDGMENTS = (
    "you finally got it", "you got it", "finally got it", "you're all done", "youre all done",
    "you are all done", "we're all done", "were all done", "all done", "that's it", "thats it",
    "that works", "good job", "great job", "nice job", "well done", "thank you", "thanks a lot",
    "thanks so much", "appreciate it",
)

_QUANTITY_REFINEMENT_WORDS = frozenset({
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen", "twenty", "thirty", "forty", "fifty", "hundred", "dozen", "couple", "few",
    "half", "quarter", "both", "all", "none", "more", "less", "extra", "another",
    "first", "second", "third", "fourth", "fifth", "last", "next", "previous",
    "instead", "those", "these", "bigger", "smaller", "higher", "lower", "faster", "slower",
    "wider", "narrower", "darker", "lighter", "brighter", "closer", "farther", "further",
    "left", "right", "up", "down", "top", "bottom", "center", "middle", "again",
})
_REFINEMENT_PHRASES = (
    "that one", "this one", "not that", "not this", "other one", "same one",
)


_HESITATION_FILLERS = frozenset({
    "um", "uh", "hmm", "hm", "huh", "oh", "ah", "er", "erm",
    "and", "so", "well", "but", "like", "hey", "hi",
})


def _looks_like_side_chatter(low: str, *, active_task: bool, awaiting_answer: bool = False) -> bool:
    """Filter out casual room chatter and polite closing remarks when no wake word was spoken."""
    words = low.split()
    if not words:
        return True
    if awaiting_answer:
        # When the agent just asked a question, reject ONLY pure non-answer hesitation fillers
        # so short replies like "Yes", "Yeah", "No", "Nope", "Okay", "No thanks" pass through cleanly!
        return all(w in _HESITATION_FILLERS for w in words)
    if low in OPEN_MIC_FILLERS:
        return True
    has_verb = any(w in _COMMAND_VERBS for w in words)
    if not has_verb and len(words) <= 8 and any(ph in low for ph in _CLOSING_ACKNOWLEDGMENTS):
        return True
    has_digit = any(ch.isdigit() for ch in low)
    has_action = (
        has_verb
        or has_digit
        or any(w in _QUANTITY_REFINEMENT_WORDS for w in words)
        or any(ph in low for ph in _REFINEMENT_PHRASES)
    )
    if len(words) <= 2 and not has_action:
        return True
    if active_task and len(words) <= 4 and not has_action:
        return True
    return False


@dataclass
class UtteranceIntent:
    kind: str  # "stop" | "replace" | "continue" | "there" | "approve_yes" | "approve_no" | "approve_pivot" | "request" | "wake_only" | "ignored"
    text: str = ""
    addressed_by_wake: bool = False
    guidance: str = ""


def classify_utterance(
    raw_text: str,
    *,
    wake_word: str = "",
    stop_wake_word: str = "computer",
    active_task: bool = False,
    awaiting_approval: bool = False,
    wake_window_open: bool = False,
    awaiting_answer: bool = False,
) -> UtteranceIntent:
    """Classify a transcribed utterance with strict stop-word safety and addressed-speech gating."""
    cleaned = re.sub(r"[^\w\s'-]", " ", raw_text).strip()
    low = " ".join(cleaned.lower().split())
    if not low:
        return UtteranceIntent("ignored")

    # 1. Always recognize stop-and-replace (even if job just finished or an approval/checkpoint is open),
    #    urgent stop, & glide 'there'
    if repl := _extract_replace_request(raw_text, wake_word=wake_word, stop_wake_word=stop_wake_word):
        return UtteranceIntent("replace", repl, addressed_by_wake=True)
    if awaiting_approval:
        trimmed_ap = _strip_wake_prefix(low.split(), wake_word=wake_word, stop_wake_word=stop_wake_word)
        joined_ap = " ".join(trimmed_ap)
        if low in STOP_WORDS or low in STOP_PHRASES or joined_ap in STOP_WORDS or joined_ap in STOP_PHRASES:
            return UtteranceIntent("stop", low)
    elif _is_stop_utterance(low, wake_word=wake_word, stop_wake_word=stop_wake_word):
        return UtteranceIntent("stop", low)
    if low == "there":
        return UtteranceIntent("there", low)

    # 2. Natural conversational voice approval / denial / pivot while approval card is open
    if awaiting_approval:
        # Ignore 1-word ambient noise like "uh"/"and" during approval
        if low in OPEN_MIC_FILLERS and low not in APPROVE_YES_WORDS and low not in APPROVE_NO_WORDS:
            return UtteranceIntent("ignored")
        return _classify_approval_utterance(raw_text, low, wake_word=wake_word, stop_wake_word=stop_wake_word)

    # 3. Continue / resume with optional extra context
    is_cont, cont_extra = _extract_continue(raw_text, low, wake_word=wake_word, stop_wake_word=stop_wake_word)
    if is_cont and not active_task:
        return UtteranceIntent("continue", cont_extra)

    # 4. Check for explicit wake word ANYWHERE in the utterance (discards side-talk before 'Hey computer, ...'!)
    cfg_ww = (wake_word or stop_wake_word).strip()
    if cfg_ww:
        found_w, after_w = _extract_mid_sentence_wake(raw_text, cfg_ww)
        if found_w:
            if not after_w:
                return UtteranceIntent("wake_only" if not active_task else "ignored", "", addressed_by_wake=True)
            after_clean = re.sub(r"[^\w\s'-]", " ", after_w).strip().lower()
            after_low = " ".join(after_clean.split())
            if repl := _extract_replace_request(after_w, wake_word="", stop_wake_word=cfg_ww):
                return UtteranceIntent("replace", repl, addressed_by_wake=True)
            if _is_stop_utterance(after_low, wake_word="", stop_wake_word=cfg_ww):
                return UtteranceIntent("stop", after_low, addressed_by_wake=True)
            if not active_task:
                ic2, ce2 = _extract_continue(after_w, after_low, wake_word="", stop_wake_word=cfg_ww)
                if ic2:
                    return UtteranceIntent("continue", ce2, addressed_by_wake=True)
            return UtteranceIntent("request", after_w, addressed_by_wake=True)

    # 5. If wake word is required (Smart Addressed Mode when idle), ignore unaddressed side-conversations!
    if wake_word.strip() and not active_task and not wake_window_open:
        return UtteranceIntent("ignored")

    # 6. Open-mic / follow-up window / active-task steering without explicit wake word:
    #    filter out casual side-chatter so talking to someone else in the room doesn't misfire.
    if _looks_like_side_chatter(low, active_task=active_task, awaiting_answer=awaiting_answer):
        return UtteranceIntent("ignored")
    return UtteranceIntent("request", raw_text.strip(), addressed_by_wake=False)


def frame_rms_s16le(pcm_chunk: bytes) -> float:
    """Compute normalized RMS (0.0..1.0) of a 16-bit signed little-endian mono PCM frame."""
    n = len(pcm_chunk) // 2
    if n == 0:
        return 0.0
    samples = struct.unpack(f"<{n}h", pcm_chunk[: n * 2])
    acc = sum(s * s for s in samples)
    return math.sqrt(acc / n) / 32768.0


def frame_speech_features(pcm_chunk: bytes) -> tuple[float, float, float]:
    """Return `(rms, hf_ratio, zcr)` for lightweight voice-vs-rumble discrimination (<0.2ms/frame)."""
    n = len(pcm_chunk) // 2
    if n < 2:
        return (0.0, 0.0, 0.0)
    samples = struct.unpack(f"<{n}h", pcm_chunk[: n * 2])
    acc = 0.0
    diff_acc = 0.0
    zc = 0
    prev = samples[0]
    acc += prev * prev
    for s in samples[1:]:
        acc += s * s
        d = s - prev
        diff_acc += d * d
        if (s >= 0) != (prev >= 0):
            zc += 1
        prev = s
    rms = math.sqrt(acc / n) / 32768.0
    hf_rms = math.sqrt(diff_acc / (n - 1)) / 32768.0
    hf_ratio = hf_rms / (rms + 1e-6)
    zcr = zc / float(n - 1)
    return (rms, hf_ratio, zcr)


def _stt_base_url(url: str) -> str:
    """Normalize an STT URL by stripping `/transcribe` or `/v1/audio/transcriptions`."""
    u = url.strip().rstrip("/")
    for suffix in ("/v1/audio/transcriptions", "/transcribe"):
        if u.endswith(suffix):
            u = u[: -len(suffix)].rstrip("/")
    return u


def _sanitize_header_ascii(text: str, max_len: int = 200) -> str:
    """ASCII-fold and strip control characters so HTTP context headers are always valid & safe."""
    if not text:
        return ""
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", folded)
    # Strip AFTER slicing so truncation can never leave trailing whitespace (which httpx rejects as Illegal header value)
    return " ".join(cleaned.split())[:max_len].strip(" ,")


def _pcm16_to_wav_bytes(pcm_s16le: bytes, sample_rate: int = 16000) -> bytes:
    """Wrap raw 16kHz s16le mono PCM in a valid WAV container (enforcing even byte length)."""
    even_len = len(pcm_s16le) & ~1
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_s16le[:even_len])
    return buf.getvalue()


def _detect_pw_source_info() -> tuple[str, list[str]]:
    """Inspect active PipeWire default audio source via `wpctl status` (blocking; call in a thread)."""
    if not shutil.which("wpctl"):
        return ("", [])
    try:
        out = subprocess.check_output(
            ["wpctl", "status"],
            stderr=subprocess.DEVNULL,
            timeout=1.5,
            env=_audio_env(),
        ).decode("utf-8", errors="ignore")
    except Exception:
        return ("", [])
    in_audio = False
    in_sources = False
    default_src = ""
    all_sources: list[str] = []
    for raw_line in out.splitlines():
        line = raw_line.rstrip()
        if line.startswith("Audio"):
            in_audio = True
            in_sources = False
            continue
        if in_audio and line and not line[0].isspace() and not line.startswith("├") and not line.startswith("└") and not line.startswith("│"):
            in_audio = False
            in_sources = False
            continue
        if not in_audio:
            continue
        if "Sources:" in line:
            in_sources = True
            continue
        if in_sources:
            stripped = re.sub(r"^[│├└─\s]+", "", line).strip()
            if not stripped:
                in_sources = False
                continue
            if stripped.endswith(":"):
                in_sources = False
                continue
            is_default = stripped.startswith("*")
            name = stripped.lstrip("* ").strip()
            if name:
                all_sources.append(name)
                if is_default:
                    default_src = name
    return (default_src, all_sources)


def _callback_arity(fn: Any) -> int:
    """Return number of positional parameters accepted by `fn` (or 99 for `*args`)."""
    if fn is None:
        return 0
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return 0
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_POSITIONAL:
            return 99
    return sum(
        1
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )


def _transcribe_supported_kwargs(fn: Any) -> set[str] | None:
    """Return keyword names accepted by `voice.transcribe_pcm16`, or None if `**kwargs` is accepted."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return set()
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            return None
    return {
        name
        for name, p in sig.parameters.items()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }


def _compact_peek_delta(prev_text: str, curr_text: str) -> str:
    """Format a compact incremental suffix for `[stt:peek]` console logs."""
    if not prev_text:
        return repr(curr_text)
    if curr_text.lower().startswith(prev_text.lower()):
        delta = curr_text[len(prev_text) :].lstrip(" ,;:-")
        return f"+{delta!r}" if delta else repr(curr_text)
    prev_w = prev_text.split()
    curr_w = curr_text.split()
    i = 0
    while (
        i < len(prev_w)
        and i < len(curr_w)
        and prev_w[i].lower().strip(".,!?;:") == curr_w[i].lower().strip(".,!?;:")
    ):
        i += 1
    new_part = " ".join(curr_w[i:]).strip()
    if i >= 2 and new_part:
        return f"+{new_part!r}"
    return repr(curr_text)


_EARCON_SPECS: dict[str, tuple[tuple[float, int], ...]] = {
    "wake": ((520.0, 35), (740.0, 35)),
    "accepted": ((660.0, 55),),
    "done": ((587.0, 40), (880.0, 45)),
    "error": ((300.0, 75),),
}
_EARCON_WAV_CACHE: dict[str, bytes] = {}


def _build_earcon_wav(kind: str) -> bytes:
    """Build and cache a soft 16 kHz mono 16-bit WAV earcon tone with click-free fade envelope."""
    cached = _EARCON_WAV_CACHE.get(kind)
    if cached is not None:
        return cached
    spec = _EARCON_SPECS.get(kind)
    if not spec:
        return b""
    sr = 16000
    amp = 0.18 * 32767.0
    fade_samples_max = int(sr * 0.006)  # 6 ms smooth fade-in/fade-out per note
    pcm_parts: list[bytes] = []
    for freq_hz, dur_ms in spec:
        n = max(1, int(sr * dur_ms / 1000.0))
        fade = min(fade_samples_max, n // 2)
        samples: list[int] = []
        omega = 2.0 * math.pi * freq_hz / sr
        for i in range(n):
            env = 1.0
            if fade > 0:
                if i < fade:
                    env = i / fade
                elif i >= n - fade:
                    env = (n - 1 - i) / fade
            val = int(round(amp * env * math.sin(omega * i)))
            samples.append(max(-32768, min(32767, val)))
        pcm_parts.append(struct.pack(f"<{n}h", *samples))
    pcm = b"".join(pcm_parts)
    data_len = len(pcm)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_len,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        sr,
        sr * 2,
        2,
        16,
        b"data",
        data_len,
    )
    wav_bytes = header + pcm
    _EARCON_WAV_CACHE[kind] = wav_bytes
    return wav_bytes


class VoiceClient:
    def __init__(self, cfg: VoiceConfig, perf: PerfLogger | None = None) -> None:
        self.cfg = cfg
        self.perf = perf
        self._http = httpx.AsyncClient(timeout=20.0)
        self._play_proc: subprocess.Popen[bytes] | None = None
        self._speaking_until: float = 0.0
        self._speak_epoch: int = 0
        self.last_spoken_text: str = ""
        self.last_spoken_ts: float = 0.0
        self._supports_hotwords: bool = True
        self._keepalive_task: asyncio.Task[None] | None = None
        self._last_peek_utt_id: int = -1
        self._last_peek_text: str = ""

    @property
    def is_speaking(self) -> bool:
        if self._play_proc is not None and self._play_proc.poll() is None:
            return True
        return time.monotonic() < self._speaking_until

    def strip_echo(self, transcript: str) -> str:
        age = time.monotonic() - self.last_spoken_ts if self.last_spoken_ts > 0 else 999.0
        return strip_tts_echo(transcript, self.last_spoken_text, age)

    def start_tts_keepalive(self, interval_s: float = 420.0) -> None:
        """Periodically ping Kokoro TTS in the background (every 7 min) to avoid cold-start stalls."""
        if not self.cfg.speak or self.cfg.speak_mode == "off":
            return
        if self._keepalive_task is not None and not self._keepalive_task.done():
            self._keepalive_task.cancel()
        self._keepalive_task = asyncio.create_task(self._tts_keepalive_loop(interval_s))

    async def _tts_keepalive_loop(self, interval_s: float) -> None:
        try:
            while True:
                await asyncio.sleep(interval_s)
                if not self.cfg.speak or self.cfg.speak_mode == "off":
                    continue
                if self.is_speaking:
                    continue
                await self.warmup_tts()
        except asyncio.CancelledError:
            return

    async def close(self) -> None:
        self.hush()
        if self._keepalive_task is not None:
            self._keepalive_task.cancel()
            try:
                await self._keepalive_task
            except asyncio.CancelledError:
                pass
            self._keepalive_task = None
        await self._http.aclose()

    async def health(self) -> dict[str, bool]:
        out = {"tts": False, "stt": False}
        try:
            r = await self._http.get(f"{self.cfg.tts_url.rstrip('/')}/health", timeout=3.0)
            out["tts"] = r.status_code < 500
        except Exception:
            pass
        try:
            r = await self._http.get(f"{_stt_base_url(self.cfg.stt_url)}/health", timeout=3.0)
            out["stt"] = r.status_code == 200
        except Exception:
            pass
        return out

    async def synthesize_mp3(self, text: str) -> bytes:
        t0 = time.perf_counter()
        r = await self._http.post(
            f"{self.cfg.tts_url.rstrip('/')}/speak",
            json={"text": text, "voice": self.cfg.tts_voice, "speed": self.cfg.tts_speed},
        )
        r.raise_for_status()
        if self.perf:
            ms = (time.perf_counter() - t0) * 1000.0
            self.perf.emit(
                "voice_tts",
                console_msg=f"[tts] {ms:.0f}ms ({len(r.content)} bytes): {text[:80]}",
                tts_ms=round(ms, 1),
                bytes_len=len(r.content),
                text_len=len(text),
                text=text[:200],
            )
        return r.content

    async def warmup_tts(self) -> None:
        """Fire a tiny background Kokoro TTS synthesis at startup to eliminate the 5.5s cold-start stall."""
        if not self.cfg.speak or self.cfg.speak_mode == "off":
            return
        try:
            await self._http.post(
                f"{self.cfg.tts_url.rstrip('/')}/speak",
                json={"text": "ok", "voice": self.cfg.tts_voice, "speed": self.cfg.tts_speed},
                timeout=15.0,
            )
        except Exception:
            pass

    async def warmup(self) -> None:
        """Backwards-compatible alias for `warmup_tts()`."""
        await self.warmup_tts()

    async def warmup_stt(self) -> None:
        """Warm up the configured STT backend with a tiny silent audio buffer."""
        try:
            silence = b"\x00" * 8000  # 0.25s @ 16 kHz s16le mono
            backend = self._resolve_stt_backend(self.cfg.stt_url, is_fallback=False)
            await self._post_stt(
                self.cfg.stt_url,
                backend,
                silence,
                timeout=httpx.Timeout(8.0, connect=1.5),
                context_prompt="",
                hotwords="",
            )
        except Exception:
            pass

    async def speak(self, text: str) -> None:
        clean = format_for_speech(text)
        if not self.cfg.speak or self.cfg.speak_mode == "off" or not clean:
            return
        self.hush()
        my_epoch = self._speak_epoch
        try:
            mp3 = await self.synthesize_mp3(clean)
        except Exception as e:
            if self.perf:
                self.perf.emit("error", where="voice_tts", message=str(e)[:180])
            return
        if my_epoch != self._speak_epoch:
            return
        player = shutil.which("ffplay") or shutil.which("mpg123") or shutil.which("pw-play")
        if not player:
            return
        if "ffplay" in player:
            cmd = [player, "-nodisp", "-autoexit", "-loglevel", "quiet", "-"]
        elif "mpg123" in player:
            cmd = [player, "-q", "-"]
        else:
            cmd = [player, "-"]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=_audio_env(),
        )
        self._play_proc = proc
        self.last_spoken_text = clean
        self.last_spoken_ts = time.monotonic()
        self._speaking_until = time.monotonic() + 0.35

        def _feed_and_wait() -> None:
            try:
                assert proc.stdin is not None
                proc.stdin.write(mp3)
                proc.stdin.close()
                proc.wait()
            except OSError:
                pass

        try:
            await asyncio.to_thread(_feed_and_wait)
        except asyncio.CancelledError:
            self.hush()
            raise
        finally:
            if self._play_proc is proc:
                self._play_proc = None
                self.last_spoken_ts = time.monotonic()
                self._speaking_until = time.monotonic() + 0.12

    async def play_earcon(self, kind: str) -> None:
        """Play a short subtle PipeWire earcon tone without blocking or self-triggering VAD."""
        if not getattr(self.cfg, "earcons", True):
            return
        pw_play = shutil.which("pw-play")
        if not pw_play:
            return
        wav = _build_earcon_wav(kind)
        if not wav:
            return
        # Mark speaking window BEFORE spawning pw-play so 64 ms VAD onset never self-triggers.
        self._speaking_until = max(self._speaking_until, time.monotonic() + 0.35)
        try:
            proc = await asyncio.create_subprocess_exec(
                pw_play,
                "-",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                env=_audio_env(),
            )
            try:
                await asyncio.wait_for(proc.communicate(wav), timeout=1.5)
            except asyncio.TimeoutError:
                try:
                    proc.kill()
                    await proc.wait()
                except Exception:
                    pass
        except Exception:
            return

    def hush(self) -> None:
        self._speak_epoch += 1
        if self._play_proc and self._play_proc.poll() is None:
            try:
                self._play_proc.kill()
            except OSError:
                pass
        self._play_proc = None
        self._speaking_until = 0.0

    def _resolve_stt_backend(self, url: str, *, is_fallback: bool = False) -> str:
        low_u = url.strip().lower()
        if is_fallback:
            return "whisper" if "/v1/audio/transcriptions" in low_u else "parakeet"
        cfg_b = (self.cfg.stt_backend or "auto").strip().lower()
        if cfg_b in ("whisper", "parakeet"):
            return cfg_b
        return "whisper" if "/v1/audio/transcriptions" in low_u else "parakeet"

    def _stt_endpoint_url(self, url: str, backend: str) -> str:
        u = url.strip().rstrip("/")
        if backend == "whisper":
            if u.endswith("/v1/audio/transcriptions"):
                return u
            return f"{_stt_base_url(u)}/v1/audio/transcriptions"
        if u.endswith("/transcribe"):
            return u
        return f"{_stt_base_url(u)}/transcribe"

    async def _post_stt(
        self,
        url: str,
        backend: str,
        pcm_s16le: bytes,
        *,
        timeout: float | httpx.Timeout,
        context_prompt: str,
        hotwords: str,
    ) -> str:
        endpoint = self._stt_endpoint_url(url, backend)
        if backend == "whisper":
            wav_bytes = _pcm16_to_wav_bytes(pcm_s16le)
            prompt_val = context_prompt.strip()[:300]
            hw_val = hotwords.strip()[:240]
            data: dict[str, str] = {"model": self.cfg.stt_model or "large-v3-turbo"}
            if hw_val and self._supports_hotwords:
                data["hotwords"] = hw_val
                if prompt_val:
                    data["prompt"] = prompt_val
            else:
                merged = ", ".join(p for p in (prompt_val, hw_val) if p).strip()[:300]
                if merged:
                    data["prompt"] = merged
            r = await self._http.post(
                endpoint,
                files={"file": ("audio.wav", wav_bytes, "audio/wav")},
                data=data,
                timeout=timeout,
            )
            if r.status_code in (400, 422) and "hotwords" in data:
                self._supports_hotwords = False
                retry_data: dict[str, str] = {"model": self.cfg.stt_model or "large-v3-turbo"}
                merged = ", ".join(p for p in (prompt_val, hw_val) if p).strip()[:300]
                if merged:
                    retry_data["prompt"] = merged
                r = await self._http.post(
                    endpoint,
                    files={"file": ("audio.wav", wav_bytes, "audio/wav")},
                    data=retry_data,
                    timeout=timeout,
                )
            r.raise_for_status()
            return str((r.json() or {}).get("text") or "").strip()

        headers: dict[str, str] = {"Content-Type": "application/octet-stream"}
        hw_h = _sanitize_header_ascii(hotwords, 200)
        pr_h = _sanitize_header_ascii(context_prompt, 240)
        if hw_h:
            headers["X-Yeet-Hotwords"] = hw_h
        if pr_h:
            headers["X-Yeet-Prompt"] = pr_h
        r = await self._http.post(
            endpoint,
            content=pcm_s16le,
            headers=headers,
            timeout=timeout,
        )
        r.raise_for_status()
        return str((r.json() or {}).get("text") or "").strip()

    def _merge_hotwords(self, dynamic_hotwords: str = "", *, max_chars: int = 240) -> str:
        """Merge dynamic context hotwords, user-configured `cfg.hotwords`, and universal base terms."""
        candidates: list[str] = []
        if dynamic_hotwords:
            candidates.extend(part.strip() for part in dynamic_hotwords.split(",") if part.strip())
        for hw in getattr(self.cfg, "hotwords", None) or ():
            s = str(hw or "").strip()
            if s:
                candidates.append(s)
        candidates.extend(_BASE_HOTWORDS)

        parts: list[str] = []
        seen: set[str] = set()
        total = 0
        for item in candidates:
            clean = " ".join(item.split()).strip(" ,.;:-")
            if not clean:
                continue
            key = clean.lower()
            if key in seen:
                continue
            sep = 2 if parts else 0
            if total + sep + len(clean) > max_chars:
                continue
            seen.add(key)
            parts.append(clean)
            total += sep + len(clean)
        return ", ".join(parts)

    async def transcribe_pcm16(
        self,
        pcm_s16le: bytes,
        *,
        is_interim: bool = False,
        utt_id: int = 0,
        context_prompt: str = "",
        hotwords: str = "",
    ) -> str:
        t0 = time.perf_counter()
        timeout = httpx.Timeout(3.0, connect=1.5) if is_interim else httpx.Timeout(10.0, connect=1.5)
        primary_url = self.cfg.stt_url.strip()
        used_backend = self._resolve_stt_backend(primary_url, is_fallback=False)
        used_fallback = False
        effective_hotwords = (
            self._merge_hotwords(hotwords)
            if (not is_interim or hotwords or getattr(self.cfg, "hotwords", None))
            else ""
        )
        try:
            txt = await self._post_stt(
                primary_url,
                used_backend,
                pcm_s16le,
                timeout=timeout,
                context_prompt=context_prompt,
                hotwords=effective_hotwords,
            )
        except Exception:
            fb_url = (self.cfg.stt_fallback_url or "").strip()
            if fb_url and _stt_base_url(fb_url) != _stt_base_url(primary_url):
                used_backend = self._resolve_stt_backend(fb_url, is_fallback=True)
                used_fallback = True
                txt = await self._post_stt(
                    fb_url,
                    used_backend,
                    pcm_s16le,
                    timeout=timeout,
                    context_prompt=context_prompt,
                    hotwords=effective_hotwords,
                )
            else:
                raise

        if self.perf:
            ms = (time.perf_counter() - t0) * 1000.0
            audio_ms = (len(pcm_s16le) / 2.0 / 16000.0) * 1000.0
            if is_interim:
                if utt_id != self._last_peek_utt_id:
                    self._last_peek_utt_id = utt_id
                    self._last_peek_text = ""
                console_msg: str | None = None
                if txt and txt != self._last_peek_text:
                    delta_disp = _compact_peek_delta(self._last_peek_text, txt)
                    self._last_peek_text = txt
                    utt_tag = f"utt#{utt_id} " if utt_id > 0 else ""
                    console_msg = f"[stt:peek] ({utt_tag}{audio_ms/1000:.1f}s) {delta_disp}"
                self.perf.emit(
                    "voice_stt_interim",
                    console_msg=console_msg,
                    min_level="debug",
                    utt_id=utt_id,
                    audio_ms=round(audio_ms, 1),
                    stt_ms=round(ms, 1),
                    backend=used_backend,
                    fallback=used_fallback,
                    text=txt[:300],
                )
            else:
                self.perf.emit(
                    "voice_stt",
                    console_msg=f"[stt] {ms:.0f}ms ({audio_ms/1000:.1f}s audio) -> {txt!r}",
                    utt_id=utt_id,
                    audio_ms=round(audio_ms, 1),
                    stt_ms=round(ms, 1),
                    backend=used_backend,
                    fallback=used_fallback,
                    text_len=len(txt),
                    text=txt[:600],
                )
        return txt


class MicVadLoop:
    """Continuous 16 kHz PipeWire microphone listener with rolling streaming STT.

    Key upgrades:
    - Rolling interim STT peeks every ~1.25s while the user is still talking
      with smart throttling so Yeet acts while speaking without re-transcribing idle chatter!
    - Early empty-noise abort: if >1.4s recorded and STT hears empty "", cancels the noise
      capture immediately instead of stalling for 14s on fan/room hum!
    - Instant mid-speech "stop" detection (~1.1s without waiting for silence!).
    - Instant TTS barge-in via adaptive speaker-bleed floor + TTS echo text-overlap stripping.
    """

    FRAME_BYTES = 1024  # 32 ms at 16 kHz s16le mono
    STREAM_INTERVAL_FRAMES = 39  # ~1.25s between incremental streaming peeks
    PRE_ROLL_FRAMES = 15  # ~480 ms pre-roll to preserve soft leading syllables before VAD onset

    def __init__(
        self,
        *,
        voice: VoiceClient,
        on_speech_start: Callable[..., Awaitable[None]],
        on_false_alarm: Callable[..., Awaitable[None]],
        on_utterance: Callable[..., Awaitable[None]],
        on_stream_partial: Callable[..., Awaitable[None]] | None = None,
        on_interim_stop: Callable[..., Awaitable[None]] | None = None,
        perf: PerfLogger | None = None,
        rms_threshold: float = 0.011,
        is_busy: Callable[[], bool] | None = None,
        is_awaiting_approval: Callable[[], bool] | None = None,
        is_stream_active: Callable[[], bool] | None = None,
        is_wake_open: Callable[[], bool] | None = None,
        get_stt_context: Callable[[], tuple[str, str]] | None = None,
        is_active_task: Callable[[], bool] | None = None,
        on_exit: Callable[[], None] | None = None,
    ) -> None:
        self.voice = voice
        self.on_speech_start = on_speech_start
        self.on_false_alarm = on_false_alarm
        self.on_utterance = on_utterance
        self.on_stream_partial = on_stream_partial
        self.on_interim_stop = on_interim_stop
        self.perf = perf
        self.rms_threshold = rms_threshold
        self.is_busy = is_busy
        self.is_awaiting_approval = is_awaiting_approval
        self.is_stream_active = is_stream_active
        self.is_wake_open = is_wake_open
        self.get_stt_context = get_stt_context
        self.is_active_task = is_active_task
        self.on_exit = on_exit

        self._arity_speech_start = _callback_arity(on_speech_start)
        self._arity_false_alarm = _callback_arity(on_false_alarm)
        self._arity_utterance = _callback_arity(on_utterance)
        self._arity_stream_partial = _callback_arity(on_stream_partial)
        self._transcribe_kwargs = _transcribe_supported_kwargs(voice.transcribe_pcm16)

        self._proc: asyncio.subprocess.Process | None = None
        self._task: asyncio.Task[None] | None = None
        self._inflight: set[asyncio.Task[None]] = set()
        self._final_stt_tasks: set[asyncio.Task[None]] = set()
        self._interim_task: asyncio.Task[None] | None = None
        self._interim_in_http: bool = False
        self._running = False
        self._allow_restart = False
        self._in_speech = False
        self._utt_seq = 0
        self._aborted_utt_id = -1
        self._interim_stopped_utt_id: int = -1
        self._last_partial_sent = ""
        self._last_partial_buf_bytes = 0
        self._utt_peek_misses = 0
        self._utt_peeks_suppressed = False
        self._utt_heard_wake = False

    @property
    def is_user_speaking(self) -> bool:
        return bool(self._in_speech or self._final_stt_tasks)

    def _pw_record_cmd(self) -> list[str]:
        cmd = ["pw-record", "--rate", "16000", "--channels", "1", "--format", "s16"]
        target = (self.voice.cfg.mic_target or "").strip()
        if target:
            cmd.extend(["--target", target])
        cmd.append("-")
        return cmd

    async def _spawn_pw_record(self) -> asyncio.subprocess.Process:
        cmd = self._pw_record_cmd()
        return await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env=_audio_env(),
        )

    async def _call_speech_start(self, utt_id: int, start_ts: float) -> None:
        if self._arity_speech_start >= 2:
            await self.on_speech_start(utt_id, start_ts)
        elif self._arity_speech_start == 1:
            await self.on_speech_start(utt_id)
        else:
            await self.on_speech_start()

    async def _call_false_alarm(self, utt_id: int) -> None:
        if self._arity_false_alarm >= 1:
            await self.on_false_alarm(utt_id)
        else:
            await self.on_false_alarm()

    async def _call_utterance(self, text: str, utt_id: int) -> None:
        if self._arity_utterance >= 2:
            await self.on_utterance(text, utt_id)
        else:
            await self.on_utterance(text)

    async def _call_stream_partial(self, text: str, utt_id: int) -> None:
        if self.on_stream_partial is None:
            return
        if self._arity_stream_partial >= 2:
            await self.on_stream_partial(text, utt_id)
        else:
            await self.on_stream_partial(text)

    async def _call_transcribe(
        self,
        pcm: bytes,
        *,
        is_interim: bool = False,
        utt_id: int = 0,
        context_prompt: str = "",
        hotwords: str = "",
    ) -> str:
        kw: dict[str, Any] = {}
        supported = self._transcribe_kwargs
        if is_interim and (supported is None or "is_interim" in supported):
            kw["is_interim"] = True
        if utt_id and (supported is None or "utt_id" in supported):
            kw["utt_id"] = utt_id
        if context_prompt and (supported is None or "context_prompt" in supported):
            kw["context_prompt"] = context_prompt
        if hotwords and (supported is None or "hotwords" in supported):
            kw["hotwords"] = hotwords
        return await self.voice.transcribe_pcm16(pcm, **kw)

    async def start(self) -> bool:
        if self._running or not shutil.which("pw-record"):
            return False
        self._running = True
        self._allow_restart = True
        self._proc = await self._spawn_pw_record()
        self._task = asyncio.create_task(self._loop())
        if self.perf:
            mode = "open-mic" if self.voice.cfg.open_mic else f"addressed wake={self.voice.cfg.wake_word!r}"
            target_note = f", target={self.voice.cfg.mic_target!r}" if self.voice.cfg.mic_target.strip() else ""
            self.perf.info(f"[mic] listening via PipeWire (16 kHz, {mode}{target_note}, streaming STT=on)")
            # Log active PipeWire default source in background thread (never block start!)
            asyncio.create_task(self._log_pw_source())
        return True

    async def _log_pw_source(self) -> None:
        try:
            default_src, all_sources = await asyncio.to_thread(_detect_pw_source_info)
        except Exception:
            return
        if not self.perf or not default_src:
            return
        target = (self.voice.cfg.mic_target or "").strip()
        if target:
            self.perf.info(f"[mic] PipeWire target override={target!r} (system default: {default_src})")
            return
        self.perf.info(f"[mic] PipeWire default source: {default_src}")
        low_def = default_src.lower()
        webcam_markers = ("webcam", "brio", "c920", "c922", "camera")
        if any(m in low_def for m in webcam_markers):
            alts = [s for s in all_sources if s != default_src and not any(m in s.lower() for m in webcam_markers)]
            if alts:
                self.perf.info(
                    f"[mic] WARNING: default mic looks like a webcam ({default_src}); "
                    f"other mic available ({alts[0]}) — pass --mic <id/name> or set YEET_MIC_TARGET for better STT"
                )

    async def stop(self) -> None:
        self._running = False
        self._allow_restart = False
        self._in_speech = False
        if self._proc and self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                self._proc.kill()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        for t in list(self._inflight):
            t.cancel()
        self._inflight.clear()
        self._final_stt_tasks.clear()
        self._interim_task = None
        self._interim_in_http = False
        self._proc = None
        self._task = None

    def _spawn_interim(self, pcm: bytes, utt_id: int) -> None:
        if self._interim_task is not None and not self._interim_task.done():
            return
        task = asyncio.create_task(self._run_interim(pcm, utt_id))
        self._interim_task = task
        self._inflight.add(task)
        task.add_done_callback(self._inflight.discard)

    async def _run_interim(self, pcm: bytes, utt_id: int) -> None:
        self._interim_in_http = True
        try:
            raw = await self._call_transcribe(pcm, is_interim=True, utt_id=utt_id)
        except asyncio.CancelledError:
            return
        except Exception:
            return
        finally:
            self._interim_in_http = False
        if utt_id != self._utt_seq or not self._in_speech:
            return
        # Early empty-noise abort: >1.4s recorded and STT hears ZERO speech -> kill noise capture!
        if not raw and len(pcm) >= 44800:
            self._aborted_utt_id = utt_id
            if self.perf:
                self.perf.emit(
                    "vad_abort",
                    console_msg=f"[vad] empty non-speech noise ({len(pcm)/32000:.1f}s) -> cancelled",
                    audio_s=round(len(pcm) / 32000.0, 2),
                    reason="empty_non_speech_noise",
                )
            return
        txt = self.voice.strip_echo(raw).strip()
        if not txt:
            return
        self._last_partial_buf_bytes = len(pcm)
        ww = (self.voice.cfg.wake_word or "computer").strip()
        if is_stop_command(txt, wake_word="", stop_wake_word=ww):
            if utt_id != self._interim_stopped_utt_id:
                self._interim_stopped_utt_id = utt_id
                if self.on_interim_stop:
                    if _callback_arity(self.on_interim_stop) >= 2:
                        await self.on_interim_stop(txt, utt_id)
                    else:
                        await self.on_interim_stop(txt)
            return
        if utt_id == self._interim_stopped_utt_id:
            return
        # Track idle wake-word peek misses so unaddressed room chatter stops burning STT peels after 3 misses (>=3.75s)
        found_wake, _ = _extract_mid_sentence_wake(txt, ww)
        if found_wake:
            self._utt_heard_wake = True
            self._utt_peek_misses = 0
        else:
            active_now = bool((self.is_active_task and self.is_active_task()) or (self.is_busy and self.is_busy()))
            wake_open_now = bool(self.voice.cfg.open_mic or (self.is_wake_open and self.is_wake_open()) or self._utt_heard_wake)
            if not active_now and not wake_open_now:
                self._utt_peek_misses += 1
                if self._utt_peek_misses >= 3 and len(pcm) >= 120000:  # >= 3.75s @ 16kHz s16le
                    self._utt_peeks_suppressed = True

        if txt != self._last_partial_sent:
            self._last_partial_sent = txt
            if self.on_stream_partial:
                try:
                    await self._call_stream_partial(txt, utt_id)
                except Exception as e:
                    if self.perf:
                        self.perf.emit("error", console_msg=f"[stream:ERR] {e}", where="stream", message=str(e))

    def _spawn_transcribe(self, pcm: bytes, utt_id: int) -> None:
        task = asyncio.create_task(self._transcribe_and_handle(pcm, utt_id))
        self._final_stt_tasks.add(task)
        self._inflight.add(task)
        task.add_done_callback(self._final_stt_tasks.discard)
        task.add_done_callback(self._inflight.discard)

    async def _transcribe_and_handle(self, pcm: bytes, utt_id: int) -> None:
        ctx_prompt = ""
        hotwords = ""
        if self.get_stt_context is not None:
            try:
                ctx_prompt, hotwords = self.get_stt_context()
            except Exception:
                ctx_prompt, hotwords = ("", "")
        try:
            raw = await self._call_transcribe(
                pcm,
                is_interim=False,
                utt_id=utt_id,
                context_prompt=ctx_prompt,
                hotwords=hotwords,
            )
        except asyncio.CancelledError:
            return
        except Exception as e:
            if self.perf:
                self.perf.emit("error", console_msg=f"[stt:ERR] {e}", where="stt", message=str(e))
            if hasattr(self.voice, "play_earcon"):
                try:
                    asyncio.create_task(self.voice.play_earcon("error"))
                except RuntimeError:
                    pass
            raw = ""
        text = self.voice.strip_echo(raw).strip()
        if raw and not text and self.perf:
            self.perf.emit(
                "vad_echo",
                console_msg=f"[vad] ignored TTS speaker echo: {raw[:70]!r}",
                text=raw[:200],
            )
        if text:
            try:
                await self._call_utterance(text, utt_id)
            except asyncio.CancelledError:
                return
            except Exception as e:
                if self.perf:
                    self.perf.emit("error", console_msg=f"[voice:ERR] {e}", where="voice", message=str(e))
        else:
            await self._call_false_alarm(utt_id)

    async def _loop(self) -> None:
        in_speech = False
        speech_frames = 0
        quiet_frames = 0
        frames_since_peek = 0
        noise_floor = 0.004
        calibrated = 0
        tts_floor = 0.004
        tts_frames = 0
        buf = bytearray()
        pre_roll: deque[bytes] = deque(maxlen=self.PRE_ROLL_FRAMES)  # ~480ms pre-roll ring buffer
        restarts = 0
        healthy_frames = 0
        restart_backoffs = (0.3, 0.8, 1.5)
        max_restart_backoff = 5.0

        try:
            while self._running:
                eof_hit = False
                eof_reason = "EOF"
                if self._proc is None or self._proc.stdout is None:
                    eof_hit = True
                    eof_reason = "unavailable"
                else:
                    try:
                        chunk = await asyncio.wait_for(
                            self._proc.stdout.readexactly(self.FRAME_BYTES),
                            timeout=3.0,
                        )
                        if not chunk:
                            eof_hit = True
                    except asyncio.TimeoutError:
                        eof_hit = True
                        eof_reason = "read timeout"
                    except (asyncio.IncompleteReadError, BrokenPipeError, ConnectionResetError):
                        eof_hit = True
                    except asyncio.CancelledError:
                        return

                if eof_hit:
                    if in_speech:
                        in_speech = False
                        self._in_speech = False
                        buf.clear()
                        speech_frames = 0
                        quiet_frames = 0
                        frames_since_peek = 0
                        await self._call_false_alarm(self._utt_seq)
                    if not self._running or not self._allow_restart:
                        break
                    delay = restart_backoffs[restarts] if restarts < len(restart_backoffs) else max_restart_backoff
                    restarts += 1
                    if self.perf:
                        self.perf.emit(
                            "error",
                            console_msg=f"[mic:ERR] pw-record stream {eof_reason} — restarting (attempt {restarts}) in {delay:.1f}s",
                            where="mic",
                            message=f"pw-record {eof_reason} restart #{restarts}",
                        )
                    old_proc = self._proc
                    self._proc = None
                    if old_proc and old_proc.returncode is None:
                        try:
                            old_proc.terminate()
                            await asyncio.wait_for(old_proc.wait(), timeout=1.0)
                        except Exception:
                            try:
                                old_proc.kill()
                            except Exception:
                                pass
                    in_speech = False
                    self._in_speech = False
                    buf.clear()
                    pre_roll.clear()
                    speech_frames = 0
                    quiet_frames = 0
                    frames_since_peek = 0
                    healthy_frames = 0
                    await asyncio.sleep(delay)
                    if not self._running:
                        break
                    try:
                        self._proc = await self._spawn_pw_record()
                    except Exception as e:
                        if self.perf:
                            self.perf.emit("error", console_msg=f"[mic:ERR] pw-record restart failed: {e}", where="mic", message=str(e))
                        self._proc = None
                    continue

                healthy_frames += 1
                if healthy_frames >= 937 and restarts > 0:  # ~30s healthy stream resets retry budget
                    restarts = 0

                rms, hf_ratio, zcr = frame_speech_features(chunk)
                # Reject pure ultra-high-frequency hiss/static while keeping normal speech & voice tests passing
                likely_static_hiss = zcr > 0.68 and hf_ratio > 1.25

                speaking_tts = self.voice.is_speaking
                busy = bool(self.is_busy and self.is_busy())
                start_thresh = max(self.rms_threshold, noise_floor * 3.0)
                min_onset_frames = 2  # ~64ms onset when idle
                if speaking_tts:
                    if tts_frames < 4:
                        tts_floor = ((tts_floor * tts_frames) + rms) / (tts_frames + 1)
                        tts_frames += 1
                    start_thresh = min(0.032, max(self.rms_threshold * 1.15, noise_floor * 3.0, tts_floor * 1.75))
                    min_onset_frames = 3
                else:
                    tts_frames = 0
                    tts_floor = noise_floor
                    if busy:
                        min_onset_frames = 3
                keep_thresh = max(self.rms_threshold * 0.45, noise_floor * 1.8)

                if not in_speech:
                    self._in_speech = False
                    if not speaking_tts:
                        if calibrated < 10:
                            noise_floor = ((noise_floor * calibrated) + rms) / (calibrated + 1)
                            calibrated += 1
                        elif rms < start_thresh:
                            noise_floor = noise_floor * 0.96 + rms * 0.04
                        noise_floor = max(0.002, min(noise_floor, 0.032))
                    elif rms < start_thresh:
                        tts_floor = max(noise_floor, min(0.022, tts_floor * 0.90 + rms * 0.10))

                    pre_roll.append(chunk)  # ring buffer capped at PRE_ROLL_FRAMES (15 frames / ~480ms)
                    if rms >= start_thresh and not likely_static_hiss:
                        speech_frames += 1
                        if speech_frames >= min_onset_frames:
                            in_speech = True
                            self._in_speech = True
                            self._utt_seq += 1
                            self._last_partial_sent = ""
                            self._last_partial_buf_bytes = 0
                            self._utt_peek_misses = 0
                            self._utt_peeks_suppressed = False
                            self._utt_heard_wake = False
                            quiet_frames = 0
                            frames_since_peek = 0
                            buf = bytearray(b"".join(pre_roll))
                            pre_roll.clear()
                            start_ts = time.monotonic()
                            if speaking_tts:
                                self.voice.hush()
                            if self.perf:
                                self.perf.emit(
                                    "vad_start",
                                    console_msg=(
                                        f"[vad] {'barge-in over TTS' if speaking_tts else 'speech detected'} "
                                        f"(rms={rms:.3f}, floor={tts_floor if speaking_tts else noise_floor:.3f}) -> listening"
                                    ),
                                    utt_id=self._utt_seq,
                                    barge_in=speaking_tts,
                                    rms=round(rms, 4),
                                    floor=round(tts_floor if speaking_tts else noise_floor, 4),
                                    busy=busy,
                                )
                            await self._call_speech_start(self._utt_seq, start_ts)
                    else:
                        speech_frames = 0
                else:
                    # Check if interim STT peek aborted empty background noise!
                    if self._aborted_utt_id == self._utt_seq:
                        aborted_id = self._utt_seq
                        in_speech = False
                        self._in_speech = False
                        buf.clear()
                        speech_frames = 0
                        quiet_frames = 0
                        frames_since_peek = 0
                        await self._call_false_alarm(aborted_id)
                        continue

                    buf.extend(chunk)
                    frames_since_peek += 1
                    if rms >= keep_thresh and not likely_static_hiss:
                        speech_frames += 1
                        quiet_frames = 0
                    else:
                        quiet_frames += 1

                    # Rolling incremental STT peek with smart throttling (final STT always still runs!)
                    awaiting_appr = bool(self.is_awaiting_approval and self.is_awaiting_approval())
                    audio_s = len(buf) / 32000.0
                    stream_active = bool(self.is_stream_active and self.is_stream_active())
                    active_job = bool((self.is_active_task and self.is_active_task()) or busy)
                    peeks_throttled = (
                        self._utt_peeks_suppressed
                        or (self._utt_seq == self._interim_stopped_utt_id)
                        or (active_job and not stream_active and audio_s > 3.2)
                        or (audio_s > 8.0 and not stream_active)
                    )
                    peek_interval = 62 if len(buf) > self.FRAME_BYTES * 250 else self.STREAM_INTERVAL_FRAMES
                    if (
                        not awaiting_appr
                        and not peeks_throttled
                        and frames_since_peek >= peek_interval
                        and len(buf) >= self.FRAME_BYTES * 35  # >= ~1.1s audio
                        and quiet_frames < 18
                    ):
                        frames_since_peek = 0
                        self._spawn_interim(bytes(buf), self._utt_seq)

                    # Adaptive pause tolerance:
                    # - Dangling phrase ending on article/conjunction ('just like a', 'and', 'to'): 2180ms (68 frames)
                    #   (checked BEFORE short-utterance cutoff, only when partial is fresh!)
                    # - Short 1-2 word commands (<0.6s voiced, e.g. 'stop', 'yes', 'no'): 700ms silence (22 frames)
                    # - Multi-clause sentences (>=0.6s voiced): 1450ms silence (45 frames)
                    # - Safety cap: 35s (1094 frames)
                    last_partial = self._last_partial_sent.strip()
                    last_word = last_partial.rstrip(",;:-").rsplit(" ", 1)[-1].lower() if last_partial else ""
                    partial_fresh = (
                        self._last_partial_buf_bytes > 0
                        and (len(buf) - self._last_partial_buf_bytes) < self.FRAME_BYTES * 65
                    )
                    dangling_end = partial_fresh and last_word in {
                        "a", "an", "the", "and", "or", "but", "to", "of", "for", "like",
                        "um", "uh", "just", "that", "with", "so", "because", "in", "on", "at",
                    }
                    end_quiet_frames = 68 if dangling_end else (22 if speech_frames < 19 else 45)
                    if quiet_frames >= end_quiet_frames or len(buf) >= self.FRAME_BYTES * 1094:
                        in_speech = False
                        pcm = bytes(buf)
                        utt_id = self._utt_seq
                        buf.clear()
                        was_short = speech_frames < 5  # <160ms = click/cough
                        speech_frames = 0
                        quiet_frames = 0
                        frames_since_peek = 0
                        # Cancel in-flight interim HTTP peek ONLY while awaiting HTTP (never during callbacks!)
                        if self._interim_task is not None and not self._interim_task.done() and self._interim_in_http:
                            self._interim_task.cancel()
                        if was_short:
                            self._in_speech = False
                            if self.perf:
                                self.perf.info("[vad] short noise / false alarm -> unfreezing")
                            await self._call_false_alarm(utt_id)
                            continue
                        # Register final STT task BEFORE clearing self._in_speech so is_user_speaking has zero gap!
                        self._spawn_transcribe(pcm, utt_id)
                        self._in_speech = False
        finally:
            self._running = False
            self._in_speech = False
            if self.on_exit is not None:
                try:
                    self.on_exit()
                except Exception:
                    pass
