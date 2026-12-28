"""Typed configuration for Yeet (~/.config/yeet/config.toml)."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


DEFAULT_MODEL_PRESET = "local"

MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "local": {
        "base_url": "http://127.0.0.1:8000/v1",
        "label": "Local OpenAI-Compatible (:8000)",
        "default_reasoning": "low",
        "max_parallel": 2,
        "timeout_s": 120.0,
        "vision_floor_width": 0,
        "gateway_url": "",
    },
    "ollama": {
        "base_url": "http://127.0.0.1:11434/v1",
        "label": "Ollama (:11434)",
        "default_reasoning": "none",
        "max_parallel": 2,
        "timeout_s": 120.0,
        "vision_floor_width": 0,
        "gateway_url": "",
    },
    "lmstudio": {
        "base_url": "http://127.0.0.1:1234/v1",
        "label": "LM Studio (:1234)",
        "default_reasoning": "none",
        "max_parallel": 2,
        "timeout_s": 120.0,
        "vision_floor_width": 0,
        "gateway_url": "",
    },
}


def _normalize_base_url(url: str) -> str:
    raw = (url or "").strip().rstrip("/")
    if not raw:
        return ""
    parsed = urlsplit(raw)
    if parsed.scheme in ("http", "https") and not parsed.path:
        return f"{raw}/v1"
    return raw


def _normalize_preset_entry(name: str, data: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a preset dict (built-in or user custom preset)."""
    base_url = _normalize_base_url(str(data.get("base_url") or ""))
    if not base_url:
        raise ValueError(f"Model preset {name!r} is missing required 'base_url'.")
    raw_aliases = data.get("aliases") or ()
    aliases = tuple(str(a).strip().lower() for a in raw_aliases if str(a).strip())
    return {
        "id": name,
        "base_url": base_url,
        "label": str(data.get("label") or name),
        "model": str(data.get("model") or "auto"),
        "default_reasoning": str(data.get("default_reasoning") or "none"),
        "max_parallel": int(data.get("max_parallel") or 2),
        "timeout_s": float(data.get("timeout_s") or 120.0),
        "vision_floor_width": int(data.get("vision_floor_width") or 0),
        "gateway_url": str(data.get("gateway_url") or "").strip().rstrip("/"),
        **({"aliases": aliases} if aliases else {}),
    }


def _merged_presets(custom_presets: dict[str, dict[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for pid, pdata in MODEL_PRESETS.items():
        merged[pid] = _normalize_preset_entry(pid, pdata)
    if custom_presets:
        for pid, pdata in custom_presets.items():
            if isinstance(pdata, dict):
                merged[pid] = _normalize_preset_entry(pid, pdata)
    return merged


def infer_model_preset(
    base_url: str,
    custom_presets: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Infer a known preset ID from a model base URL, or return the normalized URL."""
    url = _normalize_base_url(base_url)
    if not url:
        return ""
    # Check custom presets first so user-defined presets take precedence over built-ins.
    if custom_presets:
        for pid, pdata in custom_presets.items():
            if isinstance(pdata, dict) and _normalize_base_url(str(pdata.get("base_url") or "")) == url:
                return pid
    for pid, pdata in MODEL_PRESETS.items():
        if _normalize_base_url(str(pdata.get("base_url") or "")) == url:
            return pid
    return url


def resolve_model_preset(
    spec: str,
    custom_presets: dict[str, dict[str, Any]] | None = None,
    *,
    allow_none: bool = False,
) -> dict[str, Any] | None:
    """Resolve a custom preset, built-in preset, 'none', or http(s):// URL into a normalized preset dict."""
    raw = (spec or "").strip()
    low = raw.lower()
    if not raw or low in ("none", "off", "null"):
        if allow_none:
            return None
        raise ValueError("Primary model cannot be 'none'.")

    # 1. User-defined custom presets take precedence over built-ins.
    if custom_presets:
        for pid, pdata in custom_presets.items():
            if not isinstance(pdata, dict):
                continue
            aliases = tuple(str(a).strip().lower() for a in (pdata.get("aliases") or ()) if str(a).strip())
            if low == pid.lower() or low in aliases:
                return _normalize_preset_entry(pid, pdata)

    # 2. Built-in local-first presets.
    for pid, pdata in MODEL_PRESETS.items():
        aliases = tuple(str(a).strip().lower() for a in (pdata.get("aliases") or ()) if str(a).strip())
        if low == pid.lower() or low in aliases:
            return _normalize_preset_entry(pid, pdata)

    # 3. Direct OpenAI-compatible http(s):// URL.
    if raw.startswith(("http://", "https://")):
        url = _normalize_base_url(raw)
        return {
            "id": url,
            "label": url,
            "base_url": url,
            "model": "auto",
            "default_reasoning": "none",
            "max_parallel": 2,
            "timeout_s": 120.0,
            "vision_floor_width": 0,
            "gateway_url": "",
        }

    available = list(_merged_presets(custom_presets).keys())
    raise ValueError(
        f"Unknown model {spec!r}. Choose one of: {', '.join(available)}"
        + (", none" if allow_none else "")
        + ", or an http(s):// URL."
    )


def resolve_model_spec(
    spec: str,
    *,
    allow_none: bool = False,
    custom_presets: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Resolve a preset ID, 'none', or http(s):// URL into a model spec dict."""
    return resolve_model_preset(spec, custom_presets=custom_presets, allow_none=allow_none)


VALID_THINK_LEVELS: tuple[str, ...] = ("none", "off", "low", "medium", "high", "xhigh", "max", "auto")


def _validate_think(think: str) -> str:
    val = str(think).strip().lower()
    if val not in VALID_THINK_LEVELS:
        raise ValueError(
            f"Unknown think level {think!r}. Choose one of: {', '.join(VALID_THINK_LEVELS)}."
        )
    return val


def apply_model_selection(
    cfg: Config,
    model: str | None = None,
    *,
    primary: str | None = None,
    think: str | None = None,
) -> dict[str, Any]:
    """Resolve the active single model preset or URL and update cfg.model in-place.

    When only `think` is supplied (neither `model` nor `primary`), validate `think`
    and update ONLY `cfg.model.reasoning_effort` without resetting explicit `model`,
    `base_url`, `timeout_s`, `max_parallel`, or `served_model_id`.
    """
    target_model = model if model is not None else primary
    clean_think = _validate_think(think) if think is not None else None
    if target_model is None:
        if clean_think is not None:
            cfg.model.reasoning_effort = clean_think
        return {
            "model": cfg.model.primary,
            "primary": cfg.model.primary,
            "reasoning_effort": cfg.model.reasoning_effort,
        }
    return cfg.model.apply_preset(target_model, think=clean_think)


MIN_UI_READING_WIDTH = 768


def _vision_floor_width(model_cfg: ModelConfig, served_model_id: str = "") -> int:
    """Return the active primary model's minimum effective vision width (e.g. 1280 for Qwen4's ~1024-token floor)."""
    explicit_floor = int(getattr(model_cfg, "vision_floor_width", 0) or 0)
    if explicit_floor > 0:
        return explicit_floor

    presets = model_cfg.all_presets() if hasattr(model_cfg, "all_presets") else MODEL_PRESETS
    raw_primary = (getattr(model_cfg, "primary", "") or "").strip()
    low_primary = raw_primary.lower()
    preset_id = ""
    if low_primary:
        for pid, pdata in presets.items():
            aliases = tuple(str(a).strip().lower() for a in (pdata.get("aliases") or ()) if str(a).strip())
            if low_primary == pid.lower() or low_primary in aliases:
                preset_id = pid
                break
    if not preset_id:
        inferred = infer_model_preset(
            getattr(model_cfg, "base_url", "") or "",
            custom_presets=getattr(model_cfg, "custom_presets", None),
        )
        if inferred in presets:
            preset_id = inferred

    if preset_id:
        pfloor = int(presets.get(preset_id, {}).get("vision_floor_width", 0) or 0)
        if pfloor > 0:
            return pfloor

    mid_candidates = (
        low_primary,
        preset_id.lower(),
        (served_model_id or "").strip().lower(),
        (getattr(model_cfg, "served_model_id", "") or "").strip().lower(),
        (getattr(model_cfg, "model", "") or "").strip().lower(),
    )
    if any("qwen4" in c for c in mid_candidates if c):
        return 1280
    return 0


def resolve_capture_spec(
    model_cfg: ModelConfig,
    tier: str = "standard",
    *,
    cropped: bool = False,
) -> tuple[int, int]:
    """Return `(max_width, jpeg_quality)` for a capture tier, adapting to the primary model's vision encoder.

    Never drops below `MIN_UI_READING_WIDTH` (768px — 7/7 UI Reading Score in Phase 1 benchmarks).

    Tiers:
      - `high`:         1600 when standard >= 1280 (e.g. Qwen4), else max(1280, standard), quality 80
      - `standard`:     overview_width (auto-bumped to vision_floor_width e.g. 1280 on Qwen4 when unset), quality 76
      - `lite`:         max(768, lite_width) if > 0 else min(standard, max(768, vision_floor_width)), quality 74
      - `watch_coarse`: max(768, watch_coarse_width) if > 0 else (960/floor on floor models, 768 on scaling models), quality 70
      - `watch_text`:   960/floor on floor models, 768 on scaling models (crops never upscale), quality 72
    """
    floor = _vision_floor_width(model_cfg)
    overview_w = max(MIN_UI_READING_WIDTH, int(getattr(model_cfg, "overview_width", 1024) or 1024))
    has_explicit_overview = ("YEET_OVERVIEW_WIDTH" in os.environ) or (overview_w != 1024)
    std_w = overview_w if has_explicit_overview else max(overview_w, floor)
    lite_override = int(getattr(model_cfg, "lite_width", 0) or 0)
    watch_coarse_override = int(getattr(model_cfg, "watch_coarse_width", 0) or 0)

    t = (tier or "standard").strip().lower()
    if t == "high":
        high_w = max(1600, std_w) if std_w >= 1280 else max(1280, std_w)
        return (high_w, 80)
    if t == "lite":
        if lite_override > 0:
            return (max(MIN_UI_READING_WIDTH, lite_override), 74)
        return (max(MIN_UI_READING_WIDTH, min(std_w, max(MIN_UI_READING_WIDTH, floor))), 74)
    if t == "watch_coarse":
        if watch_coarse_override > 0:
            return (max(MIN_UI_READING_WIDTH, watch_coarse_override), 70)
        if floor > 0:
            return (max(MIN_UI_READING_WIDTH, 960 if cropped else floor), 70)
        return (MIN_UI_READING_WIDTH, 70)
    if t == "watch_text":
        if floor > 0:
            return (max(MIN_UI_READING_WIDTH, 960 if cropped else floor), 72)
        return (MIN_UI_READING_WIDTH, 72)
    return (std_w, 76)


def _parse_custom_presets(raw_presets: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(raw_presets, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for pname, pdata in raw_presets.items():
        if not isinstance(pdata, dict):
            continue
        key = str(pname).strip()
        if not key:
            continue
        out[key] = _normalize_preset_entry(key, pdata)
    return out


def _load_model_config(sec: dict[str, Any]) -> ModelConfig:
    """Build ModelConfig with strict precedence: Env vars > config.toml > defaults."""
    valid_keys = {f.name for f in fields(ModelConfig)} - {"custom_presets", "served_model_id"}
    kwargs: dict[str, Any] = {k: v for k, v in sec.items() if k in valid_keys}
    custom_presets = _parse_custom_presets(sec.get("presets"))
    if custom_presets:
        kwargs["custom_presets"] = custom_presets

    env_primary = (os.environ.get("YEET_MODEL", "") or os.environ.get("YEET_PRIMARY", "")).strip()
    env_base_url = os.environ.get("YEET_MODEL_URL", "").strip()
    env_reasoning = os.environ.get("YEET_REASONING", "").strip()
    env_gateway = os.environ.get("YEET_MODEL_GATEWAY", "").strip()
    env_coder = os.environ.get("YEET_CODER", "").strip()
    env_coder_reasoning = os.environ.get("YEET_CODER_REASONING", "").strip()

    if env_primary:
        kwargs["primary"] = env_primary
        for k in ("base_url", "model", "max_parallel", "timeout_s", "reasoning_effort", "vision_floor_width", "gateway_url"):
            kwargs.pop(k, None)
    if env_base_url:
        kwargs["base_url"] = env_base_url
        if not env_primary:
            kwargs.pop("primary", None)
    if env_reasoning:
        kwargs["reasoning_effort"] = env_reasoning
    if env_gateway:
        kwargs["gateway_url"] = env_gateway
    if "YEET_MAX_PARALLEL" in os.environ:
        kwargs["max_parallel"] = int(os.environ["YEET_MAX_PARALLEL"])
    if "YEET_OVERVIEW_WIDTH" in os.environ:
        kwargs["overview_width"] = int(os.environ["YEET_OVERVIEW_WIDTH"])
    if "YEET_LITE_WIDTH" in os.environ:
        kwargs["lite_width"] = int(os.environ["YEET_LITE_WIDTH"])
    if "YEET_WATCH_COARSE_WIDTH" in os.environ:
        kwargs["watch_coarse_width"] = int(os.environ["YEET_WATCH_COARSE_WIDTH"])
    if env_coder:
        kwargs["coder"] = env_coder
    if env_coder_reasoning:
        kwargs["coder_reasoning"] = env_coder_reasoning
    if "YEET_CODER_MAX_TOKENS" in os.environ:
        kwargs["coder_max_tokens"] = int(os.environ["YEET_CODER_MAX_TOKENS"])

    return ModelConfig(**kwargs)


@dataclass
class MonitorConfig:
    connector: str = "HDMI-1"
    x: int = 0
    y: int = 0
    width: int = 1920
    height: int = 1080


@dataclass
class ModelConfig:
    primary: str = field(
        default_factory=lambda: os.environ.get("YEET_MODEL", "") or os.environ.get("YEET_PRIMARY", "")
    )
    base_url: str = field(default_factory=lambda: os.environ.get("YEET_MODEL_URL", ""))
    model: str = "auto"
    reasoning_effort: str = field(default_factory=lambda: os.environ.get("YEET_REASONING", ""))
    max_parallel: int = field(
        default_factory=lambda: int(os.environ["YEET_MAX_PARALLEL"]) if "YEET_MAX_PARALLEL" in os.environ else 0
    )
    timeout_s: float = 0.0
    vision_floor_width: int = 0
    gateway_url: str = field(default_factory=lambda: os.environ.get("YEET_MODEL_GATEWAY", "").strip())
    overview_width: int = field(default_factory=lambda: int(os.environ.get("YEET_OVERVIEW_WIDTH", "1024")))
    lite_width: int = field(default_factory=lambda: int(os.environ.get("YEET_LITE_WIDTH", "0")))
    watch_coarse_width: int = field(default_factory=lambda: int(os.environ.get("YEET_WATCH_COARSE_WIDTH", "0")))
    max_turns: int = 1000
    # Background coding worker options (runs in parallel on active model or optional dedicated `coder` preset/URL)
    coder: str = field(default_factory=lambda: os.environ.get("YEET_CODER", ""))
    coder_reasoning: str = field(default_factory=lambda: os.environ.get("YEET_CODER_REASONING", "low"))
    coder_max_tokens: int = 8192
    custom_presets: dict[str, dict[str, Any]] = field(default_factory=dict)
    served_model_id: str = ""

    def all_presets(self) -> dict[str, dict[str, Any]]:
        """Return merged built-in + user-defined custom presets (custom presets override built-ins)."""
        return {**MODEL_PRESETS, **self.custom_presets}

    def apply_preset(self, spec: str, *, think: str | None = None) -> dict[str, Any]:
        """Resolve a preset name or http(s):// URL and update this ModelConfig in-place."""
        p_info = resolve_model_preset(spec, custom_presets=self.custom_presets, allow_none=False)
        assert p_info is not None

        self.primary = str(p_info["id"])
        self.base_url = str(p_info["base_url"])
        self.model = str(p_info.get("model") or "auto")
        self.max_parallel = int(p_info.get("max_parallel") or 2)
        self.timeout_s = float(p_info.get("timeout_s") or 120.0)
        self.vision_floor_width = int(p_info.get("vision_floor_width") or 0)
        self.gateway_url = str(p_info.get("gateway_url") or "").strip().rstrip("/")
        self.reasoning_effort = think if think is not None else str(p_info.get("default_reasoning") or "none")
        self.served_model_id = ""

        return {
            "model": self.primary,
            "primary": self.primary,
            "reasoning_effort": self.reasoning_effort,
        }

    def __post_init__(self) -> None:
        if self.custom_presets:
            self.custom_presets = _parse_custom_presets(self.custom_presets)

        has_primary = bool(self.primary.strip())
        has_base_url = bool(self.base_url.strip())
        has_reasoning = bool(self.reasoning_effort.strip())
        has_max_parallel = self.max_parallel > 0
        has_timeout = self.timeout_s > 0
        has_floor = self.vision_floor_width > 0
        has_gateway = bool(self.gateway_url.strip())

        if has_primary:
            p_info = resolve_model_preset(
                self.primary,
                custom_presets=self.custom_presets,
                allow_none=False,
            )
            assert p_info is not None
            self.primary = str(p_info["id"])
        elif has_base_url:
            inferred = infer_model_preset(self.base_url, custom_presets=self.custom_presets)
            p_info = resolve_model_preset(
                inferred,
                custom_presets=self.custom_presets,
                allow_none=False,
            )
            assert p_info is not None
            self.primary = inferred
        else:
            p_info = resolve_model_preset(
                DEFAULT_MODEL_PRESET,
                custom_presets=self.custom_presets,
                allow_none=False,
            )
            assert p_info is not None
            self.primary = str(p_info["id"])

        if not has_base_url:
            self.base_url = str(p_info["base_url"])
        else:
            self.base_url = self.base_url.strip()
        if self.model == "auto" and p_info.get("model") and str(p_info["model"]) != "auto":
            self.model = str(p_info["model"])
        if not has_reasoning:
            self.reasoning_effort = str(p_info["default_reasoning"])
        if not has_max_parallel:
            self.max_parallel = int(p_info["max_parallel"])
        if not has_timeout:
            self.timeout_s = float(p_info["timeout_s"])
        if not has_floor:
            self.vision_floor_width = int(p_info.get("vision_floor_width") or 0)
        if not has_gateway:
            self.gateway_url = str(p_info.get("gateway_url") or "").strip().rstrip("/")
        else:
            self.gateway_url = self.gateway_url.strip().rstrip("/")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("0", "false", "off", "no"):
        return False
    if raw in ("1", "true", "on", "yes"):
        return True
    return default


@dataclass
class VoiceConfig:
    enabled: bool = False
    speak: bool = True
    speak_mode: str = "questions"  # "off" | "questions" | "all"
    earcons: bool = field(default_factory=lambda: _env_bool("YEET_EARCONS", True))
    open_mic: bool = False  # True = listen without requiring wake word whenever mic is ON
    wake_word: str = "computer"
    tts_url: str = field(default_factory=lambda: os.environ.get("YEET_TTS_URL", "http://127.0.0.1:8880"))
    tts_voice: str = "af_heart"
    tts_speed: float = 1.0
    stt_url: str = field(default_factory=lambda: os.environ.get("YEET_STT_URL", "http://127.0.0.1:8881"))
    stt_backend: str = field(default_factory=lambda: os.environ.get("YEET_STT_BACKEND", "auto"))  # "auto" | "parakeet" | "whisper"
    stt_fallback_url: str = field(default_factory=lambda: os.environ.get("YEET_STT_FALLBACK_URL", ""))
    stt_model: str = field(default_factory=lambda: os.environ.get("YEET_STT_MODEL", "large-v3-turbo"))
    mic_target: str = field(default_factory=lambda: os.environ.get("YEET_MIC_TARGET", ""))
    hotwords: list[str] = field(default_factory=list)


@dataclass
class SafetyConfig:
    care: str = "normal"  # "normal" | "careful"
    allowed_hosts: list[str] = field(
        default_factory=lambda: ["127.0.0.1", "localhost"]
    )


@dataclass
class WebConfig:
    enabled: bool = True
    cdp_port: int = field(default_factory=lambda: int(os.environ.get("YEET_CDP_PORT", "9222")))


@dataclass
class StorageConfig:
    keep_traces: bool = True
    traces_max_gb: float = 2.0
    traces_keep_days: int = 30
    undo_max_gb: float = 1.0
    undo_keep_days: int = 7
    trace_exclude_apps: list[str] = field(
        default_factory=lambda: [
            "keepassxc", "bitwarden", "1password", "seahorse", "gnome-keyring",
            "bank", "checkout", "paypal", "tax",
        ]
    )


@dataclass
class PluginsConfig:
    disabled: list[str] = field(default_factory=list)
    enabled: list[str] = field(default_factory=list)  # empty = enable all discovered unless in `disabled`
    extra_dirs: list[str] = field(default_factory=list)
    load_user_plugins: bool = True


@dataclass
class Config:
    monitor: MonitorConfig = field(default_factory=MonitorConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    web: WebConfig = field(default_factory=WebConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    plugins: PluginsConfig = field(default_factory=PluginsConfig)

    @staticmethod
    def state_dir() -> Path:
        base = os.environ.get("XDG_STATE_HOME")
        root = Path(base) if base else Path.home() / ".local" / "state"
        return root / "yeet"

    @staticmethod
    def logs_dir() -> Path:
        override = os.environ.get("YEET_LOG_DIR")
        if override:
            return Path(override)
        return Config.state_dir() / "logs"

    @staticmethod
    def perf_log_path() -> Path:
        return Config.logs_dir() / "perf.jsonl"

    @staticmethod
    def body_log_path() -> Path:
        return Config.logs_dir() / "body.log"

    @staticmethod
    def runtime_socket() -> Path:
        rt = os.environ.get("XDG_RUNTIME_DIR", "/tmp")
        return Path(rt) / "yeet" / "body.sock"

    @staticmethod
    def brain_socket() -> Path:
        rt = os.environ.get("XDG_RUNTIME_DIR", "/tmp")
        return Path(rt) / "yeet" / "brain.sock"

    @staticmethod
    def default_path() -> Path:
        env_path = os.environ.get("YEET_CONFIG", "").strip()
        if env_path:
            return Path(env_path).expanduser()
        base = os.environ.get("XDG_CONFIG_HOME")
        root = Path(base) if base else Path.home() / ".config"
        return root / "yeet" / "config.toml"

    @staticmethod
    def preferences_path() -> Path:
        return Config.default_path().parent / "preferences.md"

    @staticmethod
    def hints_path() -> Path:
        return Config.state_dir() / "hints.json"

    @staticmethod
    def user_plugins_dir() -> Path:
        return Config.default_path().parent / "plugins"

    @classmethod
    def load_preferences(cls, path: Path | None = None) -> str:
        p = path or cls.preferences_path()
        if not p.exists():
            return ""
        return p.read_text(encoding="utf-8", errors="ignore").strip()[:2000]

    @classmethod
    def load(cls, path: Path | None = None) -> Config:
        p = path or cls.default_path()
        if not p.exists():
            return cls()
        raw = tomllib.loads(p.read_text(encoding="utf-8"))
        model_sec = raw.get("model", {})
        if isinstance(model_sec, dict) and model_sec:
            cfg = cls(model=_load_model_config(model_sec))
        else:
            cfg = cls()
        for sec_name, target in [
            ("monitor", cfg.monitor),
            ("voice", cfg.voice),
            ("safety", cfg.safety),
            ("web", cfg.web),
            ("storage", cfg.storage),
            ("plugins", cfg.plugins),
        ]:
            sec = raw.get(sec_name, {})
            if isinstance(sec, dict):
                for k, v in sec.items():
                    if hasattr(target, k):
                        setattr(target, k, v)
        if os.environ.get("YEET_EARCONS", "").strip():
            cfg.voice.earcons = _env_bool("YEET_EARCONS", cfg.voice.earcons)
        if os.environ.get("YEET_TTS_URL", "").strip():
            cfg.voice.tts_url = os.environ["YEET_TTS_URL"].strip()
        if os.environ.get("YEET_STT_URL", "").strip():
            cfg.voice.stt_url = os.environ["YEET_STT_URL"].strip()
        if os.environ.get("YEET_STT_FALLBACK_URL", "").strip():
            cfg.voice.stt_fallback_url = os.environ["YEET_STT_FALLBACK_URL"].strip()
        if os.environ.get("YEET_CDP_PORT", "").strip():
            cfg.web.cdp_port = int(os.environ["YEET_CDP_PORT"].strip())
        return cfg
