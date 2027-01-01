"""Configuration for auto-mcq-watcher.

Values can be overridden via environment variables (see `.env.example`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"


def _load_dotenv(path: Path = ENV_FILE) -> None:
    """Load simple KEY=VALUE pairs from `.env` without overriding existing env vars."""
    if not path.is_file():
        return
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            if key:
                os.environ.setdefault(key, value)
    except OSError:
        pass


_load_dotenv()


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


# --- API / General settings (env var placeholders) ---
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
# Ordered by expected reasoning/answer accuracy (strongest first).
GEMINI_MODELS: tuple[str, ...] = (
    "gemini-4-helium",
    "gemini-helium",
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
)
GEMINI_TIMEOUT_SECONDS: int = _get_int("GEMINI_TIMEOUT_SECONDS", 30)
GEMINI_FALLBACK_MODEL: str = (
    os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite").strip()
    or "gemini-3.5-flash-lite"
)
GEMINI_FALLBACK_TIMEOUT_SECONDS: int = max(
    5, _get_int("GEMINI_FALLBACK_TIMEOUT_SECONDS", 35)
)
GEMINI_MAX_RETRIES: int = max(0, _get_int("GEMINI_MAX_RETRIES", 1))
GEMINI_RETRY_BACKOFF_SECONDS: float = max(0.2, _get_float("GEMINI_RETRY_BACKOFF_SECONDS", 1.5))
REFRESH_INTERVAL_SECONDS: int = _get_int("MCQ_REFRESH_INTERVAL", 30)

# --- Groq / Important-mode verification settings ---
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip() or "openai/gpt-oss-120b"
GROQ_TIMEOUT_SECONDS: int = max(5, _get_int("GROQ_TIMEOUT_SECONDS", 20))
TIEBREAKER_MODEL: str = os.getenv("TIEBREAKER_MODEL", "gemini-4-helium").strip() or "gemini-4-helium"
TIEBREAKER_TIMEOUT_SECONDS: int = max(10, _get_int("TIEBREAKER_TIMEOUT_SECONDS", 45))

# --- Tesseract / OCR settings ---
TESSERACT_CMD: str = os.getenv("TESSERACT_CMD", "")
OCR_LANG: str = os.getenv("OCR_LANG", "eng")
OCR_PSM: int = _get_int("OCR_PSM", 6)
OCR_DPI: int = _get_int("OCR_DPI", 300)
OCR_DARK_MODE_INVERT: bool = _get_bool("OCR_DARK_MODE_INVERT", False)
OCR_AUTO_DARK_MODE: bool = _get_bool("OCR_AUTO_DARK_MODE", True)
OCR_UPSCALE_FACTOR: float = _get_float("OCR_UPSCALE_FACTOR", 2.0)
OCR_BORDER_PADDING: int = _get_int("OCR_BORDER_PADDING", 24)
OCR_SIMILARITY_THRESHOLD: float = _get_float("OCR_SIMILARITY_THRESHOLD", 0.92)
OCR_DEBUG_SAVE: bool = _get_bool("OCR_DEBUG_SAVE", False)

# --- Capture settings ---
# Optional override: "x11", "wayland", or "" for auto-detection.
CAPTURE_BACKEND_OVERRIDE: str = os.getenv("CAPTURE_BACKEND", "").strip().lower()
CAPTURE_TIMEOUT_SECONDS: int = _get_int("CAPTURE_TIMEOUT_SECONDS", 15)
SCREENCAST_TOKEN_PATH: str = os.getenv(
    "SCREENCAST_TOKEN_PATH",
    os.path.expanduser("~/.config/auto-mcq-watcher/screencast_token"),
)
STATE_FILE_PATH: str = os.getenv(
    "MCQ_STATE_PATH",
    os.path.expanduser("~/.config/auto-mcq-watcher/state.json"),
)


@dataclass(frozen=True)
class OCRConfig:
    """Bundled OCR configuration options."""

    lang: str = OCR_LANG
    psm: int = OCR_PSM
    invert_dark_mode: bool = OCR_DARK_MODE_INVERT
    upscale_factor: float = OCR_UPSCALE_FACTOR
    tesseract_cmd: str = TESSERACT_CMD


DEFAULT_OCR_CONFIG = OCRConfig()
