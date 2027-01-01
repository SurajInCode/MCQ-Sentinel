"""Configuration for auto-mcq-watcher.

Values can be overridden via environment variables (see `.env.example`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass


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
REFRESH_INTERVAL_SECONDS: int = _get_int("MCQ_REFRESH_INTERVAL", 30)

# --- Tesseract / OCR settings ---
TESSERACT_CMD: str = os.getenv("TESSERACT_CMD", "")
OCR_LANG: str = os.getenv("OCR_LANG", "eng")
OCR_PSM: int = _get_int("OCR_PSM", 6)
OCR_DARK_MODE_INVERT: bool = _get_bool("OCR_DARK_MODE_INVERT", False)
OCR_UPSCALE_FACTOR: float = _get_float("OCR_UPSCALE_FACTOR", 2.0)

# --- Capture settings ---
# Optional override: "x11", "wayland", or "" for auto-detection.
CAPTURE_BACKEND_OVERRIDE: str = os.getenv("CAPTURE_BACKEND", "").strip().lower()
CAPTURE_TIMEOUT_SECONDS: int = _get_int("CAPTURE_TIMEOUT_SECONDS", 15)
SCREENCAST_TOKEN_PATH: str = os.getenv(
    "SCREENCAST_TOKEN_PATH",
    os.path.expanduser("~/.config/auto-mcq-watcher/screencast_token"),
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
