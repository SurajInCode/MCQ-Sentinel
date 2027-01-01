"""OCR preprocessing, Tesseract extraction, and MD5 change detection."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Optional, Tuple

from PIL import Image, ImageOps

import config


@dataclass(frozen=True)
class OCRResult:
    """Result of running OCR and hashing on a captured region."""

    text: str
    text_hash: str
    preprocessed_size: Tuple[int, int]


def preprocess_image(
    image: Image.Image,
    *,
    invert_dark_mode: Optional[bool] = None,
    upscale_factor: Optional[float] = None,
) -> Image.Image:
    """Convert image to grayscale, optionally invert for dark mode, and upscale."""
    invert = (
        config.OCR_DARK_MODE_INVERT
        if invert_dark_mode is None
        else invert_dark_mode
    )
    scale = (
        config.OCR_UPSCALE_FACTOR
        if upscale_factor is None
        else upscale_factor
    )

    processed = image.convert("L")
    if invert:
        processed = ImageOps.invert(processed)

    if scale and scale > 1.0:
        new_w = max(1, int(round(processed.width * scale)))
        new_h = max(1, int(round(processed.height * scale)))
        processed = processed.resize((new_w, new_h), Image.Resampling.LANCZOS)

    return processed


def _normalize_extracted_text(text: str) -> str:
    """Trim trailing spaces and collapse excessive blank lines."""
    lines = [line.rstrip() for line in text.splitlines()]
    cleaned = "\n".join(lines).strip()
    return re.sub(r"\n{3,}", "\n\n", cleaned)


def compute_text_hash(text: str) -> str:
    """Return the MD5 hex digest of whitespace-normalized text."""
    normalized = " ".join(text.split())
    return hashlib.md5(normalized.encode("utf-8"), usedforsecurity=False).hexdigest()


def extract_text(
    image: Image.Image,
    *,
    psm: Optional[int] = None,
    lang: Optional[str] = None,
    invert_dark_mode: Optional[bool] = None,
    upscale_factor: Optional[float] = None,
) -> str:
    """Preprocess `image` and extract text with Tesseract (`--psm 6` by default)."""
    import pytesseract

    if config.TESSERACT_CMD:
        pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD

    target_psm = config.OCR_PSM if psm is None else psm
    target_lang = config.OCR_LANG if lang is None else lang

    processed = preprocess_image(
        image,
        invert_dark_mode=invert_dark_mode,
        upscale_factor=upscale_factor,
    )
    raw = pytesseract.image_to_string(
        processed,
        lang=target_lang,
        config=f"--psm {target_psm}",
    )
    return _normalize_extracted_text(raw)


def extract_mcq_text(
    image: Image.Image,
    *,
    psm: Optional[int] = None,
    lang: Optional[str] = None,
    invert_dark_mode: Optional[bool] = None,
    upscale_factor: Optional[float] = None,
) -> OCRResult:
    """Run preprocessing, OCR, and MD5 hashing in one call."""
    processed = preprocess_image(
        image,
        invert_dark_mode=invert_dark_mode,
        upscale_factor=upscale_factor,
    )
    import pytesseract

    if config.TESSERACT_CMD:
        pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD

    target_psm = config.OCR_PSM if psm is None else psm
    target_lang = config.OCR_LANG if lang is None else lang
    raw = pytesseract.image_to_string(
        processed,
        lang=target_lang,
        config=f"--psm {target_psm}",
    )
    text = _normalize_extracted_text(raw)
    return OCRResult(
        text=text,
        text_hash=compute_text_hash(text),
        preprocessed_size=processed.size,
    )


class ChangeDetector:
    """Tracks the previous text MD5 hash to detect screen content changes."""

    def __init__(self) -> None:
        self._last_hash: Optional[str] = None

    @property
    def last_hash(self) -> Optional[str]:
        return self._last_hash

    def has_changed(self, text_hash: str) -> bool:
        """Return True if `text_hash` differs from the last seen hash."""
        if self._last_hash == text_hash:
            return False
        self._last_hash = text_hash
        return True

    def reset(self) -> None:
        """Clear stored hash state."""
        self._last_hash = None
