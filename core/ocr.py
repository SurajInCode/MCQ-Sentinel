"""OCR preprocessing, Tesseract extraction, and MD5 change detection."""

from __future__ import annotations

import difflib
import hashlib
import re
from dataclasses import dataclass
from typing import Optional, Tuple

from PIL import Image, ImageOps, ImageStat

import config


@dataclass(frozen=True)
class OCRResult:
    """Result of running OCR and hashing on a captured region."""

    text: str
    text_hash: str
    preprocessed_size: Tuple[int, int]


def _median_luminance(gray: Image.Image) -> float:
    """Estimate background luminance using the grayscale histogram median."""
    hist = gray.histogram()
    total = gray.width * gray.height
    if total <= 0:
        return 255.0
    half = total // 2
    cumulative = 0
    for level, count in enumerate(hist):
        cumulative += count
        if cumulative >= half:
            return float(level)
    return 255.0


def _choose_upscale_factor(height: int, requested: float) -> float:
    """Pick an effective upscale factor suited for digital screen text."""
    if requested <= 1.0:
        return 1.0
    # Very small single-line / compact crops benefit from stronger upscaling.
    if height < 80:
        return max(requested, 3.0)
    # Already-tall regions (e.g., large headings or zoomed text) lose accuracy if blown up too far.
    if height >= 600:
        return min(requested, 1.5)
    return requested


def preprocess_image(
    image: Image.Image,
    *,
    invert_dark_mode: Optional[bool] = None,
    auto_invert: Optional[bool] = None,
    upscale_factor: Optional[float] = None,
    border_padding: Optional[int] = None,
) -> Image.Image:
    """Normalize polarity, boost contrast, upscale smartly, and pad for Tesseract."""
    force_invert = (
        config.OCR_DARK_MODE_INVERT
        if invert_dark_mode is None
        else bool(invert_dark_mode)
    )
    use_auto_invert = (
        (config.OCR_AUTO_DARK_MODE and not force_invert)
        if auto_invert is None
        else bool(auto_invert)
    )
    requested_scale = (
        config.OCR_UPSCALE_FACTOR
        if upscale_factor is None
        else float(upscale_factor)
    )
    padding = (
        config.OCR_BORDER_PADDING
        if border_padding is None
        else max(0, int(border_padding))
    )

    processed = image.convert("L")

    # Ensure dark text on light background for Tesseract 5 LSTM accuracy.
    if force_invert:
        processed = ImageOps.invert(processed)
    elif use_auto_invert and _median_luminance(processed) < 120.0:
        processed = ImageOps.invert(processed)

    # Stretch subtle gray-on-white / slate contrast without clipping real text.
    processed = ImageOps.autocontrast(processed, cutoff=0.5)

    scale = _choose_upscale_factor(processed.height, requested_scale)
    if scale > 1.0:
        new_w = max(1, int(round(processed.width * scale)))
        new_h = max(1, int(round(processed.height * scale)))
        processed = processed.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # Add a white quiet zone so characters near crop edges are not clipped.
    if padding > 0:
        processed = ImageOps.expand(processed, border=padding, fill=255)

    return processed


def _normalize_extracted_text(text: str) -> str:
    """Trim trailing spaces and collapse excessive blank lines."""
    lines = [line.rstrip() for line in text.splitlines()]
    cleaned = "\n".join(lines).strip()
    return re.sub(r"\n{3,}", "\n\n", cleaned)


def _tesseract_config(psm: int, dpi: Optional[int] = None) -> str:
    target_dpi = config.OCR_DPI if dpi is None else int(dpi)
    return f"--oem 3 --psm {psm} --dpi {target_dpi} -c preserve_interword_spaces=1"


def _maybe_save_debug_images(raw: Image.Image, processed: Image.Image) -> None:
    if not config.OCR_DEBUG_SAVE:
        return
    try:
        raw.save(config.BASE_DIR / "debug_ocr_raw.png")
        processed.save(config.BASE_DIR / "debug_ocr_processed.png")
    except OSError:
        pass


def compute_image_hash(image: Image.Image) -> str:
    """Return a fast MD5 digest of a small grayscale snapshot for pre-OCR gating."""
    thumb = image.convert("L")
    if thumb.width > 320 or thumb.height > 180:
        thumb.thumbnail((320, 180), Image.Resampling.BILINEAR)
    header = f"{image.width}x{image.height}:".encode("ascii")
    return hashlib.md5(header + thumb.tobytes(), usedforsecurity=False).hexdigest()


def inspect_crop_quality(image: Image.Image) -> Optional[str]:
    """Return a short warning if a captured crop looks blank, tiny, or low-contrast."""
    w, h = image.size
    if w < 40 or h < 20:
        return f"Tiny region ({w}×{h}) — select a larger box for better OCR."
    gray = image.convert("L")
    stat = ImageStat.Stat(gray)
    lo, hi = stat.extrema[0]
    stddev = stat.stddev[0]
    if hi == 0 and lo == 0:
        return "Captured region is pure black (check DRM or capture permissions)."
    if stddev < 3.5:
        return "Captured region looks blank or solid color."
    if (hi - lo) < 25:
        return "Low contrast region — OCR may struggle (try Send Image)."
    return None


def compute_text_hash(text: str) -> str:
    """Return the MD5 hex digest of whitespace-normalized text."""
    normalized = " ".join(text.split())
    return hashlib.md5(normalized.encode("utf-8"), usedforsecurity=False).hexdigest()


def text_similarity(a: str, b: str) -> float:
    """Return normalized similarity ratio `[0.0, 1.0]` between two text snippets."""
    na = " ".join(a.split()).lower()
    nb = " ".join(b.split()).lower()
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def extract_text(
    image: Image.Image,
    *,
    psm: Optional[int] = None,
    lang: Optional[str] = None,
    invert_dark_mode: Optional[bool] = None,
    auto_invert: Optional[bool] = None,
    upscale_factor: Optional[float] = None,
) -> str:
    """Preprocess `image` and extract text with Tesseract (`--oem 3 --psm 6 --dpi 300`)."""
    import pytesseract

    if config.TESSERACT_CMD:
        pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD

    target_psm = config.OCR_PSM if psm is None else psm
    target_lang = config.OCR_LANG if lang is None else lang

    processed = preprocess_image(
        image,
        invert_dark_mode=invert_dark_mode,
        auto_invert=auto_invert,
        upscale_factor=upscale_factor,
    )
    _maybe_save_debug_images(image, processed)
    raw = pytesseract.image_to_string(
        processed,
        lang=target_lang,
        config=_tesseract_config(target_psm),
    )
    return _normalize_extracted_text(raw)


def extract_mcq_text(
    image: Image.Image,
    *,
    psm: Optional[int] = None,
    lang: Optional[str] = None,
    invert_dark_mode: Optional[bool] = None,
    auto_invert: Optional[bool] = None,
    upscale_factor: Optional[float] = None,
) -> OCRResult:
    """Run preprocessing, OCR, and MD5 hashing in one call."""
    processed = preprocess_image(
        image,
        invert_dark_mode=invert_dark_mode,
        auto_invert=auto_invert,
        upscale_factor=upscale_factor,
    )
    _maybe_save_debug_images(image, processed)

    import pytesseract

    if config.TESSERACT_CMD:
        pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD

    target_psm = config.OCR_PSM if psm is None else psm
    target_lang = config.OCR_LANG if lang is None else lang
    raw = pytesseract.image_to_string(
        processed,
        lang=target_lang,
        config=_tesseract_config(target_psm),
    )
    text = _normalize_extracted_text(raw)
    return OCRResult(
        text=text,
        text_hash=compute_text_hash(text),
        preprocessed_size=processed.size,
    )


class ChangeDetector:
    """Tracks image and text state to skip redundant OCR and jittery AI calls."""

    def __init__(self, similarity_threshold: Optional[float] = None) -> None:
        self._last_hash: Optional[str] = None
        self._last_text: Optional[str] = None
        self._last_image_hash: Optional[str] = None
        self._similarity_threshold = (
            config.OCR_SIMILARITY_THRESHOLD
            if similarity_threshold is None
            else float(similarity_threshold)
        )

    @property
    def last_hash(self) -> Optional[str]:
        return self._last_hash

    @property
    def last_image_hash(self) -> Optional[str]:
        return self._last_image_hash

    def has_image_changed(self, image_hash: str) -> bool:
        """Return True if the captured region pixels changed since the last tick."""
        if self._last_image_hash == image_hash:
            return False
        self._last_image_hash = image_hash
        return True

    def has_changed(self, text_hash: str) -> bool:
        """Return True if `text_hash` differs from the last seen hash."""
        if self._last_hash == text_hash:
            return False
        self._last_hash = text_hash
        return True

    def has_text_changed(
        self,
        text: str,
        text_hash: str,
        similarity_threshold: Optional[float] = None,
    ) -> Tuple[bool, float]:
        """Check exact MD5 and fuzzy similarity to avoid duplicate AI calls on jitter."""
        if self._last_hash == text_hash:
            return False, 1.0
        threshold = (
            self._similarity_threshold
            if similarity_threshold is None
            else float(similarity_threshold)
        )
        if self._last_text is not None and 0.0 < threshold < 1.0:
            ratio = text_similarity(self._last_text, text)
            if ratio >= threshold:
                return False, ratio
            self._last_hash = text_hash
            self._last_text = text
            return True, ratio
        self._last_hash = text_hash
        self._last_text = text
        return True, 0.0

    def reset(self) -> None:
        """Clear stored image and text hash state."""
        self._last_hash = None
        self._last_text = None
        self._last_image_hash = None
