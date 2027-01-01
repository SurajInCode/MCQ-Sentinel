"""Core processing modules (OCR and change detection)."""

from core.ocr import (
    ChangeDetector,
    OCRResult,
    compute_text_hash,
    extract_mcq_text,
    extract_text,
    preprocess_image,
)

__all__ = [
    "ChangeDetector",
    "OCRResult",
    "compute_text_hash",
    "extract_mcq_text",
    "extract_text",
    "preprocess_image",
]
