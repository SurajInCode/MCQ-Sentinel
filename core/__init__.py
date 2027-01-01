"""Core processing modules (OCR, change detection, AI client, watcher)."""

from core.ai_client import AIResponse, GeminiMCQClient, ask_gemini_mcq
from core.ocr import (
    ChangeDetector,
    OCRResult,
    compute_text_hash,
    extract_mcq_text,
    extract_text,
    preprocess_image,
)
from core.watcher import MCQWatcher

__all__ = [
    "AIResponse",
    "ChangeDetector",
    "GeminiMCQClient",
    "MCQWatcher",
    "OCRResult",
    "ask_gemini_mcq",
    "compute_text_hash",
    "extract_mcq_text",
    "extract_text",
    "preprocess_image",
]
