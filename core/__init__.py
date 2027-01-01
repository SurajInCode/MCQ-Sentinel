"""Core processing modules (OCR, change detection, AI client, state, watcher)."""

from core.ai_client import AIResponse, DEFAULT_MODE, PROMPT_PRESETS, GeminiMCQClient, ask_gemini_mcq
from core.ocr import (
    ChangeDetector,
    OCRResult,
    compute_image_hash,
    compute_text_hash,
    extract_mcq_text,
    extract_text,
    inspect_crop_quality,
    preprocess_image,
    text_similarity,
)
from core.state import load_last_region, save_last_region
from core.watcher import MCQWatcher

__all__ = [
    "AIResponse",
    "ChangeDetector",
    "DEFAULT_MODE",
    "GeminiMCQClient",
    "MCQWatcher",
    "OCRResult",
    "PROMPT_PRESETS",
    "ask_gemini_mcq",
    "compute_image_hash",
    "compute_text_hash",
    "extract_mcq_text",
    "extract_text",
    "inspect_crop_quality",
    "load_last_region",
    "preprocess_image",
    "save_last_region",
    "text_similarity",
]
