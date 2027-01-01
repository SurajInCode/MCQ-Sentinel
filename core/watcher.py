"""Background watcher with image-hash gating, fuzzy text dedup, and manual Vision."""

from __future__ import annotations

import inspect
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

from PIL import Image

import config
from capture.screen import capture_region
from core.ai_client import AIResponse, DEFAULT_MODE, GeminiMCQClient
from core.ocr import (
    ChangeDetector,
    OCRResult,
    compute_image_hash,
    extract_mcq_text,
    inspect_crop_quality,
)

Region = Tuple[int, int, int, int]  # (x, y, width, height)
StatusCallback = Callable[[str], None]
OCRCallback = Callable[[OCRResult, bool], None]
AnswerCallback = Callable[[AIResponse, Optional[OCRResult]], None]
CountdownCallback = Callable[[int], None]
PreviewCallback = Callable[[Image.Image, Optional[str]], None]


def _safe_call(callback: Optional[Callable[..., Any]], *args: Any) -> None:
    if callback is None:
        return
    try:
        callback(*args)
    except Exception:
        # Never let a UI or logger callback crash the watcher thread.
        pass


def _supports_kwarg(fn: Callable[..., Any], name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    if name in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


class MCQWatcher:
    """Polls a screen region in a background thread and queries AI only on new text.

    Pipeline per tick:
    1. Capture region
    2. Pre-OCR thumbnail hash check (skips Tesseract on identical screens)
    3. OCR preprocessing + Tesseract extraction
    4. Exact MD5 + fuzzy similarity check (skips AI on minor OCR jitter)
    5. Gemini text lookup (direct Vision image lookup is strictly manual)
    """

    def __init__(
        self,
        region: Region,
        interval: Optional[int] = None,
        *,
        mode: str = DEFAULT_MODE,
        ai_client: Optional[GeminiMCQClient] = None,
        capture_fn: Optional[Callable[[Region], Image.Image]] = None,
        ocr_fn: Optional[Callable[..., OCRResult]] = None,
        ocr_kwargs: Optional[Dict[str, Any]] = None,
        on_status: Optional[StatusCallback] = None,
        on_ocr: Optional[OCRCallback] = None,
        on_answer: Optional[AnswerCallback] = None,
        on_countdown: Optional[CountdownCallback] = None,
        on_preview: Optional[PreviewCallback] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._region: Region = region
        self._interval: int = max(
            1,
            int(config.REFRESH_INTERVAL_SECONDS if interval is None else interval),
        )
        self._mode: str = mode
        self._ai_client = ai_client or GeminiMCQClient()
        self._capture_fn = capture_fn or capture_region
        self._ocr_fn = ocr_fn or extract_mcq_text
        self._ocr_kwargs = dict(ocr_kwargs or {})
        self._on_status = on_status
        self._on_ocr = on_ocr
        self._on_answer = on_answer
        self._on_countdown = on_countdown
        self._on_preview = on_preview

        self._detector = ChangeDetector()
        self._last_image: Optional[Image.Image] = None
        self._last_ocr: Optional[OCRResult] = None
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def region(self) -> Region:
        with self._lock:
            return self._region

    @property
    def interval(self) -> int:
        with self._lock:
            return self._interval

    @property
    def mode(self) -> str:
        with self._lock:
            return self._mode

    @property
    def last_image(self) -> Optional[Image.Image]:
        with self._lock:
            return self._last_image.copy() if self._last_image is not None else None

    def update_region(self, region: Region) -> None:
        """Update the watched region and reset change detection."""
        with self._lock:
            self._region = region
            self._last_image = None
            self._last_ocr = None
        self._detector.reset()
        _safe_call(self._on_status, f"Region updated to {region}.")

    def update_interval(self, interval: int) -> None:
        """Update polling interval (seconds, minimum 1)."""
        with self._lock:
            self._interval = max(1, int(interval))
        _safe_call(self._on_status, f"Interval updated to {self.interval}s.")

    def update_mode(self, mode: str) -> None:
        """Update prompt mode (`MCQ`, `Explain`, `Summarize`)."""
        with self._lock:
            self._mode = mode
        _safe_call(self._on_status, f"Mode set to {mode}.")

    def reset_change_detection(self) -> None:
        """Force the next non-empty capture to be treated as new text."""
        self._detector.reset()

    def update_ocr_options(self, *, reset_hash: bool = False, **kwargs: Any) -> None:
        """Update OCR keyword arguments (e.g., `invert_dark_mode`) thread-safely."""
        with self._lock:
            self._ocr_kwargs.update(kwargs)
        if reset_hash:
            self._detector.reset()

    def trigger_now(self) -> None:
        """Capture immediately (wakes running loop, or runs one cycle in a thread)."""
        if self.is_running:
            self._wake_event.set()
            return
        threading.Thread(target=self.run_once, name="MCQManualCapture", daemon=True).start()

    def _call_solve_mcq(self, text: str) -> AIResponse:
        if _supports_kwarg(self._ai_client.solve_mcq, "mode"):
            return self._ai_client.solve_mcq(text, mode=self.mode)
        return self._ai_client.solve_mcq(text)

    def send_image_vision(self, *, force_fresh_capture: bool = False) -> None:
        """Manually send the cropped region image directly to Gemini Vision in a thread."""

        def worker() -> None:
            image = None if force_fresh_capture else self.last_image
            if image is None:
                region = self.region
                try:
                    _safe_call(self._on_status, f"Capturing region {region} for Vision...")
                    image = self._capture_fn(region)
                    with self._lock:
                        self._last_image = image.copy()
                    warning = inspect_crop_quality(image)
                    _safe_call(self._on_preview, image.copy(), warning)
                except Exception as exc:
                    _safe_call(self._on_status, f"Capture failed: {exc}")
                    return

            _safe_call(
                self._on_status,
                f"Sending image directly to {self._ai_client.model} (Vision, {self.mode})...",
            )
            t_ai = time.monotonic()
            response = self._ai_client.solve_image(image, mode=self.mode)
            ai_s = time.monotonic() - t_ai
            with self._lock:
                last_ocr = self._last_ocr
            _safe_call(self._on_answer, response, last_ocr)
            if response.ok:
                fb_note = " [fallback]" if response.fallback_used else ""
                _safe_call(
                    self._on_status,
                    f"Vision answer received from {response.model}{fb_note} (ai {ai_s:.1f}s).",
                )
            else:
                _safe_call(self._on_status, f"AI error: {response.error}")

        threading.Thread(target=worker, name="MCQVisionCall", daemon=True).start()

    def run_once(self) -> Optional[AIResponse]:
        """Execute a single capture -> image hash -> OCR -> fuzzy check -> optional AI cycle."""
        region = self.region
        t_cap = time.monotonic()
        try:
            _safe_call(self._on_status, f"Capturing region {region}...")
            image = self._capture_fn(region)
        except Exception as exc:
            _safe_call(self._on_status, f"Capture failed: {exc}")
            return None
        cap_s = time.monotonic() - t_cap

        with self._lock:
            self._last_image = image.copy()
        warning = inspect_crop_quality(image)
        _safe_call(self._on_preview, image.copy(), warning)

        # Fast pre-OCR pixel hash check skips Tesseract entirely on static screens.
        img_hash = compute_image_hash(image)
        if not self._detector.has_image_changed(img_hash):
            with self._lock:
                last_ocr = self._last_ocr
            if last_ocr is not None:
                _safe_call(self._on_ocr, last_ocr, False)
            _safe_call(
                self._on_status,
                f"Text unchanged (screen identical; OCR skipped, cap {cap_s:.2f}s).",
            )
            return None

        with self._lock:
            ocr_kwargs = dict(self._ocr_kwargs)
        t_ocr = time.monotonic()
        try:
            result = self._ocr_fn(image, **ocr_kwargs)
        except Exception as exc:
            _safe_call(self._on_status, f"OCR failed: {exc}")
            return None
        ocr_s = time.monotonic() - t_ocr

        with self._lock:
            self._last_ocr = result

        if not result.text.strip():
            _safe_call(self._on_ocr, result, False)
            msg = f"No text detected; skipping AI call (cap {cap_s:.2f}s · ocr {ocr_s:.2f}s)."
            if warning:
                msg = f"{msg} ({warning})"
            _safe_call(self._on_status, msg)
            return None

        is_new, similarity = self._detector.has_text_changed(result.text, result.text_hash)
        _safe_call(self._on_ocr, result, is_new)

        if not is_new:
            sim_note = f", sim={similarity*100:.0f}%" if similarity < 1.0 else ""
            _safe_call(
                self._on_status,
                f"Text unchanged (hash={result.text_hash[:8]}{sim_note}; cap {cap_s:.2f}s · ocr {ocr_s:.2f}s).",
            )
            return None

        _safe_call(
            self._on_status,
            f"New text detected (cap {cap_s:.2f}s · ocr {ocr_s:.2f}s); querying {self._ai_client.model}...",
        )
        t_ai = time.monotonic()
        response = self._call_solve_mcq(result.text)
        ai_s = time.monotonic() - t_ai
        _safe_call(self._on_answer, response, result)

        if response.ok:
            fb_note = " [fallback]" if response.fallback_used else ""
            _safe_call(
                self._on_status,
                f"Answer received from {response.model}{fb_note} (cap {cap_s:.2f}s · ocr {ocr_s:.2f}s · ai {ai_s:.1f}s).",
            )
        else:
            _safe_call(self._on_status, f"AI error: {response.error}")
        return response

    def _loop(self) -> None:
        _safe_call(self._on_status, f"Watcher started (interval={self.interval}s).")
        while not self._stop_event.is_set():
            self._wake_event.clear()
            _safe_call(self._on_countdown, 0)
            self.run_once()
            remaining = float(self.interval)
            while remaining > 0 and not self._stop_event.is_set() and not self._wake_event.is_set():
                remaining = min(remaining, float(self.interval))
                _safe_call(self._on_countdown, max(1, int(round(remaining))))
                step = min(1.0, remaining)
                self._wake_event.wait(step)
                remaining -= step
        _safe_call(self._on_countdown, -1)
        _safe_call(self._on_status, "Watcher stopped.")

    def start(self) -> None:
        """Start the background watcher thread."""
        if self.is_running:
            return
        self._stop_event.clear()
        self._wake_event.clear()
        self._thread = threading.Thread(
            target=self._loop,
            name="MCQWatcherThread",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Signal the watcher thread to stop and wait briefly for exit."""
        self._stop_event.set()
        self._wake_event.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        self._thread = None
