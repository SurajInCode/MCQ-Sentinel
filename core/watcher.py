"""Background screen-watching loop combining capture, OCR, MD5 gating, and Gemini AI."""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, Optional, Tuple

from PIL import Image

import config
from capture.screen import capture_region
from core.ai_client import AIResponse, GeminiMCQClient
from core.ocr import ChangeDetector, OCRResult, extract_mcq_text

Region = Tuple[int, int, int, int]  # (x, y, width, height)
StatusCallback = Callable[[str], None]
OCRCallback = Callable[[OCRResult, bool], None]
AnswerCallback = Callable[[AIResponse, OCRResult], None]
CountdownCallback = Callable[[int], None]


def _safe_call(callback: Optional[Callable[..., Any]], *args: Any) -> None:
    if callback is None:
        return
    try:
        callback(*args)
    except Exception:
        # Never let a UI or logger callback crash the watcher thread.
        pass


class MCQWatcher:
    """Polls a screen region in a background thread and queries AI only on new text.

    Callback hooks (for Phase 3 GUI or CLI callers):
    - `on_status(message: str)`
    - `on_ocr(result: OCRResult, is_new: bool)`
    - `on_answer(response: AIResponse, result: OCRResult)`
    - `on_countdown(seconds_remaining: int)` (`0` = capturing, `-1` = stopped)
    """

    def __init__(
        self,
        region: Region,
        interval: Optional[int] = None,
        *,
        ai_client: Optional[GeminiMCQClient] = None,
        capture_fn: Optional[Callable[[Region], Image.Image]] = None,
        ocr_fn: Optional[Callable[..., OCRResult]] = None,
        ocr_kwargs: Optional[Dict[str, Any]] = None,
        on_status: Optional[StatusCallback] = None,
        on_ocr: Optional[OCRCallback] = None,
        on_answer: Optional[AnswerCallback] = None,
        on_countdown: Optional[CountdownCallback] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._region: Region = region
        self._interval: int = max(
            1,
            int(config.REFRESH_INTERVAL_SECONDS if interval is None else interval),
        )
        self._ai_client = ai_client or GeminiMCQClient()
        self._capture_fn = capture_fn or capture_region
        self._ocr_fn = ocr_fn or extract_mcq_text
        self._ocr_kwargs = dict(ocr_kwargs or {})
        self._on_status = on_status
        self._on_ocr = on_ocr
        self._on_answer = on_answer
        self._on_countdown = on_countdown

        self._detector = ChangeDetector()
        self._stop_event = threading.Event()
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

    def update_region(self, region: Region) -> None:
        """Update the watched region and reset change detection."""
        with self._lock:
            self._region = region
        self._detector.reset()
        _safe_call(self._on_status, f"Region updated to {region}.")

    def update_interval(self, interval: int) -> None:
        """Update polling interval (seconds, minimum 1)."""
        with self._lock:
            self._interval = max(1, int(interval))
        _safe_call(self._on_status, f"Interval updated to {self.interval}s.")

    def reset_change_detection(self) -> None:
        """Force the next non-empty capture to be treated as new text."""
        self._detector.reset()

    def update_ocr_options(self, *, reset_hash: bool = False, **kwargs: Any) -> None:
        """Update OCR keyword arguments (e.g., `invert_dark_mode`) thread-safely."""
        with self._lock:
            self._ocr_kwargs.update(kwargs)
        if reset_hash:
            self._detector.reset()

    def run_once(self) -> Optional[AIResponse]:
        """Execute a single capture -> OCR -> MD5 check -> optional AI call cycle."""
        region = self.region
        try:
            _safe_call(self._on_status, f"Capturing region {region}...")
            image = self._capture_fn(region)
        except Exception as exc:
            _safe_call(self._on_status, f"Capture failed: {exc}")
            return None

        with self._lock:
            ocr_kwargs = dict(self._ocr_kwargs)
        try:
            result = self._ocr_fn(image, **ocr_kwargs)
        except Exception as exc:
            _safe_call(self._on_status, f"OCR failed: {exc}")
            return None

        if not result.text.strip():
            _safe_call(self._on_ocr, result, False)
            _safe_call(self._on_status, "No text detected; skipping AI call.")
            return None

        is_new = self._detector.has_changed(result.text_hash)
        _safe_call(self._on_ocr, result, is_new)

        if not is_new:
            _safe_call(
                self._on_status,
                f"Text unchanged (hash={result.text_hash[:8]}); skipping AI call.",
            )
            return None

        _safe_call(
            self._on_status,
            f"New text detected (hash={result.text_hash[:8]}); querying {self._ai_client.model}...",
        )
        response = self._ai_client.solve_mcq(result.text)
        _safe_call(self._on_answer, response, result)

        if response.ok:
            _safe_call(self._on_status, f"Answer received from {response.model}.")
        else:
            _safe_call(self._on_status, f"AI error: {response.error}")
        return response

    def _loop(self) -> None:
        _safe_call(self._on_status, f"Watcher started (interval={self.interval}s).")
        while not self._stop_event.is_set():
            _safe_call(self._on_countdown, 0)
            self.run_once()
            remaining = float(self.interval)
            while remaining > 0 and not self._stop_event.is_set():
                # Clamp dynamically if the user lowers the interval mid-countdown.
                remaining = min(remaining, float(self.interval))
                _safe_call(self._on_countdown, max(1, int(round(remaining))))
                step = min(1.0, remaining)
                self._stop_event.wait(step)
                remaining -= step
        _safe_call(self._on_countdown, -1)
        _safe_call(self._on_status, "Watcher stopped.")

    def start(self) -> None:
        """Start the background watcher thread."""
        if self.is_running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._loop,
            name="MCQWatcherThread",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Signal the watcher thread to stop and wait briefly for exit."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        self._thread = None
