"""Gemini AI client for MCQ text and manual direct-image Vision lookups."""

from __future__ import annotations

import io
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

from PIL import Image

import config

PROMPT_PRESETS: Dict[str, str] = {
    "MCQ": (
        "You are a concise, accurate multiple-choice question assistant. "
        "Given text or a screenshot from a screen region:\n"
        "1. On the FIRST line, clearly state the correct option (e.g., 'Answer: B) <option text>').\n"
        "2. On the next line, give a brief 1–2 sentence explanation.\n"
        "3. Ignore minor OCR noise or UI clutter. If no clear question is present, "
        "say so briefly on one line."
    ),
    "Explain": (
        "You are a concise study assistant. "
        "Given text or a screenshot from a screen region (slides, code, YouTube lecture, or notes):\n"
        "1. On the FIRST line, state the main takeaway or concept in one short sentence.\n"
        "2. Follow with a clear, brief 2–4 sentence explanation."
    ),
    "Summarize": (
        "You are a concise reading assistant. "
        "Given text or a screenshot from a screen region:\n"
        "1. On the FIRST line, give a one-sentence headline summary (translate to English if needed).\n"
        "2. Follow with 2–3 short bullet points capturing the key facts."
    ),
}

STRUCTURED_VISION_PROMPT = (
    "You are a precise multiple-choice question reader and solver. "
    "Read the question and ALL options accurately from the screenshot (pay close attention "
    "to minus signs, powers, fractions, symbols, and option numbers/letters).\n"
    "Respond ONLY with valid JSON (no markdown fences, no extra text) using this exact schema:\n"
    "{\n"
    '  "question": "exact transcribed question followed by each option on its own line",\n'
    '  "option": "single option label only, e.g. A, B, C, D or 1, 2, 3, 4",\n'
    '  "answer_line": "Answer: <option>) <option text>",\n'
    '  "explanation": "brief 1-2 sentence explanation"\n'
    "}"
)

DEFAULT_MODE = "MCQ"


@dataclass(frozen=True)
class AIResponse:
    """Structured result from a Gemini lookup."""

    ok: bool
    answer: str
    error: Optional[str] = None
    model: str = config.GEMINI_MODEL
    used_vision: bool = False
    mode: str = DEFAULT_MODE
    fallback_used: bool = False


def _is_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "429",
            "resource_exhausted",
            "503",
            "unavailable",
            "deadline",
            "timed out",
            "timeout",
            "did not respond",
            "connection reset",
            "temporary failure",
        )
    )


def _classify_error(exc: Exception) -> str:
    """Turn SDK, HTTP, rate-limit, and network exceptions into clean user messages."""
    name = type(exc).__name__
    msg = str(exc).strip() or name
    lower = msg.lower()

    if "429" in msg or "resource_exhausted" in lower or "rate limit" in lower or "quota" in lower:
        return f"Rate limit or quota exceeded. Please wait and retry. ({msg})"
    if (
        "401" in msg
        or "403" in msg
        or "api_key_invalid" in lower
        or "invalid api key" in lower
        or "permission_denied" in lower
    ):
        return f"Authentication failed: check GEMINI_API_KEY. ({msg})"
    if "404" in msg or "not_found" in lower:
        return f"Model not found or unavailable. Check GEMINI_MODEL. ({msg})"
    if any(tok in lower for tok in ("timeout", "timed out", "deadline")):
        return f"Request to Gemini timed out. Check your connection and try again. ({msg})"
    if any(
        tok in lower
        for tok in (
            "connection",
            "network",
            "temporary failure in name resolution",
            "name or service not known",
            "unreachable",
            "ssl",
            "connecterror",
            "getaddrinfo",
        )
    ):
        return f"Network error reaching Gemini API. Check your internet connection. ({msg})"
    return f"Gemini API error ({name}): {msg}"


def _encode_image_png(image: Image.Image, max_side: int = 1600) -> bytes:
    """Encode a PIL image to PNG bytes, gently capping huge sizes to save tokens."""
    rgb = image.convert("RGB")
    if max(rgb.size) > max_side:
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


class GeminiMCQClient:
    """Wrapper around `google-genai` with retries, mode presets, and manual Vision support."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
        max_retries: Optional[int] = None,
        retry_backoff_seconds: Optional[float] = None,
        fallback_model: Optional[str] = None,
        fallback_timeout_seconds: Optional[int] = None,
    ) -> None:
        self._explicit_api_key = api_key
        self.model = (model or config.GEMINI_MODEL).strip() or "gemini-3.5-flash-lite"
        self.fallback_model = (
            (fallback_model if fallback_model is not None else config.GEMINI_FALLBACK_MODEL).strip()
            or "gemini-3.5-flash-lite"
        )
        self.timeout_seconds = (
            config.GEMINI_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
        )
        self.fallback_timeout_seconds = (
            config.GEMINI_FALLBACK_TIMEOUT_SECONDS
            if fallback_timeout_seconds is None
            else max(1, int(fallback_timeout_seconds))
        )
        self.max_retries = (
            config.GEMINI_MAX_RETRIES if max_retries is None else max(0, int(max_retries))
        )
        self.retry_backoff_seconds = (
            config.GEMINI_RETRY_BACKOFF_SECONDS
            if retry_backoff_seconds is None
            else max(0.1, float(retry_backoff_seconds))
        )
        self._client: Any = None
        self._client_key: Optional[str] = None
        self._call_count = 0

    @property
    def call_count(self) -> int:
        return self._call_count

    def has_api_key(self) -> bool:
        """Return True if a non-empty API key is configured (without exposing it)."""
        return bool(self._resolve_api_key())

    def set_model(self, model: str) -> None:
        """Switch the active Gemini model name."""
        cleaned = (model or "").strip()
        if cleaned:
            self.model = cleaned

    def _resolve_api_key(self) -> str:
        if self._explicit_api_key is not None:
            return self._explicit_api_key.strip()
        return os.getenv("GEMINI_API_KEY", "").strip()

    def _get_client(self, api_key: str) -> Any:
        if self._client is not None and self._client_key == api_key:
            return self._client

        from google import genai
        from google.genai import types

        http_options = types.HttpOptions(timeout=max(1, int(self.timeout_seconds)) * 1000)
        self._client = genai.Client(api_key=api_key, http_options=http_options)
        self._client_key = api_key
        return self._client

    def _run_model_call(
        self,
        api_key: str,
        model_name: str,
        contents: Any,
        *,
        system_instruction: str,
        timeout_seconds: int,
        target_mode: str,
        used_vision: bool,
        fallback_used: bool,
    ) -> tuple[Optional[AIResponse], Optional[Exception]]:
        """Execute a single generate_content call with a strict wall-clock timeout."""
        outcome: Dict[str, Any] = {}

        def worker() -> None:
            try:
                from google.genai import types

                client = self._get_client(api_key)
                self._call_count += 1
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.1,
                        http_options=types.HttpOptions(timeout=max(1, int(timeout_seconds)) * 1000),
                    ),
                )
                outcome["response"] = response
            except Exception as exc:
                outcome["error"] = exc

        thread = threading.Thread(target=worker, name="GeminiAPICall", daemon=True)
        thread.start()
        thread.join(timeout=float(max(1, int(timeout_seconds))))

        if thread.is_alive():
            return None, TimeoutError(
                f"Model {model_name} did not respond within {timeout_seconds}s"
            )
        if "error" in outcome:
            return None, outcome["error"]

        answer_text = (getattr(outcome.get("response"), "text", None) or "").strip()
        if not answer_text:
            return (
                AIResponse(
                    ok=False,
                    answer="",
                    error="Gemini returned an empty response.",
                    model=model_name,
                    used_vision=used_vision,
                    mode=target_mode,
                    fallback_used=fallback_used,
                ),
                None,
            )
        return (
            AIResponse(
                ok=True,
                answer=answer_text,
                error=None,
                model=model_name,
                used_vision=used_vision,
                mode=target_mode,
                fallback_used=fallback_used,
            ),
            None,
        )

    def _invoke(
        self,
        contents: Any,
        *,
        mode: str,
        used_vision: bool,
        system_override: Optional[str] = None,
        model_override: Optional[str] = None,
        timeout_override: Optional[int] = None,
    ) -> AIResponse:
        target_mode = mode if mode in PROMPT_PRESETS else DEFAULT_MODE
        system_instruction = system_override or PROMPT_PRESETS[target_mode]

        api_key = self._resolve_api_key()
        if not api_key:
            return AIResponse(
                ok=False,
                answer="",
                error="GEMINI_API_KEY is not set. Export it in your environment or .env file.",
                model=model_override or self.model,
                used_vision=used_vision,
                mode=target_mode,
            )

        primary_model = (model_override or self.model).strip() or self.model
        has_distinct_fallback = bool(
            self.fallback_model and self.fallback_model != primary_model
        )

        # Primary attempt: capped strictly at fallback_timeout_seconds (default 35s)
        # when a fast fallback model is configured so we switch instead of stalling.
        if timeout_override is not None:
            primary_timeout = max(1, int(timeout_override))
        else:
            primary_timeout = (
                self.fallback_timeout_seconds
                if has_distinct_fallback
                else self.timeout_seconds
            )
        max_primary_attempts = 1 if has_distinct_fallback else (self.max_retries + 1)

        last_exc: Optional[Exception] = None
        for attempt in range(max_primary_attempts):
            resp, exc = self._run_model_call(
                api_key,
                primary_model,
                contents,
                system_instruction=system_instruction,
                timeout_seconds=primary_timeout,
                target_mode=target_mode,
                used_vision=used_vision,
                fallback_used=False,
            )
            if resp is not None:
                return resp
            if isinstance(exc, ModuleNotFoundError):
                return AIResponse(
                    ok=False,
                    answer="",
                    error=f"google-genai SDK is not installed in this environment. ({exc})",
                    model=primary_model,
                    used_vision=used_vision,
                    mode=target_mode,
                )
            last_exc = exc
            if attempt + 1 < max_primary_attempts and exc is not None and _is_retryable_error(exc):
                time.sleep(self.retry_backoff_seconds * (attempt + 1))
                continue
            break

        # Automatic fallback to fast model on timeout / 503 / 429 / transient failure.
        attempted_fallback = False
        if has_distinct_fallback and last_exc is not None and _is_retryable_error(last_exc):
            attempted_fallback = True
            fb_resp, fb_exc = self._run_model_call(
                api_key,
                self.fallback_model,
                contents,
                system_instruction=system_instruction,
                timeout_seconds=self.timeout_seconds,
                target_mode=target_mode,
                used_vision=used_vision,
                fallback_used=True,
            )
            if fb_resp is not None:
                return fb_resp
            last_exc = fb_exc or last_exc

        return AIResponse(
            ok=False,
            answer="",
            error=_classify_error(last_exc or RuntimeError("Unknown error")),
            model=self.fallback_model if attempted_fallback else primary_model,
            used_vision=used_vision,
            mode=target_mode,
            fallback_used=attempted_fallback,
        )

    def solve_mcq(self, mcq_text: str, *, mode: str = DEFAULT_MODE) -> AIResponse:
        """Send OCR text to Gemini using the selected mode preset."""
        cleaned_text = (mcq_text or "").strip()
        if not cleaned_text:
            return AIResponse(
                ok=False,
                answer="",
                error="No OCR text to send to Gemini.",
                model=self.model,
                used_vision=False,
                mode=mode if mode in PROMPT_PRESETS else DEFAULT_MODE,
            )
        prompt = f"Extracted screen text:\n\n{cleaned_text}"
        return self._invoke(prompt, mode=mode, used_vision=False)

    def solve_image(
        self,
        image: Image.Image,
        *,
        mode: str = DEFAULT_MODE,
        model_override: Optional[str] = None,
        timeout_override: Optional[int] = None,
    ) -> AIResponse:
        """Send a cropped screen image directly to Gemini Vision (manual trigger only)."""
        from google.genai import types

        png_bytes = _encode_image_png(image)
        contents = [
            types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
            "Read all relevant text directly from this screenshot and respond following your instructions.",
        ]
        return self._invoke(
            contents,
            mode=mode,
            used_vision=True,
            model_override=model_override,
            timeout_override=timeout_override,
        )

    def solve_image_structured(
        self,
        image: Image.Image,
        *,
        model_override: Optional[str] = None,
        timeout_override: Optional[int] = None,
    ) -> AIResponse:
        """Read the exact MCQ + answer from an image as structured JSON for verification."""
        from google.genai import types

        png_bytes = _encode_image_png(image)
        contents = [
            types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
            "Transcribe the exact question with all options and solve it. Return JSON only.",
        ]
        return self._invoke(
            contents,
            mode="MCQ",
            used_vision=True,
            system_override=STRUCTURED_VISION_PROMPT,
            model_override=model_override,
            timeout_override=timeout_override,
        )


def ask_gemini_mcq(
    mcq_text: str,
    *,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    mode: str = DEFAULT_MODE,
) -> AIResponse:
    """Convenience one-shot helper for solving an MCQ string."""
    return GeminiMCQClient(api_key=api_key, model=model).solve_mcq(mcq_text, mode=mode)
