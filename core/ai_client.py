"""Gemini AI client for solving extracted MCQ text using the official `google-genai` SDK."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional

import config

MCQ_SYSTEM_PROMPT = (
    "You are a concise, accurate multiple-choice question assistant. "
    "Given text extracted via OCR from a screen region:\n"
    "1. On the FIRST line, clearly state the correct option (e.g., 'Answer: B) <option text>').\n"
    "2. On the next line, give a brief 1–2 sentence explanation.\n"
    "3. Ignore minor OCR noise or UI clutter. If no clear question is present, "
    "say so briefly on one line."
)


@dataclass(frozen=True)
class AIResponse:
    """Structured result from an MCQ AI lookup."""

    ok: bool
    answer: str
    error: Optional[str] = None
    model: str = config.GEMINI_MODEL


def _classify_error(exc: Exception) -> str:
    """Turn SDK, HTTP, rate-limit, and network exceptions into clean user messages."""
    name = type(exc).__name__
    msg = str(exc).strip() or name
    lower = msg.lower()

    if "429" in msg or "resource_exhausted" in lower or "rate limit" in lower or "quota" in lower:
        return f"Rate limit or quota exceeded. Please wait and retry. ({msg})"
    if "401" in msg or "403" in msg or "api_key_invalid" in lower or "invalid api key" in lower or "permission_denied" in lower:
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


class GeminiMCQClient:
    """Thin wrapper around the official `google-genai` SDK with graceful error handling."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
    ) -> None:
        self._explicit_api_key = api_key
        self.model = (model or config.GEMINI_MODEL).strip() or "gemini-2.5-flash"
        self.timeout_seconds = (
            config.GEMINI_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
        )
        self._client: Any = None
        self._client_key: Optional[str] = None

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

    def solve_mcq(self, mcq_text: str) -> AIResponse:
        """Ask Gemini to answer `mcq_text` and return a structured `AIResponse`."""
        cleaned_text = (mcq_text or "").strip()
        if not cleaned_text:
            return AIResponse(
                ok=False,
                answer="",
                error="No OCR text to send to Gemini.",
                model=self.model,
            )

        api_key = self._resolve_api_key()
        if not api_key:
            return AIResponse(
                ok=False,
                answer="",
                error="GEMINI_API_KEY is not set. Export it in your environment or .env file.",
                model=self.model,
            )

        try:
            from google.genai import types

            client = self._get_client(api_key)
            prompt = f"Extracted MCQ text:\n\n{cleaned_text}"
            response = client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=MCQ_SYSTEM_PROMPT,
                    temperature=0.1,
                ),
            )
            answer_text = (getattr(response, "text", None) or "").strip()
            if not answer_text:
                return AIResponse(
                    ok=False,
                    answer="",
                    error="Gemini returned an empty response.",
                    model=self.model,
                )
            return AIResponse(ok=True, answer=answer_text, error=None, model=self.model)
        except ModuleNotFoundError as exc:
            return AIResponse(
                ok=False,
                answer="",
                error=f"google-genai SDK is not installed in this environment. ({exc})",
                model=self.model,
            )
        except Exception as exc:
            return AIResponse(
                ok=False,
                answer="",
                error=_classify_error(exc),
                model=self.model,
            )


def ask_gemini_mcq(
    mcq_text: str,
    *,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> AIResponse:
    """Convenience one-shot helper for solving an MCQ string."""
    return GeminiMCQClient(api_key=api_key, model=model).solve_mcq(mcq_text)
