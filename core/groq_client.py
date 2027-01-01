"""Lightweight Groq AI client for independent second-opinion MCQ verification."""

from __future__ import annotations

import os
from typing import Optional

import requests

import config
from core.ai_client import AIResponse, DEFAULT_MODE, PROMPT_PRESETS

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"


def _classify_groq_error(status_code: Optional[int], message: str) -> str:
    msg = message.strip() or "Unknown error"
    lower = msg.lower()
    if status_code == 429 or "rate limit" in lower or "quota" in lower:
        return f"Groq rate limit exceeded. ({msg})"
    if status_code in {401, 403} or "invalid api key" in lower or "authentication" in lower:
        return f"Groq authentication failed: check GROQ_API_KEY. ({msg})"
    if status_code == 404 or "model_not_found" in lower or "does not exist" in lower:
        return f"Groq model unavailable. Check GROQ_MODEL. ({msg})"
    if status_code is not None and status_code >= 500:
        return f"Groq server error ({status_code}). ({msg})"
    return f"Groq API error: {msg}"


class GroqVerifierClient:
    """OpenAI-compatible REST client for Groq using `requests` (zero extra SDKs)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
    ) -> None:
        self._explicit_api_key = api_key
        self.model = (model or config.GROQ_MODEL).strip() or "openai/gpt-oss-120b"
        self.timeout_seconds = (
            config.GROQ_TIMEOUT_SECONDS if timeout_seconds is None else max(3, int(timeout_seconds))
        )
        self._call_count = 0

    @property
    def call_count(self) -> int:
        return self._call_count

    def has_api_key(self) -> bool:
        """Return True if a non-empty `GROQ_API_KEY` is configured (never exposes it)."""
        return bool(self._resolve_api_key())

    def set_model(self, model: str) -> None:
        cleaned = (model or "").strip()
        if cleaned:
            self.model = cleaned

    def _resolve_api_key(self) -> str:
        if self._explicit_api_key is not None:
            return self._explicit_api_key.strip()
        return os.getenv("GROQ_API_KEY", "").strip()

    def solve_mcq(self, question_text: str, *, mode: str = DEFAULT_MODE) -> AIResponse:
        """Independently answer `question_text` via Groq (blind — never sees Gemini's answer)."""
        cleaned = (question_text or "").strip()
        target_mode = mode if mode in PROMPT_PRESETS else DEFAULT_MODE
        if not cleaned:
            return AIResponse(
                ok=False,
                answer="",
                error="No question text provided to Groq.",
                model=self.model,
                used_vision=False,
                mode=target_mode,
            )

        api_key = self._resolve_api_key()
        if not api_key:
            return AIResponse(
                ok=False,
                answer="",
                error="GROQ_API_KEY is not set in .env.",
                model=self.model,
                used_vision=False,
                mode=target_mode,
            )

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": PROMPT_PRESETS[target_mode]},
                {
                    "role": "user",
                    "content": (
                        "Solve this multiple-choice question carefully and independently:\n\n"
                        f"{cleaned}"
                    ),
                },
            ],
        }

        try:
            self._call_count += 1
            resp = requests.post(
                GROQ_API_URL,
                headers=headers,
                json=payload,
                timeout=self.timeout_seconds,
            )
        except requests.Timeout:
            return AIResponse(
                ok=False,
                answer="",
                error=f"Groq request timed out after {self.timeout_seconds}s.",
                model=self.model,
                used_vision=False,
                mode=target_mode,
            )
        except requests.RequestException as exc:
            return AIResponse(
                ok=False,
                answer="",
                error=f"Network error reaching Groq API: {exc}",
                model=self.model,
                used_vision=False,
                mode=target_mode,
            )

        if resp.status_code != 200:
            err_msg = resp.text
            try:
                data = resp.json()
                err_msg = data.get("error", {}).get("message") or resp.text
            except ValueError:
                pass
            return AIResponse(
                ok=False,
                answer="",
                error=_classify_groq_error(resp.status_code, str(err_msg)),
                model=self.model,
                used_vision=False,
                mode=target_mode,
            )

        try:
            data = resp.json()
            answer_text = (data["choices"][0]["message"]["content"] or "").strip()
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            return AIResponse(
                ok=False,
                answer="",
                error=f"Unexpected Groq response format: {exc}",
                model=self.model,
                used_vision=False,
                mode=target_mode,
            )

        if not answer_text:
            return AIResponse(
                ok=False,
                answer="",
                error="Groq returned an empty response.",
                model=self.model,
                used_vision=False,
                mode=target_mode,
            )

        return AIResponse(
            ok=True,
            answer=answer_text,
            error=None,
            model=self.model,
            used_vision=False,
            mode=target_mode,
        )
