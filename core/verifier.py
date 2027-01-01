"""Dual-AI verification pipeline for Important mode (Gemini Vision -> blind Groq -> tie-breaker)."""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

from PIL import Image

import config
from core.ai_client import AIResponse, GeminiMCQClient
from core.groq_client import GroqVerifierClient

StepCallback = Callable[[str], None]


def extract_option_label(text: str) -> Optional[str]:
    """Normalize an answer line into a short option label (`A`..`Z` or `1`..`9`)."""
    raw = (text or "").strip()
    if not raw:
        return None
    first_line = raw.splitlines()[0].strip()
    # Strip markdown bold/backticks
    cleaned = re.sub(r"[*_`]", "", first_line).strip()

    patterns = (
        r"(?:answer|correct(?:\s+option|\s+answer)?|option)\s*[:\-]?\s*\(?([A-Za-z]|[1-9])\)?(?=[\s\)\.\:\-,]|$)",
        r"^\(?([A-Za-z]|[1-9])\)?[\)\.\:\-]\s+",
        r"^([A-Za-z]|[1-9])$",
    )
    for pat in patterns:
        match = re.search(pat, cleaned, flags=re.IGNORECASE)
        if match:
            return match.group(1).upper()
    return None


def _parse_structured_vision(raw_text: str) -> Tuple[str, Optional[str], str]:
    """Parse `(question_text, option_label, display_answer)` from Gemini Vision JSON."""
    text = (raw_text or "").strip()
    fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        data = json.loads(fenced)
        if isinstance(data, dict):
            question = str(data.get("question") or "").strip()
            option_raw = str(data.get("option") or "").strip()
            answer_line = str(data.get("answer_line") or "").strip()
            explanation = str(data.get("explanation") or "").strip()

            option = extract_option_label(option_raw) or extract_option_label(answer_line)
            if not answer_line and option:
                answer_line = f"Answer: {option}"
            display = f"{answer_line}\n{explanation}".strip() if explanation else answer_line
            return question, option, display or text
    except (ValueError, TypeError):
        pass

    # Fallback if a model returned plain text instead of strict JSON.
    option = extract_option_label(text)
    return "", option, text


@dataclass(frozen=True)
class VerificationResult:
    """Complete result from an Important-mode double-verification run."""

    status: str  # "verified" | "tiebreak_resolved" | "disagreement" | "single_model" | "error"
    summary_badge: str
    overlay_text: str
    final_option: Optional[str]
    final_answer: str
    question_text: str
    gemini_response: AIResponse
    groq_response: Optional[AIResponse] = None
    tiebreaker_response: Optional[AIResponse] = None
    tiebreaker_used: bool = False
    total_seconds: float = 0.0


class ImportantVerifier:
    """Runs Gemini Vision -> blind Groq check -> automatic higher-model tie-breaker on conflict."""

    def __init__(
        self,
        gemini_client: GeminiMCQClient,
        groq_client: GroqVerifierClient,
        *,
        tiebreaker_model: Optional[str] = None,
        tiebreaker_timeout_seconds: Optional[int] = None,
    ) -> None:
        self.gemini_client = gemini_client
        self.groq_client = groq_client
        self.tiebreaker_model = (
            (tiebreaker_model or config.TIEBREAKER_MODEL).strip() or "gemini-4-helium"
        )
        self.tiebreaker_timeout_seconds = (
            config.TIEBREAKER_TIMEOUT_SECONDS
            if tiebreaker_timeout_seconds is None
            else max(5, int(tiebreaker_timeout_seconds))
        )

    def verify_image(
        self,
        image: Image.Image,
        *,
        on_step: Optional[StepCallback] = None,
    ) -> VerificationResult:
        t0 = time.monotonic()

        def emit(msg: str) -> None:
            if on_step is not None:
                try:
                    on_step(msg)
                except Exception:
                    pass

        # Step 1: Gemini Vision transcribes the exact question AND provides its answer.
        emit(f"Important 1/3: Reading image with {self.gemini_client.model} (Vision)...")
        gemini_res = self.gemini_client.solve_image_structured(image)
        if not gemini_res.ok:
            return VerificationResult(
                status="error",
                summary_badge="✗ GEMINI VISION ERROR",
                overlay_text="Error (Vision)",
                final_option=None,
                final_answer=gemini_res.error or "Gemini Vision failed.",
                question_text="",
                gemini_response=gemini_res,
                total_seconds=time.monotonic() - t0,
            )

        question_text, gemini_opt, gemini_display = _parse_structured_vision(gemini_res.answer)
        gem_label = gemini_opt or "?"

        # If Gemini couldn't transcribe a question string, return its Vision answer gracefully.
        if not question_text:
            return VerificationResult(
                status="single_model",
                summary_badge=f"⚠ SINGLE MODEL (No question text for Groq) · Gemini: {gem_label}",
                overlay_text=f"Gemini: {gem_label} (unverified)",
                final_option=gemini_opt,
                final_answer=gemini_display,
                question_text="",
                gemini_response=gemini_res,
                total_seconds=time.monotonic() - t0,
            )

        # Step 2: Independent blind verification via Groq (never sees Gemini's answer).
        emit(f"Important 2/3: Blind check with Groq ({self.groq_client.model})...")
        groq_res = self.groq_client.solve_mcq(question_text, mode="MCQ")
        if not groq_res.ok:
            detail = (
                f"{gemini_display}\n\n"
                f"Groq verification skipped: {groq_res.error}"
            )
            return VerificationResult(
                status="single_model",
                summary_badge=f"⚠ SINGLE MODEL (Groq unavailable) · Gemini: {gem_label}",
                overlay_text=f"Gemini: {gem_label} (no Groq)",
                final_option=gemini_opt,
                final_answer=detail,
                question_text=question_text,
                gemini_response=gemini_res,
                groq_response=groq_res,
                total_seconds=time.monotonic() - t0,
            )

        groq_opt = extract_option_label(groq_res.answer)
        groq_label = groq_opt or "?"

        # Agreement! Return immediately without spending a tie-breaker call.
        if gemini_opt and groq_opt and gemini_opt == groq_opt:
            final_text = (
                f"✓ VERIFIED MATCH: Option {gemini_opt} (Gemini + Groq agree)\n\n"
                f"{gemini_display}\n\n"
                f"[Groq ({groq_res.model})]: {groq_res.answer}"
            )
            return VerificationResult(
                status="verified",
                summary_badge=f"✓ VERIFIED MATCH: {gemini_opt}",
                overlay_text=f"✓ {gemini_opt} (Verified)",
                final_option=gemini_opt,
                final_answer=final_text,
                question_text=question_text,
                gemini_response=gemini_res,
                groq_response=groq_res,
                total_seconds=time.monotonic() - t0,
            )

        # Step 3: Disagreement -> call higher tie-breaker model with the raw image!
        chosen_tb_model = self.tiebreaker_model
        if chosen_tb_model == gemini_res.model:
            # Prefer a distinct higher Gemini model if the user already picked tiebreaker_model.
            for candidate in config.GEMINI_MODELS:
                if candidate != gemini_res.model:
                    chosen_tb_model = candidate
                    break

        emit(
            f"Important 3/3: Disagreement (Gemini {gem_label} vs Groq {groq_label}) — "
            f"calling tie-breaker {chosen_tb_model}..."
        )
        tb_res = self.gemini_client.solve_image(
            image,
            mode="MCQ",
            model_override=chosen_tb_model,
            timeout_override=self.tiebreaker_timeout_seconds,
        )
        tb_opt = extract_option_label(tb_res.answer) if tb_res.ok else None
        tb_label = tb_opt or "?"
        tb_fb = " [fallback]" if tb_res.fallback_used else ""

        votes = [v for v in (gemini_opt, groq_opt, tb_opt) if v]
        counts = Counter(votes)
        winner, winner_count = (counts.most_common(1)[0] if counts else (None, 0))

        sections = [
            f"Gemini ({gemini_res.model}): {gemini_display}",
            f"Groq ({groq_res.model}): {groq_res.answer}",
            (
                f"Tie-Breaker ({tb_res.model}{tb_fb}): {tb_res.answer}"
                if tb_res.ok
                else f"Tie-Breaker ({self.tiebreaker_model}): unavailable ({tb_res.error})"
            ),
        ]

        if winner is not None and winner_count >= 2:
            supporters = []
            if gemini_opt == winner:
                supporters.append("Gemini")
            if groq_opt == winner:
                supporters.append("Groq")
            if tb_opt == winner:
                supporters.append("Tie-Breaker")
            badge = f"⚖ TIE-BREAKER RESOLVED: Option {winner} ({' + '.join(supporters)})"
            final_text = f"{badge}\n\n" + "\n\n".join(sections)
            return VerificationResult(
                status="tiebreak_resolved",
                summary_badge=badge,
                overlay_text=f"⚖ {winner} ({winner_count}/3)",
                final_option=winner,
                final_answer=final_text,
                question_text=question_text,
                gemini_response=gemini_res,
                groq_response=groq_res,
                tiebreaker_response=tb_res,
                tiebreaker_used=True,
                total_seconds=time.monotonic() - t0,
            )

        badge = f"⚠ DISAGREEMENT: Gemini {gem_label} | Groq {groq_label} | Tie-Breaker {tb_label}"
        final_text = f"{badge}\n\n" + "\n\n".join(sections)
        return VerificationResult(
            status="disagreement",
            summary_badge=badge,
            overlay_text=f"⚠ {gem_label}/{groq_label}/{tb_label}",
            final_option=None,
            final_answer=final_text,
            question_text=question_text,
            gemini_response=gemini_res,
            groq_response=groq_res,
            tiebreaker_response=tb_res,
            tiebreaker_used=True,
            total_seconds=time.monotonic() - t0,
        )
