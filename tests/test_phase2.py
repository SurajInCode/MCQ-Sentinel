"""CLI verification script for Phase 2 (AI client, graceful errors, MD5 watcher gating)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core import (  # noqa: E402
    AIResponse,
    GeminiMCQClient,
    MCQWatcher,
    OCRResult,
    compute_text_hash,
)

SAMPLE_MCQ = (
    "Q1. Which protocol does HTTP/3 use as its underlying transport layer?\n"
    "A) TCP\n"
    "B) QUIC (over UDP)\n"
    "C) SCTP\n"
    "D) ICMP"
)


def _test_missing_key() -> None:
    print("=== Test 1: Missing API Key Handling ===")
    client = GeminiMCQClient(api_key="")
    res = client.solve_mcq(SAMPLE_MCQ)
    assert not res.ok, "Expected ok=False when API key is missing"
    assert res.error and "GEMINI_API_KEY" in res.error, f"Unexpected error: {res.error!r}"
    print(f"[PASS] Graceful error: {res.error}")


def _test_watcher_unchanged_gating() -> None:
    print("\n=== Test 2: Watcher MD5 Change Detection Gating ===")
    calls = 0

    class StubAI:
        model = "stub-model"

        def solve_mcq(self, text: str) -> AIResponse:
            nonlocal calls
            calls += 1
            return AIResponse(
                ok=True,
                answer="Answer: B) QUIC (over UDP)\nHTTP/3 runs over QUIC instead of TCP.",
                model=self.model,
            )

    dummy_img = Image.new("RGB", (100, 50), "white")
    sample_hash = compute_text_hash(SAMPLE_MCQ)

    def stub_ocr(_img: Image.Image) -> OCRResult:
        return OCRResult(text=SAMPLE_MCQ, text_hash=sample_hash, preprocessed_size=(200, 100))

    statuses: list[str] = []
    ocr_events: list[bool] = []
    answers: list[AIResponse] = []

    watcher = MCQWatcher(
        region=(0, 0, 100, 50),
        interval=30,
        ai_client=StubAI(),  # type: ignore[arg-type]
        capture_fn=lambda _r: dummy_img,
        ocr_fn=stub_ocr,
        on_status=statuses.append,
        on_ocr=lambda _res, is_new: ocr_events.append(is_new),
        on_answer=lambda resp, _res: answers.append(resp),
    )

    first = watcher.run_once()
    second = watcher.run_once()
    assert first is not None and first.ok
    assert second is None, "Second unchanged capture should skip AI call"
    assert calls == 1, f"Expected 1 AI call, got {calls}"
    assert ocr_events == [True, False], f"Unexpected ocr_events: {ocr_events}"
    assert len(answers) == 1
    print(f"[PASS] AI called {calls} time(s) for 2 identical captures.")
    print(f"       Last status: {statuses[-1]}")


def _test_live_gemini_call() -> int:
    print("\n=== Test 3: Live Gemini API Call ===")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        print(
            "[SKIP] GEMINI_API_KEY is not set in your environment.\n"
            "       Run with your key to test a live call:\n"
            "       GEMINI_API_KEY='your_key' MCQven/bin/python tests/test_phase2.py"
        )
        return 0

    client = GeminiMCQClient()
    print(f"Model: {client.model}")
    print("Sample MCQ:")
    print("-" * 50)
    print(SAMPLE_MCQ)
    print("-" * 50)
    res = client.solve_mcq(SAMPLE_MCQ)
    if res.ok:
        print("\nGemini response:")
        print(res.answer)
        print("\n[PASS] Live Gemini API call succeeded.")
        return 0

    print(f"\n[ERROR] Graceful failure returned: {res.error}")
    return 1


def main() -> int:
    _test_missing_key()
    _test_watcher_unchanged_gating()
    return _test_live_gemini_call()


if __name__ == "__main__":
    raise SystemExit(main())
