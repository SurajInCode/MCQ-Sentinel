"""Quick interactive CLI test for Phase 1 (snapshot -> region select -> OCR -> hash check)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from capture import (  # noqa: E402
    capture_full_screen,
    capture_region,
    close_capture_session,
    detect_session_type,
    get_last_backend_used,
    select_region,
)
from core import ChangeDetector, extract_mcq_text  # noqa: E402


def main() -> int:
    session = detect_session_type()
    print(f"[Phase 1] Detected session type: {session}")

    try:
        print("[Phase 1] Taking initial screen snapshot for region selection...")
        if session == "wayland":
            print("          (If GNOME prompts to share your screen, pick your monitor once.)")
        snapshot = capture_full_screen()
        print(
            f"[Phase 1] Snapshot captured via '{get_last_backend_used()}' "
            f"(size: {snapshot.size})."
        )
        print("[Phase 1] Drag to select the MCQ region on screen (Esc to cancel)...")

        region = select_region(background_image=snapshot)
        if region is None:
            print("[Phase 1] Selection cancelled.")
            return 1

        print(f"[Phase 1] Selected region (x, y, width, height): {region}")
        # Brief pause so the selector window finishes unmapping before Capture 1.
        time.sleep(0.35)

        detector = ChangeDetector()

        print("\n--- Capture 1 ---")
        img1 = capture_region(region)
        res1 = extract_mcq_text(img1)
        changed1 = detector.has_changed(res1.text_hash)
        print(f"Backend:           {get_last_backend_used()}")
        print(f"Captured size:     {img1.size}")
        print(f"Preprocessed size: {res1.preprocessed_size}")
        print(f"MD5 hash:          {res1.text_hash}")
        print(f"Status:            {'changed' if changed1 else 'unchanged'}")
        print("Extracted MCQ text:")
        print("-" * 50)
        print(res1.text if res1.text else "<no text detected>")
        print("-" * 50)

        print("\n[Phase 1] Keep the screen the same for Capture 2...")
        time.sleep(1.5)

        print("\n--- Capture 2 ---")
        img2 = capture_region(region)
        res2 = extract_mcq_text(img2)
        changed2 = detector.has_changed(res2.text_hash)
        print(f"Backend:           {get_last_backend_used()}")
        print(f"MD5 hash:          {res2.text_hash}")
        print(f"Status:            {'changed' if changed2 else 'unchanged'}")

        if not changed2:
            print("\n[PASS] Second capture of the same screen was flagged as 'unchanged'.")
            return 0

        print("\n[WARN] Second capture hash differed from the first (screen or OCR changed).")
        return 2
    finally:
        close_capture_session()


if __name__ == "__main__":
    raise SystemExit(main())
