# auto-mcq-watcher

Modular Python desktop utility for watching a selected screen region containing multiple-choice questions, extracting text with Tesseract OCR, and detecting changes via MD5 hashing. Designed for Kali Linux (GNOME) across X11 and Wayland sessions.

## Project Structure

```text
.
├── config.py              # Defaults, env var placeholders, OCR config
├── capture/
│   ├── __init__.py
│   ├── selector.py        # Transparent drag-to-select Tkinter overlay
│   └── screen.py          # Auto X11/Wayland screenshot capture with fallbacks
├── core/
│   ├── __init__.py
│   └── ocr.py             # Grayscale, optional invert, upscale, Tesseract --psm 6, MD5 hash
├── tests/
│   └── test_phase1.py     # Interactive CLI verification for Phase 1
├── .env.example
├── .gitignore
└── requirements.txt
```

## Setup (Kali Linux / GNOME)

1. Ensure system dependencies are installed:
   ```bash
   sudo apt update && sudo apt install -y tesseract-ocr python3-tk python3-pil gnome-screenshot
   ```
2. Create and activate the `MCQven` virtual environment (reusing global packages like Pillow and Tkinter):
   ```bash
   python3 -m venv --system-site-packages MCQven
   source MCQven/bin/activate
   pip install -r requirements.txt
   ```
3. (Optional) Copy `.env.example` to `.env` and fill in `GEMINI_API_KEY` when moving to later phases.

## Phase 1 Verification

```bash
MCQven/bin/python tests/test_phase1.py
```

1. Drag to select an MCQ region on screen (press `Esc` or right-click to cancel).
2. Confirm the extracted text and MD5 hash are printed for Capture 1.
3. Keep the screen unchanged and confirm Capture 2 is flagged as `unchanged`.

## License

See [LICENSE](LICENSE).
