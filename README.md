# MCQ-Sentinel

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Kali%20Linux%20%7C%20GNOME-557C94?logo=kalilinux&logoColor=white)
![Session](https://img.shields.io/badge/Display-Wayland%20%26%20X11-22c55e)
![License](https://img.shields.io/badge/License-MIT-blue)

A modular Python desktop assistant for Kali Linux (GNOME) that watches any selected screen region — MCQs, browser tabs, YouTube lectures, slides, PDFs, or reels — extracts text with **Tesseract OCR**, skips unchanged frames automatically, answers via **Google Gemini**, and offers an **`Important` dual-AI verification mode** powered by **Gemini Vision + blind Groq (`openai/gpt-oss-120b`) + automatic tie-breaker**.

## Demo

![MCQ-Sentinel Demo](docs/demo.png)

## Features

- **Cross-session screen capture:** Auto-detects X11 vs Wayland (`mss` on X11; native **XDG Desktop Portal PipeWire ScreenCast** with persistent `restore_token` on GNOME 41–51+ Wayland, plus solid-black-frame protection).
- **Snapshot-first region selector:** Uses **GTK 3 + Cairo** to render your real frozen screen with a dimmed spotlight drag box (eliminating black XWayland overlays), HiDPI-safe pixel mapping, and a Tkinter fallback.
- **Tesseract OCR + smart gating:** Auto dark-mode detection, contrast stretch, 24px quiet border, smart upscaling, `--oem 3 --psm 6 --dpi 300`, pre-OCR thumbnail hashing (skips Tesseract entirely on static screens), and fuzzy text similarity gating (`0.92`) to prevent duplicate API calls from OCR jitter.
- **Gemini AI + 35s automatic fallback:** Official `google-genai` SDK reading `GEMINI_API_KEY` from `.env`, mode presets (`MCQ` / `Explain` / `Summarize`), live model switcher ranked by expected answer accuracy (`gemini-4-helium` → `gemini-helium` → `gemini-3.8-flash` → `gemini-3.5-flash` → `gemini-3.5-flash-lite`), and strict **35s fallback** to `gemini-3.5-flash-lite` on timeout / `503` / `429`.
- **Manual `Send Image (Vision)` trigger:** Keeps image token costs low — direct screenshots are only sent to Gemini Vision when you click the button (ideal for minus signs, fractions, math formulas, diagrams, or stylized video fonts).
- **`Casual` vs `Important` double-verification:**
  - **`Casual` (default):** Automated OCR + Gemini loop with countdown timer and live per-step timing (`cap`, `ocr`, `ai`).
  - **`Important` (manual-only):** Sends the raw cropped image to **Gemini Vision**, sends **only the transcribed question blindly** to **Groq** (`openai/gpt-oss-120b`) to prevent confirmation bias, and automatically invokes a higher **tie-breaker model** (`gemini-4-helium`, or the next distinct model if already selected) when they disagree.
- **Modern Tkinter dashboard:** Thread-safe `root.after` updates, remembered last region, preview thumbnail with tiny/blank/low-contrast crop warnings, Gemini & Groq key status dots, combined API call counter, live `AI: Xs` elapsed timer, Dark Mode OCR toggle, and a **Compact** always-on-top mini answer overlay.

## Project Architecture

```text
MCQ-Sentinel/
├── main.py                # Single entry point launching the desktop dashboard
├── config.py              # .env loader, defaults, OCR, capture, Gemini & Groq config
├── capture/
│   ├── __init__.py
│   ├── portal.py          # XDG Desktop Portal PipeWire ScreenCast & Screenshot
│   ├── screen.py          # Auto X11/Wayland capture with black-frame guard
│   └── selector.py        # GTK 3 + Cairo snapshot-first selector (+ Tk fallback)
├── core/
│   ├── __init__.py
│   ├── ocr.py             # Preprocessing, Tesseract OCR, image hash & fuzzy dedup
│   ├── ai_client.py       # google-genai client, Vision, presets & 35s fallback
│   ├── groq_client.py     # Lightweight Groq REST client (blind second opinion)
│   ├── verifier.py        # Important-mode pipeline (Vision -> Groq -> Tie-Breaker)
│   ├── state.py           # Persistent last-selected region storage
│   └── watcher.py         # Background polling thread with UI callback hooks
├── ui/
│   ├── __init__.py
│   └── dashboard.py       # Thread-safe Tkinter dashboard & Compact overlay
├── tests/
│   ├── test_phase1.py     # Interactive capture + OCR + MD5 unchanged test
│   └── test_phase2.py     # AI error handling, watcher gating & live Gemini test
├── docs/
│   └── demo.png           # Dashboard screenshot
├── .env.example
├── .gitignore
├── requirements.txt
└── LICENSE
```

## Setup (Kali Linux / GNOME)

### 1. Install system dependencies

```bash
sudo apt update && sudo apt install -y \
  tesseract-ocr \
  python3-tk \
  python3-pil \
  python3-gi \
  gir1.2-gtk-3.0 \
  gir1.2-gstreamer-1.0 \
  gstreamer1.0-pipewire \
  gnome-screenshot
```

### 2. Create the virtual environment & install Python packages

Reuse global packages (Pillow, Tkinter, PyGObject, GStreamer) with `--system-site-packages`:

```bash
python3 -m venv --system-site-packages MCQven
source MCQven/bin/activate
pip install -r requirements.txt
```

### 3. Configure API keys

```bash
cp .env.example .env
chmod 600 .env
```

Edit `.env` and add your keys:

```env
GEMINI_API_KEY=your_gemini_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_FALLBACK_MODEL=gemini-3.5-flash-lite
GEMINI_FALLBACK_TIMEOUT_SECONDS=35

# Required only for Important double-verification mode
GROQ_API_KEY=your_groq_key_here
GROQ_MODEL=openai/gpt-oss-120b
TIEBREAKER_MODEL=gemini-4-helium
```

> **Security:** `.env` is excluded in `.gitignore`. Never commit real API keys.

## X11 vs Wayland Notes (Kali / GNOME)

| Session | Primary Backend | Notes |
| :--- | :--- | :--- |
| **X11** | `mss` | Fast direct screen grab; falls back to Portal / `gnome-screenshot` / `grim`. |
| **Wayland (GNOME 41–51+)** | `portal-screencast` | `grim` lacks `wlr-screencopy` support on Mutter, `gnome-screenshot` cannot use the restricted shell interface on modern GNOME, and `mss` returns black frames under XWayland. MCQ-Sentinel uses the standard **XDG Desktop Portal ScreenCast + PipeWire** API instead. On first run, choose your monitor in GNOME's native **Share Screen** dialog; a `restore_token` is cached at `~/.config/auto-mcq-watcher/screencast_token` for future runs. |

> **Tip on DRM video:** Hardware/DRM-protected streams (e.g., Netflix/Prime) intentionally render black in OS screenshot tools. Regular browsers, PDFs, YouTube, slides, and MCQ platforms capture normally.

## Usage

### Launch the Desktop Dashboard

```bash
MCQven/bin/python main.py
```

1. Click **1. Select Screen Region** and drag a box over the question or content area (`Esc` or right-click to cancel). Tip: exclude ticking quiz timers from the box so unchanged questions aren't re-scanned.
2. **`Casual` mode (default):** Set **Interval (s)**, pick a **Mode** (`MCQ`, `Explain`, `Summarize`) and **Model**, then click **2. Start Auto-Monitor** (or **Capture Now** for an instant scan). Use **Send Image (Vision)** manually whenever OCR might misread formulas, signs, or stylized text.
3. **`Important` mode:** Switch **Profile** to **`Important`** — auto-monitor locks off to save credits. Click **Verify (Vision + Groq)** to run Gemini Vision → blind Groq verification → automatic tie-breaker if they disagree.
4. Click **Compact** to switch to the slim always-on-top mini answer overlay.

### Troubleshooting OCR

If a specific screen produces unexpected OCR output, enable debug crop saving:

```bash
OCR_DEBUG_SAVE=true MCQven/bin/python main.py
```

This writes `debug_ocr_raw.png` and `debug_ocr_processed.png` (both gitignored) so you can inspect exactly what Tesseract received.

### Run Verification Tests

```bash
# Phase 1: Capture + OCR + MD5 unchanged check (interactive)
MCQven/bin/python tests/test_phase1.py

# Phase 2: Missing-key handling, smart gating & live Gemini call
MCQven/bin/python tests/test_phase2.py
```

## License

This project is licensed under the **MIT License** — Copyright (c) 2026-2027 Suraj Sah. See [LICENSE](LICENSE) for full terms.
