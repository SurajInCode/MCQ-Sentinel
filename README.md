# MCQ-Sentinel

A modular Python desktop watcher for Kali Linux (GNOME) that monitors any selected screen region (MCQs, browser tabs, YouTube lectures, slides, reels), extracts text via **Tesseract OCR**, skips duplicate frames using **MD5 hashing**, and queries **Google Gemini** only when new text appears.

## Demo

![MCQ-Sentinel Demo](docs/demo.png)

> Place your screenshot at `docs/demo.png` (or update the path above if you use a `.gif`).

## Features

- **Cross-session screen capture:** Auto-detects X11 vs Wayland (`mss` on X11; native XDG Desktop Portal **PipeWire ScreenCast** with persistent `restore_token` on GNOME Wayland).
- **Snapshot-first region selector:** Uses GTK 3 + Cairo to display your real frozen screen with a spotlight drag box (no black XWayland overlay), with HiDPI-safe pixel mapping and Tkinter fallback.
- **Tesseract OCR + smart gating:** Auto dark-mode detection, contrast stretch, 24px quiet border, smart upscaling, `--oem 3 --psm 6 --dpi 300`, pre-OCR thumbnail hash (skips Tesseract on unchanged screens), and fuzzy text similarity gating (avoids duplicate AI calls on minor OCR jitter).
- **Gemini AI + manual Vision trigger:** Official `google-genai` SDK reading `GEMINI_API_KEY` from `.env`, with `MCQ` / `Explain` / `Summarize` mode presets, live model switcher ranked by answer accuracy (`gemini-4-helium`, `gemini-helium`, `gemini-3.8-flash`, `gemini-3.5-flash`, `gemini-3.5-flash-lite`), automatic 35s fallback to `gemini-3.5-flash-lite`, and a **manual `Send Image (Vision)` button** so direct image tokens are only spent when you click it.
- **`Casual` vs `Important` double-verification:** Switch the `Profile` dropdown to **`Important`** for manual-only dual verification — sends the cropped image to Gemini Vision, blindly cross-checks the transcribed question with **Groq** (`GROQ_API_KEY`), and automatically calls a higher tie-breaker model (`TIEBREAKER_MODEL`, default `gemini-4-helium`) if they disagree.
- **Desktop dashboard:** Thread-safe Tkinter UI with live countdown timer, `Capture Now` button, remembered last region, preview thumbnail with blank/low-contrast warnings, API key & call counter indicators, Dark Mode OCR toggle, and an always-on-top **Compact** mini answer overlay.

## Project Architecture

```text
MCQ-Sentinel/
├── main.py                # Single entry point launching the desktop dashboard
├── config.py              # .env loader, defaults, OCR, capture & Gemini config
├── capture/
│   ├── __init__.py
│   ├── portal.py          # XDG Desktop Portal PipeWire ScreenCast & Screenshot
│   ├── screen.py          # Auto X11/Wayland capture with black-frame guard
│   └── selector.py        # GTK 3 + Cairo snapshot-first selector (+ Tk fallback)
├── core/
│   ├── __init__.py
│   ├── ocr.py             # Preprocessing, Tesseract --psm 6, MD5 ChangeDetector
│   ├── ai_client.py       # Official google-genai client & graceful error handling
│   └── watcher.py         # Background polling thread with UI callback hooks
├── ui/
│   ├── __init__.py
│   └── dashboard.py       # Thread-safe Tkinter dashboard (root.after)
├── tests/
│   ├── test_phase1.py     # Interactive capture + OCR + MD5 unchanged test
│   └── test_phase2.py     # AI error handling, watcher gating, live Gemini test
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

### 3. Configure your Gemini API key

```bash
cp .env.example .env
chmod 600 .env
```

Edit `.env` and set your key:

```env
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-2.5-flash
```

> **Security:** `.env` is excluded in `.gitignore`. Never commit real API keys.

## X11 vs Wayland Notes (Kali / GNOME)

| Session | Primary Backend | Notes |
| :--- | :--- | :--- |
| **X11** | `mss` | Fast direct screen grab; falls back to Portal / `gnome-screenshot` / `grim`. |
| **Wayland (GNOME 41–51+)** | `portal-screencast` | `grim` lacks `wlr-screencopy` support on Mutter, `gnome-screenshot` cannot use the restricted shell interface on modern GNOME, and `mss` returns black frames under XWayland. MCQ-Sentinel uses the standard **XDG Desktop Portal ScreenCast + PipeWire** API instead. On first run, pick your monitor in GNOME's native **Share Screen** dialog; a `restore_token` is cached at `~/.config/auto-mcq-watcher/screencast_token` for future runs. |

**Note on DRM video:** Hardware/DRM-protected streams (e.g., Netflix/Prime) intentionally render black in OS screenshot tools. Regular browsers, PDFs, YouTube, slides, and MCQ platforms capture normally.

## Usage

### Launch the Desktop Dashboard

```bash
MCQven/bin/python main.py
```

1. Click **1. Select Screen Region** and drag a box over the question or text area (press `Esc` or right-click to cancel).
2. Adjust **Interval (s)** (default `30`s) or toggle **Dark Mode OCR** for light text on dark backgrounds.
3. Click **2. Start Auto-Monitor**. New text triggers a Gemini lookup and updates both scrollable panes automatically.

### Run Verification Tests

```bash
# Phase 1: Capture + OCR + MD5 unchanged check (interactive)
MCQven/bin/python tests/test_phase1.py

# Phase 2: Missing-key error handling, MD5 gating, and live Gemini call
MCQven/bin/python tests/test_phase2.py
```

## License

See [LICENSE](LICENSE).
