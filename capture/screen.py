"""Screen capture with automatic X11/Wayland detection and clean fallbacks.

- On X11: uses `mss` first, falling back to `gnome-screenshot` / `grim` if needed.
- On Wayland: uses `gnome-screenshot` or `grim` (and tries `mss` only if CLI
  tools are unavailable or blocked).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, List, Tuple

from PIL import Image

import config

Region = Tuple[int, int, int, int]  # (x, y, width, height)


class CaptureError(RuntimeError):
    """Raised when no screen capture backend succeeds."""


def detect_session_type() -> str:
    """Detect whether the current desktop session is `x11`, `wayland`, or `unknown`."""
    if config.CAPTURE_BACKEND_OVERRIDE in {"x11", "wayland"}:
        return config.CAPTURE_BACKEND_OVERRIDE

    xdg = os.environ.get("XDG_SESSION_TYPE", "").strip().lower()
    if xdg in {"x11", "wayland"}:
        return xdg
    if os.environ.get("WAYLAND_DISPLAY"):
        return "wayland"
    if os.environ.get("DISPLAY"):
        return "x11"
    return "unknown"


def _validate_region(region: Region) -> Region:
    if len(region) != 4:
        raise ValueError(f"Region must be (x, y, width, height), got {region!r}")
    x, y, width, height = (int(v) for v in region)
    if width <= 0 or height <= 0:
        raise ValueError(f"Region width and height must be positive, got {region!r}")
    return x, y, width, height


def _crop_image(image: Image.Image, region: Region) -> Image.Image:
    x, y, width, height = region
    img_w, img_h = image.size
    left = max(0, min(x, img_w))
    top = max(0, min(y, img_h))
    right = max(left, min(x + width, img_w))
    bottom = max(top, min(y + height, img_h))
    if right <= left or bottom <= top:
        raise CaptureError(
            f"Selected region {region} is outside captured image bounds {image.size}"
        )
    return image.crop((left, top, right, bottom)).convert("RGB")


def _capture_with_mss(region: Region) -> Image.Image:
    import mss  # Imported lazily so Wayland users aren't blocked if missing.

    x, y, width, height = region
    monitor = {"left": x, "top": y, "width": width, "height": height}
    with mss.mss() as sct:
        shot = sct.grab(monitor)
        return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")


def _capture_with_gnome_screenshot(region: Region) -> Image.Image:
    if not shutil.which("gnome-screenshot"):
        raise FileNotFoundError("gnome-screenshot is not installed")

    with tempfile.TemporaryDirectory(prefix="mcq_capture_") as tmpdir:
        out_path = Path(tmpdir) / "screen.png"
        result = subprocess.run(
            ["gnome-screenshot", "-f", str(out_path)],
            capture_output=True,
            text=True,
            timeout=config.CAPTURE_TIMEOUT_SECONDS,
            check=False,
        )
        if result.returncode != 0 or not out_path.is_file():
            detail = (result.stderr or result.stdout).strip() or f"exit {result.returncode}"
            raise RuntimeError(f"gnome-screenshot failed: {detail}")
        with Image.open(out_path) as full_img:
            return _crop_image(full_img, region)


def _capture_with_grim(region: Region) -> Image.Image:
    if not shutil.which("grim"):
        raise FileNotFoundError("grim is not installed")

    x, y, width, height = region
    geometry = f"{x},{y} {width}x{height}"
    with tempfile.TemporaryDirectory(prefix="mcq_capture_") as tmpdir:
        out_path = Path(tmpdir) / "region.png"
        result = subprocess.run(
            ["grim", "-g", geometry, str(out_path)],
            capture_output=True,
            text=True,
            timeout=config.CAPTURE_TIMEOUT_SECONDS,
            check=False,
        )
        if result.returncode != 0 or not out_path.is_file():
            detail = (result.stderr or result.stdout).strip() or f"exit {result.returncode}"
            raise RuntimeError(f"grim failed: {detail}")
        with Image.open(out_path) as img:
            return img.convert("RGB")


def capture_region(region: Region) -> Image.Image:
    """Capture `(x, y, width, height)` as an RGB `PIL.Image.Image`."""
    validated = _validate_region(region)
    session = detect_session_type()

    if session == "x11":
        backends: List[Tuple[str, Callable[[Region], Image.Image]]] = [
            ("mss", _capture_with_mss),
            ("gnome-screenshot", _capture_with_gnome_screenshot),
            ("grim", _capture_with_grim),
        ]
    else:
        # On Wayland (especially GNOME), native screenshot tools avoid blank
        # frames or blocked XWayland captures from mss.
        backends = [
            ("gnome-screenshot", _capture_with_gnome_screenshot),
            ("grim", _capture_with_grim),
            ("mss", _capture_with_mss),
        ]

    errors: List[str] = []
    for name, fn in backends:
        try:
            return fn(validated)
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")

    joined = "; ".join(errors)
    raise CaptureError(f"All capture backends failed (session={session}): {joined}")
