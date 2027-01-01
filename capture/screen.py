"""Screen capture with automatic X11/Wayland detection and clean fallbacks.

- On X11: uses `mss` first, falling back to XDG Portal / `gnome-screenshot` / `grim`.
- On Wayland (GNOME): uses persistent XDG Desktop Portal ScreenCast (PipeWire)
  first for fast, silent, real-time capture across any window or video, falling
  back to XDG Portal Screenshot, `grim`, `gnome-screenshot`, and `mss` (with
  black-frame protection so silent Wayland black frames are never accepted).
"""

from __future__ import annotations

import atexit
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from PIL import Image

import config

Region = Tuple[int, int, int, int]  # (x, y, width, height)


class CaptureError(RuntimeError):
    """Raised when no screen capture backend succeeds."""


_screencast_session: Optional[object] = None
_last_backend_used: Optional[str] = None


def get_last_backend_used() -> Optional[str]:
    """Return the name of the backend that produced the most recent capture."""
    return _last_backend_used


def close_capture_session() -> None:
    """Close any active persistent PipeWire ScreenCast session."""
    global _screencast_session
    if _screencast_session is not None:
        try:
            _screencast_session.close()  # type: ignore[attr-defined]
        except Exception:
            pass
        _screencast_session = None


atexit.register(close_capture_session)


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


def _is_solid_black(image: Image.Image) -> bool:
    extrema = image.convert("RGB").getextrema()
    return extrema == ((0, 0), (0, 0), (0, 0))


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


def _mss_client() -> object:
    import mss

    return mss.MSS() if hasattr(mss, "MSS") else mss.mss()


def _capture_full_with_mss(session: str) -> Image.Image:
    with _mss_client() as sct:  # type: ignore[attr-defined]
        mon = sct.monitors[0]
        shot = sct.grab(mon)
        img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
    if session == "wayland" and _is_solid_black(img):
        raise RuntimeError("mss returned a solid black frame on Wayland")
    return img


def _capture_region_with_mss(region: Region, session: str) -> Image.Image:
    x, y, width, height = region
    monitor = {"left": x, "top": y, "width": width, "height": height}
    with _mss_client() as sct:  # type: ignore[attr-defined]
        shot = sct.grab(monitor)
        img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
    if session == "wayland" and _is_solid_black(img):
        raise RuntimeError("mss returned a solid black frame on Wayland")
    return img


def _capture_full_with_portal_screencast() -> Image.Image:
    global _screencast_session
    from capture.portal import PortalScreenCast

    if _screencast_session is None:
        session = PortalScreenCast(persist_token=True)
        session.start()
        _screencast_session = session
    return _screencast_session.grab_frame()  # type: ignore[attr-defined]


def _capture_full_with_portal_screenshot() -> Image.Image:
    from capture.portal import capture_portal_screenshot

    return capture_portal_screenshot(interactive=False)


def _capture_full_with_gnome_screenshot() -> Image.Image:
    if not shutil.which("gnome-screenshot"):
        raise FileNotFoundError("gnome-screenshot is not installed")

    timeout = min(5, config.CAPTURE_TIMEOUT_SECONDS)
    with tempfile.TemporaryDirectory(prefix="mcq_capture_") as tmpdir:
        out_path = Path(tmpdir) / "screen.png"
        result = subprocess.run(
            ["gnome-screenshot", "-f", str(out_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if result.returncode != 0 or not out_path.is_file():
            detail = (result.stderr or result.stdout).strip() or f"exit {result.returncode}"
            raise RuntimeError(f"gnome-screenshot failed: {detail}")
        with Image.open(out_path) as full_img:
            return full_img.convert("RGB").copy()


def _capture_full_with_grim() -> Image.Image:
    if not shutil.which("grim"):
        raise FileNotFoundError("grim is not installed")

    with tempfile.TemporaryDirectory(prefix="mcq_capture_") as tmpdir:
        out_path = Path(tmpdir) / "screen.png"
        result = subprocess.run(
            ["grim", str(out_path)],
            capture_output=True,
            text=True,
            timeout=config.CAPTURE_TIMEOUT_SECONDS,
            check=False,
        )
        if result.returncode != 0 or not out_path.is_file():
            detail = (result.stderr or result.stdout).strip() or f"exit {result.returncode}"
            raise RuntimeError(f"grim failed: {detail}")
        with Image.open(out_path) as img:
            return img.convert("RGB").copy()


def _capture_region_with_grim(region: Region) -> Image.Image:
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
            return img.convert("RGB").copy()


def capture_full_screen() -> Image.Image:
    """Capture the full screen as an RGB `PIL.Image.Image`."""
    global _last_backend_used
    session = detect_session_type()

    if session == "x11":
        backends: List[Tuple[str, Callable[[], Image.Image]]] = [
            ("mss", lambda: _capture_full_with_mss(session)),
            ("portal-screenshot", _capture_full_with_portal_screenshot),
            ("gnome-screenshot", _capture_full_with_gnome_screenshot),
            ("grim", _capture_full_with_grim),
        ]
    else:
        backends = [
            ("portal-screencast", _capture_full_with_portal_screencast),
            ("portal-screenshot", _capture_full_with_portal_screenshot),
            ("grim", _capture_full_with_grim),
            ("gnome-screenshot", _capture_full_with_gnome_screenshot),
            ("mss", lambda: _capture_full_with_mss(session)),
        ]

    errors: List[str] = []
    for name, fn in backends:
        try:
            img = fn()
            _last_backend_used = name
            return img
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")

    joined = "; ".join(errors)
    raise CaptureError(f"All capture backends failed (session={session}): {joined}")


def capture_region(region: Region) -> Image.Image:
    """Capture `(x, y, width, height)` as an RGB `PIL.Image.Image`."""
    global _last_backend_used
    validated = _validate_region(region)
    session = detect_session_type()

    if session == "x11":
        backends: List[Tuple[str, Callable[[], Image.Image]]] = [
            ("mss", lambda: _capture_region_with_mss(validated, session)),
            ("portal-screenshot", lambda: _crop_image(_capture_full_with_portal_screenshot(), validated)),
            ("gnome-screenshot", lambda: _crop_image(_capture_full_with_gnome_screenshot(), validated)),
            ("grim", lambda: _capture_region_with_grim(validated)),
        ]
    else:
        backends = [
            ("portal-screencast", lambda: _crop_image(_capture_full_with_portal_screencast(), validated)),
            ("portal-screenshot", lambda: _crop_image(_capture_full_with_portal_screenshot(), validated)),
            ("grim", lambda: _capture_region_with_grim(validated)),
            ("gnome-screenshot", lambda: _crop_image(_capture_full_with_gnome_screenshot(), validated)),
            ("mss", lambda: _capture_region_with_mss(validated, session)),
        ]

    errors: List[str] = []
    for name, fn in backends:
        try:
            img = fn()
            _last_backend_used = name
            return img
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")

    joined = "; ".join(errors)
    raise CaptureError(f"All capture backends failed (session={session}): {joined}")
