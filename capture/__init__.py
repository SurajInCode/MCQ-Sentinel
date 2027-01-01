"""Screen region selection and cross-session screenshot capture."""

from capture.screen import (
    CaptureError,
    capture_full_screen,
    capture_region,
    close_capture_session,
    detect_session_type,
    get_last_backend_used,
)
from capture.selector import Region, select_region

__all__ = [
    "CaptureError",
    "Region",
    "capture_full_screen",
    "capture_region",
    "close_capture_session",
    "detect_session_type",
    "get_last_backend_used",
    "select_region",
]
