"""Screen region selection and cross-session screenshot capture."""

from capture.screen import CaptureError, capture_region, detect_session_type
from capture.selector import Region, select_region

__all__ = [
    "CaptureError",
    "Region",
    "capture_region",
    "detect_session_type",
    "select_region",
]
