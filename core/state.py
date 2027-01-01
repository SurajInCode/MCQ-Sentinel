"""Lightweight persistence for UI preferences such as the last selected region."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Tuple

import config

Region = Tuple[int, int, int, int]  # (x, y, width, height)


def _state_path() -> Path:
    return Path(config.STATE_FILE_PATH).expanduser()


def load_last_region() -> Optional[Region]:
    """Load the previously selected `(x, y, width, height)` region, if valid."""
    path = _state_path()
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        raw = data.get("last_region")
        if isinstance(raw, list) and len(raw) == 4:
            x, y, w, h = (int(v) for v in raw)
            if w > 0 and h > 0:
                return (x, y, w, h)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None
    return None


def save_last_region(region: Region) -> None:
    """Persist the last selected region safely to disk."""
    path = _state_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = {}
        if path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = loaded
            except (OSError, ValueError, json.JSONDecodeError):
                existing = {}
        existing["last_region"] = [int(v) for v in region]
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        tmp_path.replace(path)
    except OSError:
        pass
