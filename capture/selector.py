"""Transparent drag-to-select screen region overlay using Tkinter."""

from __future__ import annotations

import tkinter as tk
from typing import Optional, Tuple

Region = Tuple[int, int, int, int]  # (x, y, width, height)


class RegionSelector:
    """Fullscreen translucent overlay for dragging a rectangular region."""

    def __init__(self, alpha: float = 0.25, overlay_color: str = "black") -> None:
        self._alpha = alpha
        self._overlay_color = overlay_color
        self._root: Optional[tk.Tk] = None
        self._canvas: Optional[tk.Canvas] = None
        self._start_canvas: Optional[Tuple[int, int]] = None
        self._start_root: Optional[Tuple[int, int]] = None
        self._rect_id: Optional[int] = None
        self._label_id: Optional[int] = None
        self._region: Optional[Region] = None

    def select(self) -> Optional[Region]:
        """Display the overlay and return `(x, y, width, height)` or `None`."""
        root = tk.Tk()
        self._root = root
        root.title("Select MCQ Region")
        root.attributes("-fullscreen", True)
        root.attributes("-topmost", True)
        try:
            root.attributes("-alpha", self._alpha)
        except tk.TclError:
            # Compositor may not support window alpha; overlay remains usable.
            pass
        root.configure(background=self._overlay_color, cursor="crosshair")

        canvas = tk.Canvas(
            root,
            bg=self._overlay_color,
            highlightthickness=0,
            cursor="crosshair",
        )
        canvas.pack(fill=tk.BOTH, expand=True)
        self._canvas = canvas

        # Subtle instruction banner at top-center.
        screen_w = root.winfo_screenwidth()
        canvas.create_text(
            screen_w // 2,
            28,
            text="Drag to select MCQ region  •  Esc / Right-click to cancel",
            fill="white",
            font=("Sans", 12, "bold"),
        )

        canvas.bind("<ButtonPress-1>", self._on_press)
        canvas.bind("<B1-Motion>", self._on_drag)
        canvas.bind("<ButtonRelease-1>", self._on_release)
        root.bind("<Escape>", self._on_cancel)
        root.bind("<ButtonPress-3>", self._on_cancel)

        root.focus_force()
        root.mainloop()
        return self._region

    def _on_press(self, event: tk.Event) -> None:
        self._start_canvas = (event.x, event.y)
        self._start_root = (event.x_root, event.y_root)
        if self._canvas is None:
            return
        if self._rect_id is not None:
            self._canvas.delete(self._rect_id)
        if self._label_id is not None:
            self._canvas.delete(self._label_id)
        self._rect_id = self._canvas.create_rectangle(
            event.x,
            event.y,
            event.x,
            event.y,
            outline="#00e5ff",
            width=2,
            fill="#00e5ff",
            stipple="gray25",
        )
        self._label_id = self._canvas.create_text(
            event.x,
            max(14, event.y - 14),
            text="0 × 0",
            fill="#00e5ff",
            font=("Sans", 10, "bold"),
            anchor=tk.SW,
        )

    def _on_drag(self, event: tk.Event) -> None:
        if self._canvas is None or self._start_canvas is None or self._rect_id is None:
            return
        x0, y0 = self._start_canvas
        x1, y1 = event.x, event.y
        self._canvas.coords(self._rect_id, x0, y0, x1, y1)
        width = abs(x1 - x0)
        height = abs(y1 - y0)
        if self._label_id is not None:
            left = min(x0, x1)
            top = min(y0, y1)
            self._canvas.coords(self._label_id, left, max(14, top - 6))
            self._canvas.itemconfigure(self._label_id, text=f"{width} × {height}")

    def _on_release(self, event: tk.Event) -> None:
        if self._start_root is None:
            self._close()
            return
        x0, y0 = self._start_root
        x1, y1 = event.x_root, event.y_root
        left = min(x0, x1)
        top = min(y0, y1)
        width = abs(x1 - x0)
        height = abs(y1 - y0)
        if width >= 5 and height >= 5:
            self._region = (int(left), int(top), int(width), int(height))
        else:
            self._region = None
        self._close()

    def _on_cancel(self, _event: Optional[tk.Event] = None) -> None:
        self._region = None
        self._close()

    def _close(self) -> None:
        if self._root is not None:
            try:
                self._root.quit()
                self._root.destroy()
            except tk.TclError:
                pass
            self._root = None


def select_region(alpha: float = 0.25) -> Optional[Region]:
    """Open the drag-to-select overlay and return `(x, y, width, height)` or `None`."""
    return RegionSelector(alpha=alpha).select()
