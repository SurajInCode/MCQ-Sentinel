"""Thread-safe Tkinter dashboard for MCQ-Sentinel."""

from __future__ import annotations

import time
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Optional

import config
from capture import (
    CaptureError,
    Region,
    capture_full_screen,
    close_capture_session,
    detect_session_type,
    get_last_backend_used,
    select_region,
)
from core import AIResponse, GeminiMCQClient, MCQWatcher, OCRResult

# Palette (modern dark slate theme)
BG_WINDOW = "#111827"
BG_PANEL = "#1f2937"
BG_TEXT = "#0f172a"
BORDER = "#374151"
FG_PRIMARY = "#f3f4f6"
FG_MUTED = "#9ca3af"
ACCENT = "#38bdf8"
ACCENT_HOVER = "#0ea5e9"
GREEN = "#22c55e"
AMBER = "#f59e0b"
RED = "#ef4444"
BTN_BG = "#2563eb"
BTN_STOP_BG = "#dc2626"
BTN_NEUTRAL_BG = "#334155"


def _classify_status(message: str) -> tuple[str, str]:
    """Map raw watcher status messages to `(badge_label, color)`."""
    lower = message.lower()
    if "watcher stopped" in lower:
        return "Stopped", RED
    if "capturing" in lower:
        return "Capturing", AMBER
    if "new text detected" in lower:
        return "New MCQ Detected", ACCENT
    if "querying" in lower:
        return "Asking AI", AMBER
    if "text unchanged" in lower or "no text detected" in lower:
        return "No Change", FG_MUTED
    if "answer received" in lower:
        return "Waiting", GREEN
    if "failed" in lower or "error" in lower:
        return "Error", RED
    if "watcher started" in lower:
        return "Waiting", GREEN
    return "Waiting", FG_MUTED


class MCQDashboard:
    """Main Tkinter desktop UI wired to `MCQWatcher` via `root.after`."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("MCQ-Sentinel — Auto MCQ Watcher")
        self.root.geometry("860x660")
        self.root.minsize(680, 480)
        self.root.configure(bg=BG_WINDOW)

        self._session_type = detect_session_type()
        self._region: Optional[Region] = None
        self._closing = False
        self._ai_client = GeminiMCQClient()
        self._watcher: Optional[MCQWatcher] = None

        self._interval_var = tk.StringVar(value=str(config.REFRESH_INTERVAL_SECONDS))
        self._dark_mode_var = tk.BooleanVar(value=config.OCR_DARK_MODE_INVERT)
        self._region_var = tk.StringVar(value="No region selected")
        self._status_badge_var = tk.StringVar(value="Waiting")
        self._status_detail_var = tk.StringVar(
            value=f"Select a screen region to begin · Gemini model: {self._ai_client.model}"
        )
        self._countdown_var = tk.StringVar(value="Next: —")
        self._ocr_meta_var = tk.StringVar(value="MD5: —")
        self._ai_meta_var = tk.StringVar(value=f"Model: {self._ai_client.model}")

        self._configure_styles()
        self._build_layout()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("TFrame", background=BG_WINDOW)
        style.configure("Panel.TFrame", background=BG_PANEL)
        style.configure("TLabel", background=BG_WINDOW, foreground=FG_PRIMARY, font=("Sans", 10))
        style.configure("Panel.TLabel", background=BG_PANEL, foreground=FG_PRIMARY, font=("Sans", 10))
        style.configure("Muted.TLabel", background=BG_PANEL, foreground=FG_MUTED, font=("Sans", 9))
        style.configure(
            "Dark.TCheckbutton",
            background=BG_PANEL,
            foreground=FG_PRIMARY,
            font=("Sans", 10),
        )
        style.map(
            "Dark.TCheckbutton",
            background=[("active", BG_PANEL)],
            foreground=[("active", ACCENT)],
        )
        style.configure(
            "Vertical.TScrollbar",
            background=BORDER,
            troughcolor=BG_TEXT,
            bordercolor=BG_TEXT,
            arrowcolor=FG_MUTED,
        )
        style.configure("TPanedwindow", background=BG_WINDOW)
        style.configure("Sash", sashthickness=6, background=BG_WINDOW)

    def _build_layout(self) -> None:
        # --- Header ---
        header = tk.Frame(self.root, bg=BG_WINDOW, padx=16, pady=12)
        header.pack(fill=tk.X)

        title_lbl = tk.Label(
            header,
            text="MCQ-Sentinel",
            bg=BG_WINDOW,
            fg=FG_PRIMARY,
            font=("Sans", 15, "bold"),
        )
        title_lbl.pack(side=tk.LEFT)

        session_badge = tk.Label(
            header,
            text=self._session_type.upper(),
            bg=BTN_NEUTRAL_BG,
            fg=ACCENT,
            font=("Sans", 8, "bold"),
            padx=8,
            pady=3,
        )
        session_badge.pack(side=tk.LEFT, padx=(10, 0))

        region_lbl = tk.Label(
            header,
            textvariable=self._region_var,
            bg=BG_WINDOW,
            fg=FG_MUTED,
            font=("Sans", 9),
        )
        region_lbl.pack(side=tk.RIGHT)

        # --- Controls Bar ---
        controls = tk.Frame(
            self.root,
            bg=BG_PANEL,
            padx=14,
            pady=10,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        controls.pack(fill=tk.X, padx=16)

        self._select_btn = tk.Button(
            controls,
            text="1. Select Screen Region",
            command=self._on_select_region,
            bg=BTN_NEUTRAL_BG,
            fg=FG_PRIMARY,
            activebackground="#475569",
            activeforeground=FG_PRIMARY,
            relief=tk.FLAT,
            padx=14,
            pady=7,
            font=("Sans", 10, "bold"),
            cursor="hand2",
        )
        self._select_btn.pack(side=tk.LEFT)

        self._toggle_btn = tk.Button(
            controls,
            text="2. Start Auto-Monitor",
            command=self._on_toggle_monitor,
            bg=BTN_BG,
            fg="white",
            activebackground=ACCENT_HOVER,
            activeforeground="white",
            relief=tk.FLAT,
            padx=14,
            pady=7,
            font=("Sans", 10, "bold"),
            cursor="hand2",
        )
        self._toggle_btn.pack(side=tk.LEFT, padx=(10, 18))

        # Refresh interval control
        interval_frame = tk.Frame(controls, bg=BG_PANEL)
        interval_frame.pack(side=tk.LEFT)
        tk.Label(
            interval_frame,
            text="Interval (s):",
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Sans", 9),
        ).pack(side=tk.LEFT, padx=(0, 6))

        self._interval_spin = tk.Spinbox(
            interval_frame,
            from_=1,
            to=3600,
            width=5,
            textvariable=self._interval_var,
            command=self._on_interval_changed,
            bg=BG_TEXT,
            fg=FG_PRIMARY,
            buttonbackground=BTN_NEUTRAL_BG,
            insertbackground=FG_PRIMARY,
            relief=tk.FLAT,
            highlightbackground=BORDER,
            highlightthickness=1,
            font=("Sans", 10),
        )
        self._interval_spin.pack(side=tk.LEFT)
        self._interval_spin.bind("<Return>", lambda _e: self._on_interval_changed())
        self._interval_spin.bind("<FocusOut>", lambda _e: self._on_interval_changed())

        # Dark Mode OCR toggle
        dark_chk = ttk.Checkbutton(
            controls,
            text="Dark Mode OCR",
            variable=self._dark_mode_var,
            command=self._on_dark_mode_toggled,
            style="Dark.TCheckbutton",
        )
        dark_chk.pack(side=tk.RIGHT, padx=(12, 0))

        # --- Status Bar ---
        status_bar = tk.Frame(
            self.root,
            bg=BG_PANEL,
            padx=14,
            pady=7,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        status_bar.pack(fill=tk.X, padx=16, pady=(8, 10))

        self._status_dot = tk.Label(
            status_bar,
            text="●",
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Sans", 11),
        )
        self._status_dot.pack(side=tk.LEFT)

        self._status_badge = tk.Label(
            status_bar,
            textvariable=self._status_badge_var,
            bg=BG_PANEL,
            fg=FG_PRIMARY,
            font=("Sans", 10, "bold"),
        )
        self._status_badge.pack(side=tk.LEFT, padx=(6, 12))

        detail_lbl = tk.Label(
            status_bar,
            textvariable=self._status_detail_var,
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Sans", 9),
            anchor=tk.W,
        )
        detail_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self._countdown_lbl = tk.Label(
            status_bar,
            textvariable=self._countdown_var,
            bg=BG_TEXT,
            fg=FG_MUTED,
            font=("Monospace", 9, "bold"),
            padx=10,
            pady=3,
        )
        self._countdown_lbl.pack(side=tk.RIGHT, padx=(10, 0))

        # --- Split Panes (OCR Top / AI Answer Bottom) ---
        paned = ttk.PanedWindow(self.root, orient=tk.VERTICAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 14))

        ocr_pane = self._create_text_pane(
            paned,
            title="Extracted Question (OCR)",
            meta_var=self._ocr_meta_var,
            font=("Monospace", 10),
        )
        self._ocr_text = ocr_pane["text"]
        paned.add(ocr_pane["frame"], weight=1)

        ai_pane = self._create_text_pane(
            paned,
            title="AI Answer & Explanation",
            meta_var=self._ai_meta_var,
            font=("Sans", 11),
        )
        self._ai_text = ai_pane["text"]
        self._ai_text.tag_configure("answer_line", foreground=GREEN, font=("Sans", 12, "bold"))
        self._ai_text.tag_configure("body", foreground=FG_PRIMARY, font=("Sans", 11))
        self._ai_text.tag_configure("error", foreground=RED, font=("Sans", 10, "bold"))
        paned.add(ai_pane["frame"], weight=1)

        self._set_text(
            self._ocr_text,
            "No text captured yet.\nClick '1. Select Screen Region' and drag over an MCQ or screen text.",
        )
        self._set_text(
            self._ai_text,
            "AI responses will appear here automatically whenever new question text is detected.",
        )

    def _create_text_pane(
        self,
        parent: ttk.PanedWindow,
        *,
        title: str,
        meta_var: tk.StringVar,
        font: tuple,
    ) -> dict:
        outer = tk.Frame(
            parent,
            bg=BG_PANEL,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        head = tk.Frame(outer, bg=BG_PANEL, padx=12, pady=7)
        head.pack(fill=tk.X)

        tk.Label(
            head,
            text=title,
            bg=BG_PANEL,
            fg=ACCENT,
            font=("Sans", 10, "bold"),
        ).pack(side=tk.LEFT)

        tk.Label(
            head,
            textvariable=meta_var,
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Sans", 9),
        ).pack(side=tk.RIGHT)

        body = tk.Frame(outer, bg=BG_TEXT)
        body.pack(fill=tk.BOTH, expand=True, padx=1, pady=(0, 1))

        scrollbar = ttk.Scrollbar(body, orient=tk.VERTICAL, style="Vertical.TScrollbar")
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        text_widget = tk.Text(
            body,
            wrap=tk.WORD,
            bg=BG_TEXT,
            fg=FG_PRIMARY,
            insertbackground=FG_PRIMARY,
            relief=tk.FLAT,
            padx=12,
            pady=10,
            font=font,
            state=tk.DISABLED,
            yscrollcommand=scrollbar.set,
        )
        text_widget.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.configure(command=text_widget.yview)
        return {"frame": outer, "text": text_widget}

    def _set_text(self, widget: tk.Text, content: str, *, is_error: bool = False, is_ai: bool = False) -> None:
        widget.configure(state=tk.NORMAL)
        widget.delete("1.0", tk.END)
        if is_ai and content:
            if is_error:
                widget.insert(tk.END, content, "error")
            else:
                lines = content.splitlines()
                widget.insert(tk.END, lines[0], "answer_line")
                if len(lines) > 1:
                    widget.insert(tk.END, "\n\n" + "\n".join(lines[1:]).lstrip("\n"), "body")
        else:
            widget.insert(tk.END, content)
        widget.configure(state=tk.DISABLED)

    def _parse_interval(self) -> int:
        try:
            value = int(self._interval_var.get().strip())
        except ValueError:
            value = config.REFRESH_INTERVAL_SECONDS
        value = max(1, min(3600, value))
        self._interval_var.set(str(value))
        return value

    def _set_status(self, badge: str, color: str, detail: str) -> None:
        self._status_badge_var.set(badge)
        self._status_dot.configure(fg=color)
        self._status_detail_var.set(detail)

    # --- UI Action Handlers ---
    def _on_select_region(self) -> None:
        was_running = self._watcher is not None and self._watcher.is_running
        if was_running and self._watcher is not None:
            self._watcher.stop()
            self._update_toggle_button(False)

        self._set_status("Capturing", AMBER, "Taking screen snapshot for region selection...")
        self.root.withdraw()
        self.root.update_idletasks()
        time.sleep(0.2)

        region: Optional[Region] = None
        error_msg: Optional[str] = None
        backend: Optional[str] = None
        try:
            snapshot = capture_full_screen()
            backend = get_last_backend_used()
            region = select_region(background_image=snapshot)
        except CaptureError as exc:
            error_msg = str(exc)
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
        finally:
            self.root.deiconify()
            self.root.lift()
            self.root.focus_force()

        if error_msg:
            self._set_status("Error", RED, error_msg)
            messagebox.showerror("Screen Capture Failed", error_msg, parent=self.root)
            return

        if region is None:
            self._set_status("Waiting", FG_MUTED, "Region selection cancelled.")
            return

        self._region = region
        x, y, w, h = region
        self._region_var.set(f"{w}×{h} @ ({x}, {y})")
        if self._watcher is not None:
            self._watcher.update_region(region)
        backend_info = f" via {backend}" if backend else ""
        self._set_status(
            "Waiting",
            GREEN,
            f"Region selected: {w}×{h} at ({x}, {y}){backend_info}. Ready to monitor.",
        )

    def _on_toggle_monitor(self) -> None:
        if self._watcher is not None and self._watcher.is_running:
            self._watcher.stop()
            self._update_toggle_button(False)
            self._set_status("Stopped", RED, "Auto-monitor stopped by user.")
            return

        if self._region is None:
            messagebox.showinfo(
                "Select Region First",
                "Click '1. Select Screen Region' to drag a box around the MCQ area first.",
                parent=self.root,
            )
            return

        interval = self._parse_interval()
        dark_invert = self._dark_mode_var.get()

        if self._watcher is None:
            self._watcher = MCQWatcher(
                region=self._region,
                interval=interval,
                ai_client=self._ai_client,
                ocr_kwargs={"invert_dark_mode": dark_invert},
                on_status=self._handle_status_threadsafe,
                on_ocr=self._handle_ocr_threadsafe,
                on_answer=self._handle_answer_threadsafe,
                on_countdown=self._handle_countdown_threadsafe,
            )
        else:
            self._watcher.update_region(self._region)
            self._watcher.update_interval(interval)
            self._watcher.update_ocr_options(reset_hash=True, invert_dark_mode=dark_invert)

        self._watcher.start()
        self._update_toggle_button(True)

    def _update_toggle_button(self, running: bool) -> None:
        if running:
            self._toggle_btn.configure(
                text="2. Stop Auto-Monitor",
                bg=BTN_STOP_BG,
                activebackground="#b91c1c",
            )
        else:
            self._toggle_btn.configure(
                text="2. Start Auto-Monitor",
                bg=BTN_BG,
                activebackground=ACCENT_HOVER,
            )
            self._set_countdown_display(-1)

    def _set_countdown_display(self, seconds_remaining: int) -> None:
        if seconds_remaining < 0:
            self._countdown_var.set("Next: —")
            self._countdown_lbl.configure(fg=FG_MUTED)
        elif seconds_remaining == 0:
            self._countdown_var.set("Capturing now…")
            self._countdown_lbl.configure(fg=AMBER)
        else:
            self._countdown_var.set(f"Next in {seconds_remaining}s")
            self._countdown_lbl.configure(fg=AMBER if seconds_remaining <= 3 else ACCENT)

    def _handle_countdown_threadsafe(self, seconds_remaining: int) -> None:
        def apply() -> None:
            if self._closing:
                return
            self._set_countdown_display(seconds_remaining)

        self._post_ui(apply)

    def _on_interval_changed(self) -> None:
        interval = self._parse_interval()
        if self._watcher is not None:
            self._watcher.update_interval(interval)

    def _on_dark_mode_toggled(self) -> None:
        invert = self._dark_mode_var.get()
        if self._watcher is not None:
            self._watcher.update_ocr_options(reset_hash=True, invert_dark_mode=invert)
        state_lbl = "enabled" if invert else "disabled"
        self._set_status(
            self._status_badge_var.get(),
            ACCENT if invert else FG_MUTED,
            f"Dark Mode OCR {state_lbl} (next capture will re-scan).",
        )

    # --- Thread-safe Watcher Callbacks (always marshaled via root.after) ---
    def _post_ui(self, fn) -> None:
        if self._closing:
            return
        try:
            self.root.after(0, fn)
        except tk.TclError:
            pass

    def _handle_status_threadsafe(self, message: str) -> None:
        def apply() -> None:
            if self._closing:
                return
            badge, color = _classify_status(message)
            backend = get_last_backend_used()
            detail = f"{message}  [{backend}]" if backend and "captur" in message.lower() else message
            self._set_status(badge, color, detail)
            if "new text detected" in message.lower():
                self._set_status("Asking AI", AMBER, message)
            elif "watcher stopped" in message.lower():
                self._update_toggle_button(False)

        self._post_ui(apply)

    def _handle_ocr_threadsafe(self, result: OCRResult, is_new: bool) -> None:
        def apply() -> None:
            if self._closing:
                return
            short_hash = result.text_hash[:10] if result.text_hash else "—"
            tag = "NEW" if is_new else "unchanged"
            w, h = result.preprocessed_size
            self._ocr_meta_var.set(f"MD5: {short_hash} · {tag} · OCR {w}×{h}")
            display_text = result.text if result.text.strip() else "<no text detected>"
            self._set_text(self._ocr_text, display_text)

        self._post_ui(apply)

    def _handle_answer_threadsafe(self, response: AIResponse, _result: OCRResult) -> None:
        def apply() -> None:
            if self._closing:
                return
            self._ai_meta_var.set(f"Model: {response.model}")
            if response.ok:
                self._set_text(self._ai_text, response.answer, is_ai=True, is_error=False)
            else:
                self._set_text(
                    self._ai_text,
                    response.error or "Unknown AI error.",
                    is_ai=True,
                    is_error=True,
                )

        self._post_ui(apply)

    def _on_close(self) -> None:
        self._closing = True
        if self._watcher is not None:
            self._watcher.stop(timeout=2.0)
        close_capture_session()
        try:
            self.root.destroy()
        except tk.TclError:
            pass


def launch_dashboard() -> int:
    """Create the Tk root window, mount `MCQDashboard`, and run the mainloop."""
    root = tk.Tk()
    MCQDashboard(root)
    root.mainloop()
    return 0
