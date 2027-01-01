"""Thread-safe Tkinter dashboard for MCQ-Sentinel."""

from __future__ import annotations

import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Optional

from PIL import Image, ImageTk

import config
from capture import (
    CaptureError,
    Region,
    capture_full_screen,
    capture_region,
    close_capture_session,
    detect_session_type,
    get_last_backend_used,
    select_region,
)
from core import (
    AIResponse,
    DEFAULT_MODE,
    GeminiMCQClient,
    GroqVerifierClient,
    ImportantVerifier,
    MCQWatcher,
    OCRResult,
    PROMPT_PRESETS,
    VerificationResult,
    inspect_crop_quality,
    load_last_region,
    save_last_region,
)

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
BTN_VISION_BG = "#7c3aed"
BTN_VISION_HOVER = "#6d28d9"


def _classify_status(message: str) -> tuple[str, str]:
    """Map raw watcher status messages to `(badge_label, color)`."""
    lower = message.lower()
    if "watcher stopped" in lower:
        return "Stopped", RED
    if "important 3/3" in lower or "tie-breaker" in lower:
        return "Tie-Breaker", AMBER
    if "important 2/3" in lower or "blind check" in lower:
        return "Verifying (Groq)", AMBER
    if "important 1/3" in lower:
        return "Asking AI (Vision)", AMBER
    if "sending image directly" in lower:
        return "Asking AI (Vision)", AMBER
    if "querying" in lower:
        return "Asking AI", AMBER
    if "capturing" in lower:
        return "Capturing", AMBER
    if "new text detected" in lower:
        return "New MCQ Detected", ACCENT
    if "text unchanged" in lower or "no text detected" in lower:
        return "No Change", FG_MUTED
    if "answer received" in lower or "vision answer received" in lower:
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
        self.root.geometry("900x720")
        self.root.minsize(720, 520)
        self.root.configure(bg=BG_WINDOW)

        self._session_type = detect_session_type()
        self._closing = False
        self._ai_client = GeminiMCQClient()
        self._groq_client = GroqVerifierClient()
        self._verifier = ImportantVerifier(self._ai_client, self._groq_client)
        self._verifying = False
        self._watcher: Optional[MCQWatcher] = None
        self._preview_photo: Optional[ImageTk.PhotoImage] = None
        self._overlay: Optional[tk.Toplevel] = None
        self._overlay_capture_btn: Optional[tk.Button] = None
        self._overlay_answer_var = tk.StringVar(value="Waiting for answer…")
        self._overlay_status_var = tk.StringVar(value="Waiting")

        saved_region = load_last_region()
        self._region: Optional[Region] = saved_region

        self._profile_var = tk.StringVar(value="Casual")
        self._interval_var = tk.StringVar(value=str(config.REFRESH_INTERVAL_SECONDS))
        self._mode_var = tk.StringVar(value=DEFAULT_MODE)
        model_choices = list(config.GEMINI_MODELS)
        if self._ai_client.model not in model_choices:
            model_choices.insert(0, self._ai_client.model)
        self._model_choices = tuple(model_choices)
        self._model_var = tk.StringVar(value=self._ai_client.model)
        self._dark_mode_var = tk.BooleanVar(value=config.OCR_DARK_MODE_INVERT)

        if saved_region is not None:
            sx, sy, sw, sh = saved_region
            self._region_var = tk.StringVar(value=f"{sw}×{sh} @ ({sx}, {sy}) (saved)")
            init_detail = "Loaded last saved region. Click '2. Start Auto-Monitor' or 'Capture Now'."
        else:
            self._region_var = tk.StringVar(value="No region selected")
            init_detail = f"Select a screen region to begin · Gemini model: {self._ai_client.model}"

        self._calls_var = tk.StringVar(value="Calls: 0")
        self._status_badge_var = tk.StringVar(value="Waiting")
        self._status_detail_var = tk.StringVar(value=init_detail)
        self._countdown_var = tk.StringVar(value="Next: —")
        self._ocr_meta_var = tk.StringVar(value="MD5: —")
        self._ai_meta_var = tk.StringVar(value=f"Model: {self._ai_client.model}")
        self._warning_var = tk.StringVar(value="")

        self._ai_wait_started_at: Optional[float] = None
        self._ai_timer_after_id: Optional[str] = None
        self._configure_styles()
        self._build_layout()
        self._refresh_key_indicator()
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
        style.configure("Dark.TCheckbutton", background=BG_PANEL, foreground=FG_PRIMARY, font=("Sans", 9))
        style.map(
            "Dark.TCheckbutton",
            background=[("active", BG_PANEL)],
            foreground=[("active", ACCENT)],
        )
        style.configure(
            "Dark.TCombobox",
            fieldbackground=BG_TEXT,
            background=BTN_NEUTRAL_BG,
            foreground=FG_PRIMARY,
            arrowcolor=FG_PRIMARY,
            bordercolor=BORDER,
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", BG_TEXT)],
            foreground=[("readonly", FG_PRIMARY)],
            selectbackground=[("readonly", BG_TEXT)],
            selectforeground=[("readonly", FG_PRIMARY)],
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
        header = tk.Frame(self.root, bg=BG_WINDOW, padx=16, pady=10)
        header.pack(fill=tk.X)

        tk.Label(
            header,
            text="MCQ-Sentinel",
            bg=BG_WINDOW,
            fg=FG_PRIMARY,
            font=("Sans", 15, "bold"),
        ).pack(side=tk.LEFT)

        tk.Label(
            header,
            text=self._session_type.upper(),
            bg=BTN_NEUTRAL_BG,
            fg=ACCENT,
            font=("Sans", 8, "bold"),
            padx=8,
            pady=3,
        ).pack(side=tk.LEFT, padx=(10, 0))

        self._key_lbl = tk.Label(
            header,
            text="● Key",
            bg=BG_WINDOW,
            fg=FG_MUTED,
            font=("Sans", 9, "bold"),
        )
        self._key_lbl.pack(side=tk.LEFT, padx=(12, 0))

        self._groq_key_lbl = tk.Label(
            header,
            text="● Groq",
            bg=BG_WINDOW,
            fg=FG_MUTED,
            font=("Sans", 9, "bold"),
        )
        self._groq_key_lbl.pack(side=tk.LEFT, padx=(10, 0))

        tk.Label(
            header,
            textvariable=self._calls_var,
            bg=BTN_NEUTRAL_BG,
            fg=FG_PRIMARY,
            font=("Monospace", 8, "bold"),
            padx=8,
            pady=3,
        ).pack(side=tk.LEFT, padx=(10, 0))

        self._compact_btn = tk.Button(
            header,
            text="Compact",
            command=self._toggle_compact_overlay,
            bg=BTN_NEUTRAL_BG,
            fg=FG_PRIMARY,
            activebackground="#475569",
            activeforeground=FG_PRIMARY,
            relief=tk.FLAT,
            padx=10,
            pady=3,
            font=("Sans", 8, "bold"),
            cursor="hand2",
        )
        self._compact_btn.pack(side=tk.RIGHT, padx=(10, 0))

        tk.Label(
            header,
            textvariable=self._region_var,
            bg=BG_WINDOW,
            fg=FG_MUTED,
            font=("Sans", 9),
        ).pack(side=tk.RIGHT)

        # --- Controls Bar (2 clean rows) ---
        controls = tk.Frame(
            self.root,
            bg=BG_PANEL,
            padx=14,
            pady=10,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        controls.pack(fill=tk.X, padx=16)

        row1 = tk.Frame(controls, bg=BG_PANEL)
        row1.pack(fill=tk.X)

        self._select_btn = tk.Button(
            row1,
            text="1. Select Screen Region",
            command=self._on_select_region,
            bg=BTN_NEUTRAL_BG,
            fg=FG_PRIMARY,
            activebackground="#475569",
            activeforeground=FG_PRIMARY,
            relief=tk.FLAT,
            padx=12,
            pady=6,
            font=("Sans", 10, "bold"),
            cursor="hand2",
        )
        self._select_btn.pack(side=tk.LEFT)

        self._toggle_btn = tk.Button(
            row1,
            text="2. Start Auto-Monitor",
            command=self._on_toggle_monitor,
            bg=BTN_BG,
            fg="white",
            activebackground=ACCENT_HOVER,
            activeforeground="white",
            relief=tk.FLAT,
            padx=12,
            pady=6,
            font=("Sans", 10, "bold"),
            cursor="hand2",
        )
        self._toggle_btn.pack(side=tk.LEFT, padx=(8, 0))

        self._capture_now_btn = tk.Button(
            row1,
            text="Capture Now",
            command=self._on_capture_now,
            bg="#0f766e",
            fg="white",
            activebackground="#0d9488",
            activeforeground="white",
            relief=tk.FLAT,
            padx=12,
            pady=6,
            font=("Sans", 9, "bold"),
            cursor="hand2",
        )
        self._capture_now_btn.pack(side=tk.LEFT, padx=(8, 0))

        self._vision_btn = tk.Button(
            row1,
            text="Send Image (Vision)",
            command=self._on_send_image_vision,
            bg=BTN_VISION_BG,
            fg="white",
            activebackground=BTN_VISION_HOVER,
            activeforeground="white",
            relief=tk.FLAT,
            padx=12,
            pady=6,
            font=("Sans", 9, "bold"),
            cursor="hand2",
        )
        self._vision_btn.pack(side=tk.RIGHT)

        row2 = tk.Frame(controls, bg=BG_PANEL, pady=8)
        row2.pack(fill=tk.X, pady=(6, 0))

        tk.Label(row2, text="Profile:", bg=BG_PANEL, fg=FG_MUTED, font=("Sans", 9)).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        self._profile_combo = ttk.Combobox(
            row2,
            textvariable=self._profile_var,
            values=["Casual", "Important"],
            state="readonly",
            width=10,
            style="Dark.TCombobox",
        )
        self._profile_combo.pack(side=tk.LEFT)
        self._profile_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_profile_changed())

        tk.Label(row2, text="Interval (s):", bg=BG_PANEL, fg=FG_MUTED, font=("Sans", 9)).pack(
            side=tk.LEFT, padx=(12, 6)
        )
        self._interval_spin = tk.Spinbox(
            row2,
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
            font=("Sans", 9),
        )
        self._interval_spin.pack(side=tk.LEFT)
        self._interval_spin.bind("<Return>", lambda _e: self._on_interval_changed())
        self._interval_spin.bind("<FocusOut>", lambda _e: self._on_interval_changed())

        tk.Label(row2, text="Mode:", bg=BG_PANEL, fg=FG_MUTED, font=("Sans", 9)).pack(
            side=tk.LEFT, padx=(16, 6)
        )
        self._mode_combo = ttk.Combobox(
            row2,
            textvariable=self._mode_var,
            values=list(PROMPT_PRESETS.keys()),
            state="readonly",
            width=10,
            style="Dark.TCombobox",
        )
        self._mode_combo.pack(side=tk.LEFT)
        self._mode_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_mode_changed())

        tk.Label(row2, text="Model:", bg=BG_PANEL, fg=FG_MUTED, font=("Sans", 9)).pack(
            side=tk.LEFT, padx=(16, 6)
        )
        self._model_combo = ttk.Combobox(
            row2,
            textvariable=self._model_var,
            values=list(self._model_choices),
            state="readonly",
            width=21,
            style="Dark.TCombobox",
        )
        self._model_combo.pack(side=tk.LEFT)
        self._model_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_model_changed())

        ttk.Checkbutton(
            row2,
            text="Dark Mode OCR",
            variable=self._dark_mode_var,
            command=self._on_dark_mode_toggled,
            style="Dark.TCheckbutton",
        ).pack(side=tk.RIGHT)

        # --- Status Bar ---
        status_bar = tk.Frame(
            self.root,
            bg=BG_PANEL,
            padx=14,
            pady=7,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        status_bar.pack(fill=tk.X, padx=16, pady=(8, 8))

        self._status_dot = tk.Label(status_bar, text="●", bg=BG_PANEL, fg=FG_MUTED, font=("Sans", 11))
        self._status_dot.pack(side=tk.LEFT)

        tk.Label(
            status_bar,
            textvariable=self._status_badge_var,
            bg=BG_PANEL,
            fg=FG_PRIMARY,
            font=("Sans", 10, "bold"),
        ).pack(side=tk.LEFT, padx=(6, 12))

        tk.Label(
            status_bar,
            textvariable=self._status_detail_var,
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Sans", 9),
            anchor=tk.W,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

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
            include_preview=True,
        )
        self._ocr_text = ocr_pane["text"]
        paned.add(ocr_pane["frame"], weight=1)

        ai_pane = self._create_text_pane(
            paned,
            title="AI Answer & Explanation",
            meta_var=self._ai_meta_var,
            font=("Sans", 11),
            include_preview=False,
        )
        self._ai_text = ai_pane["text"]
        self._ai_text.tag_configure("answer_line", foreground=GREEN, font=("Sans", 12, "bold"))
        self._ai_text.tag_configure("tiebreak_line", foreground=ACCENT, font=("Sans", 12, "bold"))
        self._ai_text.tag_configure("warn_line", foreground=AMBER, font=("Sans", 12, "bold"))
        self._ai_text.tag_configure("body", foreground=FG_PRIMARY, font=("Sans", 11))
        self._ai_text.tag_configure("error", foreground=RED, font=("Sans", 10, "bold"))
        paned.add(ai_pane["frame"], weight=1)

        self._set_text(
            self._ocr_text,
            "No text captured yet.\n"
            "Click '1. Select Screen Region' or 'Capture Now' to read a region.\n"
            "If OCR ever misreads stylized/video text, click 'Send Image (Vision)' manually.",
        )
        self._set_text(
            self._ai_text,
            "AI responses will appear here when new text is detected or when you trigger Vision.",
        )

    def _create_text_pane(
        self,
        parent: ttk.PanedWindow,
        *,
        title: str,
        meta_var: tk.StringVar,
        font: tuple,
        include_preview: bool,
    ) -> dict:
        outer = tk.Frame(
            parent,
            bg=BG_PANEL,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        head = tk.Frame(outer, bg=BG_PANEL, padx=12, pady=6)
        head.pack(fill=tk.X)

        tk.Label(head, text=title, bg=BG_PANEL, fg=ACCENT, font=("Sans", 10, "bold")).pack(side=tk.LEFT)
        tk.Label(head, textvariable=meta_var, bg=BG_PANEL, fg=FG_MUTED, font=("Sans", 9)).pack(side=tk.RIGHT)

        if include_preview:
            preview_bar = tk.Frame(outer, bg="#182232", padx=10, pady=5)
            preview_bar.pack(fill=tk.X)
            self._preview_lbl = tk.Label(
                preview_bar,
                text="No crop preview yet",
                bg=BG_TEXT,
                fg=FG_MUTED,
                font=("Sans", 8),
                padx=8,
                pady=4,
            )
            self._preview_lbl.pack(side=tk.LEFT)
            self._warning_lbl = tk.Label(
                preview_bar,
                textvariable=self._warning_var,
                bg="#182232",
                fg=AMBER,
                font=("Sans", 9, "bold"),
                anchor=tk.W,
            )
            self._warning_lbl.pack(side=tk.LEFT, padx=(12, 0), fill=tk.X, expand=True)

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

    def _total_calls(self) -> int:
        return self._ai_client.call_count + self._groq_client.call_count

    def _refresh_key_indicator(self) -> None:
        if self._ai_client.has_api_key():
            self._key_lbl.configure(text="● Gemini OK", fg=GREEN)
        else:
            self._key_lbl.configure(text="● No Gemini", fg=RED)
        if self._groq_client.has_api_key():
            self._groq_key_lbl.configure(text="● Groq OK", fg=GREEN)
        else:
            self._groq_key_lbl.configure(text="● No Groq", fg=FG_MUTED)

    def _ensure_watcher(self) -> Optional[MCQWatcher]:
        if self._region is None:
            return None
        interval = self._parse_interval()
        dark_invert = self._dark_mode_var.get()
        mode = self._mode_var.get()

        if self._watcher is None:
            self._watcher = MCQWatcher(
                region=self._region,
                interval=interval,
                mode=mode,
                ai_client=self._ai_client,
                ocr_kwargs={"invert_dark_mode": dark_invert},
                on_status=self._handle_status_threadsafe,
                on_ocr=self._handle_ocr_threadsafe,
                on_answer=self._handle_answer_threadsafe,
                on_countdown=self._handle_countdown_threadsafe,
                on_preview=self._handle_preview_threadsafe,
            )
        return self._watcher

    def _set_text(
        self,
        widget: tk.Text,
        content: str,
        *,
        is_error: bool = False,
        is_ai: bool = False,
        header_tag: str = "answer_line",
    ) -> None:
        widget.configure(state=tk.NORMAL)
        widget.delete("1.0", tk.END)
        if is_ai and content:
            if is_error:
                widget.insert(tk.END, content, "error")
            else:
                lines = content.splitlines()
                widget.insert(tk.END, lines[0], header_tag)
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
        self._overlay_status_var.set(badge)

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

    # --- Compact Always-on-Top Mini Answer Overlay ---
    def _toggle_compact_overlay(self) -> None:
        if self._overlay is not None and self._overlay.winfo_exists():
            self._close_compact_overlay()
            return

        overlay = tk.Toplevel(self.root)
        overlay.title("MCQ-Sentinel Overlay")
        overlay.geometry("360x132+24+24")
        overlay.attributes("-topmost", True)
        overlay.configure(bg=BG_PANEL)
        overlay.protocol("WM_DELETE_WINDOW", self._close_compact_overlay)

        top = tk.Frame(overlay, bg=BG_PANEL, padx=10, pady=6)
        top.pack(fill=tk.X)
        tk.Label(
            top,
            textvariable=self._overlay_status_var,
            bg=BG_PANEL,
            fg=ACCENT,
            font=("Sans", 8, "bold"),
        ).pack(side=tk.LEFT)
        tk.Label(
            top,
            textvariable=self._countdown_var,
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Monospace", 8),
        ).pack(side=tk.RIGHT)

        tk.Label(
            overlay,
            textvariable=self._overlay_answer_var,
            bg=BG_TEXT,
            fg=GREEN,
            font=("Sans", 10, "bold"),
            wraplength=332,
            justify=tk.LEFT,
            anchor=tk.W,
            padx=10,
            pady=8,
        ).pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 6))

        btns = tk.Frame(overlay, bg=BG_PANEL, padx=8, pady=4)
        btns.pack(fill=tk.X)
        cap_btn_text = "Verify" if self._profile_var.get() == "Important" else "Capture"
        self._overlay_capture_btn = tk.Button(
            btns,
            text=cap_btn_text,
            command=self._on_capture_now,
            bg="#0f766e",
            fg="white",
            relief=tk.FLAT,
            padx=8,
            pady=3,
            font=("Sans", 8, "bold"),
        )
        self._overlay_capture_btn.pack(side=tk.LEFT)
        tk.Button(
            btns,
            text="Vision",
            command=self._on_send_image_vision,
            bg=BTN_VISION_BG,
            fg="white",
            relief=tk.FLAT,
            padx=8,
            pady=3,
            font=("Sans", 8, "bold"),
        ).pack(side=tk.LEFT, padx=(6, 0))
        tk.Button(
            btns,
            text="Expand",
            command=self._close_compact_overlay,
            bg=BTN_NEUTRAL_BG,
            fg=FG_PRIMARY,
            relief=tk.FLAT,
            padx=8,
            pady=3,
            font=("Sans", 8, "bold"),
        ).pack(side=tk.RIGHT)

        self._overlay = overlay
        self._compact_btn.configure(text="Hide Compact")
        self.root.withdraw()

    def _close_compact_overlay(self) -> None:
        if self._overlay is not None:
            try:
                self._overlay.destroy()
            except tk.TclError:
                pass
            self._overlay = None
        self._overlay_capture_btn = None
        self._compact_btn.configure(text="Compact")
        if not self._closing:
            self.root.deiconify()
            self.root.lift()

    # --- UI Action Handlers ---
    def _on_select_region(self) -> None:
        if self._watcher is not None and self._watcher.is_running:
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
        save_last_region(region)
        x, y, w, h = region
        self._region_var.set(f"{w}×{h} @ ({x}, {y})")
        if self._watcher is not None:
            self._watcher.update_region(region)
        backend_info = f" via {backend}" if backend else ""
        self._set_status(
            "Waiting",
            GREEN,
            f"Region saved: {w}×{h} at ({x}, {y}){backend_info}. Ready to monitor.",
        )

    def _on_profile_changed(self) -> None:
        profile = self._profile_var.get()
        if profile == "Important":
            if self._watcher is not None and self._watcher.is_running:
                self._watcher.stop()
                self._update_toggle_button(False)
            self._toggle_btn.configure(state=tk.DISABLED, bg="#4b5563")
            self._capture_now_btn.configure(text="Verify (Vision + Groq)", bg="#b45309", activebackground="#d97706")
            if self._overlay_capture_btn is not None:
                self._overlay_capture_btn.configure(text="Verify")
            self._set_status(
                "Waiting",
                AMBER,
                "Important mode active (manual only). Click 'Verify (Vision + Groq)' — auto-monitor paused.",
            )
        else:
            self._toggle_btn.configure(state=tk.NORMAL, bg=BTN_BG)
            self._capture_now_btn.configure(text="Capture Now", bg="#0f766e", activebackground="#0d9488")
            if self._overlay_capture_btn is not None:
                self._overlay_capture_btn.configure(text="Capture")
            self._set_status("Waiting", FG_MUTED, "Casual mode active (OCR + Gemini).")

    def _on_toggle_monitor(self) -> None:
        if self._profile_var.get() == "Important":
            messagebox.showinfo(
                "Manual Mode in Important Profile",
                "Important mode runs only when you click 'Verify (Vision + Groq)' to protect API credits.",
                parent=self.root,
            )
            return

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

        watcher = self._ensure_watcher()
        if watcher is None:
            return
        watcher.update_region(self._region)
        watcher.update_interval(self._parse_interval())
        watcher.update_mode(self._mode_var.get())
        watcher.update_ocr_options(reset_hash=True, invert_dark_mode=self._dark_mode_var.get())
        watcher.start()
        self._update_toggle_button(True)

    def _run_important_verification(self) -> None:
        if self._region is None:
            messagebox.showinfo(
                "Select Region First",
                "Click '1. Select Screen Region' first before verifying.",
                parent=self.root,
            )
            return
        if self._verifying:
            return
        self._verifying = True
        self._capture_now_btn.configure(state=tk.DISABLED)
        region = self._region

        def worker() -> None:
            try:
                self._handle_status_threadsafe(f"Capturing region {region} for Important verification...")
                image = capture_region(region)
                warning = inspect_crop_quality(image)
                self._handle_preview_threadsafe(image, warning)
                result = self._verifier.verify_image(
                    image,
                    on_step=self._handle_status_threadsafe,
                )
                self._handle_verification_threadsafe(result)
            except Exception as exc:
                self._handle_status_threadsafe(f"Verification failed: {exc}")
                self._post_ui(
                    lambda: self._set_text(
                        self._ai_text,
                        f"Verification failed: {exc}",
                        is_ai=True,
                        is_error=True,
                    )
                )
            finally:
                def finish() -> None:
                    self._verifying = False
                    self._stop_ai_elapsed_timer()
                    if not self._closing:
                        self._capture_now_btn.configure(state=tk.NORMAL)
                        self._calls_var.set(f"Calls: {self._total_calls()}")
                        self._refresh_key_indicator()

                self._post_ui(finish)

        threading.Thread(target=worker, name="MCQImportantVerify", daemon=True).start()

    def _handle_verification_threadsafe(self, result: VerificationResult) -> None:
        def apply() -> None:
            if self._closing:
                return
            self._calls_var.set(f"Calls: {self._total_calls()}")
            self._refresh_key_indicator()

            if result.question_text:
                self._ocr_meta_var.set("Source: Gemini Vision transcription")
                self._set_text(self._ocr_text, result.question_text)

            models_used = result.gemini_response.model
            if result.groq_response is not None and result.groq_response.ok:
                models_used += f" + {result.groq_response.model}"
            if result.tiebreaker_used and result.tiebreaker_response is not None:
                models_used += f" + {result.tiebreaker_response.model}"
            self._ai_meta_var.set(f"{models_used} · {result.total_seconds:.1f}s")

            if result.status == "verified":
                self._set_text(self._ai_text, result.final_answer, is_ai=True, header_tag="answer_line")
                self._set_status("Verified", GREEN, f"{result.summary_badge} ({result.total_seconds:.1f}s)")
            elif result.status == "tiebreak_resolved":
                self._set_text(self._ai_text, result.final_answer, is_ai=True, header_tag="tiebreak_line")
                self._set_status("Tie-Breaker", ACCENT, f"{result.summary_badge} ({result.total_seconds:.1f}s)")
            elif result.status in {"disagreement", "single_model"}:
                self._set_text(self._ai_text, result.final_answer, is_ai=True, header_tag="warn_line")
                self._set_status("Review Needed", AMBER, f"{result.summary_badge} ({result.total_seconds:.1f}s)")
            else:
                self._set_text(self._ai_text, result.final_answer, is_ai=True, is_error=True)
                self._set_status("Error", RED, result.final_answer)

            self._overlay_answer_var.set(result.overlay_text)

        self._post_ui(apply)

    def _on_capture_now(self) -> None:
        if self._profile_var.get() == "Important":
            self._run_important_verification()
            return
        watcher = self._ensure_watcher()
        if watcher is None:
            messagebox.showinfo(
                "Select Region First",
                "Click '1. Select Screen Region' first before capturing.",
                parent=self.root,
            )
            return
        watcher.update_ocr_options(reset_hash=False, invert_dark_mode=self._dark_mode_var.get())
        watcher.reset_change_detection()
        watcher.trigger_now()

    def _on_send_image_vision(self) -> None:
        watcher = self._ensure_watcher()
        if watcher is None:
            messagebox.showinfo(
                "Select Region First",
                "Click '1. Select Screen Region' first before sending an image to Gemini Vision.",
                parent=self.root,
            )
            return
        # Always capture the latest view when triggered manually from the Vision button.
        watcher.send_image_vision(force_fresh_capture=True)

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

    def _on_interval_changed(self) -> None:
        interval = self._parse_interval()
        if self._watcher is not None:
            self._watcher.update_interval(interval)

    def _on_mode_changed(self) -> None:
        mode = self._mode_var.get()
        if self._watcher is not None:
            self._watcher.update_mode(mode)

    def _on_model_changed(self) -> None:
        model = self._model_var.get()
        self._ai_client.set_model(model)
        self._ai_meta_var.set(f"Model: {model}")
        self._set_status(
            self._status_badge_var.get(),
            ACCENT,
            f"Switched Gemini model to {model}.",
        )

    def _on_dark_mode_toggled(self) -> None:
        invert = self._dark_mode_var.get()
        if self._watcher is not None:
            self._watcher.update_ocr_options(reset_hash=True, invert_dark_mode=invert)
        state_lbl = "enabled" if invert else "auto"
        self._set_status(
            self._status_badge_var.get(),
            ACCENT if invert else FG_MUTED,
            f"Dark Mode OCR set to {state_lbl} (next capture will re-scan).",
        )

    # --- Thread-safe Watcher Callbacks (always marshaled via root.after) ---
    def _post_ui(self, fn) -> None:
        if self._closing:
            return
        try:
            self.root.after(0, fn)
        except tk.TclError:
            pass

    def _start_ai_elapsed_timer(self) -> None:
        self._stop_ai_elapsed_timer()
        self._ai_wait_started_at = time.monotonic()
        self._ai_meta_var.set(f"Model: {self._ai_client.model} · thinking…")
        self._tick_ai_elapsed()

    def _tick_ai_elapsed(self) -> None:
        if self._closing or self._ai_wait_started_at is None:
            return
        elapsed = int(time.monotonic() - self._ai_wait_started_at)
        self._countdown_var.set(f"AI: {elapsed}s")
        self._countdown_lbl.configure(fg=AMBER)
        try:
            self._ai_timer_after_id = self.root.after(1000, self._tick_ai_elapsed)
        except tk.TclError:
            self._ai_timer_after_id = None

    def _stop_ai_elapsed_timer(self) -> None:
        self._ai_wait_started_at = None
        if self._ai_timer_after_id is not None:
            try:
                self.root.after_cancel(self._ai_timer_after_id)
            except tk.TclError:
                pass
            self._ai_timer_after_id = None

    def _handle_status_threadsafe(self, message: str) -> None:
        def apply() -> None:
            if self._closing:
                return
            badge, color = _classify_status(message)
            lower = message.lower()
            backend = get_last_backend_used()
            detail = f"{message}  [{backend}]" if backend and "captur" in lower else message
            self._set_status(badge, color, detail)
            self._calls_var.set(f"Calls: {self._total_calls()}")
            self._refresh_key_indicator()
            if badge in {"Asking AI", "Asking AI (Vision)", "Verifying (Groq)", "Tie-Breaker"}:
                if self._ai_wait_started_at is None:
                    self._start_ai_elapsed_timer()
                else:
                    self._ai_meta_var.set(f"{badge}…")
            elif "answer received" in lower or "ai error:" in lower or "watcher stopped" in lower:
                self._stop_ai_elapsed_timer()
            if "watcher stopped" in lower:
                self._update_toggle_button(False)

        self._post_ui(apply)

    def _handle_countdown_threadsafe(self, seconds_remaining: int) -> None:
        def apply() -> None:
            if self._closing:
                return
            self._set_countdown_display(seconds_remaining)

        self._post_ui(apply)

    def _handle_preview_threadsafe(self, image: Image.Image, warning: Optional[str]) -> None:
        def apply() -> None:
            if self._closing:
                return
            thumb = image.copy()
            thumb.thumbnail((160, 52), Image.Resampling.BILINEAR)
            self._preview_photo = ImageTk.PhotoImage(thumb, master=self.root)
            self._preview_lbl.configure(image=self._preview_photo, text="", padx=0, pady=0)
            self._warning_var.set(f"⚠ {warning}" if warning else "")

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

    def _handle_answer_threadsafe(self, response: AIResponse, _result: Optional[OCRResult]) -> None:
        def apply() -> None:
            if self._closing:
                return
            src_tag = "Vision" if response.used_vision else "OCR"
            fb_tag = " · fallback" if response.fallback_used else ""
            self._ai_meta_var.set(f"Model: {response.model}{fb_tag} · {response.mode} · {src_tag}")
            self._calls_var.set(f"Calls: {self._total_calls()}")
            if response.ok:
                self._set_text(self._ai_text, response.answer, is_ai=True, is_error=False)
                first_line = response.answer.splitlines()[0] if response.answer else ""
                self._overlay_answer_var.set(first_line or "Answer received.")
            else:
                err_text = response.error or "Unknown AI error."
                self._set_text(self._ai_text, err_text, is_ai=True, is_error=True)
                self._overlay_answer_var.set(f"Error: {err_text[:90]}")

        self._post_ui(apply)

    def _on_close(self) -> None:
        self._closing = True
        self._stop_ai_elapsed_timer()
        if self._overlay is not None:
            try:
                self._overlay.destroy()
            except tk.TclError:
                pass
            self._overlay = None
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
