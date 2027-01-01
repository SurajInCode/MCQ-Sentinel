"""Screen region selection overlay.

Prefers GTK 3 + Cairo snapshot-first selection (immune to Wayland/XWayland
black-screen transparency glitches and overlay-close timing races), with a
transparent overlay fallback and Tkinter fallback for minimal X11 setups.
"""

from __future__ import annotations

from typing import Optional, Tuple

from PIL import Image

Region = Tuple[int, int, int, int]  # (x, y, width, height)


def _select_with_gtk(
    background_image: Optional[Image.Image] = None,
    alpha: float = 0.25,
) -> Optional[Region]:
    import cairo
    import gi

    gi.require_version("Gdk", "3.0")
    gi.require_version("Gtk", "3.0")
    gi.require_version("GdkPixbuf", "2.0")
    from gi.repository import Gdk, GdkPixbuf, GLib, Gtk

    pixbuf: Optional[GdkPixbuf.Pixbuf] = None
    img_w = 0
    img_h = 0
    if background_image is not None:
        rgb = background_image.convert("RGB")
        img_w, img_h = rgb.size
        raw = rgb.tobytes()
        gbytes = GLib.Bytes.new(raw)
        pixbuf = GdkPixbuf.Pixbuf.new_from_bytes(
            gbytes,
            GdkPixbuf.Colorspace.RGB,
            False,
            8,
            img_w,
            img_h,
            img_w * 3,
        )

    state = {
        "dragging": False,
        "start": None,
        "current": None,
        "region": None,
        "draw_rect": (0.0, 0.0, 1.0, 1.0),  # (offset_x, offset_y, draw_w, draw_h)
    }

    win = Gtk.Window(type=Gtk.WindowType.TOPLEVEL)
    win.set_title("Select MCQ Region")
    win.set_decorated(False)
    win.set_keep_above(True)
    win.set_app_paintable(True)

    screen = win.get_screen()
    if pixbuf is None:
        visual = screen.get_rgba_visual()
        if visual is not None and screen.is_composited():
            win.set_visual(visual)

    area = Gtk.DrawingArea()
    win.add(area)

    def _compute_fit(win_w: int, win_h: int) -> Tuple[float, float, float, float]:
        if pixbuf is None or img_w <= 0 or img_h <= 0:
            return 0.0, 0.0, float(win_w), float(win_h)
        scale = min(win_w / img_w, win_h / img_h)
        draw_w = img_w * scale
        draw_h = img_h * scale
        off_x = (win_w - draw_w) / 2.0
        off_y = (win_h - draw_h) / 2.0
        return off_x, off_y, draw_w, draw_h

    def _widget_to_image(px: float, py: float) -> Tuple[float, float]:
        if pixbuf is None or img_w <= 0 or img_h <= 0:
            return px, py
        off_x, off_y, draw_w, draw_h = state["draw_rect"]
        nx = max(0.0, min(1.0, (px - off_x) / draw_w))
        ny = max(0.0, min(1.0, (py - off_y) / draw_h))
        return nx * img_w, ny * img_h

    def on_draw(widget: Gtk.Widget, ctx: cairo.Context) -> bool:
        win_w = widget.get_allocated_width()
        win_h = widget.get_allocated_height()

        if pixbuf is not None:
            off_x, off_y, draw_w, draw_h = _compute_fit(win_w, win_h)
            state["draw_rect"] = (off_x, off_y, draw_w, draw_h)

            # Black letterbox background
            ctx.set_source_rgb(0.0, 0.0, 0.0)
            ctx.paint()

            # Draw the frozen screenshot scaled cleanly to fit
            ctx.save()
            ctx.translate(off_x, off_y)
            ctx.scale(draw_w / img_w, draw_h / img_h)
            Gdk.cairo_set_source_pixbuf(ctx, pixbuf, 0, 0)
            ctx.paint()
            ctx.restore()
        else:
            ctx.set_operator(cairo.OPERATOR_SOURCE)
            ctx.set_source_rgba(0.0, 0.0, 0.0, 0.0)
            ctx.paint()
            ctx.set_operator(cairo.OPERATOR_OVER)

        dim_alpha = 0.35 if pixbuf is not None else alpha
        start = state["start"]
        current = state["current"]

        if start is not None and current is not None:
            x0, y0 = start
            x1, y1 = current
            left, right = min(x0, x1), max(x0, x1)
            top, bottom = min(y0, y1), max(y0, y1)
            sel_w = right - left
            sel_h = bottom - top

            # Dim outside the selection rectangle (spotlight effect)
            ctx.set_source_rgba(0.0, 0.0, 0.0, dim_alpha)
            ctx.rectangle(0, 0, win_w, top)
            ctx.rectangle(0, bottom, win_w, win_h - bottom)
            ctx.rectangle(0, top, left, sel_h)
            ctx.rectangle(right, top, win_w - right, sel_h)
            ctx.fill()

            # Selection border
            ctx.set_source_rgba(0.0, 0.9, 1.0, 1.0)
            ctx.set_line_width(2.0)
            ctx.rectangle(left, top, sel_w, sel_h)
            ctx.stroke()

            # Live dimension label in target image pixels
            ix0, iy0 = _widget_to_image(left, top)
            ix1, iy1 = _widget_to_image(right, bottom)
            label = f"{int(round(abs(ix1 - ix0)))} × {int(round(abs(iy1 - iy0)))}"
            ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
            ctx.set_font_size(13)
            label_y = max(20.0, top - 8.0)
            ctx.set_source_rgba(0.0, 0.0, 0.0, 0.75)
            ctx.move_to(left + 1, label_y + 1)
            ctx.show_text(label)
            ctx.set_source_rgba(0.0, 0.9, 1.0, 1.0)
            ctx.move_to(left, label_y)
            ctx.show_text(label)
        else:
            ctx.set_source_rgba(0.0, 0.0, 0.0, dim_alpha)
            ctx.paint()

        # Instruction banner at top-center
        banner = "Drag to select region  •  Esc / Right-click to cancel"
        ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(15)
        ext = ctx.text_extents(banner)
        bx = (win_w - ext.width) / 2.0
        by = 34.0
        ctx.set_source_rgba(0.0, 0.0, 0.0, 0.65)
        ctx.rectangle(bx - 14, by - ext.height - 10, ext.width + 28, ext.height + 20)
        ctx.fill()
        ctx.set_source_rgba(1.0, 1.0, 1.0, 1.0)
        ctx.move_to(bx, by)
        ctx.show_text(banner)
        return True

    def on_button_press(_widget: Gtk.Widget, event: Gdk.EventButton) -> bool:
        if event.button == 3:
            state["region"] = None
            win.close()
            return True
        if event.button == 1:
            state["dragging"] = True
            state["start"] = (event.x, event.y)
            state["current"] = (event.x, event.y)
            area.queue_draw()
            return True
        return False

    def on_motion(_widget: Gtk.Widget, event: Gdk.EventMotion) -> bool:
        if state["dragging"]:
            state["current"] = (event.x, event.y)
            area.queue_draw()
            return True
        return False

    def on_button_release(_widget: Gtk.Widget, event: Gdk.EventButton) -> bool:
        if event.button == 1 and state["dragging"] and state["start"] is not None:
            state["dragging"] = False
            x0, y0 = state["start"]
            x1, y1 = event.x, event.y
            ix0, iy0 = _widget_to_image(min(x0, x1), min(y0, y1))
            ix1, iy1 = _widget_to_image(max(x0, x1), max(y0, y1))
            left = int(round(ix0))
            top = int(round(iy0))
            width = int(round(ix1 - ix0))
            height = int(round(iy1 - iy0))
            if width >= 5 and height >= 5:
                state["region"] = (left, top, width, height)
            else:
                state["region"] = None
            win.close()
            return True
        return False

    def on_key_press(_widget: Gtk.Widget, event: Gdk.EventKey) -> bool:
        if event.keyval == Gdk.KEY_Escape:
            state["region"] = None
            win.close()
            return True
        return False

    def on_realize(_widget: Gtk.Widget) -> None:
        gdk_win = win.get_window()
        if gdk_win is not None:
            cursor = Gdk.Cursor.new_from_name(win.get_display(), "crosshair")
            if cursor is not None:
                gdk_win.set_cursor(cursor)

    area.add_events(
        Gdk.EventMask.BUTTON_PRESS_MASK
        | Gdk.EventMask.BUTTON_RELEASE_MASK
        | Gdk.EventMask.POINTER_MOTION_MASK
    )
    area.connect("draw", on_draw)
    area.connect("button-press-event", on_button_press)
    area.connect("motion-notify-event", on_motion)
    area.connect("button-release-event", on_button_release)
    win.connect("key-press-event", on_key_press)
    win.connect("realize", on_realize)
    win.connect("destroy", Gtk.main_quit)

    win.fullscreen()
    win.show_all()
    win.present()
    Gtk.main()
    return state["region"]


def _select_with_tk(
    alpha: float = 0.25,
    background_image: Optional[Image.Image] = None,
) -> Optional[Region]:
    import tkinter as tk

    result: dict[str, Optional[Region]] = {"region": None}
    start_canvas: list[Optional[Tuple[int, int]]] = [None]
    rect_id: list[Optional[int]] = [None]
    label_id: list[Optional[int]] = [None]

    owns_root = tk._default_root is None
    root = tk.Tk() if owns_root else tk.Toplevel()
    root.title("Select MCQ Region")
    root.attributes("-fullscreen", True)
    root.attributes("-topmost", True)

    photo_ref = None
    draw_info = {"off_x": 0.0, "off_y": 0.0, "scale": 1.0, "img_w": 0, "img_h": 0}

    if background_image is not None:
        from PIL import ImageTk

        rgb = background_image.convert("RGB")
        img_w, img_h = rgb.size
        scr_w = root.winfo_screenwidth()
        scr_h = root.winfo_screenheight()
        scale = min(scr_w / img_w, scr_h / img_h)
        disp_w = max(1, int(round(img_w * scale)))
        disp_h = max(1, int(round(img_h * scale)))
        off_x = (scr_w - disp_w) / 2.0
        off_y = (scr_h - disp_h) / 2.0
        draw_info.update(
            {"off_x": off_x, "off_y": off_y, "scale": scale, "img_w": img_w, "img_h": img_h}
        )
        resized = rgb.resize((disp_w, disp_h), Image.Resampling.BILINEAR)
        photo_ref = ImageTk.PhotoImage(resized, master=root)
        root.configure(background="black", cursor="crosshair")
        canvas = tk.Canvas(root, bg="black", highlightthickness=0, cursor="crosshair")
        canvas.pack(fill=tk.BOTH, expand=True)
        canvas.create_image(int(off_x), int(off_y), anchor=tk.NW, image=photo_ref)
    else:
        try:
            root.attributes("-alpha", alpha)
        except tk.TclError:
            pass
        root.configure(background="black", cursor="crosshair")
        canvas = tk.Canvas(root, bg="black", highlightthickness=0, cursor="crosshair")
        canvas.pack(fill=tk.BOTH, expand=True)

    # Instruction banner with dark backing box for readability over any screen
    banner = "Drag to select region  •  Esc / Right-click to cancel"
    cx = root.winfo_screenwidth() // 2
    text_id = canvas.create_text(
        cx, 28, text=banner, fill="white", font=("Sans", 12, "bold")
    )
    bbox = canvas.bbox(text_id)
    if bbox:
        pad_box = canvas.create_rectangle(
            bbox[0] - 12, bbox[1] - 6, bbox[2] + 12, bbox[3] + 6,
            fill="black", outline="#00e5ff", width=1,
        )
        canvas.tag_lower(pad_box, text_id)

    def _to_image_coords(px: float, py: float) -> Tuple[int, int]:
        if background_image is None:
            return int(round(px)), int(round(py))
        ix = (px - draw_info["off_x"]) / draw_info["scale"]
        iy = (py - draw_info["off_y"]) / draw_info["scale"]
        ix = max(0.0, min(float(draw_info["img_w"]), ix))
        iy = max(0.0, min(float(draw_info["img_h"]), iy))
        return int(round(ix)), int(round(iy))

    def close() -> None:
        try:
            if owns_root:
                root.quit()
            root.destroy()
        except tk.TclError:
            pass

    def on_press(event: tk.Event) -> None:
        start_canvas[0] = (event.x, event.y)
        if rect_id[0] is not None:
            canvas.delete(rect_id[0])
        if label_id[0] is not None:
            canvas.delete(label_id[0])
        rect_id[0] = canvas.create_rectangle(
            event.x, event.y, event.x, event.y,
            outline="#00e5ff", width=2,
        )
        label_id[0] = canvas.create_text(
            event.x, max(18, event.y - 10),
            text="0 × 0", fill="#00e5ff", font=("Sans", 10, "bold"), anchor=tk.SW,
        )

    def on_drag(event: tk.Event) -> None:
        if start_canvas[0] is None or rect_id[0] is None:
            return
        x0, y0 = start_canvas[0]
        canvas.coords(rect_id[0], x0, y0, event.x, event.y)
        if label_id[0] is not None:
            ix0, iy0 = _to_image_coords(min(x0, event.x), min(y0, event.y))
            ix1, iy1 = _to_image_coords(max(x0, event.x), max(y0, event.y))
            canvas.coords(label_id[0], min(x0, event.x), max(18, min(y0, event.y) - 6))
            canvas.itemconfigure(label_id[0], text=f"{ix1 - ix0} × {iy1 - iy0}")

    def on_release(event: tk.Event) -> None:
        if start_canvas[0] is not None:
            x0, y0 = start_canvas[0]
            ix0, iy0 = _to_image_coords(min(x0, event.x), min(y0, event.y))
            ix1, iy1 = _to_image_coords(max(x0, event.x), max(y0, event.y))
            w, h = ix1 - ix0, iy1 - iy0
            if w >= 5 and h >= 5:
                result["region"] = (ix0, iy0, w, h)
        close()

    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_drag)
    canvas.bind("<ButtonRelease-1>", on_release)
    root.bind("<Escape>", lambda _e: close())
    root.bind("<ButtonPress-3>", lambda _e: close())

    root.focus_force()
    if owns_root:
        root.mainloop()
    else:
        root.grab_set()
        root.wait_window(root)
    _ = photo_ref  # Keep reference alive until closed
    return result["region"]


def select_region(
    alpha: float = 0.25,
    background_image: Optional[Image.Image] = None,
) -> Optional[Region]:
    """Open the region selector and return `(x, y, width, height)` or `None`.

    Passing `background_image` (a full-screen snapshot) enables snapshot-first
    selection via GTK 3 + Cairo, which displays your real screen with a spotlight
    overlay and works reliably on GNOME Wayland.
    """
    import sys

    try:
        return _select_with_gtk(background_image=background_image, alpha=alpha)
    except Exception as exc:
        print(
            f"[selector] GTK selector failed ({type(exc).__name__}: {exc}); "
            "falling back to Tk selector.",
            file=sys.stderr,
        )
        return _select_with_tk(alpha=alpha, background_image=background_image)
