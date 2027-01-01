"""GNOME Wayland screen capture via XDG Desktop Portal (PipeWire ScreenCast & Screenshot).

Uses only system PyGObject (`Gio`, `GLib`, `Gst`, `GstVideo`) and Pillow —
no extra pip packages required. Works natively on GNOME Shell 41–51+ Wayland.
"""

from __future__ import annotations

import os
import stat
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from PIL import Image

import config

PORTAL_BUS_NAME = "org.freedesktop.portal.Desktop"
PORTAL_OBJ_PATH = "/org/freedesktop/portal/desktop"
REQUEST_IFACE = "org.freedesktop.portal.Request"
SESSION_IFACE = "org.freedesktop.portal.Session"
SCREENCAST_IFACE = "org.freedesktop.portal.ScreenCast"
SCREENSHOT_IFACE = "org.freedesktop.portal.Screenshot"


class PortalError(RuntimeError):
    """Raised when an XDG Desktop Portal capture operation fails or is cancelled."""


def _make_token(prefix: str) -> str:
    return f"{prefix}_{os.getpid()}_{uuid.uuid4().hex[:8]}"


def _request_object_path(bus: Any, handle_token: str) -> str:
    sender = bus.get_unique_name().lstrip(":").replace(".", "_")
    return f"/org/freedesktop/portal/desktop/request/{sender}/{handle_token}"


def _session_object_path(bus: Any, session_token: str) -> str:
    sender = bus.get_unique_name().lstrip(":").replace(".", "_")
    return f"/org/freedesktop/portal/desktop/session/{sender}/{session_token}"


def _portal_call(
    bus: Any,
    interface: str,
    method: str,
    params: Any,
    handle_token: str,
    timeout_seconds: int = 60,
) -> Dict[str, Any]:
    """Invoke a portal method that returns a Request object and await its Response."""
    from gi.repository import Gio, GLib

    expected_path = _request_object_path(bus, handle_token)
    loop = GLib.MainLoop()
    outcome: Dict[str, Any] = {}

    def on_response(
        _conn: Any,
        _sender: str,
        _path: str,
        _iface: str,
        _sig: str,
        sig_params: Any,
    ) -> None:
        code, results = sig_params.unpack()
        outcome["code"] = int(code)
        outcome["results"] = results
        if loop.is_running():
            loop.quit()

    sub_id = bus.signal_subscribe(
        PORTAL_BUS_NAME,
        REQUEST_IFACE,
        "Response",
        expected_path,
        None,
        Gio.DBusSignalFlags.NONE,
        on_response,
    )

    def on_timeout() -> bool:
        outcome["timeout"] = True
        if loop.is_running():
            loop.quit()
        return False

    timeout_id = GLib.timeout_add_seconds(timeout_seconds, on_timeout)
    try:
        bus.call_sync(
            PORTAL_BUS_NAME,
            PORTAL_OBJ_PATH,
            interface,
            method,
            params,
            GLib.VariantType("(o)"),
            Gio.DBusCallFlags.NONE,
            -1,
            None,
        )
        loop.run()
    finally:
        GLib.source_remove(timeout_id)
        bus.signal_unsubscribe(sub_id)

    if outcome.get("timeout"):
        raise PortalError(f"Portal call {interface}.{method} timed out after {timeout_seconds}s")
    code = outcome.get("code", -1)
    if code == 1:
        raise PortalError(f"Portal {method} was cancelled by the user")
    if code != 0:
        raise PortalError(f"Portal {interface}.{method} failed with response code {code}")
    return outcome.get("results", {})


def _load_restore_token() -> Optional[str]:
    path = Path(config.SCREENCAST_TOKEN_PATH).expanduser()
    try:
        if path.is_file():
            token = path.read_text(encoding="utf-8").strip()
            return token or None
    except OSError:
        return None
    return None


def _save_restore_token(token: str) -> None:
    path = Path(config.SCREENCAST_TOKEN_PATH).expanduser()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_text(token.strip(), encoding="utf-8")
        os.chmod(tmp_path, stat.S_IRUSR | stat.S_IWUSR)
        tmp_path.replace(path)
    except OSError:
        pass


def _clear_restore_token() -> None:
    path = Path(config.SCREENCAST_TOKEN_PATH).expanduser()
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


class PortalScreenCast:
    """Persistent PipeWire screen-capture session via `org.freedesktop.portal.ScreenCast`.

    Requests a monitor share once via GNOME's native dialog and persists the
    `restore_token` so future runs can reconnect without prompting.
    """

    def __init__(self, persist_token: bool = True) -> None:
        self._persist_token = persist_token
        self._bus: Any = None
        self._session_handle: Optional[str] = None
        self._pipeline: Any = None
        self._appsink: Any = None
        self._pw_fd: Optional[int] = None
        self._node_id: Optional[int] = None
        self._expected_size: Optional[Tuple[int, int]] = None

    @property
    def is_active(self) -> bool:
        return self._pipeline is not None and self._appsink is not None

    def start(self, parent_window: str = "") -> None:
        """Negotiate the portal session and start the GStreamer PipeWire pipeline."""
        if self.is_active:
            return

        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gio, GLib, Gst

        Gst.init(None)
        if Gst.ElementFactory.find("pipewiresrc") is None:
            raise PortalError("GStreamer 'pipewiresrc' plugin is not installed")

        bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        self._bus = bus

        try:
            # 1. CreateSession
            create_token = _make_token("mcq_create")
            session_token = _make_token("mcq_sess")
            create_opts = {
                "handle_token": GLib.Variant("s", create_token),
                "session_handle_token": GLib.Variant("s", session_token),
            }
            create_res = _portal_call(
                bus,
                SCREENCAST_IFACE,
                "CreateSession",
                GLib.Variant("(a{sv})", (create_opts,)),
                create_token,
                timeout_seconds=30,
            )
            session_handle = str(
                create_res.get("session_handle") or _session_object_path(bus, session_token)
            )
            self._session_handle = session_handle

            # 2. SelectSources (MONITOR = 1, cursor HIDDEN = 1, persist_mode = 2)
            select_token = _make_token("mcq_select")
            select_opts: Dict[str, Any] = {
                "handle_token": GLib.Variant("s", select_token),
                "types": GLib.Variant("u", 1),
                "multiple": GLib.Variant("b", False),
                "cursor_mode": GLib.Variant("u", 1),
                "persist_mode": GLib.Variant("u", 2 if self._persist_token else 0),
            }
            saved_token = _load_restore_token() if self._persist_token else None
            if saved_token:
                select_opts["restore_token"] = GLib.Variant("s", saved_token)

            _portal_call(
                bus,
                SCREENCAST_IFACE,
                "SelectSources",
                GLib.Variant("(oa{sv})", (session_handle, select_opts)),
                select_token,
                timeout_seconds=30,
            )

            # 3. Start (may show GNOME Share Screen dialog on first run)
            start_token = _make_token("mcq_start")
            start_opts = {"handle_token": GLib.Variant("s", start_token)}
            try:
                start_res = _portal_call(
                    bus,
                    SCREENCAST_IFACE,
                    "Start",
                    GLib.Variant("(osa{sv})", (session_handle, parent_window, start_opts)),
                    start_token,
                    timeout_seconds=90,
                )
            except PortalError:
                if saved_token:
                    _clear_restore_token()
                raise

            new_token = start_res.get("restore_token")
            if self._persist_token and isinstance(new_token, str) and new_token.strip():
                _save_restore_token(new_token)

            streams = start_res.get("streams") or []
            if not streams:
                raise PortalError("Portal ScreenCast Start returned no video streams")

            node_id, stream_props = streams[0]
            self._node_id = int(node_id)
            if isinstance(stream_props, dict) and "size" in stream_props:
                size_val = stream_props["size"]
                if isinstance(size_val, (tuple, list)) and len(size_val) == 2:
                    self._expected_size = (int(size_val[0]), int(size_val[1]))

            # 4. OpenPipeWireRemote -> Unix FD
            ret, out_fd_list = bus.call_with_unix_fd_list_sync(
                PORTAL_BUS_NAME,
                PORTAL_OBJ_PATH,
                SCREENCAST_IFACE,
                "OpenPipeWireRemote",
                GLib.Variant("(oa{sv})", (session_handle, {})),
                GLib.VariantType("(h)"),
                Gio.DBusCallFlags.NONE,
                -1,
                None,
                None,
            )
            if out_fd_list is None:
                raise PortalError("OpenPipeWireRemote returned no file descriptor list")
            fd_index = ret.unpack()[0]
            raw_fd = out_fd_list.get(fd_index)
            self._pw_fd = raw_fd

            # 5. Start GStreamer pipeline keeping only the freshest RGBx frame.
            # RGBx is 4-byte aligned on every width and avoids GstVideo.VideoInfo
            # stride introspection (which triggers heap corruption on Python 3.14).
            pipeline_desc = (
                f"pipewiresrc fd={raw_fd} path={self._node_id} do-timestamp=true "
                "! videoconvert "
                "! video/x-raw,format=RGBx "
                "! appsink name=sink emit-signals=false max-buffers=1 drop=true sync=false"
            )
            pipeline = Gst.parse_launch(pipeline_desc)
            appsink = pipeline.get_by_name("sink")
            if appsink is None:
                raise PortalError("Failed to create GStreamer appsink")

            state_ret = pipeline.set_state(Gst.State.PLAYING)
            if state_ret == Gst.StateChangeReturn.FAILURE:
                raise PortalError("Failed to start PipeWire GStreamer pipeline")

            self._pipeline = pipeline
            self._appsink = appsink
        except Exception:
            self.close()
            raise

    def grab_frame(self, timeout_seconds: float = 5.0) -> Image.Image:
        """Pull the freshest frame from the PipeWire stream as an RGB `PIL.Image`."""
        if not self.is_active:
            self.start()

        deadline = time.monotonic() + timeout_seconds
        sample = None
        while time.monotonic() < deadline:
            remaining_ns = max(50_000_000, int((deadline - time.monotonic()) * 1e9))
            wait_ns = min(500_000_000, remaining_ns)
            sample = self._appsink.emit("try-pull-sample", wait_ns)
            if sample is not None:
                break

        if sample is None:
            raise PortalError(
                f"Timed out waiting for a PipeWire video frame after {timeout_seconds:.1f}s"
            )

        caps = sample.get_caps()
        buf = sample.get_buffer()
        if caps is None or buf is None or caps.get_size() == 0:
            raise PortalError("PipeWire sample missing caps or buffer")

        struct = caps.get_structure(0)
        ok_w, width = struct.get_int("width")
        ok_h, height = struct.get_int("height")
        if not ok_w or not ok_h or width <= 0 or height <= 0:
            raise PortalError(f"Invalid PipeWire video dimensions: width={width}, height={height}")

        buf_size = buf.get_size()
        if buf_size < width * height * 4:
            raise PortalError(
                f"PipeWire buffer smaller than expected RGBx frame: {buf_size} < {width * height * 4}"
            )

        raw = buf.extract_dup(0, buf_size)
        stride = len(raw) // height
        if stride < width * 4:
            raise PortalError(f"Invalid PipeWire row stride: {stride} < {width * 4}")

        return Image.frombytes(
            "RGB",
            (width, height),
            raw,
            "raw",
            "RGBX",
            stride,
            1,
        ).copy()

    def close(self) -> None:
        """Stop the GStreamer pipeline and close the portal session."""
        if self._pipeline is not None:
            try:
                from gi.repository import Gst

                self._pipeline.set_state(Gst.State.NULL)
            except Exception:
                pass
            self._pipeline = None
            self._appsink = None

        if self._pw_fd is not None:
            try:
                os.close(self._pw_fd)
            except OSError:
                pass
            self._pw_fd = None

        if self._bus is not None and self._session_handle is not None:
            try:
                from gi.repository import Gio

                self._bus.call_sync(
                    PORTAL_BUS_NAME,
                    self._session_handle,
                    SESSION_IFACE,
                    "Close",
                    None,
                    None,
                    Gio.DBusCallFlags.NONE,
                    2000,
                    None,
                )
            except Exception:
                pass
            self._session_handle = None


def capture_portal_screenshot(
    *,
    interactive: bool = False,
    parent_window: str = "",
    timeout_seconds: Optional[int] = None,
) -> Image.Image:
    """Capture a one-shot full-screen image via `org.freedesktop.portal.Screenshot`."""
    from gi.repository import Gio, GLib

    bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
    token = _make_token("mcq_shot")
    options = {
        "handle_token": GLib.Variant("s", token),
        "interactive": GLib.Variant("b", interactive),
    }
    timeout = config.CAPTURE_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
    results = _portal_call(
        bus,
        SCREENSHOT_IFACE,
        "Screenshot",
        GLib.Variant("(sa{sv})", (parent_window, options)),
        token,
        timeout_seconds=timeout,
    )
    uri = results.get("uri", "")
    if not isinstance(uri, str) or not uri.startswith("file://"):
        raise PortalError(f"Portal Screenshot returned unexpected uri: {uri!r}")

    file_path = Path(urllib.parse.unquote(urllib.parse.urlparse(uri).path))
    try:
        with Image.open(file_path) as img:
            return img.convert("RGB").copy()
    finally:
        # Remove temporary screenshot file created by the portal
        try:
            if file_path.exists() and str(file_path).startswith(("/tmp/", str(Path.home() / "Pictures"))):
                if "Screenshot" in file_path.name or file_path.parent.name == "tmp":
                    file_path.unlink()
        except OSError:
            pass
