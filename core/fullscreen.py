"""Foreground-window full-screen geometry helpers."""

from __future__ import annotations

import ctypes
import logging
import sys
from ctypes import wintypes
from typing import Iterable

LOGGER = logging.getLogger(__name__)

_IGNORED_CLASSES = {
    "progman",
    "workerw",
    "shell_traywnd",
    "notifyiconoverflowwindow",
}
_IGNORED_TITLES = {
    "system tray overflow window",
    "notification center",
    "task switching",
    "jump list",
    "popuphost",
}


def get_monitor_bounds() -> tuple[tuple[int, int, int, int], ...]:
    """Return each physical monitor rectangle; call from a worker thread."""
    if sys.platform != "win32":
        return ()
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        rectangles: list[tuple[int, int, int, int]] = []

        def append_monitor(
            _monitor: int,
            _device_context: int,
            rectangle: ctypes.POINTER(wintypes.RECT),
            _data: int,
        ) -> bool:
            rect = rectangle.contents
            bounds = (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
            if bounds[2] > bounds[0] and bounds[3] > bounds[1]:
                rectangles.append(bounds)
            return True

        callback_type = ctypes.WINFUNCTYPE(
            wintypes.BOOL,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(wintypes.RECT),
            wintypes.LPARAM,
        )
        callback = callback_type(append_monitor)
        user32.EnumDisplayMonitors.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            callback_type,
            wintypes.LPARAM,
        ]
        user32.EnumDisplayMonitors.restype = wintypes.BOOL
        if user32.EnumDisplayMonitors(None, None, callback, 0) and rectangles:
            return tuple(rectangles)
    except (AttributeError, OSError, TypeError, ValueError) as error:
        LOGGER.warning("Could not enumerate Windows monitors: %s", error)
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        width = int(user32.GetSystemMetrics(0))
        height = int(user32.GetSystemMetrics(1))
    except (AttributeError, OSError, TypeError, ValueError) as error:
        LOGGER.error("Could not read Windows display bounds: %s", error)
        return ()
    return ((0, 0, width, height),) if width > 0 and height > 0 else ()


def is_fullscreen_window(
    window_bounds: tuple[int, int, int, int] | None,
    monitor_bounds: Iterable[tuple[int, int, int, int]],
    *,
    title: str = "",
    window_class: str = "",
    process_name: str = "",
    is_pet: bool = False,
    tolerance: int = 2,
) -> bool:
    """Check if a real foreground app covers any monitor, excluding shell UI."""
    if window_bounds is None or is_pet:
        return False
    normalized_title = " ".join(title.casefold().split())
    normalized_class = window_class.casefold()
    normalized_process = process_name.replace("/", "\\").rsplit("\\", 1)[-1].casefold()
    if (
        normalized_class in _IGNORED_CLASSES
        or normalized_title in _IGNORED_TITLES
        or normalized_process == "popuphost.exe"
        or any(marker in normalized_title for marker in _IGNORED_TITLES)
    ):
        return False
    left, top, right, bottom = window_bounds
    if right <= left or bottom <= top:
        return False
    for monitor_left, monitor_top, monitor_right, monitor_bottom in monitor_bounds:
        if (
            left <= monitor_left + tolerance
            and top <= monitor_top + tolerance
            and right >= monitor_right - tolerance
            and bottom >= monitor_bottom - tolerance
        ):
            return True
    return False
