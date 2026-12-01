"""Pure geometry helpers for placing the pet beside foreground windows."""

from __future__ import annotations

from typing import TypeAlias

Rect: TypeAlias = tuple[int, int, int, int]


def compute_perch_target(
    activity: str,
    foreground_rect: Rect | None,
    taskbar_rect: Rect | None,
    screen_rect: Rect,
    pet_width: int,
    pet_height: int,
    fullscreen: bool = False,
) -> tuple[int, int] | None:
    """Return a clamped pet position using exclusive right/bottom coordinates."""
    screen_left, screen_top, screen_right, screen_bottom = screen_rect
    max_x = max(screen_left, screen_right - pet_width)
    max_y = max(screen_top, screen_bottom - pet_height)

    if activity == "idle_desktop":
        if taskbar_rect is not None:
            _, taskbar_top, _, _ = taskbar_rect
            x = screen_right - 180
            y = taskbar_top - pet_height
        else:
            x = screen_right - 180
            y = screen_bottom - pet_height
    elif foreground_rect is not None:
        _, window_top, window_right, _ = foreground_rect
        if fullscreen or window_top <= screen_top + pet_height:
            x = window_right - 260
            y = max(screen_top + 4, window_top + 4)
        else:
            x = window_right - 220
            y = window_top - pet_height
    else:
        return None

    return (
        min(max(x, screen_left), max_x),
        min(max(y, screen_top), max_y),
    )
