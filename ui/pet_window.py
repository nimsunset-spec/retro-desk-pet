"""Transparent, draggable desktop pet and system-tray controls."""

from __future__ import annotations

import math
import random
import sys
import time
from pathlib import Path

from PyQt6.QtCore import (
    QAbstractAnimation,
    QEasingCurve,
    QPoint,
    QPropertyAnimation,
    QSequentialAnimationGroup,
    Qt,
    QTimer,
    pyqtSignal,
)
from PyQt6.QtGui import QAction, QColor, QCursor, QFont, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QLabel,
    QMenu,
    QHBoxLayout,
    QWidget,
)

from core.autostart import is_autostart_enabled
from core.resources import resource_path

SPRITE_DIR = resource_path("assets", "sprites")
PET_STATES = {"idle", "happy", "sleepy", "hungry", "sassy"}


class AnimatedSprite(QLabel):
    """Draw the current pixel sprite with a low-cost state-specific motion."""

    _HEART_PIXELS = frozenset(
        {(x, y) for y, row in enumerate(
            (
                "  ##    ##   ",
                " ####  ####  ",
                "##############",
                "##############",
                "##############",
                " ############ ",
                "  ##########  ",
                "   ########   ",
                "    ######    ",
                "     ####     ",
                "      ##      ",
            )
        ) for x, pixel in enumerate(row) if pixel == "#"}
    )
    _ALERT_PIXELS = frozenset(
        {(6, y) for y in range(1, 9)}
        | {(7, y) for y in range(1, 9)}
        | {(6, 11), (7, 11), (6, 12), (7, 12)}
    )
    _ANGER_PIXELS = frozenset(
        {
            (3, 1), (4, 1), (5, 2), (6, 3), (6, 4),
            (10, 1), (9, 1), (8, 2), (7, 3), (7, 4),
            (3, 12), (4, 12), (5, 11), (6, 10), (6, 9),
            (10, 12), (9, 12), (8, 11), (7, 10), (7, 9),
        }
    )
    _SLEEP_PIXELS = frozenset(
        {
            (1, 5), (2, 5), (3, 5), (4, 5),
            (3, 6), (2, 7), (1, 8), (0, 9),
            (1, 9), (2, 9), (3, 9), (4, 9),
            (7, 0), (8, 0), (9, 0), (10, 0), (11, 0), (12, 0),
            (11, 1), (10, 2), (9, 3), (8, 4), (7, 5),
            (8, 6), (9, 7), (10, 8), (11, 8), (12, 8),
        }
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setStyleSheet("background: transparent;")
        self._state = "idle"
        self._mood = "bored"
        self._phase = 0.0
        self._activity = "idle_desktop"
        self._music_playing = False
        self._sleepy_idle = False
        self._stress_warning = False
        self._chill_mode = False
        self._startled = False
        self._landing_until = 0.0
        self._dodge_until = 0.0
        self._head_rub_until = 0.0
        self._snack_started_at = 0.0
        self._snack_catch_until = 0.0
        self._last_cursor_position = QCursor.pos()
        self._last_interaction_at = time.monotonic()
        self._next_micro_prop_at = self._last_interaction_at + 180.0
        self._micro_prop = ""
        self._micro_prop_until = 0.0
        self._frame_timer = QTimer(self)
        self._frame_timer.setInterval(100)
        self._frame_timer.timeout.connect(self._advance_frame)
        self._micro_prop_timer = QTimer(self)
        self._micro_prop_timer.setInterval(1000)
        self._micro_prop_timer.timeout.connect(self._update_micro_prop)

    def set_state(self, state: str, pixmap: QPixmap) -> None:
        self._state = state
        self.setPixmap(pixmap)
        self.update()

    def set_mood(self, mood: str) -> None:
        self._mood = mood
        self.update()

    def set_context(
        self,
        activity: str,
        music_playing: bool,
        sleepy_idle: bool,
        stress_warning: bool,
        chill_mode: bool = False,
    ) -> None:
        self._activity = activity
        self._music_playing = music_playing
        self._sleepy_idle = sleepy_idle
        self._stress_warning = stress_warning
        self._chill_mode = chill_mode
        if not chill_mode:
            self._micro_prop = ""
        self.update()

    def start_head_rub(self) -> None:
        self._head_rub_until = time.monotonic() + 1.4
        self._landing_until = time.monotonic() + 0.35
        self.update()

    def start_snack_animation(self) -> None:
        self._snack_started_at = time.monotonic()
        self._snack_catch_until = 0.0
        self.update()

    def _update_micro_prop(self) -> None:
        now = time.monotonic()
        cursor = QCursor.pos()
        if cursor != self._last_cursor_position:
            self._last_cursor_position = cursor
            self._last_interaction_at = now
            self._micro_prop = ""
            self._next_micro_prop_at = now + 180.0
        if not self._chill_mode:
            self._micro_prop = ""
            return
        if self._micro_prop and now >= self._micro_prop_until:
            self._micro_prop = ""
        if (
            not self._micro_prop
            and now >= self._next_micro_prop_at
            and now - self._last_interaction_at >= 180.0
        ):
            self._micro_prop = random.choice(("tea", "book"))
            self._micro_prop_until = now + 6.0
            self._next_micro_prop_at = now + random.uniform(180.0, 360.0)
        if self._micro_prop:
            self.update()

    def pop_alert(self, duration_ms: int = 550) -> None:
        self._startled = True
        QTimer.singleShot(duration_ms, self._clear_alert)
        self.update()

    def land(self) -> None:
        self._landing_until = time.monotonic() + 0.24
        self.update()

    def dodge(self) -> None:
        self._dodge_until = time.monotonic() + 0.55
        self.update()

    def wake(self) -> None:
        self._sleepy_idle = False
        self.pop_alert(400)

    def _clear_alert(self) -> None:
        self._startled = False
        self.update()

    @staticmethod
    def _draw_pixel_icon(
        painter: QPainter,
        x: int,
        y: int,
        pixels: frozenset[tuple[int, int]],
        color: str,
    ) -> None:
        outline = {
            (pixel_x + dx, pixel_y + dy)
            for pixel_x, pixel_y in pixels
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            if (pixel_x + dx, pixel_y + dy) not in pixels
        }
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#1b1b1b"))
        for pixel_x, pixel_y in outline:
            painter.drawRect(x + pixel_x, y + pixel_y, 1, 1)
        painter.setBrush(QColor(color))
        for pixel_x, pixel_y in pixels:
            painter.drawRect(x + pixel_x, y + pixel_y, 1, 1)

    def _advance_frame(self) -> None:
        self._phase = (self._phase + 0.18) % (2 * math.pi)
        now = time.monotonic()
        if self._landing_until and time.monotonic() >= self._landing_until:
            self._landing_until = 0.0
        if self._dodge_until and time.monotonic() >= self._dodge_until:
            self._dodge_until = 0.0
        if self._snack_started_at and now - self._snack_started_at >= 0.78:
            self._snack_started_at = 0.0
            self._snack_catch_until = now + 0.35
            self._landing_until = self._snack_catch_until
        self.update()

    def paintEvent(self, event: object) -> None:
        pixmap = self.pixmap()
        if pixmap.isNull():
            return

        phase = self._phase
        y_offset = 0.0
        angle = 0.0
        scale = 0.92
        scale_x = scale
        scale_y = scale
        if self._state == "happy":
            y_offset = -abs(math.sin(phase * 2.0)) * 3.0
            angle = math.sin(phase * 2.0) * 2.5
            scale += abs(math.sin(phase * 2.0)) * 0.035
        elif self._state == "sleepy":
            y_offset = math.sin(phase * 0.45) * 1.0
            scale += math.sin(phase * 0.45) * 0.018
        elif self._state == "hungry":
            angle = math.sin(phase * 2.8) * 2.0
            y_offset = abs(math.sin(phase * 2.8)) * 0.8
        elif self._state == "sassy":
            angle = math.sin(phase * 0.8) * 3.0
            y_offset = math.sin(phase * 1.6) * 1.0
        else:
            y_offset = math.sin(phase) * 1.2
            scale += math.sin(phase * 0.7) * 0.012
        if self._mood == "flustered":
            y_offset -= abs(math.sin(phase * 1.8)) * 1.4
            angle += math.sin(phase * 5.0) * 2.2
        elif self._mood in {"annoyed", "smug"}:
            angle += math.sin(phase * 1.2) * 1.5
        elif self._mood in {"secretly_caring", "sleepy"}:
            scale += math.sin(phase * 0.55) * 0.01
        if self._head_rub_until > time.monotonic() or self._snack_catch_until > time.monotonic():
            scale_x += 0.07
            scale_y -= 0.09

        if self._music_playing:
            pulse = math.sin(phase * 2.0)
            scale_x = scale + pulse * 0.035
            scale_y = scale - pulse * 0.045
            y_offset -= max(0.0, pulse) * 2.5
        elif self._sleepy_idle:
            breath = math.sin(phase * 0.45)
            scale_x = scale + 0.045 + breath * 0.012
            scale_y = scale - 0.055 + breath * 0.008
            y_offset += 1.0

        if self._startled:
            scale_x += 0.025
            scale_y += 0.08
            y_offset -= 7.0
        if self._landing_until:
            remaining = max(0.0, self._landing_until - time.monotonic()) / 0.24
            squish = math.sin((1.0 - remaining) * math.pi)
            scale_x += 0.065 * squish
            scale_y -= 0.085 * squish
        if self._dodge_until:
            angle += math.sin(phase * 2.8) * 5.0

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        painter.translate(self.width() / 2.0, self.height() * 0.58 + y_offset)
        painter.rotate(angle)
        painter.scale(scale_x, scale_y)
        painter.drawPixmap(-pixmap.width() // 2, -pixmap.height() // 2, pixmap)
        painter.resetTransform()
        cursor = self.mapFromGlobal(QCursor.pos())
        if self._chill_mode and self.rect().contains(cursor):
            gaze = max(-1, min(1, round((cursor.x() - self.width() / 2) / 18)))
            if self._mood in {"annoyed", "judging", "hungry_cranky"}:
                gaze *= -1
            pupil_color = QColor("#fff6d8")
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(pupil_color)
            painter.drawRect(22 + gaze, 29, 2, 2)
            painter.drawRect(42 + gaze, 29, 2, 2)
        if self._music_playing:
            bob = int((phase * 7) % 8)
            painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, False)
            painter.setFont(QFont("Consolas", 11, QFont.Weight.Bold))
            painter.setPen(QColor("#ad4b9b"))
            painter.drawText(7, max(12, 20 - bob), "♪")
            painter.drawText(48, max(10, 15 - (bob + 3) % 8), "♪")
        if self._sleepy_idle:
            lift = int((phase * 5) % 12)
            self._draw_pixel_icon(
                painter,
                42,
                max(4, 12 - lift),
                self._SLEEP_PIXELS,
                "#d9f3ff",
            )
        if self._mood in {"annoyed", "judging"}:
            self._draw_pixel_icon(
                painter,
                43,
                3,
                self._ANGER_PIXELS,
                "#d6293e",
            )
        if self._mood in {"flustered", "secretly_caring"}:
            lift = int((phase * 6) % 12)
            self._draw_pixel_icon(
                painter,
                4,
                max(2, 14 - lift),
                self._HEART_PIXELS,
                "#ff78a6",
            )
        if self._head_rub_until > time.monotonic():
            lift = int((time.monotonic() * 14) % 12)
            self._draw_pixel_icon(painter, 3, max(2, 19 - lift), self._HEART_PIXELS, "#ff78a6")
            self._draw_pixel_icon(painter, 48, max(4, 17 - (lift + 5) % 12), self._HEART_PIXELS, "#ff78a6")
        if self._snack_started_at:
            progress = min(1.0, (time.monotonic() - self._snack_started_at) / 0.78)
            snack_y = int(-18 + progress * 50)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#e5484d"))
            painter.drawRect(29, snack_y + 3, 7, 7)
            painter.drawRect(27, snack_y + 5, 11, 4)
            painter.setBrush(QColor("#46a96c"))
            painter.drawRect(30, snack_y + 1, 2, 3)
            painter.drawRect(34, snack_y + 1, 2, 3)
            painter.setBrush(QColor("#fff6d8"))
            painter.drawRect(31, snack_y + 5, 1, 1)
            painter.drawRect(34, snack_y + 7, 1, 1)
        if self._micro_prop == "tea":
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#fff6d8"))
            painter.drawRect(50, 42, 8, 6)
            painter.setBrush(QColor("#ad4b9b"))
            painter.drawRect(51, 43, 6, 3)
            painter.drawRect(58, 43, 2, 3)
            painter.setBrush(QColor("#8c5a3c"))
            painter.drawRect(52, 48, 6, 1)
        elif self._micro_prop == "book":
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#e77f55"))
            painter.drawRect(49, 41, 10, 8)
            painter.setBrush(QColor("#fff6d8"))
            painter.drawRect(50, 42, 4, 6)
            painter.drawRect(55, 42, 3, 6)
        if self._startled:
            self._draw_pixel_icon(
                painter,
                25,
                1,
                self._ALERT_PIXELS,
                "#ffd43b",
            )
            painter.setBrush(QColor("#fff8d6"))
            painter.drawRect(31, 4, 2, 5)
            painter.drawRect(31, 12, 2, 1)
        if self._stress_warning:
            pulse = int((math.sin(phase * 2.0) + 1.0) * 1.5)
            painter.setPen(QColor("#a83232"))
            painter.setBrush(QColor("#ffe07a"))
            painter.drawRect(25 - pulse // 2, 2 - pulse // 2, 15 + pulse, 13 + pulse)
            painter.setPen(QColor("#8c2626"))
            painter.drawText(27 - pulse // 2, 13, "[!]")
        painter.end()


class PetWindow(QWidget):
    """Always-on-top frameless sprite with care and tray menus."""

    PERCH_SETTLE_MILLISECONDS = 2500
    PERCH_GLIDE_MILLISECONDS = 500
    PERCH_TARGET_DEADBAND = 25

    clicked = pyqtSignal()
    double_clicked = pyqtSignal()
    position_changed = pyqtSignal()
    action_requested = pyqtSignal(str)
    autostart_requested = pyqtSignal(bool)
    mode_toggle_requested = pyqtSignal()
    perching_requested = pyqtSignal(bool)
    dragged = pyqtSignal()
    dodge_requested = pyqtSignal()
    goal_requested = pyqtSignal()
    recap_requested = pyqtSignal()
    reset_position_requested = pyqtSignal()
    custom_lines_requested = pyqtSignal()
    sound_effects_requested = pyqtSignal(bool)
    ghost_mode_requested = pyqtSignal(bool)
    MOOD_STATES = {
        "annoyed": "sassy",
        "flustered": "happy",
        "judging": "sassy",
        "secretly_caring": "sleepy",
        "bored": "idle",
        "smug": "sassy",
        "sleepy": "sleepy",
        "hungry_cranky": "hungry",
    }

    def __init__(self, pet_name: str = "Pixel") -> None:
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        super().__init__(None, flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setWindowTitle(f"{pet_name} - Retro Desktop Pet")
        self._drag_offset: QPoint | None = None
        self._press_position: QPoint | None = None
        self._dragged = False
        self.setMouseTracking(True)
        self._rub_last_x: int | None = None
        self._rub_direction = 0
        self._rub_reversals = 0
        self._rub_started_at = 0.0
        self._last_head_rub_at = 0.0
        self._mood = "bored"
        self._ghost_mode_enabled = True
        self._fullscreen_active = False
        self._opacity_target = 1.0
        self._sprite_pixmaps = self._load_sprites()

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.sprite = AnimatedSprite(self)
        self.sprite.setFixedSize(64, 64)
        self.sprite.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.focus_status = QLabel(self)
        self.focus_status.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents,
            True,
        )
        self.focus_status.setStyleSheet(
            "color: #26334a; background: rgba(255, 246, 216, 225); "
            "font-family: Consolas, monospace; font-size: 9px; "
            "padding: 4px 6px; border: 1px solid #26334a;"
        )
        self.focus_status.hide()
        layout.addWidget(self.sprite, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.focus_status)
        self.setFixedSize(64, 64)

        self.name_label = QLabel(pet_name, self)
        self.name_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.name_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.name_label.setStyleSheet(
            "color: #fff6d8; background: rgba(38, 51, 74, 190); "
            "font-family: Consolas, monospace; font-size: 10px; font-weight: bold; "
            "padding: 2px 5px;"
        )
        self.name_label.hide()

        self._tray_menu: QMenu | None = None
        self._autostart_action: QAction | None = None
        self._mode_action: QAction | None = None
        self._perching_action: QAction | None = None
        self._sound_effects_action: QAction | None = None
        self._ghost_mode_action: QAction | None = None
        self._opacity_animation = QPropertyAnimation(self, b"windowOpacity", self)
        self._opacity_animation.setDuration(300)
        self._opacity_animation.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self._perching_enabled = False
        self._recent_pokes: list[float] = []
        self._pending_perch_position: QPoint | None = None
        self._active_perch_position: QPoint | None = None
        self._position_animation = QPropertyAnimation(self, b"pos", self)
        self._position_animation.setDuration(self.PERCH_GLIDE_MILLISECONDS)
        self._position_animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._position_animation.finished.connect(self.sprite.land)
        self._position_animation.finished.connect(self.position_changed.emit)
        self._perch_settle_timer = QTimer(self)
        self._perch_settle_timer.setSingleShot(True)
        self._perch_settle_timer.setInterval(self.PERCH_SETTLE_MILLISECONDS)
        self._perch_settle_timer.timeout.connect(self._apply_pending_perch)
        self._dodge_animation = QSequentialAnimationGroup(self)
        self._dodge_animation.finished.connect(self.sprite.land)
        self._dodge_animation.finished.connect(self.position_changed.emit)
        self._goal_text = ""
        self.set_state("idle")
        self._create_tray_icon()

    def set_name(self, name: str) -> None:
        self.name_label.setText(name)
        self.setWindowTitle(f"{name} - Retro Desktop Pet")

    def set_state(self, state: str) -> None:
        if state not in PET_STATES:
            raise ValueError(f"Unknown pet sprite state: {state}")
        self.sprite.set_state(state, self._sprite_pixmaps[state])

    @staticmethod
    def _load_sprites() -> dict[str, QPixmap]:
        pixmaps: dict[str, QPixmap] = {}
        for state in PET_STATES:
            sprite_path = SPRITE_DIR / f"{state}.png"
            if not sprite_path.is_file():
                raise FileNotFoundError(f"Pet sprite does not exist: {sprite_path}")
            pixmap = QPixmap(str(sprite_path))
            if pixmap.isNull():
                raise OSError(f"Could not load pet sprite: {sprite_path}")
            pixmaps[state] = pixmap
        return pixmaps

    def set_mood(self, mood: str) -> None:
        if mood not in self.MOOD_STATES:
            raise ValueError(f"Unknown pet mood: {mood}")
        self._mood = mood
        self.sprite.set_mood(mood)
        self.set_state(self.MOOD_STATES[mood])

    def set_animation_context(
        self,
        activity: str,
        music_playing: bool,
        sleepy_idle: bool,
        stress_warning: bool,
        chill_mode: bool = False,
    ) -> None:
        self.sprite.set_context(
            activity,
            music_playing,
            sleepy_idle,
            stress_warning,
            chill_mode,
        )

    @property
    def perching_enabled(self) -> bool:
        return self._perching_enabled

    def set_perching_enabled(self, enabled: bool) -> None:
        self._perching_enabled = bool(enabled)
        if not self._perching_enabled:
            self._perch_settle_timer.stop()
            self._pending_perch_position = None
            self._active_perch_position = None
            self._position_animation.stop()
        if self._perching_action is not None:
            previous = self._perching_action.blockSignals(True)
            self._perching_action.setChecked(self._perching_enabled)
            self._perching_action.blockSignals(previous)

    def wake(self) -> None:
        self.sprite.wake()

    def ensure_on_screen(self) -> None:
        clamped = self._clamp_position(self.pos())
        if clamped != self.pos():
            self._perch_settle_timer.stop()
            self._pending_perch_position = None
            self._active_perch_position = clamped
            self.move(clamped)
            self.position_changed.emit()

    def reset_position(self) -> None:
        self._perch_settle_timer.stop()
        self._pending_perch_position = None
        self._active_perch_position = None
        self._position_animation.stop()
        self.move(self._clamp_position(QPoint(40, 100)))
        self.position_changed.emit()

    def _record_click(self) -> None:
        now = time.monotonic()
        self._recent_pokes = [
            stamp for stamp in self._recent_pokes
            if now - stamp <= 2.5
        ]
        self._recent_pokes.append(now)
        if (
            len(self._recent_pokes) >= 3
            and self._mood in {"annoyed", "judging", "flustered", "secretly_caring"}
        ):
            self._recent_pokes.clear()
            self.dodge_requested.emit()

    def glide_to(self, position: QPoint) -> None:
        """Settle on a stable perch before making a slow, small-jitter-free glide."""
        target = self._clamp_position(position)
        if (
            self._pending_perch_position is not None
            and self._within_perch_deadband(self.pos(), target)
        ):
            self._pending_perch_position = None
            self._perch_settle_timer.stop()
            return
        reference = (
            self._pending_perch_position
            or self._active_perch_position
            or self.pos()
        )
        if self._within_perch_deadband(reference, target):
            return
        if target == self._pending_perch_position:
            return
        self._position_animation.stop()
        self._perch_settle_timer.stop()
        self._active_perch_position = None
        self._pending_perch_position = target
        self._perch_settle_timer.start(self.PERCH_SETTLE_MILLISECONDS)

    @classmethod
    def _within_perch_deadband(cls, first: QPoint, second: QPoint) -> bool:
        dx = first.x() - second.x()
        dy = first.y() - second.y()
        return dx * dx + dy * dy < cls.PERCH_TARGET_DEADBAND ** 2

    def _apply_pending_perch(self) -> None:
        target = self._pending_perch_position
        self._pending_perch_position = None
        if target is None or not self._perching_enabled:
            return
        if self._within_perch_deadband(self.pos(), target):
            return
        self._active_perch_position = target
        self._position_animation.setStartValue(self.pos())
        self._position_animation.setEndValue(target)
        self._position_animation.start()

    def _clamp_position(self, position: QPoint) -> QPoint:
        screen = QApplication.screenAt(position + self.rect().center())
        if screen is None:
            screen = QApplication.primaryScreen()
        if screen is None:
            return position
        available = screen.availableGeometry()
        max_x = max(available.left(), available.right() - self.width() + 1)
        max_y = max(available.top(), available.bottom() - self.height() + 1)
        return QPoint(
            min(max(position.x(), available.left()), max_x),
            min(max(position.y(), available.top()), max_y),
        )

    def dodge_bounce(self) -> None:
        if self._dodge_animation.state() == QAbstractAnimation.State.Running:
            return
        self._dodge_animation.clear()
        start = self.pos()
        screen = QApplication.screenAt(start + self.rect().center())
        if screen is None:
            screen = QApplication.primaryScreen()
        center_x = screen.availableGeometry().center().x() if screen else start.x()
        direction = -1 if start.x() > center_x else 1
        hop = self._clamp_position(start + QPoint(direction * 20, -17))
        land = self._clamp_position(start + QPoint(direction * 25, 0))
        for origin, target, duration, easing in (
            (start, hop, 170, QEasingCurve.Type.OutQuad),
            (hop, land, 190, QEasingCurve.Type.InQuad),
        ):
            animation = QPropertyAnimation(self, b"pos", self._dodge_animation)
            animation.setDuration(duration)
            animation.setStartValue(origin)
            animation.setEndValue(target)
            animation.setEasingCurve(easing)
            self._dodge_animation.addAnimation(animation)
        self.sprite.dodge()
        self._dodge_animation.start()

    def _create_tray_icon(self) -> None:
        self._tray_menu = self._build_context_menu()

    def _build_context_menu(self) -> QMenu:
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background: #fff6d8; color: #26334a; "
            "font-family: Consolas, monospace; border: 2px solid #26334a; }"
            "QMenu::item:selected { background: #ffd166; }"
        )
        feed = QAction("Feed", menu)
        pet = QAction("Pet", menu)
        mode = QAction("Switch to Work Mode (25m)", menu)
        goal = QAction("Set Current Goal...", menu)
        recap = QAction("Today's Recap & Stats", menu)
        edit_custom_lines = QAction("Edit Custom Lines...", menu)
        edit_custom_lines.triggered.connect(self.custom_lines_requested.emit)
        sound_effects = QAction("Sound Effects", menu)
        sound_effects.setCheckable(True)
        sound_effects.setChecked(True)
        sound_effects.toggled.connect(self.sound_effects_requested.emit)
        self._sound_effects_action = sound_effects
        ghost_mode = QAction("Ghost Mode (Full-Screen Stealth)", menu)
        ghost_mode.setCheckable(True)
        ghost_mode.setChecked(self._ghost_mode_enabled)
        ghost_mode.toggled.connect(self.ghost_mode_requested.emit)
        self._ghost_mode_action = ghost_mode
        autostart = QAction("Start with Windows", menu)
        autostart.setCheckable(True)
        try:
            autostart.setChecked(is_autostart_enabled())
        except OSError as error:
            print(
                f"[PET-DEBUG] Could not read Windows startup setting: {error}",
                file=sys.stderr,
                flush=True,
            )
            autostart.setChecked(False)
        autostart.toggled.connect(self.autostart_requested.emit)
        self._autostart_action = autostart
        perching = QAction("Perch on Active Window", menu)
        perching.setCheckable(True)
        perching.setChecked(self._perching_enabled)
        perching.toggled.connect(self.perching_requested.emit)
        self._perching_action = perching
        reset_position = QAction("Reset Position", menu)
        reset_position.triggered.connect(self.reset_position_requested.emit)
        quit_action = QAction("Quit", menu)
        feed.triggered.connect(lambda checked=False: self.action_requested.emit("feed"))
        pet.triggered.connect(lambda checked=False: self.action_requested.emit("pet"))
        mode.triggered.connect(self.mode_toggle_requested.emit)
        goal.triggered.connect(self._request_goal)
        recap.triggered.connect(self.recap_requested.emit)
        quit_action.triggered.connect(QApplication.instance().quit)
        menu.addAction(feed)
        menu.addAction(pet)
        menu.addAction(mode)
        menu.addAction(goal)
        menu.addAction(recap)
        settings = menu.addMenu("Settings")
        settings.addAction(perching)
        settings.addAction(autostart)
        settings.addAction(reset_position)
        settings.addAction(edit_custom_lines)
        settings.addAction(sound_effects)
        settings.addAction(ghost_mode)
        menu.addSeparator()
        menu.addAction(quit_action)
        self._mode_action = mode
        return menu

    def set_sound_effects_enabled(self, enabled: bool) -> None:
        if self._sound_effects_action is not None:
            self._sound_effects_action.setChecked(bool(enabled))

    def set_ghost_mode_enabled(self, enabled: bool) -> None:
        self._ghost_mode_enabled = bool(enabled)
        if self._ghost_mode_action is not None:
            previous = self._ghost_mode_action.blockSignals(True)
            self._ghost_mode_action.setChecked(self._ghost_mode_enabled)
            self._ghost_mode_action.blockSignals(previous)
        self.set_fullscreen_stealth(self._fullscreen_active)

    def set_fullscreen_stealth(self, active: bool) -> None:
        self._fullscreen_active = bool(active)
        target_opacity = (
            0.25 if self._ghost_mode_enabled and self._fullscreen_active else 1.0
        )
        if target_opacity == self._opacity_target:
            return
        self._opacity_target = target_opacity
        self._opacity_animation.stop()
        self._opacity_animation.setStartValue(self.windowOpacity())
        self._opacity_animation.setEndValue(target_opacity)
        self._opacity_animation.start()

    def _request_goal(self) -> None:
        self.goal_requested.emit()

    def set_companion_status(
        self,
        mode: str,
        goal: str,
        remaining_seconds: int | None,
    ) -> None:
        """Update the single-line focus status and mode action without database access."""
        self._goal_text = goal
        if mode == "work":
            if remaining_seconds is None:
                mode_label = "Switch to Chill Mode (open-ended)"
                timer_label = "open-ended"
            else:
                minutes = max(0, (remaining_seconds + 59) // 60)
                mode_label = f"Switch to Chill Mode ({minutes}m left)"
                timer_label = f"{minutes}m"
        else:
            mode_label = "Switch to Work Mode (25m)"
            timer_label = ""
        if self._mode_action is not None and self._mode_action.text() != mode_label:
            self._mode_action.setText(mode_label)

        if mode == "work" or goal:
            short_goal = " ".join(goal.split())
            if len(short_goal) > 20:
                short_goal = short_goal[:17].rsplit(" ", 1)[0].rstrip() + "..."
            parts = ([timer_label or "WORK"] if mode == "work" else ["GOAL"])
            if short_goal:
                parts.append(short_goal)
            status_text = "  |  ".join(parts)
            status_text = self.focus_status.fontMetrics().elidedText(
                status_text,
                Qt.TextElideMode.ElideRight,
                270,
            )
            if self.focus_status.text() != status_text:
                self.focus_status.setText(status_text)
                self.focus_status.adjustSize()
            status_width = 280
            if self.focus_status.width() != status_width:
                self.focus_status.setFixedWidth(status_width)
            self.focus_status.show()
            target_size = 68 + status_width, 64
            if (self.width(), self.height()) != target_size:
                self.setFixedSize(*target_size)
        else:
            self.focus_status.hide()
            if (self.width(), self.height()) != (64, 64):
                self.setFixedSize(64, 64)

    def set_autostart_enabled(self, enabled: bool) -> None:
        """Synchronize the checkable startup action without emitting a toggle."""
        if self._autostart_action is None:
            return
        previous_block_state = self._autostart_action.blockSignals(True)
        try:
            self._autostart_action.setChecked(enabled)
        finally:
            self._autostart_action.blockSignals(previous_block_state)

    def contextMenuEvent(self, event: object) -> None:
        if self._tray_menu is not None:
            self._tray_menu.exec(QCursor.pos())
        event.accept()

    def mousePressEvent(self, event: object) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._press_position = event.globalPosition().toPoint()
            self._drag_offset = self._press_position - self.frameGeometry().topLeft()
            self._dragged = False
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: object) -> None:
        if (
            self._drag_offset is None
            and event.buttons() == Qt.MouseButton.NoButton
        ):
            self._track_head_rub(event.position().toPoint())
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            current_position = event.globalPosition().toPoint()
            if (
                self._press_position is not None
                and (current_position - self._press_position).manhattanLength()
                >= QApplication.startDragDistance()
            ):
                self._dragged = True
                self._perch_settle_timer.stop()
                self._pending_perch_position = None
                self._active_perch_position = None
                self._position_animation.stop()
            if self._dragged:
                self._position_animation.stop()
                self.move(current_position - self._drag_offset)
                self.position_changed.emit()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def _track_head_rub(self, position: QPoint) -> None:
        head_region = self.sprite.geometry().adjusted(13, 3, -13, -31)
        if not head_region.contains(position):
            self._rub_last_x = None
            self._rub_direction = 0
            self._rub_reversals = 0
            return
        x_position = position.x()
        if self._rub_last_x is None:
            self._rub_last_x = x_position
            self._rub_started_at = time.monotonic()
            return
        delta = x_position - self._rub_last_x
        self._rub_last_x = x_position
        if time.monotonic() - self._rub_started_at > 1.8:
            self._rub_direction = 0
            self._rub_reversals = 0
            self._rub_started_at = time.monotonic()
        direction = 1 if delta >= 2 else -1 if delta <= -2 else 0
        if direction and self._rub_direction and direction != self._rub_direction:
            self._rub_reversals += 1
        if direction:
            self._rub_direction = direction
        if (
            self._rub_reversals >= 2
            and time.monotonic() - self._last_head_rub_at >= 15.0
        ):
            self._last_head_rub_at = time.monotonic()
            self._rub_reversals = 0
            self.sprite.start_head_rub()
            self.action_requested.emit("head_rub")

    def mouseReleaseEvent(self, event: object) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            was_dragged = self._dragged
            if self._press_position is not None and not self._dragged:
                self.clicked.emit()
            self._press_position = None
            self._drag_offset = None
            self._dragged = False
            if was_dragged:
                self.dragged.emit()
                self.move(self._clamp_position(self.pos()))
            else:
                self._record_click()
            event.accept()
            return
        self._drag_offset = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: object) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.double_clicked.emit()
            self._press_position = None
            self._drag_offset = None
            self._dragged = False
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def showEvent(self, event: object) -> None:
        self.sprite._frame_timer.start()
        self.sprite._micro_prop_timer.start()
        super().showEvent(event)

    def hideEvent(self, event: object) -> None:
        self.sprite._frame_timer.stop()
        self.sprite._micro_prop_timer.stop()
        super().hideEvent(event)

    def closeEvent(self, event: object) -> None:
        event.accept()
