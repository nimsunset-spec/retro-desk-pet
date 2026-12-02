import asyncio
import os
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QEasingCurve, QObject, QPoint
from PyQt6.QtGui import QColor, QPainter, QPixmap
from PyQt6.QtWidgets import QApplication

from core.sensors import SystemMonitor, WindowsNotificationListener
from core.window_tracker import compute_perch_target
from main import PetApp
from ui.pet_window import AnimatedSprite, PetWindow


class PresenceFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.application = QApplication.instance() or QApplication([])

    def test_normalize_rect_rejects_empty_or_inverted_bounds(self) -> None:
        self.assertEqual(
            SystemMonitor._normalize_rect(
                SimpleNamespace(left=10, top=20, right=80, bottom=100)
            ),
            (10, 20, 80, 100),
        )
        self.assertIsNone(
            SystemMonitor._normalize_rect(
                SimpleNamespace(left=10, top=20, right=10, bottom=100)
            )
        )

    def test_sensor_hardware_sample_preserves_cached_window_bounds(self) -> None:
        class StopAfterWait:
            stopped = False

            def is_set(self) -> bool:
                return self.stopped

            def wait(self, _seconds: float) -> None:
                self.last_wait = _seconds
                self.stopped = True

        monitor = SystemMonitor()
        state = SystemMonitor._make_window_state(
            "Visual Studio Code",
            1,
            1,
            "Code.exe",
            False,
            frame_bounds=(100, 120, 900, 700),
            taskbar_bounds=(0, 1000, 1920, 1080),
        )
        monitor._read_active_window = Mock(return_value=state)
        monitor._sample_telemetry = Mock(
            return_value=replace(monitor._empty_snapshot(), activity=state.activity)
        )
        monitor._stop_event = StopAfterWait()

        monitor._run()

        snapshot = monitor.get_snapshot()
        self.assertEqual(snapshot.foreground_bounds, (100, 120, 900, 700))
        self.assertEqual(snapshot.taskbar_bounds, (0, 1000, 1920, 1080))

    def test_active_window_perching_uses_cached_foreground_rect(self) -> None:
        screen = QApplication.primaryScreen()
        self.assertIsNotNone(screen)
        assert screen is not None
        available = screen.availableGeometry()
        bounds = (
            available.left() + 40,
            available.top() + 100,
            available.left() + min(500, available.width() - 10),
            available.top() + min(500, available.height() - 10),
        )
        telemetry = replace(
            SystemMonitor._empty_snapshot(),
            activity="coding",
            foreground_bounds=bounds,
        )
        app = PetApp.__new__(PetApp)
        QObject.__init__(app)
        app._perching_enabled = True
        app._perch_paused = False
        app._last_perch_signature = telemetry.activity_signature
        app.pet_window = Mock()
        app.pet_window.width.return_value = 64
        app.pet_window.height.return_value = 64
        app.pet_window.frameGeometry.return_value.center.return_value = available.center()

        PetApp._update_perching(app, telemetry)

        target = app.pet_window.glide_to.call_args.args[0]
        self.assertIsInstance(target, QPoint)
        self.assertEqual(target.x(), bounds[2] - 220)
        self.assertEqual(target.y(), bounds[1] - 64)

    def test_perching_toggle_and_repeated_poke_dodge(self) -> None:
        pet = PetWindow()
        try:
            self.assertFalse(pet.perching_enabled)
            self.assertFalse(pet._perching_action.isChecked())
            pet.set_perching_enabled(False)
            self.assertFalse(pet.perching_enabled)
            self.assertFalse(pet._perching_action.isChecked())

            dodges: list[bool] = []
            pet.dodge_requested.connect(lambda: dodges.append(True))
            pet.set_mood("annoyed")
            for _ in range(3):
                pet._record_click()
            self.assertEqual(dodges, [True])

            pet.set_animation_context("spotify", True, False, False)
            self.assertTrue(pet.sprite._music_playing)
            pet.set_animation_context("idle_desktop", False, True, True)
            self.assertTrue(pet.sprite._sleepy_idle)
            self.assertTrue(pet.sprite._stress_warning)
            canvas = QPixmap(64, 64)
            painter = QPainter(canvas)
            pet.sprite.render(painter)
            painter.end()
            clamped = pet._clamp_position(QPoint(-10000, -10000))
            available = QApplication.primaryScreen().availableGeometry()
            self.assertGreaterEqual(clamped.x(), available.left())
            self.assertGreaterEqual(clamped.y(), available.top())
        finally:
            pet.close()
            pet.deleteLater()
            self.application.processEvents()

    def test_pixel_reaction_icons_keep_dark_outline_and_distinct_fill(self) -> None:
        canvas = QPixmap(24, 24)
        canvas.fill(QColor("transparent"))
        painter = QPainter(canvas)
        AnimatedSprite._draw_pixel_icon(
            painter,
            3,
            3,
            AnimatedSprite._ALERT_PIXELS,
            "#ffd43b",
        )
        painter.end()

        self.assertEqual(canvas.toImage().pixelColor(9, 4), QColor("#ffd43b"))
        self.assertEqual(canvas.toImage().pixelColor(8, 4), QColor("#1b1b1b"))

    def test_perching_waits_for_stable_target_and_uses_smooth_glide(self) -> None:
        pet = PetWindow()
        try:
            pet.set_perching_enabled(True)
            pet.move(100, 100)
            pet._active_perch_position = pet.pos()
            pet.glide_to(QPoint(120, 100))
            self.assertIsNone(pet._pending_perch_position)
            self.assertFalse(pet._perch_settle_timer.isActive())

            target = QPoint(160, 100)
            pet.glide_to(target)
            self.assertEqual(pet.pos(), QPoint(100, 100))
            self.assertEqual(pet._pending_perch_position, target)
            self.assertEqual(
                pet._perch_settle_timer.interval(),
                PetWindow.PERCH_SETTLE_MILLISECONDS,
            )

            pet.glide_to(QPoint(100, 100))
            self.assertIsNone(pet._pending_perch_position)
            self.assertFalse(pet._perch_settle_timer.isActive())

            pet.glide_to(target)
            pet._apply_pending_perch()
            self.assertEqual(
                pet._position_animation.duration(),
                PetWindow.PERCH_GLIDE_MILLISECONDS,
            )
            self.assertEqual(
                pet._position_animation.easingCurve().type(),
                QEasingCurve.Type.OutCubic,
            )
            self.assertEqual(pet._position_animation.endValue(), target)
        finally:
            pet._perch_settle_timer.stop()
            pet._position_animation.stop()
            pet.close()
            pet.deleteLater()
            self.application.processEvents()

    def test_maximized_window_perching_uses_top_edge_not_taskbar_fallback(self) -> None:
        screen = QApplication.primaryScreen()
        self.assertIsNotNone(screen)
        assert screen is not None
        available = screen.availableGeometry()
        taskbar_top = available.bottom() - 24
        telemetry = replace(
            SystemMonitor._empty_snapshot(),
            activity="coding",
            fullscreen=True,
            foreground_bounds=(
                available.left(),
                available.top(),
                available.right() + 1,
                available.bottom() + 1,
            ),
            taskbar_bounds=(
                available.left(),
                taskbar_top,
                available.right() + 1,
                available.bottom() + 1,
            ),
        )
        app = PetApp.__new__(PetApp)
        QObject.__init__(app)
        app._perching_enabled = True
        app._perch_paused = False
        app._last_perch_signature = telemetry.activity_signature
        app.pet_window = Mock()
        app.pet_window.width.return_value = 64
        app.pet_window.height.return_value = 64
        app.pet_window.frameGeometry.return_value.center.return_value = available.center()

        PetApp._update_perching(app, telemetry)

        target = app.pet_window.glide_to.call_args.args[0]
        self.assertEqual(target.x(), available.right() + 1 - 260)
        self.assertEqual(target.y(), available.top() + 4)

    def test_idle_desktop_perches_at_taskbar_right_and_active_missing_bounds_stay_put(self) -> None:
        screen = QApplication.primaryScreen()
        self.assertIsNotNone(screen)
        assert screen is not None
        geometry = screen.geometry()
        screen_rect = (
            geometry.left(),
            geometry.top(),
            geometry.left() + geometry.width(),
            geometry.top() + geometry.height(),
        )
        taskbar = (
            geometry.left(),
            geometry.bottom() - 24,
            geometry.right() + 1,
            geometry.bottom() + 1,
        )
        self.assertEqual(
            compute_perch_target(
                "idle_desktop",
                None,
                taskbar,
                screen_rect,
                64,
                64,
            ),
            (screen_rect[2] - 180, taskbar[1] - 64),
        )
        self.assertIsNone(
            compute_perch_target(
                "coding",
                None,
                taskbar,
                screen_rect,
                64,
                64,
            )
        )

    def test_denied_notification_access_silently_disables_listener(self) -> None:
        class FakeListener:
            async def request_access_async(self) -> str:
                return "denied"

        listener = FakeListener()
        notification_module = SimpleNamespace(NotificationKinds=object())
        management_module = SimpleNamespace(
            UserNotificationListenerAccessStatus=SimpleNamespace(ALLOWED="allowed"),
            UserNotificationListener=SimpleNamespace(current=listener),
        )
        notification_callback = Mock()
        status_callback = Mock()
        tracker = WindowsNotificationListener(
            notification_callback,
            status_callback=status_callback,
        )
        with patch(
            "core.sensors.importlib.import_module",
            side_effect=(notification_module, management_module),
        ):
            asyncio.run(tracker._listen())

        status_callback.assert_not_called()
        notification_callback.assert_not_called()

    def test_context_menu_groups_settings_and_combines_recap_stats(self) -> None:
        pet = PetWindow()
        try:
            menu = pet._tray_menu
            self.assertIsNotNone(menu)
            self.assertEqual(
                [
                    action.text()
                    for action in menu.actions()
                    if not action.isSeparator()
                ],
                [
                    "Feed",
                    "Pet",
                    "Switch to Work Mode (25m)",
                    "Set Current Goal...",
                    "Today's Recap & Stats",
                    "Settings",
                    "Quit",
                ],
            )
            settings_action = next(
                action for action in menu.actions() if action.text() == "Settings"
            )
            settings = settings_action.menu()
            self.assertEqual(
                [action.text() for action in settings.actions()],
                [
                    "Perch on Active Window",
                    "Start with Windows",
                    "Reset Position",
                    "Edit Custom Lines...",
                    "Sound Effects",
                    "Ghost Mode (Full-Screen Stealth)",
                ],
            )
        finally:
            pet.close()
            pet.deleteLater()
            self.application.processEvents()


if __name__ == "__main__":
    unittest.main()
