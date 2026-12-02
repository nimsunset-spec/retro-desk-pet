import os
import unittest
from dataclasses import replace
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from brain.engine import BrainEngine
from core.custom_lines import CustomLines
from core.fullscreen import is_fullscreen_window
from core.sensors import SystemMonitor
from ui.pet_window import PetWindow


class V016MilestoneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.application = QApplication.instance() or QApplication([])

    def test_browser_suffixes_and_dynamic_display_names(self) -> None:
        for browser, executable, display_name in (
            ("Chrome", "chrome.exe", "Chrome"),
            ("Microsoft Edge", "msedge.exe", "Microsoft Edge"),
            ("Brave", "brave.exe", "Brave"),
            ("Firefox", "firefox.exe", "Firefox"),
            ("Zen Browser", "zen.exe", "Zen Browser"),
            ("Helium", "helium.exe", "Helium"),
            ("Thorium", "thorium.exe", "Thorium"),
        ):
            with self.subTest(browser=browser):
                state = SystemMonitor._make_window_state(
                    f"Project notes - {browser}",
                    1,
                    1,
                    executable,
                    False,
                )
                self.assertEqual(state.activity, "browsing")
                self.assertEqual(state.detail, "Project notes")
                self.assertEqual(
                    BrainEngine._display_app(
                        {"activity": "browsing", "process_name": executable}
                    ),
                    display_name,
                )

        unknown_browser = SystemMonitor._make_window_state(
            "Project notes - My Browser",
            1,
            1,
            "unknown.exe",
            False,
        )
        self.assertEqual(unknown_browser.activity, "browsing")
        self.assertEqual(unknown_browser.detail, "Project notes")
        self.assertEqual(
            BrainEngine._display_app(
                {
                    "activity": "browsing",
                    "app_source": unknown_browser.app_source,
                    "process_name": unknown_browser.process_name,
                }
            ),
            "My Browser",
        )
        new_tab = SystemMonitor._make_window_state(
            "New Tab - Helium",
            1,
            1,
            "helium.exe",
            False,
        )
        self.assertEqual((new_tab.activity, new_tab.detail), ("idle_browsing", ""))

    def test_search_and_generic_homepage_classification(self) -> None:
        state = SystemMonitor._make_window_state(
            "chatgpt - Google Search - Helium",
            1,
            1,
            "helium.exe",
            False,
        )
        self.assertEqual(state.activity, "web_search")
        self.assertEqual(state.detail, "chatgpt")

        discord = SystemMonitor._make_window_state(
            "• Discord",
            1,
            1,
            "discord.exe",
            False,
        )
        self.assertEqual(discord.activity, "messaging_call")
        self.assertEqual(discord.detail, "")

        chatgpt_home = SystemMonitor._make_window_state(
            "ChatGPT: Chat - Chrome",
            1,
            1,
            "chrome.exe",
            False,
        )
        self.assertEqual(chatgpt_home.activity, "ai_chat")
        self.assertEqual(chatgpt_home.detail, "")

    def test_ignored_popup_keeps_the_last_valid_activity(self) -> None:
        for title in (
            "System tray overflow window",
            "Notification Center",
            "Task Switching",
            "Jump List",
            "PopupHost",
        ):
            with self.subTest(title=title):
                self.assertTrue(SystemMonitor._is_ignored_os_window(title))
        self.assertTrue(SystemMonitor._is_ignored_os_window("", "PopupHost.exe"))

        class StopAfterWait:
            stopped = False

            def is_set(self) -> bool:
                return self.stopped

            def wait(self, _seconds: float) -> None:
                self.stopped = True

        monitor = SystemMonitor()
        valid = SystemMonitor._make_window_state(
            "main.py - Visual Studio Code",
            12,
            34,
            "Code.exe",
            False,
        )
        initial = replace(
            monitor._empty_snapshot(),
            activity=valid.activity,
            active_window_title=valid.title,
            process_name=valid.process_name,
        )
        popup = SystemMonitor._make_window_state(
            "System tray overflow window",
            99,
            101,
            "explorer.exe",
            False,
        )
        monitor._active_window_state = valid
        monitor._snapshot = initial
        monitor._read_active_window = Mock(return_value=popup)
        monitor._sample_telemetry = Mock(return_value=initial)
        monitor._stop_event = StopAfterWait()

        monitor._run()

        self.assertEqual(monitor._sample_telemetry.call_args.args[0], valid)
        self.assertEqual(monitor.get_snapshot().activity, "coding")

    def test_fullscreen_geometry_ignores_shell_and_pet_windows(self) -> None:
        monitor = (0, 0, 1920, 1080)
        bounds = (0, 0, 1920, 1080)
        self.assertTrue(is_fullscreen_window(bounds, (monitor,), title="Movie"))
        self.assertFalse(
            is_fullscreen_window(
                bounds,
                (monitor,),
                title="System tray overflow window",
            )
        )
        self.assertFalse(is_fullscreen_window(bounds, (monitor,), is_pet=True))
        self.assertFalse(is_fullscreen_window((0, 0, 1910, 1080), (monitor,)))

    def test_ghost_mode_is_enabled_by_default_and_animates_opacity(self) -> None:
        pet = PetWindow()
        try:
            self.assertTrue(pet._ghost_mode_action.isChecked())
            pet.set_fullscreen_stealth(True)
            self.assertEqual(pet._opacity_animation.endValue(), 0.25)
            pet.set_ghost_mode_enabled(False)
            self.assertEqual(pet._opacity_animation.endValue(), 1.0)
        finally:
            pet._opacity_animation.stop()
            pet.close()
            pet.deleteLater()
            self.application.processEvents()

    def test_user_site_category_rules_are_validated_and_applied(self) -> None:
        validated = CustomLines._validate(
            {
                "site_categories": {"Figma": "creative_work"},
            }
        )
        self.assertEqual(validated["site_categories"], {"figma": "creative_work"})
        with self.assertRaises(ValueError):
            CustomLines._validate(
                {"site_categories": {"figma": "not_a_real_activity"}}
            )

        previous = dict(SystemMonitor._CUSTOM_SITE_CATEGORIES)
        try:
            SystemMonitor.set_site_categories({"figma": "creative_work"})
            state = SystemMonitor._make_window_state(
                "Figma Design - Helium",
                1,
                1,
                "helium.exe",
                False,
            )
        finally:
            SystemMonitor.set_site_categories(previous)
        self.assertEqual(state.activity, "creative_work")
        self.assertEqual(state.app_source, "figma")

    def test_unknown_chat_fallback_is_in_character_and_activity_aware(self) -> None:
        response = BrainEngine(seed=9).respond(
            "zqxv plim snorf",
            telemetry={"activity": "coding", "hour": 15},
        )
        self.assertEqual(response["intent"], "unknown")
        self.assertNotIn("I am not sure what you mean yet", response["response"])
        self.assertIn("coding", response["response"].lower())

    def test_session_arc_comments_on_hopping_and_returning_to_work(self) -> None:
        brain = BrainEngine(seed=10)
        for activity, detail, source in (
            ("youtube_video", "A tutorial", "youtube"),
            ("pinterest", "Design ideas", "pinterest"),
        ):
            brain.context_reaction(
                {
                    "activity": activity,
                    "detail": detail,
                    "app_source": source,
                    "hour": 14,
                }
            )
        hopping = brain.context_reaction(
            {
                "activity": "social_media",
                "detail": "Reddit",
                "app_source": "reddit",
                "hour": 14,
            }
        )
        self.assertIsNotNone(hopping)
        assert hopping is not None
        self.assertTrue(
            any(
                marker in hopping["message"].casefold()
                for marker in ("detours", "app tour", "switched scenes", "musical chairs", "laps across")
            )
        )

        returning_brain = BrainEngine(seed=11)
        returning_brain.context_reaction(
            {
                "activity": "streaming_media",
                "detail": "A show",
                "app_source": "netflix",
                "hour": 16,
            }
        )
        returned = returning_brain.context_reaction(
            {
                "activity": "coding",
                "detail": "main.py",
                "app_source": "code",
                "process_name": "Code.exe",
                "hour": 16,
            }
        )
        self.assertIsNotNone(returned)
        assert returned is not None
        self.assertIn("back", returned["message"].casefold())
        self.assertIn("coding", returned["message"].casefold())


if __name__ == "__main__":
    unittest.main()
