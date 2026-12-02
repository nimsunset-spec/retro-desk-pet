import json
import os
import tempfile
import threading
import unittest
import wave
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication

from brain.dialogue import ACTIVITIES, MOODS, compose_candidates
from brain.engine import BrainEngine
from core.custom_lines import CustomLines
from core.reminders import ReminderRequest, ReminderScheduler, parse_reminder_request
from core.sensors import SystemMonitor
from core.sound import SoundEffects
from ui.pet_window import PetWindow
from ui.tray import TrayController


class V015FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.application = QApplication.instance() or QApplication([])

    def test_reminder_parser_supports_natural_phrases_and_rejects_excessive_time(self) -> None:
        request = parse_reminder_request("remind me in 10m to drink water")
        self.assertIsNotNone(request)
        assert request is not None
        self.assertEqual((request.seconds, request.message), (600, "drink water"))
        request = parse_reminder_request("remind 5m check oven")
        self.assertIsNotNone(request)
        assert request is not None
        self.assertEqual((request.seconds, request.message), (300, "check oven"))
        timer = parse_reminder_request("timer 20m")
        self.assertIsNotNone(timer)
        assert timer is not None
        self.assertEqual((timer.seconds, timer.message), (1200, "your timer"))
        with self.assertRaises(ValueError):
            parse_reminder_request("timer 200h")

    def test_reminder_scheduler_delivers_expiration_off_the_calling_thread(self) -> None:
        completed = threading.Event()
        callback_threads: list[int] = []
        caller_thread = threading.get_ident()
        scheduler = ReminderScheduler(
            lambda message: (callback_threads.append(threading.get_ident()), completed.set())
        )
        try:
            scheduler.schedule(ReminderRequest(1, "stretch"))
            self.assertTrue(completed.wait(2.0))
        finally:
            scheduler.stop()
        self.assertNotEqual(callback_threads[0], caller_thread)

    def test_calculator_uses_safe_arithmetic_and_rejects_code(self) -> None:
        self.assertEqual(BrainEngine.safe_calculate("245 * 18"), "4410")
        self.assertEqual(BrainEngine.safe_calculate("(1200 / 4) + 50"), "350")
        with self.assertRaises(ValueError):
            BrainEngine.safe_calculate("__import__('os').system('whoami')")
        with self.assertRaises(ZeroDivisionError):
            BrainEngine.safe_calculate("12 / 0")

    def test_brain_responds_to_reminders_and_calculator_input(self) -> None:
        brain = BrainEngine(seed=1)
        timer = brain.respond("timer 20m")
        self.assertIn("20m", timer["response"])
        calculation = brain.respond("245 * 18")
        self.assertTrue(calculation["response"].startswith("4410."))

    def test_custom_lines_reload_and_trigger_reactions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "custom_lines.json"
            custom = CustomLines(path, poll_interval_ms=60_000)
            try:
                updated = {
                    "keyword_triggers": [
                        {
                            "keywords": ["tea break"],
                            "responses": ["A tea break? I will allow it."],
                        }
                    ],
                    "extra_reactions": {
                        "coding": ["Still coding on {title}? I noticed."],
                    },
                }
                path.write_text(json.dumps(updated), encoding="utf-8")
                custom._reload_if_changed()
                brain = BrainEngine(seed=2)
                brain.set_custom_lines(custom.lines)
                self.assertIn(
                    "tea break",
                    brain.respond("tea break")["response"].casefold(),
                )
                self.assertEqual(
                    brain._custom_activity_lines("coding"),
                    ["Still coding on {title}? I noticed."],
                )
            finally:
                custom.close()

    def test_sound_effects_are_valid_memory_only_wav_data(self) -> None:
        sounds = SoundEffects()
        self.assertEqual(len(sounds.cached_effects), 7)
        buffers = [sounds.buffer(effect) for effect in sounds.cached_effects]
        self.assertEqual(len(set(buffers)), 7)
        annoyed_poke = sounds.buffer("poke", mood="annoyed")
        self.assertNotEqual(annoyed_poke, sounds.buffer("poke", mood="bored"))
        self.assertIs(sounds.buffer("pet_chirp"), sounds.buffer("pet"))
        for sound_data in (*buffers, annoyed_poke):
            with wave.open(BytesIO(sound_data), "rb") as wav:
                self.assertEqual(wav.getnchannels(), 1)
                self.assertEqual(wav.getsampwidth(), 2)
                self.assertEqual(wav.getframerate(), 22050)
                self.assertGreater(wav.getnframes(), 0)
                self.assertGreater(len(wav.readframes(wav.getnframes())), 0)
        custom_rate = SoundEffects.synthesize("bubble_pop", sample_rate=44100)
        with wave.open(BytesIO(custom_rate), "rb") as wav:
            self.assertEqual(wav.getframerate(), 44100)

    def test_sound_mute_prevents_playback_and_is_persisted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings_path = Path(directory) / "settings.ini"
            settings = QSettings(str(settings_path), QSettings.Format.IniFormat)
            sounds = SoundEffects(settings)
            sounds.set_enabled(False)
            self.assertFalse(SoundEffects(settings).enabled)
            with patch("core.sound.sys.platform", "win32"):
                with patch.object(sounds, "_queue_playback") as enqueue:
                    self.assertFalse(sounds.play("feed"))
                    enqueue.assert_not_called()
                sounds.set_enabled(True)
                with patch.object(
                    sounds,
                    "_queue_playback",
                    return_value=True,
                ) as enqueue:
                    self.assertTrue(sounds.play("feed"))
                    enqueue.assert_called_once()

    def test_tray_menu_has_quick_controls_separate_from_pet_menu(self) -> None:
        pet = PetWindow()
        tray = TrayController(pet, Path("missing-tray-icon.png"))
        try:
            self.assertEqual(
                [action.text() for action in tray.menu.actions()],
                [
                    "Show / Hide Pet",
                    "Work Mode / Chill Mode",
                    "Today's Recap & Stats",
                    "Reset Position",
                    "Quit",
                ],
            )
            pet.show()
            tray.toggle_visibility()
            self.assertFalse(pet.isVisible())
            tray.toggle_visibility()
            self.assertTrue(pet.isVisible())
        finally:
            tray.close()
            pet.close()
            pet.deleteLater()
            self.application.processEvents()

    def test_new_windows_activity_categories_are_classified_with_detail(self) -> None:
        samples = (
            ("Downloads - File Explorer", "explorer.exe", "file_explorer", "Downloads"),
            ("The Bear - Netflix", "chrome.exe", "streaming_media", "The Bear"),
            ("Weekly meeting - Microsoft Teams", "ms-teams.exe", "messaging_call", "Weekly meeting"),
            ("Retro keyboard - Amazon", "chrome.exe", "shopping", "Retro keyboard"),
            ("Task Manager", "Taskmgr.exe", "system_tools", "Task Manager"),
        )
        for title, process, expected_activity, expected_detail in samples:
            with self.subTest(activity=expected_activity):
                state = SystemMonitor._make_window_state(
                    title,
                    1,
                    1,
                    process,
                    False,
                )
                self.assertEqual(state.activity, expected_activity)
                self.assertIn(expected_detail.casefold(), state.detail.casefold())
        meeting = SystemMonitor._make_window_state(
            "Weekly meeting - Microsoft Teams",
            1,
            1,
            "ms-teams.exe",
            False,
        )
        self.assertEqual(meeting.extra, "session=call")

    def test_activity_dialogue_has_broad_mood_coverage_and_short_lines(self) -> None:
        values = {
            "title": "a useful project",
            "artist": "a favorite artist",
            "app": "the foreground app",
            "ram_gb": "8.0",
            "unread_count": 8,
            "battery": 14,
            "tab_count": 24,
            "time_of_day": "late_night",
            "familiarity_level": "trusted",
        }
        self.assertIn("file_explorer", ACTIVITIES)
        self.assertIn("streaming_media", ACTIVITIES)
        for activity in ACTIVITIES:
            for mood in MOODS:
                with self.subTest(activity=activity, mood=mood):
                    lines = compose_candidates(activity, values, mood)
                    self.assertGreaterEqual(len(set(lines)), 25)
                    self.assertTrue(all(len(line) <= 130 for line in lines))


if __name__ == "__main__":
    unittest.main()
