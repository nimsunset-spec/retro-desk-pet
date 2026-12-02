import tempfile
import unittest
from datetime import date, datetime, time as datetime_time
from pathlib import Path

from brain.engine import BrainEngine
from core.memory import PetMemory
from core.sensors import SystemMonitor
from main import ReactionWorker


class DailyRecapFormattingTests(unittest.TestCase):
    def test_recap_filters_generic_tracks_humanizes_categories_and_formats_stats(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            memory = PetMemory(Path(temporary_directory) / "pet.sqlite3")
            start = datetime.combine(date.today(), datetime_time(12, 0)).timestamp()
            memory.record_activity_time(
                "idle_desktop",
                "Desktop",
                "idle_desktop",
                start,
            )
            memory.record_activity_time(
                "idle_desktop",
                "Desktop",
                "idle_desktop",
                start + 60,
            )
            for index, title in enumerate(
                (
                    "Spotify",
                    "Spotify Free",
                    "Spotify Premium",
                    "YouTube",
                    "YouTube Music",
                    "VLC",
                    "Media Player",
                    "",
                ),
                start=2,
            ):
                memory.record_activity_time(
                    "spotify",
                    title,
                    "Spotify",
                    start + index * 60,
                )

            summary = memory.daily_activity_summary()
            recap = BrainEngine(seed=5).daily_recap_reaction(
                {
                    **summary,
                    "top_apps": [{"app": "idle_desktop"}],
                    "top_songs": [{"song": "Spotify"}],
                }
            )

        message = recap["message"]
        stats = ReactionWorker._format_recap_stats(
            {"hunger": 0.1404, "energy": 6.8298, "happiness": 99.9692}
        )
        combined = f"{message} | {stats}"

        self.assertIn("You barely even played any real music today.", message)
        self.assertIn("the desktop", message)
        self.assertNotIn("idle_desktop", message)
        self.assertNotIn("Your top track was “Spotify.”", message)
        self.assertEqual(stats, "Hunger 0% • Energy 7% • Joy 100%")
        self.assertIn("Hunger 0% • Energy 7% • Joy 100%", combined)
        self.assertEqual(summary["top_songs"], [])

    def test_generic_player_titles_are_not_media_track_names(self) -> None:
        for title in (
            "",
            "Spotify",
            "Spotify Free",
            "Spotify Premium",
            "YouTube",
            "YouTube Music",
            "VLC",
            "Media Player",
        ):
            with self.subTest(title=title):
                self.assertTrue(SystemMonitor._is_generic_media_title(title))
        self.assertFalse(SystemMonitor._is_generic_media_title("Night Drive"))
