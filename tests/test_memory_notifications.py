import sqlite3
import tempfile
import time
import unittest
from datetime import date, datetime, time as datetime_time, timedelta
from pathlib import Path

from core.memory import PetMemory


class NotificationMemoryTests(unittest.TestCase):
    def test_notification_ids_are_persistently_deduplicated(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            memory = PetMemory(Path(temporary_directory) / "pet.sqlite3")

            self.assertTrue(memory.record_system_notification("app:12:time", "browsing"))
            self.assertFalse(memory.record_system_notification("app:12:time", "browsing"))
            self.assertEqual(memory.get_notification_count(), 1)

    def test_older_partial_schema_is_extended_without_losing_pet_name(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "pet.sqlite3"
            connection = sqlite3.connect(database_path)
            try:
                connection.execute(
                    "CREATE TABLE pet_stats (id INTEGER PRIMARY KEY, name TEXT NOT NULL)"
                )
                connection.execute(
                    "INSERT INTO pet_stats (id, name) VALUES (1, 'Mochi')"
                )
                connection.commit()
            finally:
                connection.close()

            memory = PetMemory(database_path)
            self.assertEqual(memory.get_stats()["name"], "Mochi")
            self.assertEqual(memory.get_notification_count(), 0)

    def test_pet_lines_and_activity_durations_are_persisted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            memory = PetMemory(Path(temporary_directory) / "pet.sqlite3")
            memory.add_chat_log("pet", "Hmph, I noticed.")
            memory.record_activity_switch("coding", "main.py", timestamp=100.0)
            memory.record_activity_switch("browsing", "YouTube", timestamp=160.0)

            self.assertEqual(memory.recent_spoken_lines(), ["Hmph, I noticed."])
            durations = {row["activity"]: row["seconds"] for row in memory.activity_time_summary()}
            self.assertAlmostEqual(durations["coding"], 60.0)

    def test_recent_activity_switches_are_counted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            memory = PetMemory(Path(temporary_directory) / "pet.sqlite3")
            for index in range(4):
                memory.record_activity_switch(
                    "youtube_video",
                    f"video {index}",
                )
            self.assertEqual(memory.recent_activity_switches()["youtube_video"], 4)

    def test_response_phrase_history_is_persistent_and_separate_by_clause(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "pet.sqlite3"
            memory = PetMemory(database_path)
            memory.record_response_phrases("Hmph.", "Try again, dummy.")
            memory.record_response_phrases("Honestly.", "I am not keeping score.")

            reopened = PetMemory(database_path)
            self.assertEqual(
                reopened.recent_response_phrases("opener", limit=1),
                ["Honestly."],
            )
            self.assertEqual(
                reopened.recent_response_phrases("closer", limit=2),
                ["I am not keeping score.", "Try again, dummy."],
            )

    def test_spoken_template_history_persists_only_the_latest_thirty_turns(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "pet.sqlite3"
            memory = PetMemory(database_path)
            for index in range(31):
                memory.record_spoken_template(
                    f"template-{index}",
                    f"Response number {index}.",
                    f"response number {index}",
                )

            reopened = PetMemory(database_path)
            history = reopened.recent_spoken_templates()
            recent_prefixes = reopened.recent_opener_prefixes(limit=1)

        self.assertEqual(len(history), 30)
        self.assertEqual(history[0]["template_id"], "template-30")
        self.assertEqual(history[-1]["template_id"], "template-1")
        self.assertEqual(recent_prefixes, ["response number 30"])

    def test_daily_activity_tracks_categories_apps_and_songs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            memory = PetMemory(Path(temporary_directory) / "pet.sqlite3")
            start = datetime.combine(date.today(), datetime_time(12, 0)).timestamp()
            memory.record_activity_time("coding", "main.py", "VS Code", start)
            memory.record_activity_time("coding", "main.py", "VS Code", start + 60)
            memory.record_activity_time(
                "youtube_music",
                "Instant Crush - Daft Punk",
                "Spotify",
                start + 120,
            )
            memory.record_activity_time(
                "youtube_music",
                "Instant Crush - Daft Punk",
                "Spotify",
                start + 180,
            )
            memory.record_activity_time("ai_chat", "project architecture", "Gemini", start + 240)
            memory.record_activity_time("ai_chat", "project architecture", "Gemini", start + 300)

            summary = memory.daily_activity_summary()

        self.assertEqual(summary["category_seconds"]["focus_work"], 180.0)
        self.assertEqual(summary["category_seconds"]["entertainment_browsing"], 120.0)
        self.assertIn("VS Code", [row["app"] for row in summary["top_apps"]])
        self.assertEqual(summary["top_songs"][0]["song"], "Instant Crush - Daft Punk")

    def test_daily_activity_splits_time_at_local_midnight(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            memory = PetMemory(Path(temporary_directory) / "pet.sqlite3")
            today = date.today()
            previous_day = today - timedelta(days=1)
            start = datetime.combine(previous_day, datetime_time(23, 59, 30)).timestamp()
            end = datetime.combine(today, datetime_time(0, 0, 30)).timestamp()
            memory.record_activity_time("coding", "main.py", "VS Code", start)
            memory.record_activity_time("coding", "main.py", "VS Code", end)

            yesterday = memory.daily_activity_summary(previous_day)
            this_day = memory.daily_activity_summary(today)

        self.assertAlmostEqual(yesterday["category_seconds"]["focus_work"], 30.0)
        self.assertAlmostEqual(this_day["category_seconds"]["focus_work"], 30.0)

    def test_goal_state_and_familiarity_follow_active_days_and_sprints(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            memory = PetMemory(Path(temporary_directory) / "pet.sqlite3")
            today = date.today()
            for day_offset in range(2, -1, -1):
                start = datetime.combine(
                    today - timedelta(days=day_offset),
                    datetime_time(12, 0),
                ).timestamp()
                memory.record_activity_time("coding", "task.py", "VS Code", start)
                for interval in range(1, 15):
                    memory.record_activity_time(
                        "coding",
                        "task.py",
                        "VS Code",
                        start + interval * 45,
                    )

            for index in range(2):
                started = time.time() + index * 2000
                memory.set_companion_mode("work", True, 1500, started)
                memory.finish_focus_sprint(completed=True, timestamp=started + 1200)
            memory.set_companion_mode("chill", True)

            memory.set_current_goal("Finish the report")
            state = memory.get_companion_state()
            self.assertEqual(state["current_goal"], "Finish the report")
            self.assertFalse(state["goal_completed"])
            memory.complete_current_goal()

            finished = memory.get_companion_state()
            familiarity = memory.familiarity_summary(today)

        self.assertTrue(finished["goal_completed"])
        self.assertEqual(familiarity["familiarity_level"], "acquainted")
        self.assertEqual(familiarity["active_days"], 3)
        self.assertEqual(familiarity["focus_streak"], 3)
        self.assertEqual(familiarity["completed_focus_sprints"], 2)

    def test_startup_stats_can_apply_decay_without_a_database_write(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "pet.sqlite3"
            memory = PetMemory(database_path)
            connection = sqlite3.connect(database_path)
            try:
                before = connection.execute(
                    "SELECT last_updated FROM pet_stats WHERE id = 1"
                ).fetchone()[0]
            finally:
                connection.close()

            preview = memory.get_stats(persist_decay=False)
            connection = sqlite3.connect(database_path)
            try:
                after = connection.execute(
                    "SELECT last_updated FROM pet_stats WHERE id = 1"
                ).fetchone()[0]
            finally:
                connection.close()

        self.assertEqual(before, after)
        self.assertGreaterEqual(preview["hunger"], 20.0)

    def test_idle_only_days_do_not_increase_familiarity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            memory = PetMemory(Path(temporary_directory) / "pet.sqlite3")
            start = datetime.combine(date.today(), datetime_time(12, 0)).timestamp()
            memory.record_activity_time("idle_desktop", "Desktop", "Windows", start)
            memory.record_activity_time(
                "idle_desktop",
                "Desktop",
                "Windows",
                start + 1200,
            )

            familiarity = memory.familiarity_summary()

        self.assertEqual(familiarity["active_days"], 0)
        self.assertEqual(familiarity["days_known"], 0)
        self.assertEqual(familiarity["familiarity_level"], "new")

    def test_open_ended_work_goal_completion_counts_as_a_focus_sprint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            memory = PetMemory(Path(temporary_directory) / "pet.sqlite3")
            started = time.time()
            memory.set_companion_mode("work", False, timestamp=started)
            memory.set_current_goal("Finish the report")
            memory.complete_current_goal(timestamp=started + 900)
            familiarity = memory.familiarity_summary()

        self.assertEqual(familiarity["completed_focus_sprints"], 1)
        self.assertEqual(familiarity["familiarity_level"], "new")


if __name__ == "__main__":
    unittest.main()
