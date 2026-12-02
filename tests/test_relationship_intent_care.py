import sqlite3
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path

from brain.engine import BrainEngine
from brain.intent import IntentClassifier
from core.memory import PetMemory


class IntentClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.classifier = IntentClassifier()

    def test_word_and_character_features_handle_slang_and_typos(self) -> None:
        samples = {
            "ur so cute": "compliment_affection",
            "im tiredd and overwhelmed": "tired_stressed",
            "snack tim pls": "hungry_care",
            "sry i was mean": "apology",
            "heyy little pet": "greeting_checkin",
            "im bored af": "boredom",
            "motivate me pls": "asking_motivation",
            "you absolute goof": "teasing_banter",
            "my weekend was weird": "general_chat",
        }
        for utterance, expected in samples.items():
            with self.subTest(utterance=utterance):
                intent, confidence = self.classifier.predict(utterance)
                self.assertEqual(intent, expected)
                self.assertGreater(confidence, 0.20)

    def test_direct_chat_weaves_live_activity_into_typed_reply(self) -> None:
        response = BrainEngine(seed=4).respond(
            "im tiredd and overwhelmed",
            telemetry={"activity": "coding", "hour": 1},
            pet_stats={"hunger": 80, "energy": 80, "happiness": 80},
        )
        self.assertEqual(response["intent"], "tired_stressed")
        self.assertIn("coding", response["response"])


class RelationshipAndCareTests(unittest.TestCase):
    def test_bond_tiers_require_active_days_sprints_and_care(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            memory = PetMemory(Path(temporary_directory) / "pet.sqlite3")

            def add_active_days(count: int) -> None:
                with memory._connection() as connection:
                    for offset in range(count):
                        day = (date.today() - timedelta(days=offset)).isoformat()
                        connection.execute(
                            """
                            INSERT OR REPLACE INTO daily_activity
                                (day, category, app, detail, is_song, seconds)
                            VALUES (?, 'focus_work', 'VS Code', 'task.py', 0, 600)
                            """,
                            (day,),
                        )

            def add_completed_sprints(count: int) -> None:
                with memory._connection() as connection:
                    now = datetime.now().timestamp()
                    for index in range(count):
                        connection.execute(
                            """
                            INSERT INTO focus_sprints
                                (started_at, ended_at, duration_seconds, completed, goal)
                            VALUES (?, ?, 1500, 1, 'test goal')
                            """,
                            (now - (index + 1) * 2000, now - (index + 1) * 500),
                        )

            self.assertEqual(memory.familiarity_summary()["bond_tier"], "Stranger")
            add_active_days(2)
            for _ in range(3):
                memory.perform_action("pet")
            self.assertEqual(memory.familiarity_summary()["bond_tier"], "Acquaintance")

            add_active_days(5)
            add_completed_sprints(2)
            for _ in range(7):
                memory.perform_action("pet")
            self.assertEqual(memory.familiarity_summary()["bond_tier"], "Tsundere Partner")

            add_active_days(10)
            add_completed_sprints(5)
            for _ in range(10):
                memory.perform_action("pet")
            self.assertEqual(memory.familiarity_summary()["bond_tier"], "Trusted")

    def test_daily_greeting_and_multi_day_comeback_are_once_per_launch_day(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            memory = PetMemory(Path(temporary_directory) / "pet.sqlite3")
            first = datetime(2025, 2, 1, 9, 0).timestamp()
            next_day = datetime(2025, 2, 2, 9, 0).timestamp()
            comeback = datetime(2025, 2, 4, 9, 0).timestamp()

            self.assertEqual(
                memory.record_launch_ritual(first)["kind"],
                "daily_greeting",
            )
            self.assertEqual(memory.record_launch_ritual(first)["kind"], "")
            self.assertEqual(
                memory.record_launch_ritual(next_day)["kind"],
                "daily_greeting",
            )
            ritual = memory.record_launch_ritual(comeback)
            self.assertEqual(ritual, {"kind": "comeback", "days_absent": 2})

        brain = BrainEngine(seed=2)
        message = brain.startup_ritual_reaction("comeback", 2)["message"]
        self.assertTrue(message)
        self.assertNotIn("{days}", message)

    def test_feeding_restores_fullness_and_head_rub_persists_care(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            memory = PetMemory(Path(temporary_directory) / "pet.sqlite3")
            with memory._connection() as connection:
                connection.execute("UPDATE pet_stats SET hunger = 10 WHERE id = 1")
            before = memory.get_stats()
            fed = memory.perform_action("feed")
            petted = memory.perform_action("head_rub")
            summary = memory.familiarity_summary()

        self.assertLess(before["hunger"], 15)
        self.assertGreater(fed["hunger"], 15)
        self.assertGreater(petted["happiness"], fed["happiness"])
        self.assertEqual(summary["care_interactions"], 2)
        self.assertEqual(BrainEngine(seed=1).action_reaction("head_rub")["mood"], "flustered")
        self.assertEqual(BrainEngine(seed=1).action_reaction("feed")["mood"], "flustered")

    def test_hungry_mood_recovers_after_feed_and_recap_shows_bond(self) -> None:
        brain = BrainEngine(seed=3)
        hungry_reply = brain.respond(
            "hello",
            pet_stats={"hunger": 10, "energy": 80, "happiness": 80},
        )
        self.assertEqual(hungry_reply["mood"], "hungry_cranky")

        with tempfile.TemporaryDirectory() as temporary_directory:
            memory = PetMemory(Path(temporary_directory) / "pet.sqlite3")
            with memory._connection() as connection:
                connection.execute("UPDATE pet_stats SET hunger = 10 WHERE id = 1")
            fed_stats = memory.perform_action("feed")
            fed_reply = brain.respond("hello", pet_stats=fed_stats)
            recap = brain.daily_recap_reaction(
                {"category_seconds": {}, "bond_tier": "Trusted"}
            )

        self.assertGreater(fed_stats["hunger"], 15)
        self.assertNotEqual(fed_reply["mood"], "hungry_cranky")
        self.assertIn("Bond tier: Trusted", recap["message"])

    def test_v6_hunger_values_migrate_to_fullness_without_losing_name(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "pet.sqlite3"
            connection = sqlite3.connect(database_path)
            try:
                connection.execute(
                    """
                    CREATE TABLE pet_stats (
                        id INTEGER PRIMARY KEY,
                        name TEXT NOT NULL,
                        hunger REAL NOT NULL,
                        energy REAL NOT NULL,
                        happiness REAL NOT NULL,
                        friendship_xp INTEGER NOT NULL,
                        last_updated REAL NOT NULL
                    )
                    """
                )
                connection.execute(
                    "INSERT INTO pet_stats VALUES (1, 'Mochi', 10, 70, 60, 12, ?)",
                    (datetime.now().timestamp(),),
                )
                connection.execute("PRAGMA user_version = 6")
                connection.commit()
            finally:
                connection.close()

            stats = PetMemory(database_path).get_stats()

        self.assertEqual(stats["name"], "Mochi")
        self.assertAlmostEqual(stats["hunger"], 90, places=3)


if __name__ == "__main__":
    unittest.main()
