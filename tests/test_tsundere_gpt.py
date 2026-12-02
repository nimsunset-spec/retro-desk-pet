import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from brain.dialogue import (
    ACTIVITY_FOLLOW_UPS,
    ACTIVITY_OBSERVATIONS,
    ACTIVITIES,
    MOODS,
    MOOD_CLOSERS,
    MOOD_OPENERS,
    compose_candidates,
    safe_format,
)
from brain.engine import BrainEngine
from brain.generate_dataset import (
    SCENARIOS,
    iter_examples,
    iter_feature_examples,
    write_dataset,
)
from brain.markov import TrigramScorer, build_ngram_model
from brain.train import train
from core.memory import PetMemory


class TsundereEngineTests(unittest.TestCase):
    def test_each_mood_has_twenty_five_distinct_openers_and_closers(self) -> None:
        for mood in MOODS:
            self.assertGreaterEqual(len(MOOD_OPENERS[mood]), 25)
            self.assertGreaterEqual(len(set(MOOD_OPENERS[mood])), 25)
            self.assertGreaterEqual(len(MOOD_CLOSERS[mood]), 25)
            self.assertGreaterEqual(len(set(MOOD_CLOSERS[mood])), 25)

    def test_composer_provides_at_least_fifty_patterns_per_mood_and_activity(self) -> None:
        for activity in ACTIVITIES:
            for mood in MOODS:
                candidates = compose_candidates(
                    activity,
                    {
                        "title": "a readable title",
                        "artist": "an artist",
                        "app": "the app",
                        "ram_gb": "8.0",
                        "unread_count": 12,
                    },
                    mood,
                )
                self.assertGreaterEqual(len(candidates), 50)
                self.assertEqual(len(set(candidates)), len(candidates))
                for response in candidates:
                    self.assertTrue(response[0].isupper())
                    self.assertIn(response[-1], ".!?")
                    self.assertLessEqual(len(response), 125)
                    self.assertNotIn("working on working on", response.lower())
                    self.assertNotIn("playing playing", response.lower())

    def test_activity_pools_cover_initial_and_sustained_dialogue_safely(self) -> None:
        for activity in ACTIVITIES:
            with self.subTest(activity=activity):
                self.assertGreaterEqual(len(ACTIVITY_OBSERVATIONS[activity]), 15)
                self.assertGreaterEqual(len(ACTIVITY_FOLLOW_UPS[activity]), 25)
                self.assertEqual(
                    len(ACTIVITY_FOLLOW_UPS[activity]),
                    len(set(ACTIVITY_FOLLOW_UPS[activity])),
                )
                initial = compose_candidates(
                    activity,
                    {
                        "title": "a sample title",
                        "artist": "a sample artist",
                        "app": "the app",
                        "ram_gb": "8.0",
                        "unread_count": 8,
                        "battery": 14,
                        "tab_count": 24,
                    },
                    "annoyed",
                )
                follow_ups = [
                    safe_format(
                        template,
                        {"minutes": 17, "activity_noun": "activity"},
                    )
                    for template in ACTIVITY_FOLLOW_UPS[activity]
                ]
                self.assertTrue(all(len(line) <= 130 for line in initial))
                self.assertTrue(all(len(line) <= 130 for line in follow_ups))

        self.assertNotIn(
            "{",
            safe_format(
                "Title {title}; artist {artist}; battery {battery}%; "
                "memory {ram_gb} GB; folder {folder}; goal {goal}.",
                {},
            ),
        )

    def test_corpus_generator_covers_all_categories_and_moods(self) -> None:
        examples = list(iter_examples())
        self.assertEqual(len(examples), 45_000)
        self.assertEqual(set(SCENARIOS), set(ACTIVITIES))
        activities = {
            activity
            for example in examples
            for activity in ACTIVITIES
            if f"activity={activity}|" in example["context"]
        }
        moods = {
            mood
            for example in examples
            for mood in MOODS
            if f"mood={mood}|" in example["context"]
        }
        self.assertEqual(activities, set(ACTIVITIES))
        self.assertEqual(moods, set(MOODS))
        self.assertIn("“", examples[0]["response"])
        self.assertTrue(
            all(
                len(example["response"]) <= 125
                and len(
                    re.split(r"(?<=[.!?])\s+", example["response"].strip())
                ) <= 2
                for example in examples
            )
        )

    def test_feature_corpus_and_context_dialogue_cover_focus_and_recap(self) -> None:
        feature_examples = list(iter_feature_examples())
        activities = {
            example["context"].split("|", 1)[0].removeprefix("<ctx>")
            for example in feature_examples
        }
        self.assertTrue(
            {
                "activity=focus_distraction",
                "activity=focus_praise",
                "activity=goal_complete",
                "activity=break_reminder",
                "activity=late_night_care",
                "activity=daily_recap",
                "activity=ai_chat",
                "activity=youtube_video",
                "activity=youtube_music",
                "activity=spotify",
                "activity=spotify_browsing",
                "activity=pinterest",
                "activity=social_media",
                "activity=coding",
                "activity=gaming",
                "activity=idle_desktop",
                "activity=stacked_notifications",
                "activity=high_ram",
            }.issubset(activities)
        )
        self.assertIn(
            "rabbit hole",
            " ".join(
                example["response"].lower()
                for example in feature_examples
                if "activity=youtube_video|" in example["context"]
            ),
        )
        for activity in (
            "youtube_video",
            "youtube_music",
            "spotify",
            "pinterest",
            "social_media",
            "coding",
            "gaming",
            "idle_desktop",
            "stacked_notifications",
            "high_ram",
        ):
            self.assertGreaterEqual(len(ACTIVITY_OBSERVATIONS[activity]), 5)
        ai_chat_contexts = [
            example["context"]
            for example in feature_examples
            if "activity=ai_chat|" in example["context"]
        ]
        for provider in ("ChatGPT", "Gemini", "Claude", "Groq", "DeepSeek", "Perplexity", "Copilot"):
            self.assertTrue(any(f"app={provider}|" in context for context in ai_chat_contexts))
        for example in feature_examples:
            limit = 230 if "activity=daily_recap|" in example["context"] else 125
            self.assertLessEqual(len(example["response"]), limit)

        brain = BrainEngine(seed=2)
        distraction = brain.focus_distraction_reaction(
            {
                "activity": "youtube_video",
                "detail": "a video",
                "app_source": "YouTube",
                "process_name": "chrome.exe",
            },
            "finish the report",
            600,
        )
        recap = brain.daily_recap_reaction(
            {
                "category_seconds": {
                    "focus_work": 3600,
                    "entertainment_browsing": 900,
                    "gaming": 300,
                },
                "top_apps": [{"app": "VS Code"}],
                "top_songs": [{"song": "Instant Crush - Daft Punk"}],
            }
        )
        break_reminder = brain.break_reminder_reaction()
        late_night = brain.late_night_care_reaction(2, "coding")
        stats = brain.stats_reaction(
            {
                "name": "Pixel",
                "level": 1,
                "hunger": 20,
                "energy": 80,
                "happiness": 80,
                "friendship_xp": 0,
            },
            {
                "days_known": 5,
                "focus_streak": 3,
                "familiarity_level": "acquainted",
            },
        )
        chill = brain.chill_activity_reaction(
            {
                "activity": "youtube_video",
                "detail": "a relaxing video",
                "app_source": "YouTube",
                "process_name": "chrome.exe",
            }
        )

        self.assertIn("finish the report", distraction["message"])
        self.assertIn("10 minutes", distraction["message"])
        self.assertIn("60 minutes", recap["message"])
        self.assertIn("20 minutes", recap["message"])
        self.assertIn("VS Code", recap["message"])
        self.assertIn("Instant Crush", recap["message"])
        self.assertIn("90 minutes", break_reminder["message"])
        self.assertIn("2:00 AM", late_night["message"])
        self.assertIn("Known 5 days | 3-day focus streak | Acquainted", stats["message"])
        self.assertIsNotNone(chill)
        self.assertNotIn("dummy", chill["message"].casefold())
        self.assertNotIn("warn", chill["message"].casefold())

    def test_train_builds_a_small_json_interpolated_ngram_model(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output = root / "tsundere_corpus.jsonl"
            write_dataset(output, example_count=150)
            model_path = root / "ngram_model.json"
            result_path = train(
                corpus_path=output,
                model_path=model_path,
            )
            model = json.loads(model_path.read_text(encoding="utf-8"))
            model_size = model_path.stat().st_size

        self.assertEqual(result_path, model_path)
        self.assertEqual(model["version"], 2)
        self.assertTrue(model["trigrams"])
        self.assertTrue(model["fourgrams"])
        self.assertLess(model_size, 2_000_000)

    def test_context_reactions_are_grounded_grammatical_and_non_repeating(self) -> None:
        brain = BrainEngine(seed=11)
        memory_lines = [
            "Hmph. You are watching “a real video title” on YouTube. Try not to make a habit of it, dummy."
        ]
        brain._scorer = TrigramScorer(
            build_ngram_model(["You are watching a video on YouTube. Hmph."])
        )
        response = brain._select_composed_response(
            "youtube_video",
            {"title": "a real video title", "app": "Google Chrome"},
            "annoyed",
            memory_lines,
        )
        self.assertNotIn(response, memory_lines)
        self.assertIn("a real video title", response)
        self.assertTrue(response.endswith("."))

    def test_context_response_avoids_the_last_ten_openers_and_closers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            memory = PetMemory(Path(temporary_directory) / "pet.sqlite3")
            for index in range(10):
                memory.record_response_phrases(
                    MOOD_OPENERS["smug"][index],
                    MOOD_CLOSERS["smug"][index],
                )
            recent_openers = set(memory.recent_response_phrases("opener", limit=10))
            recent_closers = set(memory.recent_response_phrases("closer", limit=10))

            reaction = BrainEngine(seed=1).context_reaction(
                {"activity": "youtube_video", "detail": "a video", "mood": "judging"},
                memory,
            )

        self.assertNotIn(reaction["opener"], recent_openers)
        self.assertNotIn(reaction["closer"], recent_closers)

    def test_runtime_engine_does_not_import_torch(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from brain.engine import BrainEngine; "
                "BrainEngine(seed=1); print('torch' in sys.modules)",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.stdout.strip(), "False")


if __name__ == "__main__":
    unittest.main()
