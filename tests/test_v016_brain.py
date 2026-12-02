import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from brain.dialogue import COMPOUND_REACTIONS, safe_format
from brain.engine import BrainEngine, humanize_entity
from brain.markov import CandidateQualityReranker, TrigramScorer, build_ngram_model
from core.memory import PetMemory


class V016BrainTests(unittest.TestCase):
    def test_title_humanizer_removes_metadata_and_returns_title_free_for_generic_names(self) -> None:
        self.assertEqual(
            humanize_entity(
                "The Great Escape (Official Music Video) [4K] | Lyrics",
                "youtube_video",
            ),
            "The Great Escape",
        )
        self.assertEqual(
            humanize_entity("A useful tutorial — Helium", "youtube_video"),
            "A useful tutorial",
        )
        self.assertEqual(humanize_entity("New Tab - Helium", "youtube_video"), "")
        self.assertEqual(humanize_entity("Gemini", "ai_chat"), "")
        cleaned = humanize_entity(
            "An unusually long documentary title with a (dangling qualifier",
            "youtube_video",
        )
        self.assertLessEqual(len(cleaned), 32)
        self.assertTrue(cleaned.endswith("..."))
        self.assertEqual(cleaned.count("("), cleaned.count(")"))

    def test_generic_titles_use_title_free_observations_and_compound_lines_stay_short(self) -> None:
        reaction = BrainEngine(seed=8).context_reaction(
            {
                "activity": "youtube_video",
                "detail": "New Tab - Helium",
                "app_source": "helium",
                "process_name": "helium.exe",
                "hour": 14,
            }
        )
        self.assertNotIn("new tab", reaction["message"].lower())
        self.assertNotIn("helium", reaction["message"].lower())

        values = {
            "previous": "creative work",
            "current": "watching a video",
            "duration": 120,
            "hour": 1,
            "ram_percent": 92,
            "ram_display": "12.4 GB",
            "app": "Chrome",
            "battery": 12,
        }
        lines = [
            safe_format(template, values)
            for templates in COMPOUND_REACTIONS.values()
            for template in templates
        ]
        self.assertTrue(all(len(line) <= 130 for line in lines))

    def test_quick_pivot_and_earned_break_connect_previous_focus_duration(self) -> None:
        for elapsed, expected in ((300.0, "detour"), (3000.0, "minutes")):
            with self.subTest(elapsed=elapsed):
                brain = BrainEngine(seed=4)
                coding = {
                    "activity": "coding",
                    "detail": "main.py",
                    "app_source": "code",
                    "process_name": "Code.exe",
                    "hour": 15,
                }
                video = {
                    "activity": "youtube_video",
                    "detail": "A useful video",
                    "app_source": "youtube",
                    "process_name": "chrome.exe",
                    "hour": 15,
                }
                with patch(
                    "brain.engine.time.monotonic",
                    side_effect=(100.0, 100.0 + elapsed),
                ):
                    brain.context_reaction(coding)
                    reaction = brain.context_reaction(video)
                self.assertIn("coding", reaction["message"].lower())
                self.assertIn("youtube", reaction["message"].lower())
                if elapsed < 600:
                    self.assertTrue(
                        any(
                            phrase in reaction["message"].lower()
                            for phrase in ("already", "quick pivot", "record time")
                        )
                    )
                else:
                    self.assertIn(expected, reaction["message"].lower())
                self.assertEqual(brain.prev_category, "coding")
                self.assertAlmostEqual(brain.prev_duration_sec, elapsed)

    def test_late_night_and_system_stress_reactions_combine_context(self) -> None:
        late = BrainEngine(seed=5).context_reaction(
            {
                "activity": "gaming",
                "detail": "Hades",
                "app_source": "Hades",
                "hour": 1,
            }
        )
        self.assertIn("1 AM", late["message"])
        self.assertIn("gaming", late["message"])

        stressed = BrainEngine(seed=6).context_reaction(
            {
                "activity": "youtube_music",
                "detail": "Night Drive",
                "media_title": "Night Drive",
                "app_source": "youtube",
                "ram_percent": 91,
                "battery_percent": 14,
                "hour": 14,
            }
        )
        self.assertIn("91%", stressed["message"])
        self.assertIn("music", stressed["message"].lower())

    def test_direct_chat_uses_intent_and_live_activity_context(self) -> None:
        brain = BrainEngine(seed=7)
        late_coding = brain.respond(
            "I'm tired",
            telemetry={"activity": "coding", "hour": 1},
        )
        self.assertEqual(late_coding["intent"], "tired_stressed")
        self.assertIn("1 AM", late_coding["response"])
        self.assertIn("coding", late_coding["response"].lower())

        video_chat = brain.respond(
            "I'm bored",
            telemetry={"activity": "youtube_video", "hour": 14},
        )
        self.assertEqual(video_chat["intent"], "boredom")
        self.assertIn("video", video_chat["response"].lower())

        greeting = brain.respond(
            "Hey, how are you?",
            telemetry={"activity": "study_work", "hour": 10},
        )
        self.assertEqual(greeting["intent"], "greeting_checkin")
        self.assertIn("studying", greeting["response"].lower())

    def test_thirty_same_activity_turns_have_no_duplicate_lines_or_adjacent_openers(self) -> None:
        for activity, title, source, process in (
            ("youtube_video", "Lost Echoes Trailer", "YouTube", "chrome.exe"),
            ("spotify", "Night Drive", "Spotify", "spotify.exe"),
        ):
            with self.subTest(activity=activity), tempfile.TemporaryDirectory() as folder:
                brain = BrainEngine(seed=17)
                memory = PetMemory(Path(folder) / "pet.sqlite3")
                telemetry = {
                    "activity": activity,
                    "detail": title,
                    "media_title": title,
                    "media_artist": "Pixel Dreams",
                    "media_state": "playing",
                    "app_source": source,
                    "process_name": process,
                    "hour": 15,
                }
                messages: list[str] = []
                prefixes: list[str] = []
                with patch("brain.engine.time.monotonic", side_effect=range(100, 130)):
                    for _ in range(30):
                        reaction = brain.context_reaction(telemetry, memory)
                        self.assertIsNotNone(reaction)
                        messages.append(reaction["message"])
                        prefixes.append(reaction["_opener_prefix"])
                        memory.record_spoken_template(
                            reaction["_template_id"],
                            reaction["message"],
                            reaction["_opener_prefix"],
                        )
                self.assertEqual(len(set(messages)), 30)
                self.assertTrue(
                    all(left != right for left, right in zip(prefixes, prefixes[1:]))
                )
                self.assertIn(title, messages[0])
                self.assertTrue(all(title not in message for message in messages[1:]))

    def test_interpolated_fourgram_scorer_and_quality_reranker(self) -> None:
        model = build_ngram_model(["A careful little pet watches your coding session."])
        self.assertIn("fourgrams", model)
        scorer = TrigramScorer(model)
        self.assertGreater(scorer.score("A careful little pet watches your coding session."), float("-inf"))
        reranker = CandidateQualityReranker(scorer)
        ranked = reranker.rerank(
            [
                "A careful little pet watches your coding session.",
                "This is an unrelated short line.",
                "A careful little pet watches your coding session.",
            ],
            context="coding session",
        )
        self.assertEqual(len(ranked), 2)
        self.assertEqual(ranked[0], "A careful little pet watches your coding session.")


if __name__ == "__main__":
    unittest.main()
