"""Generate varied, fully formed local tsundere dialogue examples."""

from __future__ import annotations

import argparse
import json
import re
import sys
from itertools import count
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parent
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT.parent))

from brain.dialogue import (
    ACTIVITY_FOLLOW_UPS,
    ACTIVITY_OBSERVATIONS,
    AI_CHAT_DIALOGUE,
    CHAT_INTENT_DIALOGUE,
    CARE_DIALOGUE,
    COMPOUND_REACTIONS,
    ACTIVITIES,
    FOCUS_PRAISE,
    GOAL_COMPLETE_DIALOGUE,
    LATE_NIGHT_CHAT_DIALOGUE,
    MOODS,
    SPECIAL_DIALOGUE,
    SESSION_ARC_REACTIONS,
    TRUSTED_CHAT_DIALOGUE,
    UNKNOWN_CHAT_DIALOGUE,
    _FOLLOW_UP_NOUNS,
    compose_candidates,
    safe_format,
)
from brain.intent import INTENT_EXAMPLES

DEFAULT_OUTPUT = ROOT / "dataset.jsonl"


def _limit_training_line(
    text: str,
    max_characters: int = 125,
    max_sentences: int = 2,
) -> str:
    normalized = " ".join(text.split())
    sentences = re.split(r"(?<=[.!?])\s+", normalized)
    selected: list[str] = []
    for sentence in sentences:
        candidate = " ".join((*selected, sentence))
        if len(candidate) <= max_characters and len(selected) < max_sentences:
            selected.append(sentence)
            continue
        if not selected:
            clipped = sentence[: max_characters - 1]
            boundary = clipped.rfind(" ")
            if boundary > 0:
                clipped = clipped[:boundary]
            selected.append(clipped.rstrip(" ,;:-") + ".")
        break
    return " ".join(selected)


SCENARIOS: dict[str, tuple[dict[str, Any], ...]] = {
    "youtube_music": tuple(
        {"title": title, "artist": artist, "app": "YouTube"}
        for title, artist in (
            ("Instant Crush", "Daft Punk"),
            ("Take On Me", "a-ha"),
            ("Bohemian Rhapsody", "Queen"),
            ("Blinding Lights", "The Weeknd"),
            ("a synthwave mix", "various artists"),
        )
    ),
    "file_explorer": tuple(
        {"title": folder, "app": "File Explorer"}
        for folder in ("Downloads", "Documents", "Pictures", "Music", "Recycle Bin")
    ),
    "streaming_media": tuple(
        {"title": title, "app": app}
        for app, title in (
            ("Netflix", "the new mystery series"),
            ("Crunchyroll", "an anime finale"),
            ("Prime Video", "a sci-fi film"),
            ("Twitch", "the live stream"),
            ("VLC", "the downloaded movie"),
        )
    ),
    "messaging_call": tuple(
        {"title": title, "app": app}
        for app, title in (
            ("WhatsApp", "the group chat"),
            ("Telegram", "the project update"),
            ("Discord", "the study server"),
            ("Zoom", "the weekly meeting"),
            ("Microsoft Teams", "the planning call"),
        )
    ),
    "shopping": tuple(
        {"title": title, "app": app}
        for app, title in (
            ("Amazon", "a new keyboard"),
            ("Flipkart", "the sale page"),
            ("Myntra", "another outfit"),
            ("eBay", "a retro computer"),
            ("Steam Store", "a game on sale"),
        )
    ),
    "system_tools": tuple(
        {"title": title, "app": app}
        for app, title in (
            ("Task Manager", "CPU usage"),
            ("Windows Settings", "display settings"),
            ("Steam", "launcher settings"),
            ("Epic Games Launcher", "the library"),
            ("Task Manager", "memory usage"),
        )
    ),
    "youtube_video": tuple(
        {"title": title, "app": "YouTube"}
        for title in (
            "a keyboard repair guide",
            "a Blender tutorial",
            "a speedrun breakdown",
            "a cooking lesson",
            "a science documentary",
        )
    ),
    "low_battery": tuple(
        {"title": "low battery", "app": "Windows", "battery": value}
        for value in (8, 12, 16, 19, 20)
    ),
    "tab_hoarder": tuple(
        {"title": "browser tabs", "app": "Google Chrome", "tab_count": count, "ram_gb": ram}
        for count, ram in ((20, "2.6"), (24, "3.1"), (31, "4.0"), (42, "5.2"), (57, "6.7"))
    ),
    "spotify": tuple(
        {"title": title, "artist": artist, "app": "Spotify"}
        for title, artist in (
            ("Instant Crush", "Daft Punk"),
            ("No Surprises", "Radiohead"),
            ("Sweden", "C418"),
            ("From the Start", "Laufey"),
            ("a lo-fi study mix", "various artists"),
        )
    ),
    "pinterest": tuple(
        {"title": title, "app": "Pinterest"}
        for title in (
            "pixel-art character ideas",
            "cozy desk layouts",
            "retro computer builds",
            "anime sketch references",
            "weekend craft projects",
        )
    ),
    "social_media": tuple(
        {"title": title, "app": app}
        for app, title in (
            ("Reddit", "a programming discussion"),
            ("X", "your timeline"),
            ("Instagram", "an art feed"),
            ("Discord", "a study server"),
            ("TikTok", "a short video feed"),
        )
    ),
    "ai_chat": tuple(
        {"title": title, "app": app}
        for app in ("ChatGPT", "Gemini", "Claude", "Groq", "DeepSeek", "Perplexity", "Copilot")
        for title in (
            "a debugging question",
            "the project architecture",
            "a tricky concept",
            "a writing draft",
        )
    ),
    "github_work": tuple(
        {"title": title, "app": "GitHub"}
        for title in (
            "open pull requests",
            "the project issue list",
            "a feature branch",
            "release notes",
            "a code review",
        )
    ),
    "study_work": tuple(
        {"title": title, "app": app}
        for app, title in (
            ("Google Docs", "the project outline"),
            ("Microsoft Word", "the research draft"),
            ("Obsidian", "class notes"),
            ("Wikipedia", "the history article"),
            ("Coursera", "the course lesson"),
        )
    ),
    "creative_work": tuple(
        {"title": title, "app": app}
        for app, title in (
            ("Figma", "the landing page mockup"),
            ("Canva", "the presentation cover"),
            ("Photoshop", "the poster design"),
            ("Blender", "the low-poly scene"),
            ("CapCut", "the short video edit"),
        )
    ),
    "coding": tuple(
        {"title": title, "app": "Visual Studio Code"}
        for title in (
            "sensors.py in the pet project",
            "a failing unit test",
            "a PyQt widget",
            "a SQLite migration",
            "a new feature branch",
        )
    ),
    "gaming": tuple(
        {"title": title, "app": title}
        for title in ("Minecraft", "Stardew Valley", "Hades", "Celeste", "Terraria")
    ),
    "idle_desktop": tuple(
        {"title": "the desktop", "app": "Windows"}
        for _ in range(5)
    ),
    "high_ram": tuple(
        {"title": "memory use", "app": app, "ram_gb": ram}
        for app, ram in (
            ("Chrome", "8.0"),
            ("Visual Studio Code", "9.2"),
            ("a background browser", "7.4"),
            ("several open apps", "10.1"),
            ("a video editor", "11.3"),
        )
    ),
    "stacked_notifications": tuple(
        {"title": "the Action Center", "app": app, "unread_count": unread}
        for app, unread in (
            ("Discord", 8),
            ("Mail", 12),
            ("team chat", 17),
            ("social apps", 9),
            ("your apps", 21),
        )
    ),
    "user_chat": tuple(
        {"title": text, "app": "you"}
        for text in (
            "your latest message",
            "that question",
            "your friendly hello",
            "your tiny joke",
            "your helpful reminder",
        )
    ),
}


def iter_examples(example_count: int = 45_000) -> Iterator[dict[str, str]]:
    """Yield context/response pairs spanning every activity, mood, and clause set."""
    minimum = len(ACTIVITIES) * len(MOODS)
    if example_count < minimum:
        raise ValueError(f"example_count must be at least {minimum}.")
    pattern_count = 160
    maximum = minimum * pattern_count * min(len(entities) for entities in SCENARIOS.values())
    if example_count > maximum:
        raise ValueError(f"At most {maximum:,} unique response patterns are defined.")

    cycle_length = minimum * pattern_count
    candidate_cache: dict[tuple[str, str, int, str, str, str, str], tuple[str, ...]] = {}
    for index in count():
        if index >= example_count:
            return
        activity = ACTIVITIES[index % len(ACTIVITIES)]
        mood_index = (index // len(ACTIVITIES)) % len(MOODS)
        mood = MOODS[mood_index]
        pattern_index = (index // minimum) % pattern_count
        entity_index = (index // cycle_length) % len(SCENARIOS[activity])
        values = dict(SCENARIOS[activity][entity_index])
        values["time_of_day"] = ("morning", "afternoon", "evening", "late_night")[
            pattern_index % 3
        ]
        values["familiarity_level"] = (
            "new" if pattern_index % 2 == 0 else "trusted"
        )
        values["bond_tier"] = (
            "Stranger",
            "Acquaintance",
            "Tsundere Partner",
            "Trusted",
        )[pattern_index % 4]
        values["hunger_state"] = "hungry" if pattern_index % 5 == 0 else "sated"
        candidate_key = (
            activity,
            mood,
            entity_index,
            values["time_of_day"],
            values["familiarity_level"],
            values["bond_tier"],
            values["hunger_state"],
        )
        if candidate_key not in candidate_cache:
            candidate_cache[candidate_key] = tuple(
                compose_candidates(activity, values, mood)
            )
        candidates = candidate_cache[candidate_key]
        response = candidates[pattern_index % len(candidates)]
        context = (
            f"<ctx>activity={activity}|title={values.get('title', '')}|"
            f"artist={values.get('artist', '')}|app={values.get('app', '')}|"
            f"mood={mood}|ram_gb={values.get('ram_gb', '')}|"
            f"time={values['time_of_day']}|familiarity={values['familiarity_level']}|"
            f"bond={values['bond_tier']}|hunger={values['hunger_state']}|"
            f"unread_count={values.get('unread_count', 0)}</ctx>"
        )
        yield {
            "context": context,
            "response": response,
            "text": f"{context}<pet>{response}</pet>",
        }


def iter_feature_examples() -> Iterator[dict[str, str]]:
    """Yield original training examples for focus, care, and rich activity dialogue."""
    scenarios = {
        "low_battery": {"battery": 14},
        "tab_hoarder": {"tab_count": 24, "browser_memory_gb": "3.1"},
        "focus_distraction": {
            "distraction": "Pinterest",
            "goal": "finish the project report",
            "remaining": "18 minutes",
        },
        "break_reminder": {"minutes": 95},
        "late_night_care": {"hour": 2, "activity": "a music playlist"},
        "daily_recap": {
            "work_minutes": 125,
            "distraction_minutes": 38,
            "top_activity": "coding in VS Code",
            "song_line": "Your most-played song was “Instant Crush” by Daft Punk.",
        },
    }
    for kind, templates in SPECIAL_DIALOGUE.items():
        values = scenarios[kind]
        for index, template in enumerate(templates):
            mood = MOODS[index % len(MOODS)]
            response = _limit_training_line(
                safe_format(template, values),
                max_characters=230 if kind == "daily_recap" else 125,
                max_sentences=3 if kind == "daily_recap" else 2,
            )
            context = (
                f"<ctx>activity={kind}|mood={mood}|"
                f"goal={values.get('goal', '')}|mode={'work' if kind != 'late_night_care' else 'chill'}"
                "</ctx>"
            )
            yield {
                "context": context,
                "response": response,
                "text": f"{context}<pet>{response}</pet>",
            }
    for kind in (
        "youtube_video",
        "youtube_music",
        "spotify",
        "spotify_browsing",
        "pinterest",
        "social_media",
        "coding",
        "github_work",
        "study_work",
        "creative_work",
        "file_explorer",
        "streaming_media",
        "messaging_call",
        "shopping",
        "system_tools",
        "low_battery",
        "tab_hoarder",
        "gaming",
        "idle_desktop",
        "stacked_notifications",
        "high_ram",
    ):
        values = SCENARIOS[kind][0] if kind in SCENARIOS else {
            "title": "a paused playlist",
            "app": "Spotify",
        }
        rendered_values = {
            "title": values.get("title", "the current activity"),
            "artist": values.get("artist", "an artist"),
            "app": values.get("app", "the foreground app"),
            "ram_gb": values.get("ram_gb", "8.0"),
            "unread_count": values.get("unread_count", 8),
            "battery": values.get("battery", 14),
            "tab_count": values.get("tab_count", 24),
        }
        for index, template in enumerate(ACTIVITY_OBSERVATIONS[kind]):
            response = _limit_training_line(safe_format(template, rendered_values))
            context = (
                f"<ctx>activity={kind}|app={rendered_values['app']}|"
                f"title={rendered_values['title']}|"
                f"mood={MOODS[index % len(MOODS)]}|time={('morning', 'afternoon', 'late_night')[index % 3]}|"
                f"familiarity={'new' if index % 2 == 0 else 'trusted'}</ctx>"
            )
            yield {
                "context": context,
                "response": response,
                "text": f"{context}<pet>{response}</pet>",
            }
        for index, template in enumerate(ACTIVITY_FOLLOW_UPS[kind]):
            follow_up_values = {
                "minutes": 5 + index * 3,
                "activity_noun": _FOLLOW_UP_NOUNS.get(kind, "this activity"),
            }
            response = _limit_training_line(
                safe_format(template, follow_up_values)
            )
            context = (
                f"<ctx>activity={kind}|phase=follow_up|"
                f"minutes={follow_up_values['minutes']}|"
                f"mood={MOODS[index % len(MOODS)]}</ctx>"
            )
            yield {
                "context": context,
                "response": response,
                "text": f"{context}<pet>{response}</pet>",
            }
    for app in ("ChatGPT", "Gemini", "Claude", "Groq", "DeepSeek", "Perplexity", "Copilot"):
        for index, template in enumerate(AI_CHAT_DIALOGUE):
            values = {
                "app": app,
                "title": (
                    "a debugging question",
                    "the project architecture",
                    "a tricky concept",
                    "a writing draft",
                )[index % 4],
            }
            response = _limit_training_line(safe_format(template, values))
            context = (
                f"<ctx>activity=ai_chat|app={app}|title={values['title']}|"
                f"mood={MOODS[index % len(MOODS)]}</ctx>"
            )
            yield {
                "context": context,
                "response": response,
                "text": f"{context}<pet>{response}</pet>",
            }
    for familiarity, templates in FOCUS_PRAISE.items():
        for index, template in enumerate(templates):
            values = {"goal": "finish the project report"}
            response = _limit_training_line(safe_format(template, values))
            context = (
                f"<ctx>activity=focus_praise|mood={MOODS[index % len(MOODS)]}|"
                f"familiarity={familiarity}|goal={values['goal']}</ctx>"
            )
            yield {
                "context": context,
                "response": response,
                "text": f"{context}<pet>{response}</pet>",
            }
    for familiarity, templates in GOAL_COMPLETE_DIALOGUE.items():
        for index, template in enumerate(templates):
            values = {"goal": "finish the project report"}
            response = _limit_training_line(safe_format(template, values))
            context = (
                f"<ctx>activity=goal_complete|mood={MOODS[index % len(MOODS)]}|"
                f"familiarity={familiarity}|goal={values['goal']}</ctx>"
            )
            yield {
                "context": context,
                "response": response,
                "text": f"{context}<pet>{response}</pet>",
            }
    for kind, templates in CHAT_INTENT_DIALOGUE.items():
        for index, template in enumerate(templates):
            values = {"activity": ("coding", "watching a video", "studying")[index % 3]}
            response = _limit_training_line(safe_format(template, values))
            context = (
                f"<ctx>activity=direct_chat|intent={kind}|"
                f"mood={MOODS[index % len(MOODS)]}</ctx>"
            )
            yield {
                "context": context,
                "response": response,
                "text": f"{context}<pet>{response}</pet>",
            }
    for kind, templates in CARE_DIALOGUE.items():
        values = {"days": 3}
        for index, template in enumerate(templates):
            response = _limit_training_line(safe_format(template, values))
            context = (
                f"<ctx>activity=care|kind={kind}|bond_tier="
                f"{('Stranger', 'Acquaintance', 'Tsundere Partner', 'Trusted')[index % 4]}|"
                f"mood={MOODS[index % len(MOODS)]}</ctx>"
            )
            yield {
                "context": context,
                "response": response,
                "text": f"{context}<pet>{response}</pet>",
            }
    for intent, templates in TRUSTED_CHAT_DIALOGUE.items():
        for index, template in enumerate(templates):
            values = {"activity": ("coding", "watching a video")[index % 2]}
            response = _limit_training_line(safe_format(template, values))
            context = (
                f"<ctx>activity=direct_chat|intent={intent}|bond_tier=Trusted|"
                f"mood={MOODS[index % len(MOODS)]}</ctx>"
            )
            yield {
                "context": context,
                "response": response,
                "text": f"{context}<pet>{response}</pet>",
            }
    for intent, phrases in INTENT_EXAMPLES.items():
        templates = CHAT_INTENT_DIALOGUE.get(intent, CHAT_INTENT_DIALOGUE["general_chat"])
        for index, phrase in enumerate(phrases):
            response = _limit_training_line(
                safe_format(
                    templates[index % len(templates)],
                    {"activity": ("coding", "watching a video", "studying")[index % 3]},
                )
            )
            context = f"<ctx>activity=direct_chat|intent={intent}|utterance={phrase}</ctx>"
            yield {
                "context": context,
                "response": response,
                "text": f"{context}<pet>{response}</pet>",
            }
    for kind, templates in LATE_NIGHT_CHAT_DIALOGUE.items():
        for index, template in enumerate(templates):
            values = {"hour": 1 + index, "activity": "coding"}
            response = _limit_training_line(safe_format(template, values))
            context = (
                f"<ctx>activity=direct_chat|intent={kind}|time=late_night|"
                f"mood={MOODS[index % len(MOODS)]}</ctx>"
            )
            yield {
                "context": context,
                "response": response,
                "text": f"{context}<pet>{response}</pet>",
            }
    for kind, templates in COMPOUND_REACTIONS.items():
        values = {
            "previous": "coding",
            "current": "YouTube",
            "duration": 60,
            "hour": 1,
            "ram_percent": 91,
            "ram_display": "8.0 GB",
            "app": "Chrome",
            "battery": 14,
        }
        for index, template in enumerate(templates):
            response = _limit_training_line(safe_format(template, values))
            context = (
                f"<ctx>activity=compound|intent={kind}|"
                f"mood={MOODS[index % len(MOODS)]}</ctx>"
            )
            yield {
                "context": context,
                "response": response,
                "text": f"{context}<pet>{response}</pet>",
            }
    for kind, templates in SESSION_ARC_REACTIONS.items():
        for index, template in enumerate(templates):
            values = {
                "apps": "YouTube, Pinterest, and the browser",
                "activity": "coding",
            }
            response = _limit_training_line(safe_format(template, values))
            context = (
                f"<ctx>activity=session_arc|intent={kind}|"
                f"mood={MOODS[index % len(MOODS)]}</ctx>"
            )
            yield {
                "context": context,
                "response": response,
                "text": f"{context}<pet>{response}</pet>",
            }
    for kind, templates in UNKNOWN_CHAT_DIALOGUE.items():
        for index, template in enumerate(templates):
            values = {"activity": "watching a video"}
            response = _limit_training_line(safe_format(template, values))
            context = (
                f"<ctx>activity=direct_chat|intent=unknown|"
                f"fallback={kind}|mood={MOODS[index % len(MOODS)]}</ctx>"
            )
            yield {
                "context": context,
                "response": response,
                "text": f"{context}<pet>{response}</pet>",
            }


def write_dataset(
    output_path: str | Path = DEFAULT_OUTPUT,
    example_count: int = 60_000,
) -> int:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with destination.open("w", encoding="utf-8", newline="\n") as output:
        for example in iter_examples(example_count):
            output.write(json.dumps(example, ensure_ascii=False) + "\n")
            written += 1
        for example in iter_feature_examples():
            output.write(json.dumps(example, ensure_ascii=False) + "\n")
            written += 1
    expected_count = example_count + sum(1 for _ in iter_feature_examples())
    if written != expected_count:
        raise RuntimeError(
            f"Only generated {written} of {expected_count} expected examples."
        )
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--count", type=int, default=60_000)
    args = parser.parse_args()
    generated = write_dataset(args.output, args.count)
    print(f"Wrote {generated:,} original local examples to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
