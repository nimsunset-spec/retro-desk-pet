"""Offline intent matching and composed, grammatically complete pet dialogue."""

from __future__ import annotations

import json
import math
import random
import re
import time
from collections import deque
from difflib import SequenceMatcher
from typing import TYPE_CHECKING, Any

from brain.dialogue import (
    ACTIVITY_OBSERVATIONS,
    ACTIVITY_FOLLOW_UPS,
    AI_CHAT_DIALOGUE,
    FOCUS_PRAISE,
    GOAL_COMPLETE_DIALOGUE,
    MOOD_OPENERS,
    SHORT_MOOD_OPENERS,
    SPECIAL_DIALOGUE,
    compose_candidate_parts,
)
from brain.markov import (
    TrigramScorer,
    build_ngram_model,
    collect_dataset_texts,
    load_ngram_model,
)
from core.resources import resource_path

if TYPE_CHECKING:
    from core.memory import PetMemory
    from core.sensors import ActivitySnapshot

TOKEN_PATTERN = re.compile(r"[a-z0-9']+")
FALLBACK_CONFIDENCE_THRESHOLD = 0.30
UNKNOWN_RESPONSE = (
    "I am not sure what you mean yet. Try asking about my stats or your PC, "
    "tell me how you feel, or mention an app you have open."
)

MOOD_ALIASES = {
    "annoyed": "annoyed",
    "flustered": "flustered",
    "judging": "smug",
    "smug": "smug",
    "secretly_caring": "sleepy",
    "sleepy": "sleepy",
    "bored": "bored",
}
MOOD_SPRITES = {
    "annoyed": "sassy",
    "flustered": "happy",
    "smug": "sassy",
    "sleepy": "sleepy",
    "bored": "idle",
}
ACTIVITY_ALIASES = {
    "music": "spotify",
    "browsing": "social_media",
    "coding_slacking": "coding",
    "resource_audit": "high_ram",
    "notifications": "stacked_notifications",
    "idle": "idle_desktop",
}


def _tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.casefold())


def _word_boundary_limit(text: str, limit: int = 45) -> str:
    normalized = " ".join(text.split()).strip(" -|")
    if len(normalized) <= limit:
        return normalized
    boundary = normalized.rfind(" ", 0, limit + 1)
    return normalized[:boundary].rstrip(" -|") if boundary > 0 else normalized


def _limit_dialogue(text: str, limit: int = 125, max_sentences: int = 2) -> str:
    normalized = " ".join(text.split())
    sentences = re.split(r"(?<=[.!?])\s+", normalized)
    selected: list[str] = []
    for sentence in sentences:
        candidate = " ".join((*selected, sentence))
        if len(candidate) <= limit and len(selected) < max_sentences:
            selected.append(sentence)
            continue
        if not selected:
            clipped = sentence[: limit - 1]
            boundary = clipped.rfind(" ")
            if boundary > 0:
                clipped = clipped[:boundary]
            selected.append(clipped.rstrip(" ,;:-") + "…")
        break
    return " ".join(selected)


class BrainEngine:
    """Use a tiny local trigram scorer to select from safe response templates."""

    _INTENT_EMOTIONS = {
        "greeting": "playful",
        "praise": "proud",
        "scold": "sheepish",
        "feed": "delighted",
        "play": "delighted",
        "vent_frustration": "supportive",
        "ask_status": "curious",
        "goodbye": "wistful",
    }

    def __init__(self, seed: int | None = None) -> None:
        with resource_path("brain", "dataset.json").open("r", encoding="utf-8") as file:
            self.dataset: dict[str, Any] = json.load(file)
        self.intents = list(self.dataset["intents"])
        self._random = random.Random(seed)
        self._response_history: dict[str, deque[str]] = {}
        self.last_mentioned_title = ""
        self.current_activity_duration_seconds = 0.0
        self._current_activity_signature: tuple[str, str, str, str] | None = None
        self._current_activity_started_at = 0.0
        self._last_mentioned_activity_signature: tuple[str, str, str, str] | None = None
        self._backend_error: str | None = None
        model_path = resource_path("brain", "ngram_model.json")
        model = load_ngram_model(model_path)
        if model is None:
            model = build_ngram_model(collect_dataset_texts(self.dataset))
        self._scorer = TrigramScorer(model)
        self._examples_by_intent = {
            intent: [
                set(_tokenize(example))
                for example in content.get("examples", ())
                if _tokenize(example)
            ]
            for intent, content in self.dataset["intents"].items()
        }

    @property
    def backend(self) -> str:
        return "templates+trigram"

    @property
    def backend_error(self) -> str | None:
        return self._backend_error

    def _choose_response(self, category: str, responses: list[str]) -> str:
        if not responses:
            raise ValueError(f"No response templates configured for {category!r}.")
        history = self._response_history.setdefault(category, deque(maxlen=12))
        available = [response for response in responses if response not in history]
        selected = self._random.choice(available or responses)
        history.append(selected)
        return selected

    def _examples(self) -> list[tuple[str, str]]:
        augmentation = self.dataset.get("pattern_augmentation", {})
        prefixes = augmentation.get("prefixes", ())
        suffixes = augmentation.get("suffixes", ())
        examples: list[tuple[str, str]] = []
        for intent, content in self.dataset["intents"].items():
            for text in content["examples"]:
                examples.append((text, intent))
                examples.extend((f"{prefix}{text}", intent) for prefix in prefixes)
                examples.extend((f"{text}{suffix}", intent) for suffix in suffixes)
        return examples

    @staticmethod
    def _is_similar_response(candidate: str, recent_lines: list[str]) -> bool:
        candidate_words = set(_tokenize(candidate))
        for recent in recent_lines:
            if candidate.casefold().strip() == recent.casefold().strip():
                return True
            recent_words = set(_tokenize(recent))
            union = candidate_words | recent_words
            overlap = len(candidate_words & recent_words) / len(union) if union else 0.0
            if overlap >= 0.82 or SequenceMatcher(
                None,
                candidate.casefold(),
                recent.casefold(),
            ).ratio() >= 0.88:
                return True
        return False

    def _select_composed_response_parts(
        self,
        activity: str,
        values: dict[str, Any],
        mood: str,
        recent_lines: list[str],
        recent_openers: list[str] | None = None,
        recent_closers: list[str] | None = None,
    ) -> tuple[str, str, str]:
        activity = activity if activity in ACTIVITY_OBSERVATIONS else "user_chat"
        mood = mood if mood in MOOD_OPENERS else "bored"
        candidates = compose_candidate_parts(
            activity,
            values,
            mood,
            excluded_openers=recent_openers or (),
            excluded_closers=recent_closers or (),
        )
        lines_by_text = {
            f"{opener} {observation}".strip(): (opener, closer)
            for opener, observation, closer in candidates
        }
        novel = [
            line for line in lines_by_text
            if not self._is_similar_response(line, recent_lines)
        ]
        pool = novel or [
            line for line in lines_by_text
            if line.casefold().strip() not in {recent.casefold().strip() for recent in recent_lines}
        ] or list(lines_by_text)
        ranked = sorted(
            pool,
            key=lambda line: self._scorer.score(line) + self._random.random() * 0.025,
            reverse=True,
        )
        selected = self._choose_response(f"composed:{activity}:{mood}", ranked[:12])
        opener, closer = lines_by_text[selected]
        return selected, opener, closer

    def _select_composed_response(
        self,
        activity: str,
        values: dict[str, Any],
        mood: str,
        recent_lines: list[str],
    ) -> str:
        selected, _, _ = self._select_composed_response_parts(
            activity,
            values,
            mood,
            recent_lines,
        )
        return selected

    def _mood(self, pet_stats: dict[str, Any] | None, telemetry: dict[str, Any] | None) -> str:
        stats = pet_stats or {}
        sensors = telemetry or {}
        if (
            float(stats.get("happiness", 80.0)) < 30.0
            or float(stats.get("energy", 80.0)) < 25.0
        ):
            return "sleepy"
        requested = str(sensors.get("mood", ""))
        if requested in MOOD_ALIASES:
            return MOOD_ALIASES[requested]
        if float(sensors.get("ram_percent", 0.0)) >= 88.0:
            return "sleepy"
        if bool(sensors.get("late_night", False)):
            return "sleepy"
        return "smug"

    @staticmethod
    def _display_app(values: dict[str, Any]) -> str:
        activity = str(values.get("activity", ""))
        source = str(values.get("app_source", "")).casefold().replace("_", " ")
        social_apps = {
            "reddit": "Reddit",
            "twitter": "X",
            "x": "X",
            "instagram": "Instagram",
            "discord": "Discord",
            "tiktok": "TikTok",
            "facebook": "Facebook",
            "whatsapp": "WhatsApp",
            "telegram": "Telegram",
        }
        ai_apps = {
            "chatgpt": "ChatGPT",
            "claude": "Claude",
            "gemini": "Gemini",
            "copilot": "Copilot",
            "deepseek": "DeepSeek",
            "deepseak": "DeepSeek",
            "groq": "Groq",
            "perplexity": "Perplexity",
        }
        if activity == "social_media" and source in social_apps:
            return social_apps[source]
        if activity == "ai_chat" and source in ai_apps:
            return ai_apps[source]
        process = str(values.get("process_name", "")).replace("\\", "/").rsplit("/", 1)[-1]
        normalized = process.casefold().removesuffix(".exe")
        names = {
            "chrome": "Google Chrome",
            "msedge": "Microsoft Edge",
            "brave": "Brave",
            "firefox": "Firefox",
            "code": "Visual Studio Code",
            "spotify": "Spotify",
            "explorer": "File Explorer",
        }
        if normalized in names:
            return names[normalized]
        source = str(values.get("app_source", "")).replace("_", " ").strip()
        return source.title() if source else "the foreground app"

    @staticmethod
    def _safe_detail(values: dict[str, Any]) -> str:
        activity = str(values.get("activity", ""))
        media_source = str(values.get("media_source", "")).casefold()
        media_matches_foreground = (
            activity in {"spotify", "music"}
            and (not media_source or "spotify" in media_source)
        ) or (
            activity == "youtube_music"
            and (
                not media_source
                or any(name in media_source for name in ("chrome", "edge", "firefox", "brave"))
            )
        )
        candidates = [
            str((values.get("media_title") if media_matches_foreground else "") or ""),
            str(values.get("detail") or ""),
            str(values.get("active_filename") or ""),
            str(values.get("active_window_title") or ""),
        ]
        generic_browser_titles = {"zen browser feed", "browser feed", "zen browser"}
        detail = next(
            (
                candidate
                for candidate in candidates
                if candidate.strip()
                and " ".join(candidate.casefold().split()) not in generic_browser_titles
            ),
            "",
        )
        for suffix in (
            "Google Chrome",
            "Microsoft Edge",
            "Mozilla Firefox",
            "Zen Browser",
            "Visual Studio Code",
            "YouTube",
            "Spotify",
            "Pinterest",
            "ChatGPT",
            "Claude",
            "Gemini",
            "Copilot",
            "DeepSeek",
            "Groq",
            "Perplexity",
            "GitHub",
            "GitLab",
            "Google Docs",
            "Microsoft Word",
            "Google Sheets",
            "Microsoft Excel",
            "PowerPoint",
            "Google Slides",
            "Notion",
            "Obsidian",
            "Acrobat",
            "SumatraPDF",
            "Wikipedia",
            "Coursera",
            "Canvas",
            "Khan Academy",
            "Figma",
            "Canva",
            "Photoshop",
            "Illustrator",
            "Blender",
            "Premiere",
            "CapCut",
        ):
            delimiter = f" - {suffix}"
            if delimiter.casefold() in detail.casefold():
                detail = detail.rsplit(delimiter, 1)[0]
        if " in " in detail and values.get("activity") == "coding":
            filename, project = detail.split(" in ", 1)
            detail = f"{filename} in {project}"
        if " ".join(detail.casefold().split()) in generic_browser_titles:
            detail = ""
        fallback = (
            "the current tab"
            if activity
            in {
                "browsing",
                "web_search",
                "github_work",
                "study_work",
                "creative_work",
                "youtube_video",
                "youtube_music",
            }
            else "the current activity"
        )
        return _word_boundary_limit(detail, 45) or fallback

    def _track_activity_context(
        self,
        activity: str,
        values: dict[str, Any],
    ) -> tuple[str, bool, float]:
        title = self._safe_detail(values)
        artist = str(values.get("media_artist") or "").strip()
        app = self._display_app(values)
        signature = (
            activity.casefold(),
            title.casefold(),
            artist.casefold(),
            app.casefold(),
        )
        now = time.monotonic()
        if signature != self._current_activity_signature:
            self._current_activity_signature = signature
            self._current_activity_started_at = now
            self.current_activity_duration_seconds = 0.0
            self._last_mentioned_activity_signature = None
        else:
            self.current_activity_duration_seconds = max(
                0.0,
                now - self._current_activity_started_at,
            )
        is_media = activity in {"youtube_video", "youtube_music", "spotify"}
        already_mentioned = (
            is_media
            and bool(self.last_mentioned_title)
            and self._last_mentioned_activity_signature == signature
            and self.last_mentioned_title.casefold() == title.casefold()
        )
        return title, already_mentioned, self.current_activity_duration_seconds

    def _mark_title_mentioned(self, title: str) -> None:
        self.last_mentioned_title = title
        self._last_mentioned_activity_signature = self._current_activity_signature

    def _media_follow_up(
        self,
        activity: str,
        duration_seconds: float,
        mood: str,
    ) -> dict[str, str]:
        templates = ACTIVITY_FOLLOW_UPS[activity]
        minutes = max(1, int(duration_seconds // 60))
        line = self._choose_response(
            f"activity-follow-up:{activity}",
            [template.format(minutes=minutes) for template in templates],
        )
        return {
            "sprite": MOOD_SPRITES[mood],
            "mood": mood,
            "message": _limit_dialogue(line),
            "opener": "",
            "closer": "",
        }

    def context_reaction(
        self,
        snapshot: dict[str, Any] | ActivitySnapshot,
        memory: PetMemory | None = None,
    ) -> dict[str, str] | None:
        """Create a context-aware response using only the actual foreground snapshot."""
        values = snapshot if isinstance(snapshot, dict) else snapshot.as_dict()
        activity = str(values.get("activity", "other"))
        if activity == "other":
            self._track_activity_context(activity, values)
            return None
        if activity == "ai_chat":
            self._track_activity_context(activity, values)
            return self.ai_chat_reaction(values)

        unread = int(values.get("unread_notification_count", 0) or 0)
        ram_percent = float(values.get("ram_percent", 0.0) or 0.0)
        if unread >= 4:
            activity = "stacked_notifications"
        elif ram_percent >= 88:
            activity = "high_ram"
        else:
            if (
                activity == "spotify"
                and str(values.get("media_state", "")).casefold() == "paused"
                and not values.get("media_title")
            ):
                activity = "spotify_browsing"
            activity = ACTIVITY_ALIASES.get(activity, activity)
        if activity not in {
            "youtube_music",
            "youtube_video",
            "spotify",
            "spotify_browsing",
            "ai_chat",
            "pinterest",
            "social_media",
            "coding",
            "github_work",
            "study_work",
            "creative_work",
            "gaming",
            "idle_desktop",
            "high_ram",
            "stacked_notifications",
        }:
            self._track_activity_context(activity, values)
            return None

        mood = self._mood(None, values)
        detail, media_follow_up, duration_seconds = self._track_activity_context(
            activity,
            values,
        )
        if media_follow_up:
            return self._media_follow_up(activity, duration_seconds, mood)
        backgrounds = values.get("background_processes") or values.get("top_processes") or ()
        leading_app = ""
        if backgrounds:
            leading_app = str(backgrounds[0].get("name", "")).replace(".exe", "")
        composed_values = {
            "title": detail,
            "artist": str(values.get("media_artist") or "an artist"),
            "app": self._display_app(values) if activity != "high_ram" else leading_app or "background apps",
            "ram_gb": f"{float(values.get('ram_used_gb', 0.0) or 0.0):.1f}",
            "unread_count": unread,
        }
        recent_lines = memory.recent_spoken_lines(limit=30) if memory else []
        recent_openers = (
            memory.recent_response_phrases("opener", limit=10)
            if memory is not None
            else []
        )
        recent_closers = (
            memory.recent_response_phrases("closer", limit=10)
            if memory is not None
            else []
        )
        message, opener, closer = self._select_composed_response_parts(
            activity,
            composed_values,
            mood,
            recent_lines,
            recent_openers,
            recent_closers,
        )
        recent_sessions = (
            memory.recent_activity_switches().get(activity, 0)
            if memory is not None
            else 0
        )
        if recent_sessions >= 4 and activity in {
            "youtube_music",
            "youtube_video",
            "social_media",
        }:
            observation = message[len(opener):].strip()
            opener = f"Noted: detour number {recent_sessions}."
            message = f"{opener} {observation}"
        message = _limit_dialogue(message)
        if activity in {"youtube_video", "youtube_music", "spotify"}:
            self._mark_title_mentioned(detail)
        return {
            "sprite": MOOD_SPRITES[mood],
            "mood": mood,
            "message": message,
            "opener": opener,
            "closer": closer,
        }

    def ai_chat_reaction(
        self,
        snapshot: dict[str, Any] | ActivitySnapshot,
    ) -> dict[str, str]:
        """Tease the user about another AI while keeping the tone work-supportive."""
        values = snapshot if isinstance(snapshot, dict) else snapshot.as_dict()
        app = self._display_app(values)
        detail = _word_boundary_limit(self._safe_detail(values), 30)
        if detail.casefold() in {
            "the current activity",
            app.casefold(),
            "chatgpt",
            "claude",
            "gemini",
            "copilot",
            "deepseek",
            "groq",
            "perplexity",
        }:
            detail = "that question"
        responses = [
            template.format(app=app, title=detail)
            for template in AI_CHAT_DIALOGUE
        ]
        ranked = sorted(
            responses,
            key=lambda line: self._scorer.score(line) + self._random.random() * 0.025,
            reverse=True,
        )
        message = _limit_dialogue(self._choose_response("ai_chat", ranked[:12]))
        mood = self._random.choice(("annoyed", "flustered", "smug"))
        return {
            "sprite": MOOD_SPRITES[mood],
            "mood": mood,
            "message": message,
        }

    @staticmethod
    def _short_goal(goal: str) -> str:
        return _word_boundary_limit(goal, 120) or "your current goal"

    def mode_reaction(self, mode: str, goal: str = "") -> dict[str, str]:
        """Return a short, non-gamey response to a work/chill mode change."""
        if mode == "work":
            message = (
                "Work Mode, then. I will keep you on task, not because I am invested."
                if goal
                else "Fine, Work Mode. Let us get one useful thing done; I will be supervising."
            )
            mood = "smug"
        elif mode == "chill":
            message = "Chill Mode it is. Go enjoy your time; I was not planning to scold you."
            mood = "bored"
        else:
            raise ValueError(f"Unknown companion mode: {mode}")
        return {
            "sprite": MOOD_SPRITES[mood],
            "mood": mood,
            "message": _limit_dialogue(message),
        }

    def focus_distraction_reaction(
        self,
        snapshot: dict[str, Any] | ActivitySnapshot,
        goal: str,
        remaining_seconds: int | None,
    ) -> dict[str, str]:
        """Call out an entertainment activity during a timed work sprint."""
        values = snapshot if isinstance(snapshot, dict) else snapshot.as_dict()
        raw_activity = str(values.get("activity", "the distraction"))
        activity = raw_activity.replace("_", " ")
        app = self._display_app(values)
        detail = self._safe_detail(values)
        _, already_mentioned, _ = self._track_activity_context(raw_activity, values)
        distraction = (
            app
            if already_mentioned
            or detail.casefold() in {"the current activity", app.casefold()}
            else f"{app} ({detail})"
        )
        remaining = (
            f"{max(1, math.ceil(remaining_seconds / 60))} minutes"
            if remaining_seconds is not None
            else "the rest of your focus block"
        )
        line = self._random.choice(SPECIAL_DIALOGUE["focus_distraction"])
        message = line.format(
            distraction=distraction or activity,
            goal=self._short_goal(goal),
            remaining=remaining,
        )
        message = _limit_dialogue(message)
        if not already_mentioned and raw_activity in {
            "youtube_video",
            "youtube_music",
            "spotify",
        }:
            self._mark_title_mentioned(detail)
        return {"sprite": "sassy", "mood": "annoyed", "message": message}

    def chill_activity_reaction(
        self,
        snapshot: dict[str, Any] | ActivitySnapshot,
    ) -> dict[str, str] | None:
        """React to entertainment without reprimanding the user in Chill Mode."""
        values = snapshot if isinstance(snapshot, dict) else snapshot.as_dict()
        activity = str(values.get("activity", ""))
        if activity == "gaming":
            activity_key = "gaming"
        elif activity in {
            "youtube_music",
            "youtube_video",
            "spotify",
            "spotify_browsing",
            "pinterest",
            "social_media",
        }:
            activity_key = (
                "spotify_browsing"
                if activity == "spotify"
                and str(values.get("media_state", "")).casefold() == "paused"
                and not values.get("media_title")
                else ACTIVITY_ALIASES.get(activity, activity)
            )
            if activity_key not in ACTIVITY_OBSERVATIONS:
                activity_key = activity
        else:
            self._track_activity_context(activity, values)
            return None
        if activity_key not in ACTIVITY_OBSERVATIONS:
            activity_key = activity
        detail, media_follow_up, duration_seconds = self._track_activity_context(
            activity_key,
            values,
        )
        if media_follow_up:
            return self._media_follow_up(activity_key, duration_seconds, "bored")
        observation = self._random.choice(ACTIVITY_OBSERVATIONS[activity_key]).format(
            title=_word_boundary_limit(detail, 34),
            artist=_word_boundary_limit(str(values.get("media_artist") or "an artist"), 18),
            app=_word_boundary_limit(self._display_app(values), 16),
            ram_gb=f"{float(values.get('ram_used_gb', 0.0) or 0.0):.1f}",
            unread_count=int(values.get("unread_notification_count", 0) or 0),
        )
        mood = "bored"
        message = _limit_dialogue(observation)
        if activity_key in {"youtube_video", "youtube_music", "spotify"}:
            self._mark_title_mentioned(detail)
        return {
            "sprite": MOOD_SPRITES[mood],
            "mood": mood,
            "message": _limit_dialogue(message),
        }

    def focus_praise_reaction(
        self,
        goal: str,
        familiarity_level: str = "new",
        focus_streak: int = 0,
        completed_goal: bool = False,
    ) -> dict[str, str]:
        """Recognize a finished sprint or goal using accumulated familiarity."""
        level = (
            familiarity_level
            if familiarity_level in FOCUS_PRAISE
            else "new"
        )
        if completed_goal:
            line = self._random.choice(GOAL_COMPLETE_DIALOGUE[level])
            mood = "flustered" if level == "new" else "smug"
        else:
            line = self._random.choice(FOCUS_PRAISE[level])
            mood = "flustered" if level == "new" else "smug"
        message = line.format(goal=_word_boundary_limit(goal, 40) or "your goal")
        if focus_streak >= 3 and not completed_goal:
            message = f"{message} A {focus_streak}-day streak, too."
        message = _limit_dialogue(message)
        return {"sprite": MOOD_SPRITES[mood], "mood": mood, "message": message}

    def break_reminder_reaction(self, minutes: int = 90) -> dict[str, str]:
        line = self._random.choice(SPECIAL_DIALOGUE["break_reminder"])
        message = _limit_dialogue(line.format(minutes=max(90, int(minutes))))
        return {"sprite": "sleepy", "mood": "sleepy", "message": message}

    def late_night_care_reaction(self, hour: int, activity: str) -> dict[str, str]:
        line = self._random.choice(SPECIAL_DIALOGUE["late_night_care"])
        message = _limit_dialogue(
            line.format(hour=max(0, min(3, int(hour))), activity=activity)
        )
        return {"sprite": "sleepy", "mood": "sleepy", "message": message}

    def daily_recap_reaction(self, summary: dict[str, Any]) -> dict[str, str]:
        seconds = summary.get("category_seconds", {})
        work_minutes = round(float(seconds.get("focus_work", 0.0)) / 60)
        distraction_minutes = round(
            (
                float(seconds.get("entertainment_browsing", 0.0))
                + float(seconds.get("gaming", 0.0))
            )
            / 60
        )
        top_apps = summary.get("top_apps") or ()
        top_activity = str(top_apps[0].get("app", "")) if top_apps else "a little bit of everything"
        top_songs = summary.get("top_songs") or ()
        song_line = (
            f'Your top track was “{top_songs[0]["song"]}.”'
            if top_songs
            else "No one song dominated the soundtrack."
        )
        line = self._random.choice(SPECIAL_DIALOGUE["daily_recap"])
        message = _limit_dialogue(
            line.format(
                work_minutes=work_minutes,
                distraction_minutes=distraction_minutes,
                top_activity=_word_boundary_limit(top_activity, 32),
                song_line=_word_boundary_limit(song_line, 55),
            ),
            limit=230,
            max_sentences=3,
        )
        return {"sprite": "sassy", "mood": "smug", "message": message}

    def _emotion_response(self, emotion: str) -> dict[str, str]:
        responses = self.dataset.get("emotion_responses", {}).get(emotion)
        if responses is None:
            raise ValueError(f"No response profile configured for emotion {emotion!r}.")
        return {
            "sprite": responses["sprite"],
            "line": self._choose_response(f"emotion:{emotion}", responses["lines"]),
        }

    @staticmethod
    def _is_system_vitals_query(text: str) -> bool:
        tokens = set(_tokenize(text))
        return bool(
            tokens
            & {
                "pc",
                "computer",
                "system",
                "hardware",
                "cpu",
                "processor",
                "ram",
                "memory",
                "temperature",
                "temp",
                "battery",
            }
        )

    @staticmethod
    def _telemetry_number(telemetry: dict[str, Any], key: str) -> float | None:
        value = telemetry.get(key)
        if value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    def _system_vitals_response(self, telemetry: dict[str, Any] | None) -> str:
        sensors = telemetry or {}
        cpu = self._telemetry_number(sensors, "cpu_percent")
        ram = self._telemetry_number(sensors, "ram_percent")
        if cpu is None or ram is None:
            return "I couldn't read the live CPU and RAM sensors just now. They may be unavailable on this system."

        message = f"CPU at {cpu:.0f}%, RAM at {ram:.0f}%"
        ram_used = self._telemetry_number(sensors, "ram_used_gb")
        if ram_used is not None:
            message += f" ({ram_used:.1f} GB used)"
        message += "."
        battery = self._telemetry_number(sensors, "battery_percent")
        if battery is not None:
            power_state = "charging" if sensors.get("is_charging") else "on battery"
            message += f" Battery at {battery:.0f}% ({power_state})."
        return message

    def activity_reaction(
        self,
        activity: str,
        late_night: bool = False,
    ) -> dict[str, str] | None:
        reaction_key = "coding_late_night" if activity == "coding" and late_night else activity
        reaction = self.dataset.get("activity_reactions", {}).get(reaction_key)
        if reaction is None:
            return None
        mood = "sleepy" if late_night else "smug"
        lines = reaction.get("lines") or [reaction["message"]]
        message = self._choose_response(f"activity:{reaction_key}", lines)
        return {"sprite": MOOD_SPRITES[mood], "mood": mood, "message": message}

    def notification_reaction(self, app_name: str) -> dict[str, str]:
        reaction = self.dataset["notification_reactions"]
        safe_name = _word_boundary_limit(app_name, 45) or "an app"
        line = self._choose_response("notification", reaction["lines"])
        return {
            "sprite": "sassy",
            "mood": "annoyed",
            "message": _limit_dialogue(line.format(app=safe_name)),
        }

    def hardware_reaction(
        self,
        event: str,
        telemetry: dict[str, Any] | None = None,
    ) -> dict[str, str] | None:
        values = telemetry or {}
        if event == "low_battery":
            battery = self._telemetry_number(values, "battery_percent")
            if battery is None:
                return None
            line = self._choose_response(
                "hardware:low_battery",
                SPECIAL_DIALOGUE["low_battery"],
            )
            return {
                "sprite": "sassy",
                "mood": "annoyed",
                "message": _limit_dialogue(line.format(battery=f"{battery:.0f}")),
            }
        if event == "tab_hoarder":
            tab_count = int(self._telemetry_number(values, "tab_count") or 0)
            browser_memory_mb = self._telemetry_number(values, "browser_memory_mb") or 0.0
            browser_memory_gb = f"{browser_memory_mb / 1024.0:.1f}"
            lines = SPECIAL_DIALOGUE["tab_hoarder"]
            candidates = lines[:1] + lines[2:] if tab_count >= 20 else lines[1:2]
            line = self._choose_response("hardware:tab_hoarder", candidates)
            message = line.format(
                tab_count=tab_count,
                browser_memory_gb=browser_memory_gb,
            )
            return {
                "sprite": "sassy",
                "mood": "annoyed",
                "message": _limit_dialogue(message),
            }
        reaction = self.dataset.get("hardware_reactions", {}).get(event)
        if reaction is None:
            return None
        value_key = {
            "high_cpu": "cpu_percent",
            "high_ram": "ram_percent",
            "hot_temperature": "cpu_temperature_c",
        }.get(event)
        value = None if value_key is None else self._telemetry_number(values, value_key)
        if event == "hot_temperature" and value is None:
            value = self._telemetry_number(values, "system_temperature_c")
        if value is None:
            value = 0.0
        selected = self._choose_response(f"hardware:{event}", reaction["lines"])
        message = selected.format(value=value)
        if value_key is not None and "{value:" not in selected:
            metric = "temperature" if event == "hot_temperature" else (
                "CPU" if event == "high_cpu" else "RAM"
            )
            message += f" {metric} is at {value:.0f}{'°C' if event == 'hot_temperature' else '%' }."
        mood = "sleepy" if event == "hot_temperature" else "annoyed"
        return {
            "sprite": MOOD_SPRITES[mood],
            "mood": mood,
            "message": _limit_dialogue(message),
        }

    def idle_daydream(self) -> dict[str, str]:
        reaction = self.hardware_reaction("idle_thought")
        if reaction is None:
            raise RuntimeError("The idle-thought response bank is missing.")
        return reaction

    def ambient_reaction(
        self,
        snapshot: dict[str, Any] | ActivitySnapshot,
        memory: PetMemory | None = None,
    ) -> dict[str, str] | None:
        reaction = self.context_reaction(snapshot, memory)
        if reaction is not None:
            return reaction
        return self.idle_daydream()

    def action_reaction(self, action: str) -> dict[str, str]:
        responses = {
            "feed": (
                "A snack? I suppose you do have your moments. Thanks!",
                "Yum. Don't look so pleased with yourself; I was hungry.",
                "You fed me! I was absolutely not going to ask. Hmph.",
            ),
            "pet": (
                "That was nice. I will allow exactly one more pat.",
                "H-hey, that's actually kind of nice. Don't get used to it.",
                "Friendship points acquired. I was keeping score, obviously.",
            ),
            "play": (
                "Game on! Try to keep up with my superior pixel reflexes.",
                "Playing with me? Fine, but I am choosing the game.",
                "That was fun. I mean, adequate. My energy bar disagrees.",
            ),
        }
        message = self._choose_response(f"manual_action:{action}", list(responses[action]))
        mood = "flustered" if action == "pet" else "smug"
        return {
            "sprite": MOOD_SPRITES[mood],
            "mood": mood,
            "message": message,
        }

    def stats_reaction(
        self,
        stats: dict[str, Any],
        familiarity: dict[str, Any] | None = None,
    ) -> dict[str, str]:
        closer = self._choose_response(
            "stats",
            [
                "There. Your report. Try to look impressed.",
                "I compiled that for you. You are welcome, obviously.",
                "The numbers are fine. I checked twice, not because I care.",
            ],
        )
        familiarity_line = (
            f"Known {int(familiarity.get('days_known', 0))} days | "
            f"{int(familiarity.get('focus_streak', 0))}-day focus streak | "
            f"{str(familiarity.get('familiarity_level', 'new')).title()}\n"
            if familiarity
            else ""
        )
        message = (
            f"{stats['name']}  LV {stats['level']}\n"
            f"Hunger {stats['hunger']:.0f}%  Energy {stats['energy']:.0f}%\n"
            f"Happiness {stats['happiness']:.0f}%  XP {stats['friendship_xp']}\n"
            f"{familiarity_line}{closer}"
        )
        return {
            "sprite": MOOD_SPRITES["smug"],
            "mood": "judging",
            "message": message,
        }

    def poke_reaction(
        self,
        snapshot: dict[str, Any] | ActivitySnapshot,
        memory: PetMemory | None = None,
    ) -> dict[str, str]:
        values = snapshot if isinstance(snapshot, dict) else snapshot.as_dict()
        activity = self._safe_detail(values)
        recent_lines = memory.recent_spoken_lines(limit=30) if memory else []
        templates = [
            "You poked me while you're focused on {activity}. Rude. I was monitoring it professionally.",
            "Hey! I can see you're busy with {activity}. Not that I wanted your attention or anything.",
            "A poke? While {activity} is happening? Fine, you have my attention for exactly one pixel-second.",
            "I noticed that. You're doing {activity}, and apparently bothering me is also on the schedule.",
            "Don't poke me while I'm observing {activity}. ...Unless you have something to say.",
            "Busy with {activity}, are we? I was not waiting for a click. Obviously.",
            "That was a poke. I was watching you handle {activity}, not waiting around. Hmph.",
            "I see {activity} has competition for your attention. It is me. Don't make this weird.",
        ]
        available = [
            line for line in templates
            if not self._is_similar_response(line.format(activity=activity), recent_lines)
        ]
        template = self._choose_response("poke", available or templates)
        return {
            "sprite": "sassy",
            "mood": "annoyed",
            "message": template.format(activity=activity),
        }

    def notification_count_reaction(
        self,
        unread_count: int,
        memory: PetMemory | None = None,
    ) -> dict[str, str]:
        templates = [
            "You have {count} unread notifications stacked up. I am not judging. Much.",
            "{count} notifications are waiting for you. Your little red badges are multiplying.",
            "The Action Center says {count} unread. I can ignore them for you. Kidding. Mostly.",
            "There are {count} unread notifications now. Your inbox is getting clingy.",
            "{count} unread pings. Should I organize them, or would that be too helpful?",
            "Notification count: {count}. I noticed before you did. Don't make a big deal of it.",
        ]
        recent_lines = memory.recent_spoken_lines(limit=30) if memory else []
        available = [
            line for line in templates
            if not self._is_similar_response(line.format(count=unread_count), recent_lines)
        ]
        template = self._choose_response(
            "notification_count",
            available or templates,
        )
        return {
            "sprite": "sassy",
            "mood": "annoyed",
            "message": template.format(count=unread_count),
        }

    def _fallback_scores(self, text: str) -> dict[str, float]:
        query = set(_tokenize(text))
        scores: dict[str, float] = {}
        for intent, examples in self._examples_by_intent.items():
            best = 0.0
            for example in examples:
                union = query | example
                if union:
                    best = max(best, len(query & example) / len(union))
            scores[intent] = best
        return scores

    def predict_intent(self, text: str, telemetry: dict[str, Any] | None = None) -> tuple[str, float]:
        if not text.strip():
            raise ValueError("Input text cannot be empty.")
        scores = self._fallback_scores(text)
        intent, confidence = max(scores.items(), key=lambda item: item[1])
        return (intent, confidence) if confidence >= FALLBACK_CONFIDENCE_THRESHOLD else ("unknown", confidence)

    def respond(
        self,
        text: str,
        telemetry: dict[str, Any] | None = None,
        pet_stats: dict[str, Any] | None = None,
        memory: PetMemory | None = None,
    ) -> dict[str, Any]:
        """Respond immediately without loading a neural-network runtime."""
        if not text.strip():
            raise ValueError("Input text cannot be empty.")
        if self._is_system_vitals_query(text):
            emotion = "sarcastic" if (
                float((telemetry or {}).get("cpu_percent", 0.0)) > 80.0
                or float((telemetry or {}).get("ram_percent", 0.0)) > 85.0
            ) else "curious"
            emotional = self._emotion_response(emotion)
            return {
                "intent": "ask_status",
                "mood": self._mood(pet_stats, telemetry),
                "emotion": emotion,
                "sprite": emotional["sprite"],
                "response": _limit_dialogue(self._system_vitals_response(telemetry)),
                "confidence": 1.0,
                "backend": self.backend,
            }

        from core.sensors import SystemMonitor

        activity = SystemMonitor._detect_activity(text.casefold())
        if activity not in {"other", "idle_desktop"}:
            reaction = self.activity_reaction(
                activity,
                late_night=bool((telemetry or {}).get("late_night", False)),
            )
            if reaction is not None:
                return {
                    "intent": "activity_comment",
                    "mood": reaction["mood"],
                    "emotion": reaction["mood"],
                    "sprite": reaction["sprite"],
                    "response": _limit_dialogue(reaction["message"]),
                    "confidence": 1.0,
                    "backend": self.backend,
                }

        intent, confidence = self.predict_intent(text, telemetry)
        if intent == "unknown":
            return {
                "intent": intent,
                "mood": self._mood(pet_stats, telemetry),
                "emotion": "curious",
                "sprite": "idle",
                "response": _limit_dialogue(UNKNOWN_RESPONSE),
                "confidence": confidence,
                "backend": self.backend,
            }

        mood = self._mood(pet_stats, telemetry)
        emotion = self._INTENT_EMOTIONS.get(intent, "curious")
        emotional = self._emotion_response(emotion)
        recent_openers = (
            memory.recent_response_phrases("opener", limit=10)
            if memory is not None
            else []
        )
        recent_closers = (
            memory.recent_response_phrases("closer", limit=10)
            if memory is not None
            else []
        )
        available_openers = [
            phrase for phrase in SHORT_MOOD_OPENERS[mood] if phrase not in recent_openers
        ] or list(SHORT_MOOD_OPENERS[mood])
        opener = self._random.choice(available_openers)
        closer = ""
        response = _limit_dialogue(f"{opener} {emotional['line']}")
        return {
            "intent": intent,
            "mood": mood,
            "emotion": emotion,
            "sprite": MOOD_SPRITES[mood] if mood in MOOD_SPRITES else emotional["sprite"],
            "response": response,
            "opener": opener,
            "closer": closer,
            "confidence": confidence,
            "backend": self.backend,
        }

    def proactive_alerts(
        self,
        telemetry: dict[str, Any] | None = None,
        pet_stats: dict[str, Any] | None = None,
    ) -> list[str]:
        sensors = telemetry or {}
        stats = pet_stats or {}
        active: set[str] = set()
        battery = sensors.get("battery_percent")
        if battery is not None and float(battery) <= 15.0:
            active.add("low_battery")
        if sensors.get("late_night", False):
            active.add("late_night")
        if float(stats.get("hunger", 0.0)) >= 75.0:
            active.add("pet_hungry")
        if float(stats.get("energy", 100.0)) <= 20.0:
            active.add("pet_tired")
        return [
            alert["message"]
            for alert in self.dataset["proactive_alerts"]
            if alert["condition"] in active
        ]
