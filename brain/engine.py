"""Offline intent matching and composed, grammatically complete pet dialogue."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import operator
import random
import re
import time
from collections import deque
from difflib import SequenceMatcher
from typing import TYPE_CHECKING, Any

from brain.dialogue import (
    APP_LEVEL_OBSERVATIONS,
    ACTIVITY_OBSERVATIONS,
    ACTIVITY_FOLLOW_UPS,
    CARE_DIALOGUE,
    CHAT_INTENT_DIALOGUE,
    COMPOUND_REACTIONS,
    _FOLLOW_UP_NOUNS,
    LATE_NIGHT_CHAT_DIALOGUE,
    AI_CHAT_DIALOGUE,
    FOCUS_PRAISE,
    GOAL_COMPLETE_DIALOGUE,
    MOOD_OPENERS,
    SHORT_MOOD_OPENERS,
    TRUSTED_CHAT_DIALOGUE,
    SESSION_ARC_REACTIONS,
    SPECIAL_DIALOGUE,
    UNKNOWN_CHAT_DIALOGUE,
    compose_candidate_parts,
    safe_format,
)
from core.reminders import parse_reminder_request
from core.memory import humanize_activity_name, is_generic_track_name
from brain.markov import (
    CandidateQualityReranker,
    TrigramScorer,
    build_ngram_model,
    collect_dataset_texts,
    load_ngram_model,
)
from brain.intent import classify_intent, train_intent_model
from core.resources import resource_path

if TYPE_CHECKING:
    from core.memory import PetMemory
    from core.sensors import ActivitySnapshot

TOKEN_PATTERN = re.compile(r"[a-z0-9']+")
FALLBACK_CONFIDENCE_THRESHOLD = 0.30
_ENTITY_METADATA = re.compile(
    r"\s*[\[(]\s*(?:official(?:\s+(?:music\s+)?video)?|lyrics?|mv|audio|"
    r"4k|1080p|720p|hd|visuali[sz]er)\s*[\])]",
    re.IGNORECASE,
)
_ENTITY_SITE_SUFFIXES = (
    "YouTube Music", "YouTube", "Spotify Premium", "Spotify Free", "Spotify",
    "Vimeo", "Twitch", "Netflix", "Crunchyroll", "Prime Video", "Disney+",
    "Google Search", "DuckDuckGo", "Bing", "Google Chrome", "Chrome",
    "Microsoft Edge", "Edge", "Mozilla Firefox", "Firefox", "Zen Browser",
    "Helium", "Brave", "Opera", "Vivaldi", "Arc", "Tor Browser", "Waterfox",
    "Floorp", "Thorium",
)
_GENERIC_ENTITY_NAMES = {
    "new tab", "start page", "home", "home page", "youtube", "youtube music",
    "youtube premium", "spotify", "spotify free", "spotify premium", "vlc",
    "media player", "netflix", "crunchyroll", "prime video", "disney+", "twitch",
    "google chrome", "chrome", "microsoft edge", "edge", "firefox",
    "mozilla firefox", "zen browser", "helium", "brave", "opera", "vivaldi",
    "arc", "tor browser", "waterfox", "floorp", "chatgpt", "claude", "gemini",
    "copilot", "deepseek", "groq", "perplexity", "discord", "whatsapp",
    "telegram", "zoom", "microsoft teams", "teams", "google meet", "github",
    "task manager", "windows settings", "file explorer", "visual studio code",
    "pinterest", "reddit", "instagram", "twitter", "x", "tiktok", "facebook",
    "browser feed", "zen browser feed", "pinterest home feed", "thorium",
}


def humanize_entity(raw_title: str, category: str) -> str:
    """Clean an app/media title for speech; return empty for generic app labels."""
    title = " ".join(str(raw_title or "").split()).strip(" \t\r\n-—|")
    title = re.sub(r"^(?:[•●]\s*|\(\d+\)\s*)+", "", title)
    if not title:
        return ""
    title = title.split("|", 1)[0].strip()
    browser_suffix = re.search(r"\s+(?:-|—)\s+([^—-]+)$", title)
    if browser_suffix and "browser" in browser_suffix.group(1).casefold():
        title = title[: browser_suffix.start()].rstrip()
    title = _ENTITY_METADATA.sub("", title)
    suffix_pattern = r"\s+(?:-|—)\s+(?:" + "|".join(
        re.escape(suffix) for suffix in _ENTITY_SITE_SUFFIXES
    ) + r")\s*$"
    title = re.sub(suffix_pattern, "", title, flags=re.IGNORECASE).strip(" \t-—|")
    title = re.sub(
        r"^(?:chatgpt|gemini|claude)\s*[:—-]\s*"
        r"(?:chat|ask anything|new chat|ai chat)\b.*$",
        "",
        title,
        flags=re.IGNORECASE,
    )
    title = re.sub(r"\s+", " ", title).strip(" \"'“”‘’")
    normalized = " ".join(title.casefold().split())
    category_names = {
        "youtube_video": {"youtube", "youtube video"},
        "youtube_music": {"youtube", "youtube music"},
        "spotify": {"spotify"},
        "streaming_media": {
            "netflix", "crunchyroll", "prime video", "disney+", "twitch",
            "vlc", "mpv", "media player",
        },
        "messaging_call": {
            "discord", "whatsapp", "telegram", "zoom", "microsoft teams",
            "google meet",
        },
        "shopping": {"amazon", "flipkart", "myntra", "ebay", "steam store"},
        "system_tools": {
            "task manager", "windows settings", "steam", "epic games launcher",
        },
        "ai_chat": {
            "chatgpt", "claude", "gemini", "copilot", "deepseek", "groq",
            "perplexity",
        },
        "github_work": {"github", "gitlab"},
        "study_work": {
            "google docs", "microsoft word", "notion", "obsidian", "acrobat",
            "sumatrapdf", "wikipedia", "coursera", "canvas", "khan academy",
            "google sheets", "microsoft excel", "excel", "powerpoint",
            "google slides",
        },
        "creative_work": {
            "figma", "canva", "photoshop", "illustrator", "blender", "premiere",
            "capcut",
        },
        "social_media": {
            "reddit", "twitter", "x", "instagram", "discord", "tiktok",
            "facebook", "whatsapp", "telegram",
        },
        "pinterest": {"pinterest"},
        "idle_desktop": {"desktop", "the desktop"},
        "file_explorer": {"file explorer"},
        "coding": {"visual studio code", "vscode", "code"},
    }
    if normalized in _GENERIC_ENTITY_NAMES or normalized in category_names.get(category, set()):
        return ""
    for opening, closing in (("(", ")"), ("[", "]"), ("{", "}")):
        while title.count(opening) > title.count(closing):
            title = title[: title.rfind(opening)].rstrip()
    if not title:
        return ""
    normalized = " ".join(title.casefold().split())
    if normalized in _GENERIC_ENTITY_NAMES or normalized in category_names.get(category, set()):
        return ""
    if len(title) <= 32:
        return title

    budget = 29
    prefix = title[:budget]
    punctuation_boundaries = [
        prefix.rfind(character)
        for character in (".", ",", ";", ":", "!", "?", "—", "-")
    ]
    punctuation_boundary = max(punctuation_boundaries)
    word_boundary = prefix.rfind(" ")
    boundary = (
        punctuation_boundary + 1
        if punctuation_boundary >= int(budget * 0.55)
        else word_boundary
    )
    if boundary <= 0:
        return ""
    prefix = prefix[:boundary].rstrip(" ,;:-—")
    for opening, closing in (("(", ")"), ("[", "]"), ("{", "}")):
        if prefix.count(opening) > prefix.count(closing):
            prefix = prefix[: prefix.rfind(opening)].rstrip()
    prefix = prefix.rstrip(" ,;:-—")
    if not prefix or len(prefix) + 3 > 32:
        return ""
    return f"{prefix}..."
MOOD_ALIASES = {
    "annoyed": "annoyed",
    "flustered": "flustered",
    "judging": "smug",
    "smug": "smug",
    "secretly_caring": "sleepy",
    "sleepy": "sleepy",
    "bored": "bored",
    "hungry_cranky": "hungry_cranky",
}
MOOD_SPRITES = {
    "annoyed": "sassy",
    "flustered": "happy",
    "smug": "sassy",
    "sleepy": "sleepy",
    "bored": "idle",
    "hungry_cranky": "hungry",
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
    """Use lightweight local language scoring to select safe response templates."""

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
        self._spoken_template_history: deque[tuple[str, str, str]] = deque(maxlen=30)
        self._last_template_id = ""
        self.last_mentioned_title = ""
        self.current_activity_duration_seconds = 0.0
        self.prev_category = ""
        self.prev_duration_sec = 0.0
        self.current_time_bucket = ""
        self._current_activity_signature: tuple[str, str, str, str] | None = None
        self._current_activity_started_at = 0.0
        self._activity_arc: deque[tuple[float, str, str]] = deque(maxlen=5)
        self._last_session_arc_key: tuple[str, str, str, float] | None = None
        self._last_mentioned_activity_signature: tuple[str, str, str, str] | None = None
        self._last_compound_transition_key: tuple[str, str, float] | None = None
        self._last_compound_stress_key: tuple[str, str, str] | None = None
        self._response_lengths: deque[int] = deque(maxlen=30)
        self._backend_error: str | None = None
        self._custom_lines: dict[str, Any] = {
            "keyword_triggers": [],
            "extra_reactions": {},
            "site_categories": {},
        }
        model_path = resource_path("brain", "ngram_model.json")
        model = load_ngram_model(model_path)
        if model is None:
            model = build_ngram_model(collect_dataset_texts(self.dataset))
        self._scorer = TrigramScorer(model)
        self._reranker = CandidateQualityReranker(self._scorer)
        candidate_intent_model = model.get("intent_model")
        self._intent_model = (
            candidate_intent_model
            if isinstance(candidate_intent_model, dict)
            else train_intent_model()
        )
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

    def set_custom_lines(self, data: dict[str, Any]) -> None:
        """Replace the validated user-provided line set."""
        self._custom_lines = {
            "keyword_triggers": list(data.get("keyword_triggers", ())),
            "extra_reactions": dict(data.get("extra_reactions", {})),
            "site_categories": dict(data.get("site_categories", {})),
        }

    @staticmethod
    def safe_calculate(expression: str) -> str:
        """Evaluate a bounded arithmetic expression from a strict AST allowlist."""
        if not expression.strip() or len(expression) > 120:
            raise ValueError("Expression is empty or too long.")
        tree = ast.parse(expression, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 64:
            raise ValueError("Expression is too complex.")
        binary_operators: dict[type[ast.operator], Any] = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
            ast.FloorDiv: operator.floordiv,
            ast.Mod: operator.mod,
            ast.Pow: operator.pow,
        }
        unary_operators: dict[type[ast.unaryop], Any] = {
            ast.UAdd: operator.pos,
            ast.USub: operator.neg,
        }

        def evaluate(node: ast.AST, depth: int = 0) -> int | float:
            if depth > 16:
                raise ValueError("Expression is nested too deeply.")
            if isinstance(node, ast.Constant):
                if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                    raise ValueError("Only numeric values are allowed.")
                value: int | float = node.value
            elif isinstance(node, ast.BinOp):
                operation = binary_operators.get(type(node.op))
                if operation is None:
                    raise ValueError("That operator is not allowed.")
                left = evaluate(node.left, depth + 1)
                right = evaluate(node.right, depth + 1)
                if isinstance(node.op, ast.Pow) and abs(right) > 100:
                    raise ValueError("Exponent is too large.")
                value = operation(left, right)
            elif isinstance(node, ast.UnaryOp):
                operation = unary_operators.get(type(node.op))
                if operation is None:
                    raise ValueError("That unary operator is not allowed.")
                value = operation(evaluate(node.operand, depth + 1))
            else:
                raise ValueError("Only basic arithmetic is allowed.")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("The result is outside the supported range.")
            if abs(value) > 1e60 or (isinstance(value, int) and value.bit_length() > 200):
                raise ValueError("The result is outside the supported range.")
            return value

        result = evaluate(tree.body)
        if isinstance(result, float):
            return format(result, ".12g")
        return str(result)

    @staticmethod
    def _looks_like_arithmetic(text: str) -> bool:
        return (
            len(text) <= 120
            and re.fullmatch(r"[\d\s.+\-*/()%]+", text) is not None
            and re.search(r"[+*/%]|\d\s*-\s*\d", text) is not None
        )

    @staticmethod
    def _duration_label(seconds: int) -> str:
        if seconds % 3600 == 0:
            return f"{seconds // 3600}h"
        if seconds % 60 == 0:
            return f"{seconds // 60}m"
        return f"{seconds}s"

    def _custom_keyword_response(self, text: str) -> str | None:
        lowered = text.casefold()
        for trigger in self._custom_lines["keyword_triggers"]:
            if any(keyword.casefold() in lowered for keyword in trigger["keywords"]):
                return _limit_dialogue(self._random.choice(trigger["responses"]))
        return None

    def _custom_activity_lines(self, activity: str) -> list[str]:
        responses = self._custom_lines["extra_reactions"].get(activity, [])
        return [line for line in responses if isinstance(line, str) and line.strip()]

    def reminder_reaction(self, message: str) -> dict[str, str]:
        safe_message = _word_boundary_limit(message, 60) or "your timer"
        line = self._choose_response(
            "reminder-expired",
            (
                f"Your reminder: {safe_message}. Do it now; I am not asking twice.",
                f"Time is up for {safe_message}. You are welcome, obviously.",
                f"{safe_message} is waiting. Go handle it before I start nagging.",
            ),
        )
        return {
            "sprite": "sassy",
            "mood": "annoyed",
            "message": _limit_dialogue(line),
            "opener": "",
            "closer": "",
        }

    @staticmethod
    def _template_identifier(category: str, template: str) -> str:
        digest = hashlib.sha256(f"{category}\0{template}".encode("utf-8")).hexdigest()
        return f"{category}:{digest[:16]}"

    @staticmethod
    def _opening_prefix(message: str) -> str:
        return " ".join(_tokenize(message)[:3])

    def _replace_latest_response(self, template_id: str, message: str) -> None:
        if self._spoken_template_history and self._spoken_template_history[-1][0] == template_id:
            self._spoken_template_history[-1] = (
                template_id,
                " ".join(message.casefold().split()),
                self._opening_prefix(message),
            )

    def _choose_response(
        self,
        category: str,
        responses: list[str],
        memory: PetMemory | None = None,
        template_ids: list[str] | None = None,
        prefer_first: bool = False,
    ) -> str:
        if not responses:
            raise ValueError(f"No response templates configured for {category!r}.")
        ids = template_ids or [
            self._template_identifier(category, response) for response in responses
        ]
        if len(ids) != len(responses):
            raise ValueError("Each response template must have a matching template ID.")
        recent = list(self._spoken_template_history)
        if memory is not None:
            recent.extend(
                (
                    row["template_id"],
                    row["normalized_line"],
                    row["opener_prefix"],
                )
                for row in memory.recent_spoken_templates(limit=30)
            )
        recent_ids = {row[0] for row in recent}
        recent_lines = {row[1].casefold().strip() for row in recent}
        most_recent_prefix = ""
        if memory is not None:
            prefixes = memory.recent_opener_prefixes(limit=1)
            most_recent_prefix = prefixes[0] if prefixes else ""
        if not most_recent_prefix and self._spoken_template_history:
            most_recent_prefix = self._spoken_template_history[-1][2]

        candidates = [
            index
            for index, response in enumerate(responses)
            if ids[index] not in recent_ids
            and response.casefold().strip() not in recent_lines
            and self._opening_prefix(response) != most_recent_prefix
        ]
        if not candidates:
            candidates = [
                index
                for index, response in enumerate(responses)
                if response.casefold().strip() not in recent_lines
                and self._opening_prefix(response) != most_recent_prefix
            ]
        if not candidates:
            recency: dict[str, int] = {}
            for index, (template_id, _, _) in enumerate(recent):
                recency.setdefault(template_id, index)
            least_recent = max(
                range(len(responses)),
                key=lambda index: recency.get(ids[index], -1),
            )
            candidates = [least_recent]
        selected_index = candidates[0] if prefer_first else self._random.choice(candidates)
        selected = responses[selected_index]
        selected_id = ids[selected_index]
        normalized = " ".join(selected.casefold().split())
        prefix = self._opening_prefix(selected)
        self._last_template_id = selected_id
        self._spoken_template_history.append((selected_id, normalized, prefix))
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
        selected, opener, closer, _ = self._select_composed_response_record(
            activity,
            values,
            mood,
            recent_lines,
            recent_openers,
            recent_closers,
        )
        return selected, opener, closer

    def _select_composed_response_record(
        self,
        activity: str,
        values: dict[str, Any],
        mood: str,
        recent_lines: list[str],
        recent_openers: list[str] | None = None,
        recent_closers: list[str] | None = None,
        memory: PetMemory | None = None,
    ) -> tuple[str, str, str, str]:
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
        context = " ".join(
            str(values.get(key, ""))
            for key in ("activity", "title", "app", "time_of_day", "familiarity_level", "ram_gb")
        )
        ranked = self._reranker.rerank(
            pool,
            context,
            self._response_lengths,
            limit=12,
            relationship_tier=str(values.get("bond_tier", "Stranger")),
            hunger_state=str(values.get("hunger_state", "sated")),
            activity_category=activity,
            time_of_day=str(values.get("time_of_day", "")),
        )
        selected = self._choose_response(
            f"composed:{activity}:{mood}",
            ranked,
            memory,
            prefer_first=True,
        )
        self._response_lengths.append(len(selected))
        opener, closer = lines_by_text[selected]
        return selected, opener, closer, self._last_template_id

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
        if float(stats.get("hunger", 100.0)) < 15.0:
            return "hungry_cranky"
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
        raw_source = str(values.get("app_source", "")).strip()
        source = raw_source.casefold().replace("_", " ")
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
        if activity in {"browsing", "web_search", "idle_browsing"} and raw_source:
            return humanize_activity_name(raw_source)
        process = str(values.get("process_name", "")).replace("\\", "/").rsplit("/", 1)[-1]
        normalized_process = re.sub(r"\.exe$", "", process.casefold())
        if normalized_process:
            return humanize_activity_name(normalized_process)
        if raw_source and source not in {
            "browsing",
            "web search",
            "idle browsing",
            "idle desktop",
        }:
            return humanize_activity_name(raw_source)
        return "your browser" if source in {"browsing", "web search", "idle browsing"} else "the foreground app"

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
            "Chrome",
            "Microsoft Edge",
            "Edge",
            "Mozilla Firefox",
            "Firefox",
            "Zen Browser",
            "Zen",
            "Helium",
            "Brave",
            "Opera",
            "Vivaldi",
            "Arc",
            "Tor Browser",
            "Waterfox",
            "Floorp",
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
        detail = humanize_entity(detail, activity)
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
                "file_explorer",
                "streaming_media",
                "messaging_call",
                "shopping",
                "system_tools",
            }
            else "the current activity"
        )
        return _word_boundary_limit(detail, 45) or fallback

    def _is_app_level_title(
        self,
        activity: str,
        values: dict[str, Any],
        clean_title: str,
    ) -> bool:
        normalized_title = " ".join(clean_title.casefold().split())
        if normalized_title in {
            "",
            "the current tab",
            "the current activity",
            "that question",
        }:
            return True
        app_names = {
            " ".join(self._display_app(values).casefold().split()),
            " ".join(str(values.get("app_source", "")).casefold().replace("_", " ").split()),
        }
        activity_apps = {
            "ai_chat": {
                "chatgpt",
                "claude",
                "gemini",
                "copilot",
                "deepseek",
                "groq",
                "perplexity",
            },
            "messaging_call": {
                "discord",
                "whatsapp",
                "telegram",
                "zoom",
                "microsoft teams",
                "teams",
                "google meet",
            },
        }
        app_names.update(activity_apps.get(activity, set()))
        return normalized_title in app_names

    def _track_activity_context(
        self,
        activity: str,
        values: dict[str, Any],
    ) -> tuple[str, bool, float]:
        title = self._safe_detail(values)
        artist = str(values.get("media_artist") or "").strip()
        app = self._display_app(values)
        arc_app = str(values.get("app_source") or app).strip()
        signature = (
            activity.casefold(),
            title.casefold(),
            artist.casefold(),
            app.casefold(),
        )
        now = time.monotonic()
        if signature != self._current_activity_signature:
            self.prev_category = (
                self._current_activity_signature[0]
                if self._current_activity_signature is not None
                else ""
            )
            self.prev_duration_sec = (
                max(0.0, now - self._current_activity_started_at)
                if self._current_activity_signature is not None
                else 0.0
            )
            self._current_activity_signature = signature
            self._current_activity_started_at = now
            self.current_activity_duration_seconds = 0.0
            self._last_mentioned_activity_signature = None
            if not self._activity_arc or (
                self._activity_arc[-1][1] != activity.casefold()
                or self._activity_arc[-1][2].casefold() != arc_app.casefold()
            ):
                self._activity_arc.append((now, activity.casefold(), arc_app))
        else:
            self.current_activity_duration_seconds = max(
                0.0,
                now - self._current_activity_started_at,
            )
        is_media = activity in ACTIVITY_FOLLOW_UPS
        already_mentioned = (
            is_media
            and bool(self.last_mentioned_title)
            and self._last_mentioned_activity_signature == signature
            and self.last_mentioned_title.casefold() == title.casefold()
        )
        return title, already_mentioned, self.current_activity_duration_seconds

    def _session_arc_reaction(
        self,
        activity: str,
        memory: PetMemory | None,
    ) -> dict[str, str] | None:
        if self.current_activity_duration_seconds > 0.0 or not self._activity_arc:
            return None
        now = self._activity_arc[-1][0]
        recent = [entry for entry in self._activity_arc if now - entry[0] <= 300.0]
        if len(recent) < 2:
            return None
        prior = recent[:-1]
        distracting = {
            "youtube_video",
            "youtube_music",
            "spotify",
            "spotify_browsing",
            "streaming_media",
            "gaming",
            "social_media",
            "pinterest",
            "shopping",
            "web_search",
        }
        focused = {"coding", "study_work", "github_work", "creative_work"}
        recent_distraction_apps = {
            app.casefold()
            for _, category, app in recent
            if category in distracting and app
        }
        rule = ""
        if activity in distracting and len(recent_distraction_apps) >= 3:
            rule = "rapid_app_hopping"
        elif activity in focused and any(
            category in distracting for _, category, _ in prior
        ):
            rule = "return_to_work"
        if not rule:
            return None
        arc_key = (
            rule,
            activity.casefold(),
            self._activity_arc[-1][2].casefold(),
            self._activity_arc[-1][0],
        )
        if self._last_session_arc_key == arc_key:
            return None
        self._last_session_arc_key = arc_key
        prior_apps = list(
            dict.fromkeys(app for _, category, app in prior if category in distracting and app)
        )
        app_names = ", ".join(
            humanize_activity_name(app)
            for app in prior_apps[-3:]
        ) or "several apps"
        parameters = {
            "apps": app_names,
            "activity": humanize_activity_name(activity),
        }
        templates = SESSION_ARC_REACTIONS[rule]
        message = _limit_dialogue(
            self._choose_response(
                f"session-arc:{rule}",
                [safe_format(template, parameters) for template in templates],
                memory,
            )
        )
        mood = "smug" if rule == "return_to_work" else "annoyed"
        return {
            "sprite": MOOD_SPRITES[mood],
            "mood": mood,
            "message": message,
            "opener": "",
            "closer": "",
            "_template_id": self._last_template_id,
            "_opener_prefix": self._opening_prefix(message),
        }

    def _mark_title_mentioned(self, title: str) -> None:
        self.last_mentioned_title = title
        self._last_mentioned_activity_signature = self._current_activity_signature

    def _media_follow_up(
        self,
        activity: str,
        duration_seconds: float,
        mood: str,
        memory: PetMemory | None = None,
    ) -> dict[str, str]:
        templates = ACTIVITY_FOLLOW_UPS[activity]
        minutes = max(1, int(duration_seconds // 60))
        values = {
            "minutes": minutes,
            "activity_noun": _FOLLOW_UP_NOUNS.get(activity, "this activity"),
        }
        line = self._choose_response(
            f"activity-follow-up:{activity}",
            [safe_format(template, values) for template in templates],
            memory,
            [
                self._template_identifier(f"activity-follow-up:{activity}", template)
                for template in templates
            ],
        )
        return {
            "sprite": MOOD_SPRITES[mood],
            "mood": mood,
            "message": _limit_dialogue(line),
            "opener": "",
            "closer": "",
            "_template_id": self._last_template_id,
            "_opener_prefix": self._opening_prefix(line),
        }

    @staticmethod
    def _time_bucket(hour: int) -> str:
        if hour < 5 or hour >= 22:
            return "late_night"
        if hour < 12:
            return "morning"
        if hour < 17:
            return "afternoon"
        return "evening"

    def _compound_context_reaction(
        self,
        activity: str,
        source_activity: str,
        values: dict[str, Any],
        memory: PetMemory | None,
    ) -> dict[str, str] | None:
        hour = int(values.get("hour", time.localtime().tm_hour))
        self.current_time_bucket = self._time_bucket(hour)
        destination = activity.casefold()
        source = source_activity.casefold()
        entertainment = {
            "youtube_video",
            "youtube_music",
            "spotify",
            "spotify_browsing",
            "streaming_media",
            "gaming",
            "social_media",
            "pinterest",
            "shopping",
        }
        short_focus = {"coding", "study_work", "github_work", "creative_work"}
        stress_targets = {
            "youtube_video",
            "youtube_music",
            "spotify",
            "spotify_browsing",
            "social_media",
            "pinterest",
            "web_search",
        }
        ram_percent = float(values.get("ram_percent", 0.0) or 0.0)
        battery = values.get("battery_percent")
        try:
            battery_percent = float(battery) if battery is not None else None
        except (TypeError, ValueError):
            battery_percent = None
        rule = ""
        parameters: dict[str, Any] = {}
        if source in stress_targets and ram_percent > 85.0:
            rule = "activity_high_ram"
            backgrounds = values.get("background_processes") or values.get("top_processes") or ()
            leading_app = (
                str(backgrounds[0].get("name", "")).replace(".exe", "")
                if backgrounds
                else ""
            )
            ram_used_gb = self._telemetry_number(values, "ram_used_gb")
            parameters = {
                "current": self._chat_activity_label(values),
                "ram_percent": round(ram_percent),
                "ram_display": (
                    f"{ram_used_gb:.1f} GB"
                    if ram_used_gb is not None
                    else "an unknown amount of memory"
                ),
                "app": leading_app or self._display_app(values),
            }
        elif (
            source in stress_targets
            and battery_percent is not None
            and battery_percent < 20.0
        ):
            rule = "activity_low_battery"
            parameters = {
                "current": self._chat_activity_label(values),
                "battery": round(battery_percent),
            }
        else:
            previous = self.prev_category.casefold()
            duration = self.prev_duration_sec
            if (
                previous in short_focus
                and destination in entertainment
                and duration < 600
            ):
                rule = "quick_work_to_distraction"
                parameters = {
                    "previous": previous.replace("_", " "),
                    "current": destination.replace("_", " "),
                }
            elif (
                previous in short_focus
                and destination in entertainment
                and duration >= 2700
            ):
                rule = "earned_break"
                parameters = {
                    "previous": previous.replace("_", " "),
                    "current": destination.replace("_", " "),
                    "duration": max(45, int(duration // 60)),
                }
            elif 0 <= hour < 5 and destination in {
                "youtube_video",
                "gaming",
                "social_media",
                "pinterest",
                "youtube_music",
                "spotify",
            }:
                rule = "late_night_activity"
                parameters = {
                    "current": destination.replace("_", " "),
                    "hour": hour % 12 or 12,
                }
            elif 0 <= hour < 5 and destination in short_focus:
                rule = "late_night_work"
                parameters = {
                    "current": destination.replace("_", " "),
                    "hour": hour % 12 or 12,
                }
        if not rule:
            return None
        if (
            rule in {"quick_work_to_distraction", "earned_break"}
            and memory is not None
            and memory.recent_activity_switches().get(destination, 0) >= 4
        ):
            return None

        transition_key = (
            self.prev_category,
            destination,
            self._current_activity_started_at,
        )
        stress_key = (
            destination,
            rule,
            str(self._current_activity_started_at),
        )
        if rule.startswith("activity_"):
            if self._last_compound_stress_key == stress_key:
                return None
            self._last_compound_stress_key = stress_key
        else:
            if self._last_compound_transition_key == transition_key:
                return None
            self._last_compound_transition_key = transition_key
        templates = COMPOUND_REACTIONS[rule]
        rendered = [safe_format(template, parameters) for template in templates]
        message = _limit_dialogue(
            self._choose_response(f"compound:{rule}", rendered, memory)
        )
        mood = "sleepy" if rule.startswith("late_night") or rule == "activity_high_ram" else "annoyed"
        return {
            "sprite": MOOD_SPRITES[mood],
            "mood": mood,
            "message": message,
            "opener": "",
            "closer": "",
            "_template_id": self._last_template_id,
            "_opener_prefix": self._opening_prefix(message),
        }

    def context_reaction(
        self,
        snapshot: dict[str, Any] | ActivitySnapshot,
        memory: PetMemory | None = None,
    ) -> dict[str, str] | None:
        """Create a context-aware response using only the actual foreground snapshot."""
        values = snapshot if isinstance(snapshot, dict) else snapshot.as_dict()
        activity = str(values.get("activity", "other"))
        source_activity = activity
        hour = int(values.get("hour", time.localtime().tm_hour))
        self.current_time_bucket = self._time_bucket(hour)
        if activity == "other":
            self._track_activity_context(activity, values)
            return None
        if activity == "ai_chat":
            detail, is_follow_up, duration = self._track_activity_context(
                activity,
                values,
            )
            arc_reaction = self._session_arc_reaction(activity, memory)
            if arc_reaction is not None:
                return arc_reaction
            if is_follow_up:
                return self._media_follow_up(
                    activity,
                    duration,
                    "bored",
                    memory,
                )
            return self._ai_chat_initial_reaction(
                values,
                detail,
                memory,
                app_level=self._is_app_level_title(activity, values, detail),
            )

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
            "file_explorer",
            "streaming_media",
            "messaging_call",
            "shopping",
            "system_tools",
            "gaming",
            "idle_desktop",
            "high_ram",
            "stacked_notifications",
        }:
            self._track_activity_context(activity, values)
            return None

        pet_stats = memory.get_stats(persist_decay=False) if memory is not None else None
        mood = self._mood(pet_stats, values)
        detail, media_follow_up, duration_seconds = self._track_activity_context(
            activity,
            values,
        )
        arc_reaction = self._session_arc_reaction(activity, memory)
        if arc_reaction is not None:
            return arc_reaction
        compound = self._compound_context_reaction(
            activity,
            source_activity,
            values,
            memory,
        )
        if compound is not None:
            return compound
        if media_follow_up:
            return self._media_follow_up(activity, duration_seconds, mood, memory)
        if activity in APP_LEVEL_OBSERVATIONS and self._is_app_level_title(
            activity,
            values,
            detail,
        ):
            app = self._display_app(values)
            templates = APP_LEVEL_OBSERVATIONS[activity]
            message = _limit_dialogue(
                self._choose_response(
                    f"app-level:{activity}",
                    [safe_format(template, {"app": app}) for template in templates],
                    memory,
                    [
                        self._template_identifier(f"app-level:{activity}", template)
                        for template in templates
                    ],
                )
            )
            return {
                "sprite": MOOD_SPRITES[mood],
                "mood": mood,
                "message": message,
                "opener": "",
                "closer": "",
                "_template_id": self._last_template_id,
                "_opener_prefix": self._opening_prefix(message),
            }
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
            "battery": round(float(values.get("battery_percent", 20) or 20)),
            "tab_count": int(values.get("tab_count", 20) or 20),
            "time_of_day": (
                "late_night"
                if int(values.get("hour", time.localtime().tm_hour)) < 5
                or int(values.get("hour", time.localtime().tm_hour)) >= 22
                else "morning"
                if int(values.get("hour", time.localtime().tm_hour)) < 12
                else "afternoon"
            ),
            "familiarity_level": "new",
            "bond_tier": "Stranger",
            "hunger_state": (
                "hungry"
                if float((pet_stats or {}).get("hunger", 100.0)) < 15.0
                else "sated"
            ),
            "entity_available": detail not in {
                "the current tab",
                "the current activity",
            },
        }
        if memory is not None:
            familiarity_summary = memory.familiarity_summary()
            familiarity = familiarity_summary.get("familiarity_level", "new")
            composed_values["familiarity_level"] = (
                "trusted" if familiarity == "trusted" else "new"
            )
            composed_values["bond_tier"] = str(
                familiarity_summary.get("bond_tier", "Stranger")
            )
        custom_lines = self._custom_activity_lines(activity)
        if custom_lines:
            custom_templates = [
                line
                for line in self._custom_lines["extra_reactions"].get(activity, ())
                if isinstance(line, str) and line.strip()
            ]
            rendered_custom_lines = [
                safe_format(
                    template,
                    {
                        "title": detail,
                        "app": composed_values["app"],
                        "goal": values.get("goal"),
                        "artist": composed_values["artist"],
                        "folder": values.get("folder"),
                        "battery": composed_values["battery"],
                        "ram_gb": composed_values["ram_gb"],
                    },
                )
                for template in custom_templates
            ]
            message = self._choose_response(
                f"custom-activity:{activity}",
                rendered_custom_lines,
                memory,
                [
                    self._template_identifier(f"custom-activity:{activity}", template)
                    for template in custom_templates
                ],
            )
            message = _limit_dialogue(message)
            return {
                "sprite": MOOD_SPRITES[mood],
                "mood": mood,
                "message": message,
                "opener": "",
                "closer": "",
                "_template_id": self._last_template_id,
                "_opener_prefix": self._opening_prefix(message),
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
        message, opener, closer, template_id = self._select_composed_response_record(
            activity,
            composed_values,
            mood,
            recent_lines,
            recent_openers,
            recent_closers,
            memory,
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
        self._replace_latest_response(template_id, message)
        if activity in ACTIVITY_FOLLOW_UPS:
            self._mark_title_mentioned(detail)
        return {
            "sprite": MOOD_SPRITES[mood],
            "mood": mood,
            "message": message,
            "opener": opener,
            "closer": closer,
            "_template_id": template_id,
            "_opener_prefix": self._opening_prefix(message),
        }

    def ai_chat_reaction(
        self,
        snapshot: dict[str, Any] | ActivitySnapshot,
        memory: PetMemory | None = None,
    ) -> dict[str, str]:
        """Tease the user about another AI while keeping the tone work-supportive."""
        values = snapshot if isinstance(snapshot, dict) else snapshot.as_dict()
        detail, is_follow_up, duration = self._track_activity_context(
            "ai_chat",
            values,
        )
        if is_follow_up:
            return self._media_follow_up(
                "ai_chat",
                duration,
                "bored",
                memory,
            )
        return self._ai_chat_initial_reaction(values, detail, memory)

    def _ai_chat_initial_reaction(
        self,
        values: dict[str, Any],
        detail: str,
        memory: PetMemory | None,
        app_level: bool = False,
    ) -> dict[str, str]:
        app = self._display_app(values)
        detail = humanize_entity(detail, "ai_chat")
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
        if app_level:
            templates = APP_LEVEL_OBSERVATIONS["ai_chat"]
            responses = [safe_format(template, {"app": app}) for template in templates]
            category = "app-level:ai_chat"
        else:
            templates = AI_CHAT_DIALOGUE[:20]
            responses = [
                safe_format(template, {"app": app, "title": detail})
                for template in templates
            ]
            category = "ai_chat"
        message = _limit_dialogue(
            self._choose_response(
                category,
                responses,
                memory,
                [
                    self._template_identifier(category, template)
                    for template in templates
                ],
            )
        )
        mood = self._mood(None, values)
        return {
            "sprite": MOOD_SPRITES[mood],
            "mood": mood,
            "message": message,
            "_template_id": self._last_template_id,
            "_opener_prefix": self._opening_prefix(message),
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
        message = safe_format(
            line,
            {
                "distraction": distraction or activity,
                "goal": self._short_goal(goal),
                "remaining": remaining,
            },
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
        memory: PetMemory | None = None,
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
            return self._media_follow_up(
                activity_key,
                duration_seconds,
                "bored",
                memory,
            )
        templates = ACTIVITY_OBSERVATIONS[activity_key]
        rendered = [
            safe_format(
                template,
                {
                    "title": _word_boundary_limit(detail, 34),
                    "artist": _word_boundary_limit(
                        str(values.get("media_artist") or "an artist"),
                        18,
                    ),
                    "app": _word_boundary_limit(self._display_app(values), 16),
                    "ram_gb": f"{float(values.get('ram_used_gb', 0.0) or 0.0):.1f}",
                    "unread_count": int(values.get("unread_notification_count", 0) or 0),
                    "battery": values.get("battery_percent"),
                    "folder": detail,
                    "goal": values.get("goal"),
                },
            )
            for template in templates
        ]
        observation = self._choose_response(
            f"chill-activity:{activity_key}",
            rendered,
            memory,
            [
                self._template_identifier(f"chill-activity:{activity_key}", template)
                for template in templates
            ],
        )
        mood = "bored"
        message = _limit_dialogue(observation)
        if activity_key in {"youtube_video", "youtube_music", "spotify"}:
            self._mark_title_mentioned(detail)
        return {
            "sprite": MOOD_SPRITES[mood],
            "mood": mood,
            "message": _limit_dialogue(message),
            "_template_id": self._last_template_id,
            "_opener_prefix": self._opening_prefix(message),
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
        message = safe_format(
            line,
            {"goal": _word_boundary_limit(goal, 40) or "your current goal"},
        )
        if focus_streak >= 3 and not completed_goal:
            message = f"{message} A {focus_streak}-day streak, too."
        message = _limit_dialogue(message)
        return {"sprite": MOOD_SPRITES[mood], "mood": mood, "message": message}

    def break_reminder_reaction(self, minutes: int = 90) -> dict[str, str]:
        line = self._random.choice(SPECIAL_DIALOGUE["break_reminder"])
        message = _limit_dialogue(
            safe_format(line, {"minutes": max(90, int(minutes))})
        )
        return {"sprite": "sleepy", "mood": "sleepy", "message": message}

    def late_night_care_reaction(self, hour: int, activity: str) -> dict[str, str]:
        line = self._random.choice(SPECIAL_DIALOGUE["late_night_care"])
        message = _limit_dialogue(
            safe_format(
                line,
                {"hour": max(0, min(3, int(hour))), "activity": activity},
            )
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
        top_activity = (
            humanize_activity_name(str(top_apps[0].get("app", "")))
            if top_apps
            else "a little bit of everything"
        )
        top_songs = [
            song
            for song in summary.get("top_songs", ())
            if isinstance(song, dict)
            and not is_generic_track_name(str(song.get("song", "")))
        ]
        top_track = (
            self._truncate_track_title(str(top_songs[0].get("song", "")))
            if top_songs
            else ""
        )
        if top_songs:
            track_ending = "" if top_track.endswith("...") else "."
            song_line = f'Your top track was “{top_track}{track_ending}”'
        else:
            song_line = "You barely even played any real music today."
        line = self._random.choice(SPECIAL_DIALOGUE["daily_recap"])
        message = _limit_dialogue(
            safe_format(
                line,
                {
                    "work_minutes": work_minutes,
                    "distraction_minutes": distraction_minutes,
                    "top_activity": _word_boundary_limit(top_activity, 32),
                    "song_line": song_line,
                },
            ),
            limit=230,
            max_sentences=3,
        )
        bond_tier = str(summary.get("bond_tier", "")).strip()
        if bond_tier:
            compact_recap = _limit_dialogue(message, limit=185, max_sentences=2)
            message = _limit_dialogue(
                f"{compact_recap} Bond tier: {bond_tier}.",
                limit=230,
                max_sentences=3,
            )
        return {"sprite": "sassy", "mood": "smug", "message": message}

    @staticmethod
    def _truncate_track_title(title: str, limit: int = 48) -> str:
        normalized = " ".join(title.split())
        if len(normalized) <= limit:
            return normalized
        words: list[str] = []
        for word in normalized.split():
            candidate = " ".join((*words, word))
            if len(candidate) > limit:
                break
            words.append(word)
        clipped = " ".join(words)
        for opening, closing in (("(", ")"), ("[", "]")):
            if clipped.count(opening) > clipped.count(closing):
                unmatched = clipped.rfind(opening)
                clipped = clipped[:unmatched].rstrip()
        return f"{clipped.rstrip(' ,;:-')}..."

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
            "message": _limit_dialogue(safe_format(line, {"app": safe_name})),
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
                "message": _limit_dialogue(
                    safe_format(line, {"battery": f"{battery:.0f}"})
                ),
            }
        if event == "tab_hoarder":
            tab_count = int(self._telemetry_number(values, "tab_count") or 0)
            browser_memory_mb = self._telemetry_number(values, "browser_memory_mb") or 0.0
            browser_memory_gb = f"{browser_memory_mb / 1024.0:.1f}"
            lines = SPECIAL_DIALOGUE["tab_hoarder"]
            candidates = lines[:1] + lines[2:] if tab_count >= 20 else lines[1:2]
            line = self._choose_response("hardware:tab_hoarder", candidates)
            message = safe_format(
                line,
                {
                    "tab_count": tab_count,
                    "browser_memory_gb": browser_memory_gb,
                },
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
        message = safe_format(selected, {"value": value})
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
            "head_rub": CARE_DIALOGUE["head_rub"],
            "play": (
                "Game on! Try to keep up with my superior pixel reflexes.",
                "Playing with me? Fine, but I am choosing the game.",
                "That was fun. I mean, adequate. My energy bar disagrees.",
            ),
        }
        if action == "feed":
            message = self._choose_response(
                "manual_action:snack_catch",
                list(CARE_DIALOGUE["snack_catch"]),
            )
        else:
            message = self._choose_response(
                f"manual_action:{action}",
                list(responses[action]),
            )
        mood = "flustered" if action in {"pet", "head_rub", "feed"} else "smug"
        return {
            "sprite": MOOD_SPRITES[mood],
            "mood": mood,
            "message": message,
        }

    def hunger_complaint_reaction(self) -> dict[str, str]:
        """Return a short care prompt while the pet's fullness meter is low."""
        message = self._choose_response(
            "care:hunger", list(CARE_DIALOGUE["hunger"])
        )
        return {
            "sprite": "hungry",
            "mood": "hungry_cranky",
            "message": _limit_dialogue(message),
        }

    def startup_ritual_reaction(
        self,
        kind: str,
        days_absent: int = 0,
        bond_tier: str = "Stranger",
    ) -> dict[str, str]:
        """Create a one-time daily greeting or a multi-day comeback line."""
        ritual = "comeback" if kind == "comeback" else "daily_greeting"
        templates = CARE_DIALOGUE[ritual]
        message = self._choose_response(
            f"care:{ritual}:{bond_tier}",
            [
                safe_format(template, {"days": max(2, int(days_absent))})
                for template in templates
            ],
        )
        return {
            "sprite": "happy",
            "mood": "flustered",
            "message": _limit_dialogue(message),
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
        bond_line = (
            f"Bond tier: {familiarity.get('bond_tier', 'Stranger')}\n"
            if familiarity
            else ""
        )
        message = (
            f"{stats['name']}  LV {stats['level']}\n"
            f"Hunger {stats['hunger']:.0f}%  Energy {stats['energy']:.0f}%\n"
            f"Happiness {stats['happiness']:.0f}%  XP {stats['friendship_xp']}\n"
            f"{familiarity_line}{bond_line}{closer}"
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
            if not self._is_similar_response(
                safe_format(line, {"activity": activity}),
                recent_lines,
            )
        ]
        template = self._choose_response("poke", available or templates)
        return {
            "sprite": "sassy",
            "mood": "annoyed",
            "message": safe_format(template, {"activity": activity}),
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
            if not self._is_similar_response(
                safe_format(line, {"count": unread_count}),
                recent_lines,
            )
        ]
        template = self._choose_response(
            "notification_count",
            available or templates,
        )
        return {
            "sprite": "sassy",
            "mood": "annoyed",
            "message": safe_format(template, {"count": unread_count}),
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

    @staticmethod
    def _classify_conversational_intent(
        text: str,
        intent_model: dict[str, Any] | None = None,
    ) -> str | None:
        lowered = " ".join(text.casefold().split())
        phrases = {
            "compliment_affection": (
                "you are cute", "you're cute", "you are adorable", "you're adorable",
                "i love you", "love you", "you are the best", "you're the best",
                "i like you", "you are sweet", "thank you", "thanks, pet",
            ),
            "tired_stressed": (
                "i'm tired", "im tired", "i am tired", "exhausted", "so stressed",
                "i'm stressed", "im stressed", "overwhelmed", "burned out",
                "burnt out", "can't focus", "cannot focus", "too much to do",
            ),
            "asking_advice_motivation": (
                "give me advice", "any advice", "what should i do", "motivate me",
                "i need motivation", "help me focus", "i'm stuck", "im stuck",
                "how do i", "what do you recommend",
            ),
            "asking_motivation": (
                "motivate me", "help me focus", "help me get started",
                "give me advice", "i need encouragement", "what should i do next",
            ),
            "hungry_care": (
                "i'm hungry", "im hungry", "i am hungry", "need a snack",
                "i'm starving", "im starving", "feed me", "snack time", "did you eat",
            ),
            "apology": (
                "i'm sorry", "im sorry", "i apologize", "my bad",
                "please forgive me", "i was wrong",
            ),
            "greeting_checkin": (
                "hello", "hey", "hiya", "good morning", "good afternoon",
                "good evening", "how are you", "what's up", "whats up",
                "how are things",
            ),
            "boredom": (
                "i'm bored", "im bored", "i am bored", "so boring",
                "nothing to do", "bored now",
            ),
            "teasing_banter": (
                "you are annoying", "you're annoying", "silly pet", "dumb pet",
                "you stink", "roast me", "you are wrong", "you're wrong",
                "you are ridiculous", "you're ridiculous", "absolute goof",
                "you are a goof", "you are a dork", "hmph",
            ),
        }
        for intent in (
            "compliment_affection",
            "tired_stressed",
            "asking_advice_motivation",
            "asking_motivation",
            "hungry_care",
            "apology",
            "greeting_checkin",
            "boredom",
            "teasing_banter",
        ):
            if any(phrase in lowered for phrase in phrases[intent]):
                return intent
        if len(_tokenize(lowered)) >= 5 and re.search(r"\b(i|we|you|my|today|think|feel)\b", lowered):
            if re.search(
                r"\b(i think|i feel|today|tell me|what do you think|"
                r"i wanted to say|something happened|what's your opinion)\b",
                lowered,
            ):
                return "general_chat"
        if intent_model is not None:
            predicted, confidence = classify_intent(text, intent_model, 0.24)
            if confidence >= 0.24:
                return predicted
        return None

    @staticmethod
    def _chat_activity_label(telemetry: dict[str, Any]) -> str:
        activity = str(telemetry.get("activity", "")).casefold()
        labels = {
            "coding": "coding",
            "github_work": "reviewing GitHub",
            "study_work": "studying",
            "creative_work": "your design work",
            "ai_chat": "AI research",
            "youtube_video": "watching a video",
            "youtube_music": "listening to music",
            "spotify": "listening to music",
            "spotify_browsing": "choosing music",
            "streaming_media": "watching a show",
            "social_media": "scrolling social media",
            "pinterest": "browsing inspiration",
            "shopping": "online shopping",
            "gaming": "gaming",
            "file_explorer": "sorting your files",
            "messaging_call": "your conversation",
            "system_tools": "checking system settings",
            "idle_desktop": "the quiet desktop",
            "high_ram": "your open apps",
            "web_search": "a web search",
        }
        return labels.get(
            activity,
            humanize_activity_name(activity) if activity and activity != "other" else "your current screen",
        )

    def _conversational_response(
        self,
        intent: str,
        telemetry: dict[str, Any] | None,
        memory: PetMemory | None,
        pet_stats: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        values = telemetry or {}
        hour = int(values.get("hour", time.localtime().tm_hour))
        self.current_time_bucket = self._time_bucket(hour)
        activity = self._chat_activity_label(values)
        if intent == "asking_advice_motivation":
            intent = "asking_motivation"
        relationship = memory.familiarity_summary() if memory is not None else {}
        hungry = (
            float((pet_stats or {}).get("hunger", 100.0)) < 15.0
            if pet_stats is not None
            else False
        )
        if intent in LATE_NIGHT_CHAT_DIALOGUE and hour < 5:
            templates = LATE_NIGHT_CHAT_DIALOGUE[intent]
            mode = "late_night"
            template_values = {"hour": hour % 12 or 12, "activity": activity}
        else:
            templates = CHAT_INTENT_DIALOGUE[intent]
            mode = "contextual"
            template_values = {"activity": activity}
        if relationship.get("bond_tier") == "Trusted":
            templates = (
                *templates,
                *TRUSTED_CHAT_DIALOGUE.get(intent, ()),
            )
        line = self._choose_response(
            f"chat-intent:{intent}:{mode}",
            [safe_format(template, template_values) for template in templates],
            memory,
        )
        message = _limit_dialogue(line)
        mood = {
            "compliment_affection": "flustered",
            "teasing_banter": "smug",
            "tired_stressed": "sleepy",
            "asking_advice_motivation": "smug",
            "asking_motivation": "smug",
            "greeting_checkin": "flustered",
            "boredom": "bored",
            "hungry_care": "flustered",
            "apology": "flustered",
            "general_chat": "bored",
        }[intent]
        if hungry and mood != "sleepy":
            mood = "hungry_cranky"
        self._response_lengths.append(len(message))
        return {
            "intent": intent,
            "mood": mood,
            "emotion": intent,
            "sprite": MOOD_SPRITES[mood],
            "response": message,
            "opener": "",
            "closer": "",
            "_template_id": self._last_template_id,
            "_opener_prefix": self._opening_prefix(message),
            "confidence": 1.0,
            "backend": self.backend,
        }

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
        reminder = parse_reminder_request(text)
        if reminder is not None:
            duration = self._duration_label(reminder.seconds)
            return {
                "intent": "reminder",
                "mood": "annoyed",
                "emotion": "protective",
                "sprite": "sassy",
                "response": _limit_dialogue(
                    f"Timer set for {duration} to {reminder.message}. "
                    "Do not make me remind you twice."
                ),
                "confidence": 1.0,
                "backend": self.backend,
            }
        custom_response = self._custom_keyword_response(text)
        if custom_response is not None:
            return {
                "intent": "custom_line",
                "mood": "smug",
                "emotion": "playful",
                "sprite": "sassy",
                "response": custom_response,
                "confidence": 1.0,
                "backend": self.backend,
            }
        if self._looks_like_arithmetic(text):
            try:
                answer = self.safe_calculate(text)
                response = _limit_dialogue(
                    f"{answer}. Hmph, basic arithmetic is still useful."
                )
            except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
                response = "That calculation is not valid. Even my tiny calculator has standards."
            return {
                "intent": "calculator",
                "mood": "smug",
                "emotion": "playful",
                "sprite": "sassy",
                "response": response,
                "confidence": 1.0,
                "backend": self.backend,
            }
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

        conversational_intent = self._classify_conversational_intent(text)
        if conversational_intent is not None:
            return self._conversational_response(
                conversational_intent,
                telemetry,
                memory,
                pet_stats,
            )

        from core.sensors import SystemMonitor

        activity = SystemMonitor._detect_activity(text.casefold())
        if activity not in {"other", "idle_desktop"}:
            reaction_activity = (
                "file_system" if activity == "file_explorer" else activity
            )
            reaction = self.activity_reaction(
                reaction_activity,
                late_night=bool((telemetry or {}).get("late_night", False)),
            )
            if reaction is not None:
                activity_response = _limit_dialogue(reaction["message"])
                activity_response = activity_response.rstrip(".!?") + "."
                template_id = self._last_template_id
                self._replace_latest_response(template_id, activity_response)
                return {
                    "intent": "activity_comment",
                    "mood": reaction["mood"],
                    "emotion": reaction["mood"],
                    "sprite": reaction["sprite"],
                    "response": activity_response,
                    "_template_id": template_id,
                    "_opener_prefix": self._opening_prefix(activity_response),
                    "confidence": 1.0,
                    "backend": self.backend,
                }

        conversational_intent = self._classify_conversational_intent(
            text,
            self._intent_model,
        )
        if conversational_intent is not None:
            return self._conversational_response(
                conversational_intent,
                telemetry,
                memory,
                pet_stats,
            )

        intent, confidence = self.predict_intent(text, telemetry)
        if intent == "unknown":
            values = telemetry or {}
            activity = self._chat_activity_label(values)
            activity_key = str(values.get("activity", "")).casefold()
            fallback_kind = (
                "activity"
                if activity_key and activity_key not in {"other", "idle_desktop"}
                else "mumble"
            )
            message = self._choose_response(
                f"unknown-chat:{fallback_kind}",
                [
                    safe_format(
                        template,
                        {"activity": activity},
                    )
                    for template in UNKNOWN_CHAT_DIALOGUE[fallback_kind]
                ],
                memory,
            )
            message = _limit_dialogue(message)
            return {
                "intent": intent,
                "mood": self._mood(pet_stats, telemetry),
                "emotion": "curious",
                "sprite": "idle",
                "response": message,
                "_template_id": self._last_template_id,
                "_opener_prefix": self._opening_prefix(message),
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
        template_id = self._last_template_id
        self._replace_latest_response(template_id, response)
        return {
            "intent": intent,
            "mood": mood,
            "emotion": emotion,
            "sprite": MOOD_SPRITES[mood] if mood in MOOD_SPRITES else emotional["sprite"],
            "response": response,
            "opener": opener,
            "closer": closer,
            "_template_id": template_id,
            "_opener_prefix": self._opening_prefix(response),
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
        if float(stats.get("hunger", 100.0)) < 15.0:
            active.add("pet_hungry")
        if float(stats.get("energy", 100.0)) <= 20.0:
            active.add("pet_tired")
        return [
            alert["message"]
            for alert in self.dataset["proactive_alerts"]
            if alert["condition"] in active
        ]
