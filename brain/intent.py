"""Small offline word-and-character TF-IDF intent classifier."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any


_WORD_PATTERN = re.compile(r"[a-z0-9']+")

_BASE_EXAMPLES = {
    "compliment_affection": (
        "you are cute", "you're adorable", "i love you", "i like you",
        "you are sweet", "you are the best", "thanks for being here",
        "i missed you", "you make me smile", "you are a good friend",
        "i appreciate you", "you're kind of wonderful",
    ),
    "teasing_banter": (
        "you are so dramatic", "nice try, silly pet", "i am roasting you",
        "you are ridiculous", "you got that wrong", "what a goofy face",
        "you're annoying in a funny way", "i bet i can beat you",
        "you're a tiny know-it-all", "that was a terrible joke",
        "i'm teasing you", "you are such a dork", "you absolute goof",
        "you are a goof", "you goofball",
    ),
    "tired_stressed": (
        "i am tired", "i'm exhausted", "i feel overwhelmed",
        "i am really stressed", "i can't focus", "i have too much to do",
        "my brain is fried", "i feel burned out", "i need a break",
        "today has been rough", "i am anxious about work",
        "everything feels like too much",
    ),
    "hungry_care": (
        "i'm hungry", "i need a snack", "did you eat today",
        "let's get you some food", "you must be hungry", "time for a treat",
        "i'll feed you", "do you want a snack", "you need a little meal",
        "here is your food", "i brought you a treat", "snack time, little one",
    ),
    "asking_motivation": (
        "motivate me", "help me get started", "what should i do next",
        "give me some advice", "i need help focusing", "i feel stuck",
        "how do i keep going", "help me make a plan", "what is one small step",
        "i need encouragement", "how should i approach this",
        "help me finish this task",
    ),
    "greeting_checkin": (
        "hello", "hey there", "good morning", "how are you",
        "what's up", "hi, how are things", "good evening",
        "just checking in", "hey little pet", "are you doing okay",
        "good afternoon", "how's your day going",
    ),
    "apology": (
        "i'm sorry", "sorry i was rude", "i apologize",
        "my bad, i didn't mean that", "please forgive me",
        "sorry i ignored you", "i shouldn't have said that",
        "i feel bad about that", "can we make up", "i was wrong",
        "sorry for being mean", "i didn't mean to upset you",
    ),
    "boredom": (
        "i'm bored", "nothing to do", "this is boring",
        "i need something fun", "i don't know what to do",
        "i'm restless", "can we do something", "i need a distraction",
        "there's nothing interesting", "i'm sick of scrolling",
        "what should i do for fun", "i want to change things up",
    ),
    "general_chat": (
        "i watched a strange movie yesterday", "today has been unusual",
        "i have been thinking about my weekend", "that reminds me of something",
        "i want to tell you what happened", "i have a random question",
        "my project is coming along", "i saw a funny thing earlier",
        "let me tell you about my day", "what do you think about this",
        "something interesting happened", "i have a thought to share",
    ),
}

_PREFIXES = ("hey, ", "okay, ", "honestly, ", "so, ", "um, ")
_SUFFIXES = (" lol", " tbh", " please", " today", " right now")


def _examples_with_variants(
    examples: dict[str, tuple[str, ...]],
) -> dict[str, tuple[str, ...]]:
    expanded: dict[str, tuple[str, ...]] = {}
    for intent, phrases in examples.items():
        variants = list(phrases)
        for index, phrase in enumerate(phrases):
            variants.append(f"{_PREFIXES[index % len(_PREFIXES)]}{phrase}")
            variants.append(f"{phrase}{_SUFFIXES[index % len(_SUFFIXES)]}")
            if "you are" in phrase:
                variants.append(phrase.replace("you are", "ur", 1))
            if "i am" in phrase:
                variants.append(phrase.replace("i am", "im", 1))
        expanded[intent] = tuple(dict.fromkeys(variants))
    return expanded


INTENT_EXAMPLES = _examples_with_variants(_BASE_EXAMPLES)


def _features(text: str) -> Counter[str]:
    words = _WORD_PATTERN.findall(text.casefold())
    counts: Counter[str] = Counter()
    for word in words:
        counts[f"w:{word}"] += 1.0
    for left, right in zip(words, words[1:]):
        counts[f"b:{left} {right}"] += 0.65
    for word in words:
        padded = f"^{word}$"
        for size in (3, 4):
            counts.update(
                {f"c:{padded[index:index + size]}": 0.18
                 for index in range(max(0, len(padded) - size + 1))}
            )
    return counts


def _normalize(values: dict[str, float]) -> dict[str, float]:
    norm = math.sqrt(sum(value * value for value in values.values()))
    if norm <= 0.0:
        return {}
    return {feature: value / norm for feature, value in values.items()}


def train_intent_model(
    examples: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    """Fit compact class prototypes and inverse-document-frequency weights."""
    data = examples or INTENT_EXAMPLES
    documents = [
        (intent, phrase, _features(phrase))
        for intent, phrases in data.items()
        for phrase in phrases
        if phrase.strip()
    ]
    document_frequency: Counter[str] = Counter()
    for _, _, features in documents:
        document_frequency.update(features.keys())
    document_count = max(1, len(documents))
    idf = {
        feature: math.log((document_count + 1) / (frequency + 1)) + 1.0
        for feature, frequency in document_frequency.items()
    }
    vectors_by_intent: dict[str, list[dict[str, float]]] = defaultdict(list)
    for intent, _, features in documents:
        weighted = {
            feature: value * idf[feature]
            for feature, value in features.items()
            if feature in idf
        }
        vectors_by_intent[intent].append(_normalize(weighted))

    prototypes: dict[str, list[list[list[Any]]]] = {}
    for intent, vectors in vectors_by_intent.items():
        selected = vectors[:24]
        prototypes[intent] = [
            [[feature, round(weight, 5)] for feature, weight in vector.items()]
            for vector in selected
        ]
    return {
        "version": 1,
        "idf": idf,
        "prototypes": prototypes,
    }


def classify_intent(
    text: str,
    model: dict[str, Any],
    minimum_confidence: float = 0.20,
) -> tuple[str, float]:
    """Return the closest conversational intent and its cosine confidence."""
    if not text.strip():
        return "general_chat", 0.0
    idf = model.get("idf", {})
    weighted = {
        feature: value * float(idf[feature])
        for feature, value in _features(text).items()
        if feature in idf
    }
    query = _normalize(weighted)
    if not query:
        return "general_chat", 0.0

    best_intent = "general_chat"
    best_score = 0.0
    for intent, vectors in model.get("prototypes", {}).items():
        similarities: list[float] = []
        for vector_data in vectors:
            vector = {str(item[0]): float(item[1]) for item in vector_data}
            similarities.append(
                sum(weight * vector.get(feature, 0.0) for feature, weight in query.items())
            )
        if similarities:
            similarities.sort(reverse=True)
            score = 0.75 * similarities[0] + 0.25 * (
                sum(similarities[:3]) / min(3, len(similarities))
            )
            if score > best_score:
                best_intent = str(intent)
                best_score = score
    if best_score < minimum_confidence:
        return "general_chat", best_score
    return best_intent, best_score


class IntentClassifier:
    """Convenient in-memory wrapper around a serialized intent model."""

    def __init__(self, model: dict[str, Any] | None = None) -> None:
        self.model = model if model is not None else train_intent_model()

    def predict(self, text: str) -> tuple[str, float]:
        return classify_intent(text, self.model)
