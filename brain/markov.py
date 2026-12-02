"""Small local interpolated n-gram scorer for ranking response templates."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

WORD_PATTERN = re.compile(r"[a-z0-9]+(?:['’][a-z0-9]+)?", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return [word.casefold() for word in WORD_PATTERN.findall(text)]


def build_ngram_model(documents: Iterable[str]) -> dict[str, Any]:
    unigrams: Counter[str] = Counter()
    bigrams: Counter[str] = Counter()
    trigrams: Counter[str] = Counter()
    fourgrams: Counter[str] = Counter()
    for document in documents:
        words = ["<s>", "<s>", "<s>", *tokenize(document), "</s>"]
        unigrams.update(words[2:])
        bigrams.update(f"{left} {right}" for left, right in zip(words, words[1:]))
        trigrams.update(
            f"{first} {second} {third}"
            for first, second, third in zip(words, words[1:], words[2:])
        )
        fourgrams.update(
            f"{first} {second} {third} {fourth}"
            for first, second, third, fourth in zip(
                words, words[1:], words[2:], words[3:]
            )
        )
    return {
        "version": 2,
        "vocabulary_size": max(1, len(unigrams)),
        "unigrams": dict(unigrams),
        "bigrams": dict(bigrams),
        "trigrams": dict(trigrams),
        "fourgrams": dict(fourgrams),
    }


def collect_dataset_texts(value: Any) -> list[str]:
    documents: list[str] = []

    def visit(item: Any) -> None:
        if isinstance(item, str):
            if tokenize(item):
                documents.append(item)
        elif isinstance(item, dict):
            for child in item.values():
                visit(child)
        elif isinstance(item, list):
            for child in item:
                visit(child)

    visit(value)
    return documents


def load_ngram_model(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as source:
            model = json.load(source)
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not load local language model at {path}: {error}") from error
    if not isinstance(model, dict) or model.get("version") not in {1, 2}:
        raise ValueError(f"Unsupported n-gram language model format in {path}.")
    for key in ("unigrams", "bigrams", "trigrams"):
        if not isinstance(model.get(key), dict):
            raise ValueError(f"N-gram language model at {path} is missing {key!r}.")
    if model.get("version") == 2 and not isinstance(model.get("fourgrams"), dict):
        raise ValueError(f"Four-gram language model at {path} is missing 'fourgrams'.")
    return model


class InterpolatedNGramScorer:
    def __init__(self, model: dict[str, Any]) -> None:
        self._unigrams: dict[str, int] = model["unigrams"]
        self._bigrams: dict[str, int] = model["bigrams"]
        self._trigrams: dict[str, int] = model["trigrams"]
        self._fourgrams: dict[str, int] = model.get("fourgrams", {})
        self._vocabulary_size = max(1, int(model.get("vocabulary_size", len(self._unigrams))))
        self._unigram_total = sum(self._unigrams.values())

    def score(self, text: str) -> float:
        words = ["<s>", "<s>", "<s>", *tokenize(text), "</s>"]
        if len(words) <= 4:
            return float("-inf")
        log_probability = 0.0
        token_count = 0
        for first, second, third, fourth in zip(
            words, words[1:], words[2:], words[3:]
        ):
            context_three = f"{first} {second} {third}"
            context_two = f"{second} {third}"
            fourgram_count = self._fourgrams.get(f"{context_three} {fourth}", 0)
            trigram_context_count = self._trigrams.get(context_three, 0)
            trigram_count = self._trigrams.get(f"{second} {third} {fourth}", 0)
            bigram_context_count = self._bigrams.get(context_two, 0)
            bigram_count = self._bigrams.get(f"{third} {fourth}", 0)
            unigram_probability = (
                self._unigrams.get(fourth, 0) + 0.1
            ) / (self._unigram_total + 0.1 * self._vocabulary_size)
            bigram_probability = (bigram_count + 0.1) / (
                self._unigrams.get(third, 0) + 0.1 * self._vocabulary_size
            )
            trigram_probability = (trigram_count + 0.1) / (
                bigram_context_count + 0.1 * self._vocabulary_size
            )
            fourgram_probability = (fourgram_count + 0.1) / (
                trigram_context_count + 0.1 * self._vocabulary_size
            )
            probability = (
                0.10 * unigram_probability
                + 0.20 * bigram_probability
                + 0.30 * trigram_probability
                + 0.40 * fourgram_probability
            )
            log_probability += math.log(probability)
            token_count += 1
        return log_probability / max(1, token_count)


class CandidateQualityReranker:
    """Rank a small, diverse set using fluency and lightweight quality signals."""

    def __init__(self, scorer: InterpolatedNGramScorer) -> None:
        self._scorer = scorer

    @staticmethod
    def _naturalness(text: str) -> float:
        score = 0.0
        if 42 <= len(text) <= 112:
            score += 0.15
        if text[:1].isupper() and text.endswith((".", "!", "?")):
            score += 0.12
        if text.count("(") == text.count(")") and text.count("[") == text.count("]"):
            score += 0.08
        if not re.search(r"\((?:official|lyrics|audio|4k|hd)|\[[^\]]*$", text, re.I):
            score += 0.10
        if len(text.split()) <= 18:
            score += 0.08
        return score

    def rerank(
        self,
        candidates: Iterable[str],
        context: str = "",
        previous_lengths: Iterable[int] = (),
        limit: int = 12,
        relationship_tier: str = "Stranger",
        hunger_state: str = "sated",
        activity_category: str = "",
        time_of_day: str = "",
    ) -> list[str]:
        """Return at most 12 high-quality unique candidates, best first."""
        unique = list(dict.fromkeys(candidate.strip() for candidate in candidates if candidate.strip()))
        if not unique:
            return []
        context_tokens = set(tokenize(context))
        lengths = tuple(previous_lengths)
        average_length = sum(lengths) / len(lengths) if lengths else 78.0
        warm_tokens = {
            "proud", "believe", "team", "side", "together", "matter",
            "care", "glad", "support", "trust",
        }
        hungry_tokens = {"snack", "stomach", "hungry", "feed", "treat", "food"}
        time_tokens = {
            "late_night": {"late", "night", "sleep", "rest", "am"},
            "morning": {"morning", "coffee", "day"},
            "afternoon": {"afternoon", "day"},
            "evening": {"evening", "tonight", "rest"},
        }.get(time_of_day, set())
        activity_tokens = set(tokenize(activity_category.replace("_", " ")))

        def score(candidate: str) -> float:
            candidate_tokens = set(tokenize(candidate))
            overlap = (
                len(candidate_tokens & context_tokens) / max(1, len(context_tokens))
                if context_tokens
                else 0.0
            )
            variety = -abs(len(candidate) - average_length) / 500.0
            relationship_match = (
                len(candidate_tokens & warm_tokens) / max(1, len(warm_tokens))
                if relationship_tier == "Trusted"
                else 0.0
            )
            hunger_match = (
                len(candidate_tokens & hungry_tokens) / max(1, len(hungry_tokens))
                if hunger_state == "hungry"
                else 0.0
            )
            activity_match = (
                len(candidate_tokens & activity_tokens) / max(1, len(activity_tokens))
                if activity_tokens
                else 0.0
            )
            time_match = (
                len(candidate_tokens & time_tokens) / max(1, len(time_tokens))
                if time_tokens
                else 0.0
            )
            return (
                self._scorer.score(candidate)
                + 0.35 * overlap
                + 0.28 * relationship_match
                + 0.40 * hunger_match
                + 0.12 * activity_match
                + 0.12 * time_match
                + self._naturalness(candidate)
                + variety
            )

        return sorted(unique, key=score, reverse=True)[: max(1, min(15, limit))]


# Kept as a source-compatible name for existing callers and tests.
TrigramScorer = InterpolatedNGramScorer


def write_ngram_model(documents: Iterable[str], path: Path) -> dict[str, Any]:
    model = build_ngram_model(documents)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as output:
            json.dump(model, output, ensure_ascii=False, separators=(",", ":"))
        temporary_path.replace(path)
    except OSError:
        temporary_path.unlink(missing_ok=True)
        raise
    return model
