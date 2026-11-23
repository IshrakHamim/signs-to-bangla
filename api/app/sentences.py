"""Sentence options for a list of recognised words.

M4 ships the deterministic fallback generator only; M5 adds the SQLite cache and the local LLM
behind the same `SentenceService.generate` interface.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

# Neutral templates used when the LLM is unavailable; each yields a grammatical-enough sentence.
FALLBACK_TEMPLATES = [
    "{w}।",
    "আমি {w} চাই।",
    "{w} কোথায়?",
    "আমার {w} দরকার।",
    "{w} ভালো।",
    "তুমি কি {w} দেখেছ?",
    "{w} এখানে আছে।",
    "আমাকে {w} দাও।",
]


def fallback_sentences(words_bn: list[str], attempt: int = 0) -> list[str]:
    """4 template sentences; `attempt` rotates through the templates on regenerate."""
    w = " ".join(words_bn)
    n = len(FALLBACK_TEMPLATES)
    return [FALLBACK_TEMPLATES[(4 * attempt + i) % n].format(w=w) for i in range(4)]


@dataclass
class Options:
    sentences: list[str]
    source: str        # "cache" | "llm" | "fallback"
    latency_ms: float


class SentenceService:
    async def generate(self, word_ids: list[int], words_bn: list[str], attempt: int = 0) -> Options:
        t0 = time.perf_counter()
        return Options(fallback_sentences(words_bn, attempt), "fallback",
                       round((time.perf_counter() - t0) * 1000, 2))
