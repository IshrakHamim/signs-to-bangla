"""Sentence options for a list of recognised words: SQLite cache -> local LLM -> templates.

attempt 0 is cached (key = word ids joined by "-"); regenerate (attempt > 0) asks the LLM for
4 options that avoid the ones already shown for these words and is never cached.
"""
from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from .llm import LLMClient, LLMError

log = logging.getLogger("signs.sentences")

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


def cache_key(word_ids: list[int]) -> str:
    return "-".join(str(i) for i in word_ids)


class SentenceCache:
    """Tiny SQLite key -> 4 sentences store; safe to share between the API and precompute jobs."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS sentences (key TEXT PRIMARY KEY, words TEXT NOT NULL,"
                        " sentences TEXT NOT NULL, model TEXT, created REAL)")

    def get(self, key: str) -> list[str] | None:
        row = self.db.execute("SELECT sentences FROM sentences WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, words_bn: list[str], sents: list[str], model: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO sentences VALUES (?, ?, ?, ?, ?)",
                        (key, " ".join(words_bn), json.dumps(sents, ensure_ascii=False), model, time.time()))

    def close(self) -> None:
        self.db.close()


class SentenceService:
    def __init__(self, llm: LLMClient | None = None, cache: SentenceCache | None = None,
                 retry_temperature: float = 0.3, temperature: float = 0.7, history_size: int = 256):
        self.llm, self.cache = llm, cache
        self.temperature, self.retry_temperature = temperature, retry_temperature
        self.shown: OrderedDict[str, list[str]] = OrderedDict()  # key -> options already shown (LRU)
        self.history_size = history_size

    @classmethod
    def from_config(cls, cfg: dict, root: Path) -> "SentenceService":
        return cls(LLMClient(cfg["llm"]), SentenceCache(root / cfg["paths"]["sentence_cache"]),
                   cfg["llm"]["retry_temperature"], cfg["llm"]["temperature"])

    def _remember(self, key: str, sents: list[str], reset: bool) -> None:
        prev = self.shown.pop(key, [])
        prev = [] if reset else prev
        self.shown[key] = (prev + [s for s in sents if s not in prev])[-24:]
        while len(self.shown) > self.history_size:
            self.shown.popitem(last=False)

    async def _ask_llm(self, words_bn: list[str], avoid: list[str]) -> list[str] | None:
        if self.llm is None:
            return None
        for temp in (self.temperature, self.retry_temperature):
            try:
                return await self.llm.sentences(words_bn, temp, avoid)
            except LLMError as e:
                log.warning("LLM attempt at T=%.2f failed: %s", temp, e)
        return None

    async def generate(self, word_ids: list[int], words_bn: list[str], attempt: int = 0) -> Options:
        t0 = time.perf_counter()
        key = cache_key(word_ids)
        ms = lambda: round((time.perf_counter() - t0) * 1000, 2)  # noqa: E731
        if attempt == 0 and self.cache is not None:
            hit = await asyncio.to_thread(self.cache.get, key)
            if hit:
                self._remember(key, hit, reset=True)
                return Options(hit, "cache", ms())
        avoid = self.shown.get(key, []) if attempt > 0 else []
        sents = await self._ask_llm(words_bn, avoid)
        if sents is None:
            sents = fallback_sentences(words_bn, attempt)
            self._remember(key, sents, reset=attempt == 0)
            return Options(sents, "fallback", ms())
        if attempt == 0 and self.cache is not None:
            await asyncio.to_thread(self.cache.put, key, words_bn, sents, self.llm.model)
        self._remember(key, sents, reset=attempt == 0)
        return Options(sents, "llm", ms())

    async def warm_up(self) -> None:
        """One throwaway request so Model Runner loads the model; failures are only logged."""
        if self.llm is not None:
            try:
                await self.llm.sentences(["মা"], self.temperature)
            except LLMError as e:
                log.warning("LLM warm-up failed: %s", e)

    async def aclose(self) -> None:
        if self.llm is not None:
            await self.llm.aclose()
        if self.cache is not None:
            self.cache.close()
