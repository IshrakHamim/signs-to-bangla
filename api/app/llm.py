"""OpenAI-compatible client for the local Docker Model Runner LLM (no cloud APIs).

`LLMClient.sentences()` returns 4 validated Bangla sentences or raises `LLMError`; the caller
(sentences.SentenceService) retries once at a lower temperature, then falls back to templates.
"""
from __future__ import annotations

import json
import os
import re

import httpx

SYSTEM_PROMPT = (
    "You turn Bangla Sign Language word sequences into natural, colloquial Bangladeshi Bangla. "
    "The signer used these words, in order: {words}. This vocabulary has almost no verbs, so infer "
    'the most likely everyday meanings. Return only JSON: {{"sentences": [four strings]}}. The 4 '
    "sentences must be different, at most 8 words each, written in Bangla script, and cover different "
    "intents: 1) a statement or need, 2) a question, 3) a request, 4) another likely meaning. Each "
    "sentence must keep the meaning of every given word."
)
# Few-shot example from the spec (বাবা + ভাত).
EXAMPLE_USER = "Words: বাবা, ভাত"
EXAMPLE_ASSISTANT = json.dumps({"sentences": ["বাবা, আমি ভাত খাব।", "বাবা, তুমি কি ভাত খেয়েছ?",
                                              "বাবা, আমাকে ভাত দাও।", "বাবা ভাত খাচ্ছে।"]},
                               ensure_ascii=False)

THINK_RE = re.compile(r"<think>.*?(</think>|$)", re.S)
BANGLA_RE = re.compile(r"[ঀ-৿]")
LETTER_RE = re.compile(r"[^\W\d_]", re.U)  # letters in any script (Bangla vowel signs are \W, counted via BANGLA_RE)
MAX_WORDS = 12  # spec asks for <= 8; allow slack so a slightly long but good sentence is not thrown away


class LLMError(RuntimeError):
    pass


def endpoint_and_model(cfg: dict) -> tuple[str, str]:
    """Compose's `models:` element injects LLM_URL / LLM_MODEL; host scripts use config defaults."""
    url = os.environ.get("LLM_URL") or cfg["host_endpoint"]
    return url.rstrip("/"), os.environ.get("LLM_MODEL") or cfg["model"]


def strip_think(text: str) -> str:
    return THINK_RE.sub("", text).strip()


def parse_sentences(text: str) -> list[str]:
    """Pull the "sentences" list out of a reply that may wrap the JSON in prose or ``` fences."""
    text = strip_think(text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise LLMError(f"no JSON object in reply: {text[:120]!r}")
    try:
        obj = json.loads(text[start:end + 1])
    except json.JSONDecodeError as e:
        raise LLMError(f"bad JSON: {e}") from e
    sents = obj.get("sentences") if isinstance(obj, dict) else None
    if not isinstance(sents, list):
        raise LLMError("reply has no 'sentences' list")
    return [s.strip() for s in sents if isinstance(s, str)]


def is_mostly_bangla(s: str, min_frac: float = 0.7) -> bool:
    bn = len(BANGLA_RE.findall(s))
    other = len([c for c in LETTER_RE.findall(s) if not BANGLA_RE.match(c)])
    return bn > 0 and bn / (bn + other) >= min_frac


def validate(sents: list[str], avoid: set[str] = frozenset()) -> list[str]:
    """Exactly 4 unique, non-empty, mostly-Bangla, short sentences not in `avoid`; else LLMError."""
    if len(sents) != 4:
        raise LLMError(f"expected 4 sentences, got {len(sents)}")
    if any(not s for s in sents) or len(set(sents)) != 4:
        raise LLMError("empty or duplicate sentences")
    for s in sents:
        if not is_mostly_bangla(s):
            raise LLMError(f"not Bangla script: {s!r}")
        if len(s.split()) > MAX_WORDS:
            raise LLMError(f"too long: {s!r}")
    if avoid and set(sents) & avoid:
        raise LLMError("repeats previous options")
    return sents


class LLMClient:
    def __init__(self, cfg: dict, url: str | None = None, model: str | None = None,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.cfg = cfg
        default_url, default_model = endpoint_and_model(cfg)
        self.url, self.model = (url or default_url).rstrip("/"), model or default_model
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(cfg["timeout_s"], connect=2.0),
                                        transport=transport)

    def messages(self, words_bn: list[str], avoid: list[str]) -> list[dict]:
        user = "Words: " + ", ".join(words_bn)
        if avoid:
            user += "\nGive 4 new sentences, different from these: " + " | ".join(avoid)
        if "qwen3" in self.model.lower():
            user += " /no_think"
        return [{"role": "system", "content": SYSTEM_PROMPT.format(words=", ".join(words_bn))},
                {"role": "user", "content": EXAMPLE_USER},
                {"role": "assistant", "content": EXAMPLE_ASSISTANT},
                {"role": "user", "content": user}]

    async def sentences(self, words_bn: list[str], temperature: float, avoid: list[str] = ()) -> list[str]:
        body = {"model": self.model, "messages": self.messages(words_bn, list(avoid)),
                "temperature": temperature, "max_tokens": self.cfg["max_tokens"],
                "response_format": {"type": "json_object"}}
        try:
            r = await self.client.post(f"{self.url}/chat/completions", json=body)
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"] or ""
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
            raise LLMError(f"LLM request failed: {e!r}") from e
        return validate(parse_sentences(text), set(avoid))

    async def aclose(self) -> None:
        await self.client.aclose()
