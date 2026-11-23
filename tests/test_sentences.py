"""LLM reply parsing/validation, cache -> LLM -> fallback order, regenerate avoidance."""
import asyncio
import json
import time

import httpx
import pytest

from api.app.llm import LLMClient, LLMError, parse_sentences, strip_think, validate
from api.app.sentences import SentenceCache, SentenceService, fallback_sentences
from signs.config import load_config

CFG = load_config()["llm"]
GOOD = ["মা, আমি আম খাব।", "মা, তুমি কি আম খেয়েছ?", "মা, আমাকে আম দাও।", "মা আম কিনেছে।"]
NEW = ["মা, আম মিষ্টি।", "মা, আম কোথায়?", "মা, আম কেটে দাও।", "মায়ের আম পছন্দ।"]


def reply(content: str) -> dict:
    return {"choices": [{"message": {"content": content}}]}


def fake_llm(replies: list, seen: list | None = None) -> LLMClient:
    """LLMClient whose HTTP calls return the given replies in order (str content or int status)."""
    it = iter(replies)

    def handler(req: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(req.content))
        r = next(it)
        return httpx.Response(r) if isinstance(r, int) else httpx.Response(200, json=reply(r))
    return LLMClient(CFG, url="http://llm.test/v1", model="ai/qwen3:test", transport=httpx.MockTransport(handler))


def js(sents) -> str:
    return json.dumps({"sentences": sents}, ensure_ascii=False)


def run(coro):
    return asyncio.run(coro)


def test_parse_strips_think_and_fences():
    assert strip_think("<think>hmm</think> ok") == "ok"
    assert parse_sentences("<think>x {}</think>```json\n" + js(GOOD) + "\n```") == GOOD
    with pytest.raises(LLMError):
        parse_sentences("no json here")
    with pytest.raises(LLMError):
        parse_sentences('{"other": 1}')


@pytest.mark.parametrize("bad", [GOOD[:3], GOOD[:3] + [GOOD[0]], GOOD[:3] + [""],
                                 GOOD[:3] + ["I want mango please"], GOOD[:3] + ["আম " * 13]])
def test_validate_rejects(bad):
    with pytest.raises(LLMError):
        validate(bad)


def test_validate_accepts_and_avoid():
    assert validate(GOOD) == GOOD
    assert validate(GOOD[:3] + ["মা, TV দেখব।"])  # a little Latin is fine
    with pytest.raises(LLMError):
        validate(GOOD, avoid={GOOD[2]})


def test_messages_have_fewshot_and_no_think():
    msgs = fake_llm([]).messages(["মা", "আম"], ["পুরোনো বাক্য।"])
    assert "মা, আম" in msgs[0]["content"] and "ভাত" in msgs[2]["content"]
    assert msgs[-1]["content"].endswith("/no_think") and "পুরোনো বাক্য।" in msgs[-1]["content"]


def test_llm_then_cache(tmp_path):
    seen = []
    svc = SentenceService(fake_llm([js(GOOD)], seen), SentenceCache(tmp_path / "c.sqlite"))
    o = run(svc.generate([13, 14], ["মা", "আম"]))
    assert (o.sentences, o.source) == (GOOD, "llm") and seen[0]["temperature"] == CFG["temperature"]
    o2 = run(svc.generate([13, 14], ["মা", "আম"]))  # no more replies: must come from the cache
    assert (o2.sentences, o2.source) == (GOOD, "cache") and o2.latency_ms < 50
    # cache persists across service instances
    assert SentenceCache(tmp_path / "c.sqlite").get("13-14") == GOOD


def test_retry_at_lower_temperature_then_fallback(tmp_path):
    seen = []
    svc = SentenceService(fake_llm(["not json", js(GOOD)], seen), SentenceCache(tmp_path / "c.sqlite"),
                          retry_temperature=0.3)
    assert run(svc.generate([13, 14], ["মা", "আম"])).source == "llm"
    assert [b["temperature"] for b in seen] == [CFG["temperature"], 0.3]
    svc = SentenceService(fake_llm([500, js(GOOD[:2])]), SentenceCache(tmp_path / "d.sqlite"))
    o = run(svc.generate([0], ["বাবা"]))
    assert o.source == "fallback" and o.sentences == fallback_sentences(["বাবা"]) and len(set(o.sentences)) == 4
    assert svc.cache.get("0") is None  # fallbacks are not cached


def test_regenerate_avoids_previous_and_is_not_cached(tmp_path):
    seen = []
    cache = SentenceCache(tmp_path / "c.sqlite")
    cache.put("13-14", ["মা", "আম"], GOOD, "m")
    svc = SentenceService(fake_llm([js(GOOD), js(NEW)], seen), cache)
    assert run(svc.generate([13, 14], ["মা", "আম"])).source == "cache"
    o = run(svc.generate([13, 14], ["মা", "আম"], attempt=1))  # 1st reply repeats -> retry -> NEW
    assert (o.sentences, o.source) == (NEW, "llm") and len(seen) == 2
    assert GOOD[0] in seen[0]["messages"][-1]["content"]
    assert cache.get("13-14") == GOOD


def test_dead_endpoint_falls_back_fast():
    svc = SentenceService(LLMClient(CFG, url="http://127.0.0.1:9/v1"))
    t0 = time.perf_counter()
    o = run(svc.generate([0, 22], ["বাবা", "চা"]))
    assert o.source == "fallback" and len(o.sentences) == 4 and time.perf_counter() - t0 < 5


def test_precompute_combos_cover_singles_and_ordered_pairs():
    from scripts.precompute_sentences import all_combos
    combos = all_combos(60)
    assert len(combos) == 60 + 3540 and len(set(combos)) == len(combos)
    assert combos[:2] == [(0,), (1,)] and (3, 1) in combos and (1, 3) in combos and (2, 2) not in combos
