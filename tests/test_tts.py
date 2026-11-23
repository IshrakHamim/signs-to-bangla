"""TTS service (real mms-tts-ben on CPU) and the API's parallel pre-synthesis client."""
import asyncio
import importlib
import io
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from signs.config import ROOT, load_config

MODEL = ROOT / load_config()["tts"]["model_dir"]
SENTENCES = ["বাবা, আমি ভাত খাব।", "বাবা, তুমি কি ভাত খেয়েছ?", "বাবা, আমাকে ভাত দাও।", "বাবা ভাত খাচ্ছে।"]


def test_text_key_is_normalised():
    from tts.app import text_key
    assert text_key(" বাবা  চা ") == text_key("বাবা চা") and len(text_key("x")) == 40


@pytest.fixture(scope="module")
def tts(tmp_path_factory):
    if not (MODEL / "model.safetensors").exists():
        pytest.skip("run `make tts-model`")
    mp = pytest.MonkeyPatch()
    mp.setenv("TTS_CACHE_DIR", str(tmp_path_factory.mktemp("tts_cache")))
    mp.setenv("HF_HUB_OFFLINE", "1")
    mod = importlib.reload(importlib.import_module("tts.app"))
    with TestClient(mod.app) as c:
        yield c
    mp.undo()


def test_four_sentences_synthesise_fast_to_valid_wav(tts):
    from scipy.io import wavfile
    times = []
    for s in SENTENCES:
        t0 = time.perf_counter()
        r = tts.post("/tts", json={"text": s}).json()
        times.append(time.perf_counter() - t0)
        assert not r["cached"] and r["audio_url"].startswith("/tts/audio/")
        wav = tts.get(r["audio_url"])
        assert wav.status_code == 200 and wav.headers["content-type"] == "audio/wav"
        rate, pcm = wavfile.read(io.BytesIO(wav.content))
        assert rate == 16000 and 0.5 < len(pcm) / rate < 10 and abs(pcm).max() > 1000  # audible speech
    print("synth seconds:", [round(t, 3) for t in times])
    assert max(times) < 1.5
    again = tts.post("/tts", json={"text": SENTENCES[0]}).json()
    assert again["cached"] and again["synth_ms"] == 0


def test_speak_errors_and_determinism(tts):
    a = tts.get("/tts/speak", params={"text": "আমি চা চাই।"})
    assert a.status_code == 200 and a.content[:4] == b"RIFF"
    assert tts.get("/tts/speak", params={"text": "আমি  চা চাই। "}).content == a.content  # same cache key
    assert tts.get("/tts/audio/" + "0" * 40 + ".wav").status_code == 404
    assert tts.get("/tts/audio/../../config.yaml").status_code == 404
    assert tts.post("/tts", json={"text": ""}).status_code == 422
    assert tts.post("/tts", json={"text": "ক" * 301}).status_code == 422
    assert tts.get("/tts/health").json()["ok"]


def test_presynthesise_parallel_and_failures():
    from api.app.tts_client import TTSClient, audio_url
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        text = json.loads(req.content)["text"]
        seen.append(text)
        return httpx.Response(500 if text == "bad" else 200, json={"audio_url": "/tts/audio/x.wav"})

    async def go():
        c = TTSClient({"host_url": "http://tts", "timeout_s": 2}, transport=httpx.MockTransport(handler))
        try:
            return await c.presynthesise(["ক", "খ", "bad", "গ"])
        finally:
            await c.aclose()

    res = asyncio.run(go())
    assert sorted(seen) == sorted(["ক", "খ", "bad", "গ"]) and res.ok == 3 and len(res.failed) == 1
    assert audio_url("বাবা চা?") == "/tts/speak?text=%E0%A6%AC%E0%A6%BE%E0%A6%AC%E0%A6%BE%20%E0%A6%9A%E0%A6%BE%3F"
