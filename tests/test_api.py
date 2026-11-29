"""FastAPI app with the real champion: REST endpoints and the WebSocket on a demo clip."""
import json

import pytest
from fastapi.testclient import TestClient

from signs.config import ROOT

DEMO = ROOT / "web" / "demo"
pytestmark = pytest.mark.skipif(not (ROOT / "models/champion/model.onnx").exists(), reason="no champion")


@pytest.fixture(scope="module")
def client():
    from api.app.llm import LLMClient
    from api.app.main import CFG, app
    from api.app.sentences import SentenceService
    from api.app.tts_client import TTSClient
    with TestClient(app) as c:
        app.state.tts = TTSClient(CFG["tts"], url="http://127.0.0.1:9")  # dead TTS -> text-only warning
        # Deterministic: no cache, dead LLM endpoint -> template fallback.
        app.state.sentences = SentenceService(LLMClient(CFG["llm"], url="http://127.0.0.1:9/v1"))
        yield c


def test_health_labels_sentences(client):
    assert client.get("/api/health").json()["ok"]
    labels = client.get("/api/labels").json()
    assert len(labels) == 60
    r = client.post("/api/sentences", json={"words": [0, "চা"]}).json()
    assert len(r["options"]) == 4 and "বাবা চা" in r["options"][0]
    assert client.post("/api/sentences", json={"words": ["nope"]}).status_code == 422
    assert client.post("/api/predict", json={"frames": [{"hands": [[[0]]]}]}).status_code == 422


@pytest.mark.skipif(not (DEMO / "index.json").exists(), reason="run scripts/make_demo_sequences.py")
def test_predict_and_websocket_on_demo_clips(client):
    from scripts.simulate import check, load_clip, script
    a, b = load_clip("Father"), load_clip("Tea")
    top5 = client.post("/api/predict", json={"frames": a["frames"], "aspect": a["aspect"]}).json()["top5"]
    assert len(top5) == 5 and top5[0]["id"] == a["label"]
    events = []
    with client.websocket_connect("/ws/stream") as ws:
        for f in script(a, b):
            ws.send_text(json.dumps(f))
        ws.send_text(json.dumps({"type": "finish"}))  # thumbs-up: sentences only start on request
        while not events or events[-1].get("state") != "CHOOSING":
            events.append(ws.receive_json())
        ws.send_text(json.dumps({"type": "select", "index": 1}))
        while not any(e["type"] == "speak" for e in events) or \
                not any(e.get("source") == "tts" for e in events):
            events.append(ws.receive_json())
    assert check(events, a, b) == []
    assert "speech unavailable (4/4 failed)" in next(e for e in events if e.get("source") == "tts")["message"]
