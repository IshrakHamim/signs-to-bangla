"""FastAPI app with the real champion: REST endpoints and the WebSocket on a demo clip."""
import json

import pytest
from fastapi.testclient import TestClient

from signs.config import ROOT

DEMO = ROOT / "web" / "demo"
pytestmark = pytest.mark.skipif(not (ROOT / "models/champion/model.onnx").exists(), reason="no champion")


@pytest.fixture(scope="module")
def client():
    from api.app.main import app
    with TestClient(app) as c:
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
        while not events or events[-1].get("state") != "CHOOSING":
            events.append(ws.receive_json())
        ws.send_text(json.dumps({"type": "select", "index": 1}))
        while events[-1]["type"] != "speak":
            events.append(ws.receive_json())
    assert check(events, a, b) == []
