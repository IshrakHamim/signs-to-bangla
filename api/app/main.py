"""FastAPI app: WebSocket /ws/stream for the live session, plus a small REST API."""
from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from signs.config import ROOT, load_config

from .inference import Classifier
from .segmenter import parse_frame
from .sentences import SentenceService
from .state import Session
from .tts_client import TTSClient

log = logging.getLogger("signs.api")
CFG = load_config()
BACKGROUND: set[asyncio.Task] = set()  # strong refs to fire-and-forget tasks


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.classifier = Classifier(ROOT / CFG["paths"]["champion"])
    app.state.sentences = SentenceService.from_config(CFG, ROOT)
    app.state.tts = TTSClient(CFG["tts"])
    warm = asyncio.create_task(app.state.sentences.warm_up())  # load the LLM before the first sentence
    yield
    warm.cancel()
    await app.state.sentences.aclose()
    await app.state.tts.aclose()


app = FastAPI(title="Signs to Bangla", lifespan=lifespan)


def new_session() -> Session:
    return Session(app.state.classifier.predict, CFG["segmenter"], CFG["session"],
                   CFG["segmenter"]["confidence_threshold"])


# ---------------------------------------------------------------------- REST
@app.get("/api/health")
def health() -> dict:
    clf = getattr(app.state, "classifier", None)
    return {"ok": clf is not None, "model": clf.meta.get("uri") if clf else None,
            "classes": len(clf.labels) if clf else 0}


@app.get("/api/labels")
def labels() -> list[dict]:
    return app.state.classifier.labels


class PredictIn(BaseModel):
    frames: list[dict] = Field(..., min_length=1, max_length=1000)
    aspect: float = Field(CFG["session"]["default_aspect"], gt=0)


@app.post("/api/predict")
def predict(body: PredictIn) -> dict:
    try:
        frames = [parse_frame(f) for f in body.frames]
    except (ValueError, TypeError) as e:
        raise HTTPException(422, f"bad frame: {e}") from e
    return {"top5": app.state.classifier.predict(frames, body.aspect, k=5)}


class SentencesIn(BaseModel):
    words: list[int | str] = Field(..., min_length=1, max_length=20)  # label ids or Bangla words


@app.post("/api/sentences")
async def sentences(body: SentencesIn) -> dict:
    by_bn = {l["bangla"]: l for l in app.state.classifier.labels}
    ids: list[int] = []
    for w in body.words:
        if isinstance(w, int) and 0 <= w < len(app.state.classifier.labels):
            ids.append(w)
        elif isinstance(w, str) and w in by_bn:
            ids.append(by_bn[w]["id"])
        else:
            raise HTTPException(422, f"unknown word {w!r}")
    words_bn = [app.state.classifier.labels[i]["bangla"] for i in ids]
    opts = await app.state.sentences.generate(ids, words_bn)
    return {"options": opts.sentences, "source": opts.source, "latency_ms": opts.latency_ms}


# ---------------------------------------------------------------------- WebSocket
@app.websocket("/ws/stream")
async def stream(ws: WebSocket) -> None:
    await ws.accept()
    session = new_session()
    send_lock = asyncio.Lock()
    tasks: set[asyncio.Task] = set()

    async def send(events: list[dict]) -> None:
        async with send_lock:
            for ev in events:
                await ws.send_text(json.dumps(ev, ensure_ascii=False))

    async def generate(req: tuple) -> None:
        gen_id, ids, words_bn, attempt = req
        try:
            opts = await app.state.sentences.generate(ids, words_bn, attempt)
        except Exception as e:  # noqa: BLE001 — the state timeout falls back to templates
            log.exception("sentence generation failed")
            await send([{"type": "error", "message": f"sentence generation failed: {e}"}])
            return
        events = session.on_options(gen_id, opts)
        texts = [o["text"] for ev in events if ev.get("type") == "sentence_options" for o in ev["options"]]
        presynth = None
        if texts:  # detached + shielded: audio keeps rendering even if this socket closes
            presynth = asyncio.create_task(app.state.tts.presynthesise(texts))
            BACKGROUND.add(presynth)
            presynth.add_done_callback(BACKGROUND.discard)
        await send(events)
        if presynth is not None:
            res = await asyncio.shield(presynth)
            if res.failed:  # no silent failures: the page shows text without audio
                await send([{"type": "error", "source": "tts",
                             "message": f"speech unavailable ({len(res.failed)}/{len(texts)} failed); "
                                        "showing text only"}])

    await send(session.snapshot())
    try:
        while True:
            try:
                msg = json.loads(await ws.receive_text())
                if not isinstance(msg, dict):
                    raise ValueError("message must be a JSON object")
                events = session.on_control(msg) if "type" in msg else session.on_frame(msg)
            except (ValueError, TypeError, KeyError) as e:  # KeyError: binary frame
                events = [{"type": "error", "message": f"bad message: {e!r}"}]
            await send(events)
            if (req := session.take_generation_request()) is not None:
                task = asyncio.create_task(generate(req))
                tasks.add(task)
                task.add_done_callback(tasks.discard)
    except WebSocketDisconnect:
        pass
    finally:
        for task in tasks:
            task.cancel()
