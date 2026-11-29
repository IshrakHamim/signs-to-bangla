"""Stream a scripted session to a running API and assert the event order.

clip A, 20 rest frames, clip B, 135 rest frames, then "finish" (what the thumbs-up gesture
sends) -> expect 2 words and 4 sentence options, then select 1 -> expect a speak event. Clips come from web/demo (make_demo_sequences.py).
Usage: uv run python scripts/simulate.py [--url ws://localhost:8000/ws/stream] [--a Father --b Tea]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import websockets

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "web" / "demo"
EXPECTED = ["state:IDLE", "state:SIGNING", "sign_start", "word", "sign_start", "word",
            "state:GENERATING", "sentence_options", "state:CHOOSING", "state:SPEAKING", "speak"]


def load_clip(word_en: str) -> dict:
    for item in json.loads((DEMO / "index.json").read_text()):
        if item["word_en"] == word_en:
            return json.loads((DEMO / item["file"]).read_text())
    sys.exit(f"no demo clip for {word_en!r}; run scripts/make_demo_sequences.py")


def script(a: dict, b: dict) -> list[dict]:
    """Frame messages with continuous timestamps (30 fps)."""
    rest = lambda clip: {"hands": [None, None], "pose": clip["frames"][-1]["pose"]}  # noqa: E731
    frames = a["frames"] + [rest(a)] * 20 + b["frames"] + [rest(b)] * 135
    return [{**f, "t": round(i * 1000 / 30, 1), "aspect": a["aspect"]} for i, f in enumerate(frames)]


def key(ev: dict) -> str:
    return f"state:{ev['state']}" if ev["type"] == "state" else ev["type"]


async def run(url: str, a: dict, b: dict, timeout: float) -> list[dict]:
    events: list[dict] = []

    async def wait_for(ws, kind: str) -> dict:
        while True:
            ev = json.loads(await asyncio.wait_for(ws.recv(), timeout))
            events.append(ev)
            print("<-", json.dumps(ev, ensure_ascii=False)[:160])
            if ev["type"] == kind:
                return ev

    async with websockets.connect(url, max_size=2**22) as ws:
        t0, frames = time.perf_counter(), script(a, b)
        for f in frames:
            await ws.send(json.dumps(f))
        print(f"-> sent {len(frames)} frames in {time.perf_counter() - t0:.2f} s")
        await ws.send(json.dumps({"type": "finish"}))  # thumbs-up / Enter
        await wait_for(ws, "sentence_options")
        await wait_for(ws, "state")  # CHOOSING
        await ws.send(json.dumps({"type": "select", "index": 1}))
        await wait_for(ws, "speak")
    return events


def check(events: list[dict], a: dict, b: dict) -> list[str]:
    # TTS errors are a degraded mode (text without audio), checked separately by check_audio.
    errors = [f"server error: {e['message']}" for e in events if e["type"] == "error" and e.get("source") != "tts"]
    keys = [key(e) for e in events if key(e) in set(EXPECTED)]
    if keys != EXPECTED:
        errors.append(f"event order {keys} != {EXPECTED}")
    words = [e["id"] for e in events if e["type"] == "word"]
    if words != [a["label"], b["label"]]:
        errors.append(f"words {words} != {[a['label'], b['label']]}")
    opts = next((e for e in events if e["type"] == "sentence_options"), None)
    if not opts or len(opts["options"]) != 4 or not all(o["text"] and o["audio_url"] for o in opts["options"]):
        errors.append("sentence_options must have 4 items with text and audio_url")
    speak = next((e for e in events if e["type"] == "speak"), None)
    if opts and speak and speak["text"] != opts["options"][0]["text"]:
        errors.append("speak text is not option 1")
    return errors


def check_audio(events: list[dict], base: str) -> list[str]:
    """Fetch every option's audio_url from the TTS service (nginx proxies /tts in the full stack)."""
    import httpx
    opts = next(e for e in events if e["type"] == "sentence_options")["options"]
    errors = []
    for o in opts:
        r = httpx.get(base.rstrip("/") + o["audio_url"], timeout=10)
        if r.status_code != 200 or r.content[:4] != b"RIFF" or r.content[8:12] != b"WAVE":
            errors.append(f"audio_url {o['audio_url'][:40]}... -> HTTP {r.status_code}, not a WAV")
    return errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://localhost:8000/ws/stream")
    ap.add_argument("--a", default="Father")
    ap.add_argument("--b", default="Tea")
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--audio-base", default="http://localhost:8001", help="where /tts/... lives; '' skips")
    args = ap.parse_args()
    a, b = load_clip(args.a), load_clip(args.b)
    events = asyncio.run(run(args.url, a, b, args.timeout))
    errors = check(events, a, b)
    if not errors and args.audio_base:
        errors += check_audio(events, args.audio_base)
    for e in errors:
        print("FAIL:", e)
    if errors:
        sys.exit(1)
    words = [e["word_bn"] for e in events if e["type"] == "word"]
    speak = next(e for e in events if e["type"] == "speak")
    tts_errs = [e["message"] for e in events if e["type"] == "error" and e.get("source") == "tts"]
    print(f"OK: words {words} -> spoke {speak['text']!r}" + (f" (TTS: {tts_errs[0]})" if tts_errs else ""))


if __name__ == "__main__":
    main()
