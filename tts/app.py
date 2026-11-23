"""Local Bangla text-to-speech: facebook/mms-tts-ben (VITS) on CPU, WAV files cached by SHA-1 of the text.

POST /tts {"text"}          -> {"audio_url": "/tts/audio/<sha1>.wav", ...} (synthesises if needed)
GET  /tts/audio/<sha1>.wav  -> the cached file (404 if never synthesised)
GET  /tts/speak?text=...    -> the WAV for `text`, synthesised on demand (what option audio_urls point at)
GET  /tts/health

Self-contained (no `signs` package) so it runs in its own container. Settings come from the `tts:`
section of config.yaml when it is present; env vars TTS_MODEL_DIR / TTS_CACHE_DIR / TTS_SEED win.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
import time
import unicodedata
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import yaml
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("signs.tts")
ROOT = Path(os.environ.get("SIGNS_ROOT", Path(__file__).resolve().parents[1]))
SHA1_RE = re.compile(r"^[0-9a-f]{40}$")


def load_settings() -> dict:
    cfg_path = ROOT / "config.yaml"
    cfg = (yaml.safe_load(cfg_path.read_text()) or {}).get("tts", {}) if cfg_path.exists() else {}
    return {
        "model_dir": Path(os.environ.get("TTS_MODEL_DIR") or ROOT / cfg.get("model_dir", "models/tts/mms-tts-ben")),
        "cache_dir": Path(os.environ.get("TTS_CACHE_DIR") or ROOT / cfg.get("cache_dir", "tts/cache")),
        "seed": int(os.environ.get("TTS_SEED") or cfg.get("seed", 42)),
        "max_chars": int(cfg.get("max_chars", 300)),
    }


def normalise(text: str) -> str:
    """Canonical form used for both the cache key and synthesis (NFC, collapsed whitespace)."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def text_key(text: str) -> str:
    return hashlib.sha1(normalise(text).encode("utf-8")).hexdigest()


class Synthesiser:
    """Loads the VITS model once; synthesis is serialised so the fixed seed gives identical audio."""

    def __init__(self, model_dir: Path, cache_dir: Path, seed: int):
        import torch
        from transformers import AutoTokenizer, VitsModel

        self.torch, self.seed = torch, seed
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = VitsModel.from_pretrained(str(model_dir)).eval()
        self.rate = int(self.model.config.sampling_rate)
        self.cache_dir = cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.wav"

    def synthesise(self, text: str) -> tuple[Path, bool, float]:
        """Return (wav path, was_cached, synth seconds); writes the file atomically."""
        text = normalise(text)
        out = self.path(text_key(text))
        if out.exists():
            return out, True, 0.0
        with self.lock:
            if out.exists():  # another request finished it while we waited
                return out, True, 0.0
            t0 = time.perf_counter()
            inputs = self.tokenizer(text, return_tensors="pt")
            if inputs["input_ids"].shape[-1] == 0:
                raise ValueError("text has no characters the Bangla TTS model can speak")
            self.torch.manual_seed(self.seed)
            with self.torch.inference_mode():
                wave = self.model(**inputs).waveform[0].numpy()
            write_wav(out, wave, self.rate)
            return out, False, time.perf_counter() - t0


def write_wav(path: Path, wave: np.ndarray, rate: int) -> None:
    from scipy.io import wavfile

    pcm = (np.clip(wave, -1.0, 1.0) * 32767).astype(np.int16)
    tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    with open(tmp, "wb") as f:
        wavfile.write(f, rate, pcm)
    os.replace(tmp, path)


SETTINGS = load_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.synth = Synthesiser(SETTINGS["model_dir"], SETTINGS["cache_dir"], SETTINGS["seed"])
    app.state.synth.synthesise("নমস্কার।")  # warm-up: first call is ~3x slower
    yield


app = FastAPI(title="Signs to Bangla TTS", lifespan=lifespan)


class TTSIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=SETTINGS["max_chars"])


def checked_text(text: str) -> str:
    text = normalise(text)
    if not text or len(text) > SETTINGS["max_chars"]:
        raise HTTPException(422, f"text must be 1..{SETTINGS['max_chars']} characters")
    return text


def run(text: str) -> tuple[Path, bool, float]:
    try:
        return app.state.synth.synthesise(text)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.get("/tts/health")
def health() -> dict:
    synth = getattr(app.state, "synth", None)
    return {"ok": synth is not None, "sampling_rate": synth.rate if synth else None}


@app.post("/tts")
def tts(body: TTSIn) -> dict:
    """Sync endpoint: FastAPI runs it in a worker thread, so the event loop stays free."""
    text = checked_text(body.text)
    path, cached, secs = run(text)
    if not cached:
        log.info("synth %.0f ms %r", secs * 1000, text)
    return {"audio_url": f"/tts/audio/{path.name}", "cached": cached, "synth_ms": round(secs * 1000, 1)}


@app.get("/tts/audio/{name}")
def audio(name: str) -> FileResponse:
    key = name.removesuffix(".wav")
    if not name.endswith(".wav") or not SHA1_RE.match(key):
        raise HTTPException(404, "not found")
    path = app.state.synth.path(key)
    if not path.exists():
        raise HTTPException(404, "not synthesised yet")
    return FileResponse(path, media_type="audio/wav", headers={"Cache-Control": "public, max-age=31536000"})


@app.get("/tts/speak")
def speak(text: str = Query(..., min_length=1)) -> FileResponse:
    path, _, _ = run(checked_text(text))
    return FileResponse(path, media_type="audio/wav", headers={"Cache-Control": "public, max-age=31536000"})
