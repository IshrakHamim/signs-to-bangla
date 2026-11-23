"""Audio for sentences: URLs the browser plays (same-origin /tts via nginx) and pre-synthesis.

Option audio_urls point at /tts/speak?text=..., which serves the cached WAV or synthesises it on
demand, so the URL works even if the person chooses before pre-synthesis has finished.
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass
from urllib.parse import quote

import httpx

log = logging.getLogger("signs.tts_client")


def audio_url(text: str) -> str:
    return "/tts/speak?text=" + quote(text, safe="")


@dataclass
class PresynthResult:
    ok: int                 # sentences now cached by the TTS service
    failed: list[str]       # error messages, one per failed sentence
    latency_ms: float


class TTSClient:
    """Asks the TTS service to synthesise all options in parallel so audio is ready before a choice."""

    def __init__(self, cfg: dict, url: str | None = None, transport: httpx.AsyncBaseTransport | None = None):
        self.url = (url or os.environ.get("TTS_URL") or cfg["host_url"]).rstrip("/")
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(cfg["timeout_s"], connect=2.0),
                                        transport=transport)

    async def _one(self, text: str) -> str | None:
        """None on success, else a short error message."""
        try:
            r = await self.client.post(f"{self.url}/tts", json={"text": text})
            r.raise_for_status()
            return None
        except httpx.HTTPError as e:
            return f"{type(e).__name__}: {e}"

    async def presynthesise(self, texts: list[str]) -> PresynthResult:
        t0 = time.perf_counter()
        errors = await asyncio.gather(*(self._one(t) for t in texts))
        failed = [e for e in errors if e is not None]
        ms = (time.perf_counter() - t0) * 1000
        if failed:
            log.warning("TTS pre-synthesis: %d/%d failed (%s)", len(failed), len(texts), failed[0])
        else:
            log.info("TTS pre-synthesis: %d sentences in %.0f ms", len(texts), ms)
        return PresynthResult(len(texts) - len(failed), failed, round(ms, 1))

    async def aclose(self) -> None:
        await self.client.aclose()
