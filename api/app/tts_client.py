"""Audio URLs for sentences; the TTS service (M6) serves them same-origin under /tts."""
from __future__ import annotations

from urllib.parse import quote


def audio_url(text: str) -> str:
    return "/tts/speak?text=" + quote(text, safe="")
