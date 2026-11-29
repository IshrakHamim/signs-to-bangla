"""Per-connection session: IDLE -> SIGNING -> GENERATING -> CHOOSING -> SPEAKING -> IDLE.

Pure and synchronous so it can be unit-tested: every input returns the list of events to send.
Time comes from the client's frame timestamps (`t`, ms), so timeouts are deterministic.
Sentence generation is asynchronous: entering GENERATING leaves a request that the caller
takes with `take_generation_request()` and answers with `on_options()`. Every state has a
way out: reset, undo, and a timeout.
"""
from __future__ import annotations

import time
from enum import Enum
from typing import Callable

from .segmenter import Frame, Segmenter, parse_frame
from .sentences import Options, fallback_sentences
from .tts_client import audio_url

Classify = Callable[[list[Frame], float], list[dict]]


class State(str, Enum):
    IDLE = "IDLE"
    SIGNING = "SIGNING"
    GENERATING = "GENERATING"
    CHOOSING = "CHOOSING"
    SPEAKING = "SPEAKING"


class Session:
    def __init__(self, classify: Classify, seg_cfg: dict, session_cfg: dict, threshold: float):
        self.classify = classify
        self.seg = Segmenter(**seg_cfg)
        self.sentence_end_frames = int(seg_cfg.get("sentence_end_frames", 60))
        # 0 disables the automatic end of sentence: only "finish" (thumbs-up / Enter) generates.
        self.sentence_end_ms = float(seg_cfg.get("sentence_end_ms", 0))
        self.rest_start = 0.0  # timestamp of the first frame of the current rest run
        self.threshold = threshold
        self.aspect = float(session_cfg.get("default_aspect", 16 / 9))
        self.timeouts = {State.GENERATING: session_cfg.get("generating_timeout_ms", 8000),
                         State.CHOOSING: session_cfg.get("choosing_timeout_ms", 60000),
                         State.SPEAKING: session_cfg.get("speaking_timeout_ms", 8000)}
        self.state = State.IDLE
        self.words: list[dict] = []
        self.options: list[str] = []
        self.attempt = 0
        self.gen_id = 0
        self._gen_pending = False
        self.now = 0.0         # latest client timestamp (ms)
        self.entered = 0.0     # timestamp the current state was entered

    def snapshot(self) -> list[dict]:
        """Current state as an event (sent when a client connects)."""
        return [{"type": "state", "state": self.state.value, "words": [w["word_bn"] for w in self.words]}]

    # ------------------------------------------------------------------ helpers
    def _goto(self, state: State) -> list[dict]:
        self.state, self.entered = state, self.now
        return self.snapshot()

    def _to_idle(self) -> list[dict]:
        self.words, self.options, self.attempt = [], [], 0
        self.seg.reset(armed=False)
        return self._goto(State.IDLE)

    def _start_generation(self) -> list[dict]:
        self.gen_id += 1
        self._gen_pending = True
        return self._goto(State.GENERATING)

    def _options_event(self, opts: Options) -> list[dict]:
        self.options = opts.sentences[:4]
        ev = {"type": "sentence_options", "source": opts.source, "latency_ms": opts.latency_ms,
              "options": [{"text": s, "audio_url": audio_url(s)} for s in self.options]}
        return [ev] + self._goto(State.CHOOSING)

    # ------------------------------------------------------------------ inputs
    def on_frame(self, msg: dict) -> list[dict]:
        frame = parse_frame(msg)
        if "aspect" in msg and float(msg["aspect"]) > 0:
            self.aspect = float(msg["aspect"])
        self.now = max(self.now, frame.t)
        events = self._check_timeout()
        if self.state in (State.IDLE, State.SIGNING):
            events += self._segment(frame)
        return events

    def _check_timeout(self) -> list[dict]:
        limit = self.timeouts.get(self.state)
        if limit is None or self.now - self.entered < limit:
            return []
        if self.state == State.GENERATING:  # the generator hung: never leave the person stuck
            self._gen_pending = False
            self.gen_id += 1
            words = [w["word_bn"] for w in self.words]
            return self._options_event(Options(fallback_sentences(words, self.attempt), "fallback", limit))
        return self._to_idle()

    def _segment(self, frame: Frame) -> list[dict]:
        ev = self.seg.push(frame)
        if self.seg.rest_run == 1:
            self.rest_start = frame.t
        events: list[dict] = []
        if ev is not None and ev.kind == "sign_start":
            if self.state == State.IDLE:
                events += self._goto(State.SIGNING)
            events.append({"type": "sign_start", "t": frame.t})
        elif ev is not None and ev.kind == "sign":
            events += self._classify(ev.frames)
        elif ev is not None and ev.kind == "ignored":
            events.append({"type": "sign_ignored", "frames": len(ev.frames)})
        if (self.state == State.SIGNING and not self.seg.active
                and self.seg.rest_run >= self.sentence_end_frames):
            if not self.words:                      # only unclear/ignored signs: back to idle
                events += self._to_idle()
            elif self.sentence_end_ms > 0 and frame.t - self.rest_start >= self.sentence_end_ms:
                events += self._start_generation()
        return events

    def _remaining_ms(self) -> float | None:
        """Time left before the current rest ends the sentence (None = waits for "finish")."""
        if self.sentence_end_ms <= 0:
            return None
        return max(0.0, round(self.sentence_end_ms - (self.now - self.rest_start)))

    def _classify(self, frames: list[Frame]) -> list[dict]:
        t0 = time.perf_counter()
        top = self.classify(frames, self.aspect)
        latency = round((time.perf_counter() - t0) * 1000, 2)
        best = top[0]
        if best["conf"] < self.threshold:
            return [{"type": "unclear", "conf": best["conf"], "guess_bn": best["word_bn"],
                     "latency_ms": latency}]
        self.words.append(best)
        return [{"type": "word", "id": best["id"], "word_bn": best["word_bn"],
                 "word_en": best["word_en"], "conf": best["conf"], "latency_ms": latency,
                 "sentence_in_ms": self._remaining_ms()}]

    def on_control(self, msg: dict) -> list[dict]:
        kind = msg.get("type")
        if kind == "reset":
            return self._to_idle()
        if kind == "undo":
            if self.words:
                self.words.pop()
            self.seg.reset(armed=False)
            self._gen_pending = False
            self.gen_id += 1  # drop any in-flight generation
            return self._goto(State.SIGNING if self.words else State.IDLE)
        if kind == "finish":  # thumbs-up / Enter: "I'm done signing, make sentences"
            if self.state == State.SIGNING and self.words:
                # The gesture itself is above the rest line, so it is an open segment: drop it
                # (it is not a word) and make the hands rest before the next sign can start.
                self.seg.reset(armed=False)
                return self._start_generation()
            return [{"type": "error", "message": "sign at least one word first"}]
        if kind == "regenerate" and self.state == State.CHOOSING:
            self.attempt += 1
            return self._start_generation()
        if kind == "select" and self.state == State.CHOOSING:
            idx = msg.get("index")
            if not isinstance(idx, int) or not 1 <= idx <= len(self.options):
                return [{"type": "error", "message": f"index must be 1-{len(self.options)}"}]
            text = self.options[idx - 1]
            return self._goto(State.SPEAKING) + [{"type": "speak", "index": idx, "text": text,
                                                  "audio_url": audio_url(text)}]
        if kind == "spoken" and self.state == State.SPEAKING:
            return self._to_idle()
        if kind in ("regenerate", "select", "spoken"):
            return [{"type": "error", "message": f"'{kind}' not allowed in {self.state.value}"}]
        return [{"type": "error", "message": f"unknown message type {kind!r}"}]

    # ------------------------------------------------------------------ async generation
    def take_generation_request(self) -> tuple[int, list[int], list[str], int] | None:
        if not self._gen_pending:
            return None
        self._gen_pending = False
        return self.gen_id, [w["id"] for w in self.words], [w["word_bn"] for w in self.words], self.attempt

    def on_options(self, gen_id: int, opts: Options) -> list[dict]:
        """Result of a generation request; stale results (after reset/undo/timeout) are dropped."""
        if gen_id != self.gen_id or self.state != State.GENERATING:
            return []
        return self._options_event(opts)
