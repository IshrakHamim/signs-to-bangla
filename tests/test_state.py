"""Session state machine with a fake classifier and the fallback sentence generator."""
import asyncio

from api.app.sentences import Options, SentenceService, fallback_sentences
from api.app.state import Session, State
from tests.test_segmenter import NONE, UP

SEG = {"rest_line_y": 0.8, "start_frames": 3, "end_frames": 12, "min_sign_frames": 8,
       "max_sign_frames": 150, "sentence_end_frames": 60, "sentence_end_ms": 4000}
SESS = {"default_aspect": 1.0, "generating_timeout_ms": 8000, "choosing_timeout_ms": 60000,
        "speaking_timeout_ms": 8000}


class FakeClassifier:
    def __init__(self, confs):
        self.confs = list(confs)

    def __call__(self, frames, aspect):
        c = self.confs.pop(0)
        return [{"id": 7, "word_bn": "দাদা", "word_en": "Grandfather", "conf": c}]


class Clock:
    def __init__(self, session):
        self.s, self.t = session, 0.0

    def frames(self, msg, n):
        out = []
        for _ in range(n):
            self.t += 33.3
            out += self.s.on_frame({**msg, "t": self.t})
        return out


def make(confs=(0.9, 0.9)):
    s = Session(FakeClassifier(confs), SEG, SESS, 0.45)
    return s, Clock(s)


def kinds(events):
    return [e["state"] if e["type"] == "state" else e["type"] for e in events]


def answer(s):
    gen_id, ids, words, attempt = s.take_generation_request()
    return s.on_options(gen_id, asyncio.run(SentenceService().generate(ids, words, attempt)))


def test_full_cycle():
    s, c = make()
    ev = c.frames(UP, 20) + c.frames(NONE, 20) + c.frames(UP, 20) + c.frames(NONE, 130)
    assert kinds(ev) == ["SIGNING", "sign_start", "word", "sign_start", "word", "GENERATING"]
    assert s.take_generation_request() is not None and s.take_generation_request() is None
    s._gen_pending = True
    ev = answer(s)
    assert kinds(ev) == ["sentence_options", "CHOOSING"]
    assert len(ev[0]["options"]) == 4 and ev[0]["source"] == "fallback"
    assert all(o["audio_url"].startswith("/tts/") for o in ev[0]["options"])
    assert c.frames(UP, 30) == []                      # finger gestures do not start signs
    ev = s.on_control({"type": "select", "index": 2})
    assert kinds(ev) == ["SPEAKING", "speak"] and ev[1]["text"] == s.options[1]
    assert kinds(s.on_control({"type": "spoken"})) == ["IDLE"] and s.words == []


def test_unclear_word_not_used_and_no_words_returns_to_idle():
    s, c = make(confs=(0.2,))
    ev = c.frames(UP, 20) + c.frames(NONE, 130)
    assert kinds(ev) == ["SIGNING", "sign_start", "unclear", "IDLE"]
    assert s.take_generation_request() is None


def test_undo_reset_regenerate_and_bad_select():
    s, c = make()
    c.frames(UP, 20)
    c.frames(NONE, 20)
    assert len(s.words) == 1
    assert kinds(s.on_control({"type": "undo"})) == ["IDLE"] and s.words == []
    c.frames(NONE, 3)                                  # re-arm: hands must rest first
    c.frames(UP, 20)
    c.frames(NONE, 130)
    answer(s)
    assert s.on_control({"type": "select", "index": 9})[0]["type"] == "error"
    assert kinds(s.on_control({"type": "regenerate"})) == ["GENERATING"]
    ev = answer(s)
    assert ev[0]["options"][0]["text"] == fallback_sentences(["দাদা"], 1)[0]
    assert kinds(s.on_control({"type": "reset"})) == ["IDLE"] and s.state == State.IDLE
    assert s.on_control({"type": "bogus"})[0]["type"] == "error"


def test_stale_generation_dropped_and_timeouts():
    s, c = make()
    c.frames(UP, 20)
    c.frames(NONE, 130)
    gen_id, *_ = s.take_generation_request()
    # generator hangs: after generating_timeout_ms the fallback options arrive by themselves
    ev = c.frames(NONE, 250)
    assert kinds(ev)[:2] == ["sentence_options", "CHOOSING"] and ev[0]["source"] == "fallback"
    assert s.on_options(gen_id, Options(["x"] * 4, "llm", 1.0)) == []   # stale
    ev = c.frames(NONE, 1810)                                            # choosing timeout
    assert kinds(ev) == ["IDLE"]


def test_speaking_timeout():
    s, c = make()
    c.frames(UP, 20)
    c.frames(NONE, 130)
    answer(s)
    s.on_control({"type": "select", "index": 1})
    assert kinds(c.frames(NONE, 250)) == ["IDLE"]


def test_pause_between_words_does_not_end_sentence():
    """A 3 s think between words (90 frames, > the old 60-frame limit) keeps the sentence open."""
    s, c = make()
    ev = c.frames(UP, 20) + c.frames(NONE, 90)
    assert kinds(ev) == ["SIGNING", "sign_start", "word"] and s.state == State.SIGNING
    word = next(e for e in ev if e["type"] == "word")
    assert 3000 < word["sentence_in_ms"] <= 4000         # countdown shown in the UI
    ev = c.frames(UP, 20) + c.frames(NONE, 130)
    assert kinds(ev) == ["sign_start", "word", "GENERATING"] and len(s.words) == 2


def make_gesture_mode(confs=(0.9, 0.9)):
    """Default config: sentence_end_ms = 0, sentences only on "finish" (thumbs-up / Enter)."""
    s = Session(FakeClassifier(confs), {**SEG, "sentence_end_ms": 0}, SESS, 0.45)
    return s, Clock(s)


def test_finish_generates_now():
    s, c = make()
    assert s.on_control({"type": "finish"})[0]["type"] == "error"   # nothing signed yet
    c.frames(UP, 20)
    c.frames(NONE, 15)
    assert kinds(s.on_control({"type": "finish"})) == ["GENERATING"]
    assert s.take_generation_request() is not None


def test_gesture_mode_waits_for_finish():
    """With the default config a long rest never starts sentences: only the gesture does."""
    s, c = make_gesture_mode()
    ev = c.frames(UP, 20) + c.frames(NONE, 600)                 # 20 s of rest
    assert kinds(ev) == ["SIGNING", "sign_start", "word"] and s.state == State.SIGNING
    assert next(e for e in ev if e["type"] == "word")["sentence_in_ms"] is None
    c.frames(UP, 20)
    c.frames(NONE, 20)
    assert len(s.words) == 2
    # The thumbs-up is held above the rest line: an open segment that must not become a word.
    ev = c.frames(UP, 30)
    assert kinds(ev) == ["sign_start"] and s.seg.active
    assert kinds(s.on_control({"type": "finish"})) == ["GENERATING"]
    assert len(s.words) == 2 and not s.seg.active
    assert kinds(c.frames(NONE, 40)) == []                      # lowering the hand adds nothing


def test_gesture_mode_unclear_only_returns_to_idle():
    s, c = make_gesture_mode(confs=(0.2,))
    ev = c.frames(UP, 20) + c.frames(NONE, 70)
    assert kinds(ev) == ["SIGNING", "sign_start", "unclear", "IDLE"]
