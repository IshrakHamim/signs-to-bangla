"""Live segmenter: rest detection, start/end thresholds, min/max length, frame parsing."""
import numpy as np
import pytest

from api.app.segmenter import Segmenter, is_rest, parse_frame
from signs.features import POSE_POINTS, clip_features


def hand(x: float, wrist_y: float) -> list:
    h = np.full((21, 3), [x, wrist_y - 0.1, 0.0])
    h[0, 1] = wrist_y
    return h.tolist()


def pose33() -> list:
    p = np.zeros((33, 3))
    p[11], p[12] = [0.6, 0.5, 0], [0.4, 0.5, 0]
    return p.tolist()


UP = {"hands": [hand(0.3, 0.5), None], "pose": pose33()}
LOW = {"hands": [hand(0.3, 0.9), hand(0.7, 0.95)], "pose": pose33()}
NONE = {"hands": [None, None], "pose": pose33()}


def feed(seg: Segmenter, msgs: list) -> list:
    return [(i, e) for i, m in enumerate(msgs) if (e := seg.push(parse_frame(m)))]


def test_rest_rules():
    assert is_rest(parse_frame(NONE), 0.8)
    assert is_rest(parse_frame(LOW), 0.8)
    assert not is_rest(parse_frame(UP), 0.8)
    one_up = {"hands": [hand(0.3, 0.9), hand(0.7, 0.5)], "pose": pose33()}
    assert not is_rest(parse_frame(one_up), 0.8)  # every wrist must be low


def test_start_after_3_end_after_12_keeps_trailing_frames():
    evs = feed(Segmenter(), [NONE] * 5 + [UP] * 20 + [NONE] * 12)
    assert [(i, e.kind) for i, e in evs] == [(7, "sign_start"), (36, "sign")]
    assert len(evs[1][1].frames) == 20 + 12


def test_blips_shorter_than_start_frames_never_start():
    assert feed(Segmenter(), ([UP] * 2 + [NONE]) * 10) == []


def test_short_sign_ignored_and_gap_under_12_does_not_split():
    evs = feed(Segmenter(), [UP] * 5 + [NONE] * 12)
    assert [e.kind for _, e in evs] == ["sign_start", "ignored"]
    evs = feed(Segmenter(), [UP] * 10 + [NONE] * 11 + [UP] * 10 + [NONE] * 12)
    assert [e.kind for _, e in evs] == ["sign_start", "sign"]


def test_cut_at_max_frames():
    evs = feed(Segmenter(), [UP] * 160)
    sign = [e for _, e in evs if e.kind == "sign"][0]
    assert sign.cut and len(sign.frames) == 150


def test_disarmed_needs_rest_first():
    seg = Segmenter()
    seg.reset(armed=False)
    assert feed(seg, [UP] * 10) == []          # hands still up after a choice: no sign
    evs = feed(seg, [NONE] * 3 + [UP] * 3)
    assert [e.kind for _, e in evs] == ["sign_start"]


def test_parse_frame_slots_and_validation():
    f = parse_frame({"hands": [hand(0.7, 0.5), hand(0.2, 0.5)], "pose": pose33()})
    assert f.hand_mask.tolist() == [1, 1] and f.hands[0, 0, 0] == pytest.approx(0.2)
    f = parse_frame({"hands": [None, hand(0.3, 0.5)], "pose": None})  # slot by x vs centre 0.5
    assert f.hand_mask.tolist() == [1, 0] and not f.pose_found
    with pytest.raises(ValueError):
        parse_frame({"hands": [[[0, 0]] * 21], "pose": None})
    with pytest.raises(ValueError):
        parse_frame({"hands": [], "pose": [[0, 0, 0]] * 5})


def test_live_messages_give_the_same_features_as_training():
    """Stored clip -> client messages -> parse_frame -> clip_features == offline features."""
    rng = np.random.default_rng(0)
    t = 30
    hands = rng.uniform(0.1, 0.4, (t, 2, 21, 3)).astype(np.float32)
    hands[:, 1, :, 0] += 0.5            # slot 1 right of slot 0 and of the body centre
    mask = np.ones((t, 2), np.float32)
    mask[5:9, 1] = 0
    hands *= mask[..., None, None]
    pose = rng.uniform(0.3, 0.7, (t, 9, 3)).astype(np.float32)
    pose[:, 1, 0], pose[:, 2, 0] = 0.55, 0.45  # shoulder midpoint x = 0.5
    pmask = np.ones(t, np.float32)
    frames = []
    for i in range(t):
        p = np.zeros((33, 3))
        p[POSE_POINTS] = pose[i]
        frames.append(parse_frame({"hands": [hands[i, s].tolist() if mask[i, s] else None for s in range(2)],
                                   "pose": p.tolist()}))
    live = clip_features(np.stack([f.hands for f in frames]), np.stack([f.hand_mask for f in frames]),
                         np.stack([f.pose for f in frames]), np.ones(t), 1.5)
    np.testing.assert_allclose(live, clip_features(hands, mask, pose, pmask, 1.5), atol=1e-5)
