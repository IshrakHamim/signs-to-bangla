"""M3: feature normalisation, augmentation invariants, model shape, LR schedule."""
import numpy as np
import torch

from signs.augment import augment_features, hflip, time_positions
from signs.features import FEAT_DIM, clip_features, fill_gaps, to_body_frame
from signs.model import SignTransformer
from signs.train import lr_lambda


def _clip(t=30, missing_slot1=True, seed=0):
    rng = np.random.default_rng(seed)
    hands = rng.uniform(0.3, 0.7, (t, 2, 21, 3)).astype(np.float16)
    hm = np.ones((t, 2), np.uint8)
    if missing_slot1:
        hm[:, 1] = 0
        hands[:, 1] = 0
    pose = rng.uniform(0.3, 0.7, (t, 9, 3)).astype(np.float16)
    pose[:, 1, :2], pose[:, 2, :2] = (0.6, 0.5), (0.4, 0.5)  # shoulders: centre 0.5, width 0.2
    return hands, hm, pose, np.ones(t, np.uint8)


def test_body_frame_centre_and_scale():
    hands, hm, pose, pm = _clip()
    _, p = to_body_frame(hands, hm, pose, pm, aspect=1.0)
    assert np.allclose(p[:, 1, :2], [0.5, 0.0], atol=1e-2)   # (0.6 - 0.5) / 0.2
    assert np.allclose(p[:, 1, 0] - p[:, 2, 0], 1.0, atol=1e-2)  # shoulder width = 1
    h, _ = to_body_frame(hands, hm, pose, pm, aspect=1.0)
    assert not h[:, 1].any()                                # absent hand stays zero


def test_aspect_makes_units_square():
    hands, hm, pose, pm = _clip()
    _, p1 = to_body_frame(hands, hm, pose, pm, aspect=1.0)
    _, p2 = to_body_frame(hands, hm, pose, pm, aspect=16 / 9)
    # x and width scale together, so the shoulders stay at +-1 width in body units
    assert np.allclose(p1[:, 1, 0], p2[:, 1, 0], atol=1e-2)


def test_clip_features_shape_and_presence():
    x = clip_features(*_clip(t=17), aspect=4 / 3, seq_len=64)
    assert x.shape == (64, FEAT_DIM) and x.dtype == np.float32
    assert np.isfinite(x).all()
    assert (x[:, -2] == 1).all() and (x[:, -1] == 0).all()   # presence flags
    x1 = clip_features(*_clip(t=1), aspect=1.0)            # single-frame clip works
    assert x1.shape == (64, FEAT_DIM)


def test_fill_gaps_never_blends_with_zero():
    h = np.zeros((5, 2, 21, 3), np.float32)
    m = np.zeros((5, 2), np.float32)
    h[1, 0], h[3, 0], m[1, 0], m[3, 0] = 1, 3, 1, 1
    f = fill_gaps(h, m)
    assert f[:, 0, 0, 0].tolist() == [1, 1, 1, 3, 3]
    assert not f[:, 1].any()


def test_hflip_twice_is_identity_and_swaps_hands():
    hands, hm, pose, pm = _clip()
    hb, pb = to_body_frame(hands, hm, pose, pm, 1.0)
    f = hflip(hb, hm.astype(np.float32), pb, pm)
    assert f[1][:, 0].sum() == 0 and f[1][:, 1].all()       # hand moved to the other slot
    g = hflip(*f)
    assert np.allclose(g[0], hb) and np.allclose(g[2], pb)


def test_augment_shape_absent_hand_zero_and_seeded():
    hands, hm, pose, pm = _clip()
    hb, pb = to_body_frame(hands, hm, pose, pm, 1.0)
    a = augment_features(hb, hm, pb, pm, np.random.default_rng(1))
    b = augment_features(hb, hm, pb, pm, np.random.default_rng(1))
    assert a.shape == (64, FEAT_DIM) and np.array_equal(a, b)
    for seed in range(20):
        x = augment_features(hb, hm, pb, pm, np.random.default_rng(seed))
        present = x[:, -2:]
        body = x[:, :126].reshape(64, 2, 63)
        assert np.all(body[present == 0] == 0)


def test_time_positions_monotonic_in_range():
    for seed in range(10):
        p = time_positions(40, 64, np.random.default_rng(seed))
        assert len(p) == 64 and p.min() >= 0 and p.max() <= 39 and np.all(np.diff(p) >= -1e-9)


def test_model_forward_shape():
    m = SignTransformer(num_classes=60).eval()
    with torch.no_grad():
        y = m(torch.randn(3, 64, FEAT_DIM))
    assert y.shape == (3, 60)


def test_lr_schedule():
    f = lr_lambda(10, 100)
    assert abs(f(9) - 1.0) < 1e-9 and f(0) == 0.1
    assert abs(f(55) - 0.5) < 1e-6 and f(100) < 1e-9
