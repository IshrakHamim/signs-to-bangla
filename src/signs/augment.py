"""Training-time augmentation on body-frame landmark clips (see features.to_body_frame).

All functions take/return float32 arrays: hands (T,2,21,3), hand_mask (T,2),
pose (T,9,3), pose_mask (T,). Absent hands stay zero after every transform.
"""
from __future__ import annotations

import numpy as np

from signs.features import POSE_FLIP, frame_features, resample_clip

Clip = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def hflip(hands, hand_mask, pose, pose_mask) -> Clip:
    """Mirror left/right: negate x and swap the hand slots and the paired pose points."""
    hands, pose = hands[:, ::-1].copy(), pose[:, POSE_FLIP].copy()
    hands[..., 0] *= -1
    pose[..., 0] *= -1
    return hands, hand_mask[:, ::-1].copy(), pose, pose_mask


def affine(hands, hand_mask, pose, rng: np.random.Generator, max_deg=15.0,
           scale=(0.9, 1.1), shift=0.1) -> tuple[np.ndarray, np.ndarray]:
    """Rotate (x, y) by ±max_deg about the shoulder midpoint, scale, shift."""
    a = np.deg2rad(rng.uniform(-max_deg, max_deg))
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    s = rng.uniform(*scale)
    d = rng.uniform(-shift, shift, 2).astype(np.float32)
    out = []
    for arr in (hands, pose):
        arr = arr.copy()
        arr[..., :2] = arr[..., :2] @ rot.T * s + d
        arr[..., 2] *= s
        out.append(arr)
    out[0] *= hand_mask[..., None, None]
    return out[0], out[1]


def hide_hand_span(hands, hand_mask, rng: np.random.Generator, frac=(0.1, 0.3)) -> tuple:
    """Blank one hand for a short contiguous span (simulates tracking dropouts)."""
    t = len(hands)
    n = max(1, int(t * rng.uniform(*frac)))
    start, slot = int(rng.integers(0, max(1, t - n + 1))), int(rng.integers(0, 2))
    hands, hand_mask = hands.copy(), hand_mask.copy()
    hands[start:start + n, slot] = 0
    hand_mask[start:start + n, slot] = 0
    return hands, hand_mask


def time_positions(t: int, seq_len: int, rng: np.random.Generator, speed=(0.8, 1.25),
                   crop=0.1, drop=0.1) -> np.ndarray:
    """Fractional source-frame positions for the output sequence.

    Every clip is resampled to seq_len, so a uniform speed change alone would cancel out;
    speed is applied as a non-uniform time warp (u ** gamma, gamma in `speed`), plus a
    random trim of up to `crop` at each end (live segment boundaries are imprecise) and
    `drop` frame dropout (positions snap to the surviving frames).
    """
    keep = np.flatnonzero(rng.random(t) >= drop)
    if len(keep) < 2:
        keep = np.arange(t)
    lo, hi = rng.uniform(0, crop), 1 - rng.uniform(0, crop)
    u = np.linspace(0, 1, seq_len) ** rng.uniform(*speed)
    u = lo + (hi - lo) * u
    return np.interp(u * (len(keep) - 1), np.arange(len(keep)), keep.astype(np.float64))


def augment_features(hands, hand_mask, pose, pose_mask, rng: np.random.Generator,
                     seq_len: int = 64, noise: float = 0.01) -> np.ndarray:
    """Full training pipeline for one body-frame clip -> (seq_len, FEAT_DIM)."""
    hand_mask = hand_mask.astype(np.float32)
    if rng.random() < 0.5:
        hands, hand_mask, pose, pose_mask = hflip(hands, hand_mask, pose, pose_mask)
    hands, pose = affine(hands, hand_mask, pose, rng)
    if rng.random() < 0.3:
        hands, hand_mask = hide_hand_span(hands, hand_mask, rng)
    pos = time_positions(len(hands), seq_len, rng)
    h, m, p = resample_clip(hands, hand_mask, pose, pose_mask, pos)
    h = (h + rng.normal(0, noise, h.shape).astype(np.float32)) * m[..., None, None]
    p = p + rng.normal(0, noise, p.shape).astype(np.float32)
    return frame_features(h, m, p)
