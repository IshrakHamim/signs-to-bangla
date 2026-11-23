"""Per-frame landmark layout shared by extraction (M2), training (M3) and the browser.

Raw layout stored per clip (all float16, NaN-free; absent parts are zeros):
  hands      (T, 2, 21, 3)  slot 0 = hand on the image-left of the body centre, slot 1 = image-right
  hand_mask  (T, 2)         1 if that slot has a hand
  pose       (T, 9, 3)      pose points POSE_POINTS, normalised image coords (x, y, z)
  pose_mask  (T,)           1 if a pose was found
Frames are unmirrored. Hands are assigned by wrist x vs. the shoulder midpoint,
never by MediaPipe's handedness label (it flips with mirroring).
"""
from __future__ import annotations

import numpy as np

POSE_POINTS = [0, 11, 12, 13, 14, 15, 16, 23, 24]
L_SHOULDER, R_SHOULDER = 11, 12  # indices in MediaPipe's 33-point pose


def body_centre_x(pose33: np.ndarray | None) -> float:
    """x of the shoulder midpoint; image centre (0.5) when no pose was detected."""
    if pose33 is None:
        return 0.5
    return float((pose33[L_SHOULDER, 0] + pose33[R_SHOULDER, 0]) / 2)


def assign_hands(hands: list[np.ndarray], centre_x: float) -> tuple[np.ndarray, np.ndarray]:
    """Place up to 2 detected hands (each (21, 3)) into image-left/right slots.

    Two hands: sorted by wrist x. One hand: slot by wrist x vs. the body centre.
    Returns (2, 21, 3) coords and a (2,) presence mask.
    """
    out = np.zeros((2, 21, 3), np.float32)
    mask = np.zeros(2, np.float32)
    hands = sorted(hands[:2], key=lambda h: float(h[0, 0]))
    if len(hands) == 2:
        out[0], out[1] = hands
        mask[:] = 1
    elif len(hands) == 1:
        slot = 0 if hands[0][0, 0] < centre_x else 1
        out[slot], mask[slot] = hands[0], 1
    return out, mask


# ---------------------------------------------------------------- M3: model features
# Indices into the 9 stored POSE_POINTS (not MediaPipe's 33).
P_LSH, P_RSH = 1, 2
# Mirror pairs among the stored pose points (image-left <-> image-right).
POSE_FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7]
WRIST, MIDDLE_MCP = 0, 9
FEAT_DIM = 2 * 21 * 3 + 9 * 3 + 2 * 21 * 3 + 2  # body hands, pose, hand-local, presence = 281


def to_body_frame(hands: np.ndarray, hand_mask: np.ndarray, pose: np.ndarray,
                  pose_mask: np.ndarray, aspect: float) -> tuple[np.ndarray, np.ndarray]:
    """Raw normalised image coords -> body frame (shoulder midpoint = 0, shoulder width = 1).

    `aspect` = frame width / height, so x and y share one unit before scaling.
    Centre and scale are medians over frames with a pose (robust to jitter); with no pose at
    all the image centre and a typical shoulder width (0.3 of the frame height) are used.
    Absent hands stay exactly zero. Returns float32 hands (T,2,21,3), pose (T,9,3).
    """
    hands = hands.astype(np.float32).copy()
    pose = pose.astype(np.float32).copy()
    hands[..., 0] *= aspect
    pose[..., 0] *= aspect
    valid = pose_mask.astype(bool)
    if valid.any():
        sh = pose[valid][:, [P_LSH, P_RSH], :2]                      # (n, 2, 2)
        centre = np.median(sh.mean(axis=1), axis=0)                  # (2,)
        width = float(np.median(np.linalg.norm(sh[:, 0] - sh[:, 1], axis=-1)))
    else:
        centre, width = np.array([0.5 * aspect, 0.5], np.float32), 0.3
    width = max(width, 1e-3)
    for arr in (hands, pose):
        arr[..., :2] -= centre
        arr /= width
    hands *= hand_mask[..., None, None].astype(np.float32)
    pose *= pose_mask[:, None, None].astype(np.float32)
    return hands, pose


def hand_local(hands: np.ndarray, hand_mask: np.ndarray) -> np.ndarray:
    """Finger shape: points relative to the wrist, scaled by wrist->middle-MCP length."""
    rel = hands - hands[:, :, WRIST:WRIST + 1]
    size = np.linalg.norm(rel[:, :, MIDDLE_MCP, :2], axis=-1)[..., None, None]
    rel = rel / np.maximum(size, 1e-3)
    return rel * hand_mask[..., None, None]


def resample(x: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Linear interpolation of x (T, ...) at fractional frame positions (L,)."""
    t = len(x)
    positions = np.clip(positions, 0, t - 1)
    lo = np.floor(positions).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    w = (positions - lo).reshape(-1, *([1] * (x.ndim - 1))).astype(np.float32)
    return x[lo] * (1 - w) + x[hi] * w


def fill_gaps(hands: np.ndarray, hand_mask: np.ndarray) -> np.ndarray:
    """Copy each slot's nearest earlier (else later) present frame into its absent frames,
    so interpolation never blends a hand with the zeros of a missing one."""
    out = hands.copy()
    t = np.arange(len(hands))
    for s in range(hands.shape[1]):
        present = hand_mask[:, s].astype(bool)
        if not present.any() or present.all():
            continue
        idx = np.where(present, t, -1)
        idx = np.maximum.accumulate(idx)                       # forward fill
        first = int(np.argmax(present))
        idx[idx < 0] = first                                   # back fill the start
        out[:, s] = hands[idx, s]
    return out


def resample_clip(hands: np.ndarray, hand_mask: np.ndarray, pose: np.ndarray,
                  pose_mask: np.ndarray, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample body-frame arrays at `positions`; hand mask by nearest frame, absent hands zero.
    Pose gaps are filled from neighbouring frames (the body barely moves)."""
    near = np.clip(np.rint(positions), 0, len(hand_mask) - 1).astype(int)
    m = hand_mask.astype(np.float32)[near]
    h = resample(fill_gaps(hands, hand_mask), positions) * m[..., None, None]
    p = fill_gaps(pose[:, None], pose_mask[:, None])[:, 0]
    return h, m, resample(p, positions)


def uniform_positions(t: int, seq_len: int) -> np.ndarray:
    return np.linspace(0, t - 1, seq_len) if t > 1 else np.zeros(seq_len)


def frame_features(hands: np.ndarray, hand_mask: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Body-frame arrays (L,...) -> (L, FEAT_DIM) float32 model input."""
    n = len(hands)
    local = hand_local(hands, hand_mask)
    feat = np.concatenate([hands.reshape(n, -1), pose.reshape(n, -1),
                           local.reshape(n, -1), hand_mask.reshape(n, -1)], axis=1)
    return np.clip(feat, -10, 10).astype(np.float32)


def clip_features(hands: np.ndarray, hand_mask: np.ndarray, pose: np.ndarray,
                  pose_mask: np.ndarray, aspect: float, seq_len: int = 64) -> np.ndarray:
    """Inference path (training eval, API): raw clip -> (seq_len, FEAT_DIM), no augmentation."""
    h, p = to_body_frame(hands, hand_mask, pose, pose_mask, aspect)
    h, m, p = resample_clip(h, hand_mask, p, pose_mask, uniform_positions(len(h), seq_len))
    return frame_features(h, m, p)
