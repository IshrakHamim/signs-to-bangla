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
