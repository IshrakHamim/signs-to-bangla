"""Per-frame sign segmentation from the live landmark stream.

A frame is "at rest" when no hand is detected, or every detected wrist is below
`rest_line_y` (normalised image y grows downwards). A sign starts after `start_frames`
frames out of rest and ends after `end_frames` frames at rest. The trailing rest frames
stay in the classified buffer (training clips include the hands going down: 266 vs 257 of
300 test clips correct when kept vs dropped). Signs with fewer than `min_sign_frames`
active (non-trailing) frames are ignored; signs are cut at `max_sign_frames`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from signs.features import POSE_POINTS, assign_hands, body_centre_x


@dataclass
class Frame:
    """One parsed frame in the training layout (see signs.features)."""
    hands: np.ndarray      # (2, 21, 3) slot 0 = image-left hand
    hand_mask: np.ndarray  # (2,)
    pose: np.ndarray       # (9, 3) POSE_POINTS
    pose_found: bool
    t: float = 0.0


def _arr(x, shape: tuple[int, ...]) -> np.ndarray | None:
    if x is None:
        return None
    a = np.asarray(x, np.float32)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"expected shape {shape}, got {a.shape}")
    return a


def parse_frame(msg: dict) -> Frame:
    """Client frame message -> Frame.

    `hands` is a list of up to 2 detected hands (21x3 each, or null); they are re-slotted by
    wrist x vs. the shoulder midpoint exactly like training. `pose` is 33x3 (or the 9 stored
    POSE_POINTS) or null. Raises ValueError on malformed input.
    """
    hands = [h for h in (_arr(h, (21, 3)) for h in (msg.get("hands") or [])[:2]) if h is not None]
    pose = msg.get("pose")
    pose33 = pose9 = None
    if pose is not None:
        p = np.asarray(pose, np.float32)
        if p.shape == (33, 3):
            pose33, pose9 = p, p[POSE_POINTS]
        elif p.shape == (len(POSE_POINTS), 3):
            pose9 = p
            pose33 = np.zeros((33, 3), np.float32)
            pose33[POSE_POINTS] = p
        else:
            raise ValueError(f"pose must be 33x3 or 9x3, got {p.shape}")
        if not np.isfinite(p).all():
            raise ValueError("pose has non-finite values")
    h, m = assign_hands(hands, body_centre_x(pose33))
    if pose9 is None:
        pose9 = np.zeros((len(POSE_POINTS), 3), np.float32)
    return Frame(h, m, pose9, pose33 is not None, float(msg.get("t", 0.0)))


def is_rest(frame: Frame, rest_line_y: float) -> bool:
    present = frame.hand_mask.astype(bool)
    if not present.any():
        return True
    return bool((frame.hands[present, 0, 1] > rest_line_y).all())


@dataclass
class SegEvent:
    kind: str                       # "sign_start" | "sign" | "ignored"
    frames: list[Frame] = field(default_factory=list)
    cut: bool = False               # True when the sign hit max_sign_frames


class Segmenter:
    def __init__(self, rest_line_y: float = 0.80, start_frames: int = 3, end_frames: int = 12,
                 min_sign_frames: int = 8, max_sign_frames: int = 150, **_):
        self.rest_line_y = rest_line_y
        self.start_frames, self.end_frames = start_frames, end_frames
        self.min_sign_frames, self.max_sign_frames = min_sign_frames, max_sign_frames
        self.reset()

    def reset(self, armed: bool = True) -> None:
        """Clear everything. With armed=False the hands must rest for `start_frames` frames
        before a new sign can start (e.g. after showing fingers to pick a sentence)."""
        self.active = False
        self.buffer: list[Frame] = []
        self.rest_run = 0          # consecutive rest frames (drives sentence end)
        self.armed = armed

    def push(self, frame: Frame) -> SegEvent | None:
        rest = is_rest(frame, self.rest_line_y)
        self.rest_run = self.rest_run + 1 if rest else 0
        if not self.armed:
            self.armed = self.rest_run >= self.start_frames
            return None
        if not self.active:
            if rest:
                self.buffer.clear()
                return None
            self.buffer.append(frame)
            if len(self.buffer) >= self.start_frames:
                self.active = True
                return SegEvent("sign_start")
            return None
        self.buffer.append(frame)
        if self.rest_run >= self.end_frames:
            return self._finish(self.buffer, cut=False, active=len(self.buffer) - self.rest_run)
        if len(self.buffer) >= self.max_sign_frames:
            return self._finish(self.buffer, cut=True, active=len(self.buffer))
        return None

    def _finish(self, frames: list[Frame], cut: bool, active: int) -> SegEvent:
        self.active = False
        self.buffer = []
        if active < self.min_sign_frames:
            return SegEvent("ignored", frames)
        return SegEvent("sign", frames, cut)


def stack(frames: list[Frame]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Frames -> (hands (T,2,21,3), hand_mask (T,2), pose (T,9,3), pose_mask (T,))."""
    return (np.stack([f.hands for f in frames]), np.stack([f.hand_mask for f in frames]),
            np.stack([f.pose for f in frames]), np.array([f.pose_found for f in frames], np.float32))
