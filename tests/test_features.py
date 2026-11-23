"""Hand slot assignment (by image x vs. body centre, never by handedness label)."""
import numpy as np

from signs.features import assign_hands, body_centre_x


def _hand(x: float) -> np.ndarray:
    h = np.zeros((21, 3), np.float32)
    h[:, 0] = x
    return h


def test_two_hands_sorted_by_x():
    out, mask = assign_hands([_hand(0.7), _hand(0.3)], 0.5)
    assert mask.tolist() == [1, 1]
    assert out[0, 0, 0] == np.float32(0.3) and out[1, 0, 0] == np.float32(0.7)


def test_one_hand_slot_by_body_centre():
    _, mask = assign_hands([_hand(0.45)], 0.4)  # right of the body centre -> slot 1
    assert mask.tolist() == [0, 1]
    _, mask = assign_hands([_hand(0.45)], 0.6)
    assert mask.tolist() == [1, 0]


def test_no_hands_and_extra_hands():
    out, mask = assign_hands([], 0.5)
    assert mask.sum() == 0 and not out.any()
    _, mask = assign_hands([_hand(0.1), _hand(0.2), _hand(0.9)], 0.5)
    assert mask.tolist() == [1, 1]


def test_body_centre():
    pose = np.zeros((33, 3), np.float32)
    pose[11, 0], pose[12, 0] = 0.6, 0.4
    assert abs(body_centre_x(pose) - 0.5) < 1e-6
    assert body_centre_x(None) == 0.5
