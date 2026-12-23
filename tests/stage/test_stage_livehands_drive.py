"""Live hands on the drawn hands: what a person's hand does is what stage.mapping.hands draws, in the room."""
import math

import numpy as np
import pytest

import hand_pictures as P
from stage.livehands import drive as D, retarget as R
from stage.mapping import blocks as B, facing, hands as H


def controls(**k):
    v = {c[0]: c[3] for c in H.CONTROLS}
    v.update(room_hands=2.0, **k)
    return v


def space():
    g = B.flat((1280, 720))
    return facing.Space(g, B.viewer(g, 0.0, 0.0, 0.0, 0.0))


def drawn(row, n=0, frames=150, **k):
    h = H.Hands()
    h.live = lambda i: D.told(row, 1.0, i) if i == n else None
    v, sp = controls(**k), space()
    for _ in range(frames):
        h.frame(v, 1 / 60)
        h.bodies(sp)
    b, m = h.bodies(sp)[n]
    return b, m, sp


VIEWS = [P.PALM, np.eye(3), P.turn(90), P.turn(90) @ P.PALM, P.turn(20, 30, 25) @ P.PALM, P.turn(0, 0, -30) @ P.PALM, P.turn(40, 0, 0) @ P.PALM]


@pytest.mark.parametrize("n", [0, 1])
@pytest.mark.parametrize("k", range(len(VIEWS)))
def test_the_drawn_hand_is_turned_as_the_persons_is(n, k):
    """Row in the axes of a right hand; the drawn one at the right is its mirror image."""
    row = np.r_[P.POSES["open"], VIEWS[k].reshape(-1), 0.35, 0.0]
    b, m, sp = drawn(row, n)
    t = (m @ b[0])[:3, :3]
    t = t / np.linalg.norm(t, axis=0)
    root = m[:3, 3]
    right, up, front = sp.looks(root, "viewer", 0)
    seen = np.stack([right @ t, up @ t, front @ t])
    want = VIEWS[k] * (np.array([[-1.0], [1], [1]]) if n else 1.0)
    for axis in range(3):
        assert math.degrees(math.acos(min(1.0, float(seen[:, axis] @ want[:, axis])))) < 12, (k, axis)


def test_the_fingers_and_the_touch_arrive():
    row = np.r_[P.touching(3), P.PALM.reshape(-1), 0.35, 0.0]
    b, _, _ = drawn(row)
    tip = lambda f: (b[4 + 3 * f] @ np.append(R._ENDS[f, 2], 1))[:3]
    assert np.linalg.norm(tip(3) - tip(0)) < R.TOUCH[2] + 0.25 and np.linalg.norm(tip(1) - tip(0)) > 3


def test_the_springs_follow_a_held_hand_within_a_tenth_of_a_second():
    h, v = H.Hands(), controls()
    a, b = (np.r_[P.POSES[k], P.PALM.reshape(-1), 0.35, 0.0] for k in ("open", "fist"))
    row = [a]
    h.live = lambda i: D.told(row[0], 1.0, i)
    for _ in range(150):
        h.frame(v, 1 / 60)
    row[0], n = b, 0
    while abs(h.each[1].x[4] - b[4]) > 0.37 * abs(a[4] - b[4]):
        h.frame(v, 1 / 60)
        n += 1
    assert n <= 5, f"{n * 1000 / 60:.0f} ms to two thirds"
