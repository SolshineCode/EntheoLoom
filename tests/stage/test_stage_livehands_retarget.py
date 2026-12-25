"""Live hands, retargeting: made-up people's hands with other proportions, whose pose is known, onto the drawn hand."""
import math

import numpy as np
import pytest

import hand_pictures as P
from stage.livehands import retarget as R


def person(pose17, side="right", turn=np.eye(3), grow=None, size=0.9, at=(3, 2, 1), noise=0.0, seed=0):
    """21 points of a hand in a pose. grow: how much longer each digit's bones are than the drawn hand's (another person)."""
    j = R.joints(pose17)[0].copy()
    if grow is not None:
        for f in range(5):
            d = np.diff(j[f], axis=0) * grow[f]
            j[f, 1:] = j[f, 0] + np.cumsum(d, 0)
    p = np.r_[np.zeros((1, 3)), j.reshape(20, 3)] * size
    p = p @ np.asarray(turn).T * (-1 if side == "left" else 1, 1, 1) + at
    return p + np.random.default_rng(seed).normal(0, noise, p.shape)


ANY = np.random.default_rng(5)
RANDOM = [np.r_[np.clip(np.repeat(ANY.uniform(0, 1, 5), 3) + ANY.uniform(-.15, .15, 15), 0, 1) * np.r_[np.full(3, .8), np.ones(12)], ANY.uniform(.1, 1), ANY.uniform(0, 1)] for _ in range(12)]


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("n", range(12))
def test_every_bone_points_where_the_persons_does(n, side):
    turn = P.turn(*ANY.uniform(-180, 180, 3))
    f = R.fit(person(RANDOM[n], side, turn, grow=(1.1, .9, 1.05, .95, 1.2), noise=0.02), side)
    assert f.error < 4.0
    assert np.abs(f.turn @ np.array([0, 1, 0]) - turn @ np.array([0, 1, 0])).max() < 0.05


@pytest.mark.parametrize("name", list(P.POSES))
def test_open_fist_and_single_fingers_stay_what_they_are(name):
    f = R.fit(person(P.POSES[name], grow=(1, 1.08, 1.0, .95, .9)))
    want = P.POSES[name][:15].reshape(5, 3).mean(1)
    assert np.abs(f.curl[1:] - want[1:]).max() < 0.15


@pytest.mark.parametrize("grow", [None, (1.15, .9, .9, .9, .9), (.88, 1.1, 1.1, 1.1, 1.1)])
@pytest.mark.parametrize("finger", [1, 2, 3, 4])
def test_where_a_tip_meets_the_thumb_in_life_it_meets_it_on_the_wall(finger, grow):
    pose = P.touching(finger)
    p = person(pose, grow=grow)
    got = R.joints(R.fit(p).pose)[0]
    gap = np.linalg.norm(got[finger, 3] - got[0, 3])
    if np.linalg.norm(p[R.TIPS[finger]] - p[4]) / 0.9 < R.NEAR:            # with other proportions the same angles may not touch: then nothing is promised
        assert gap < R.TOUCH[finger - 1] + 0.45
    others = [i for i in (1, 2, 3, 4) if i != finger]
    assert all(np.linalg.norm(got[i, 3] - got[0, 3]) > 2.0 for i in others)


def test_an_open_hand_is_not_pulled_together():
    f = R.fit(person(P.POSES["open"]))
    assert f.gaps.min() > R.APART and np.abs(f.pose[3:15] - 0.05).max() < 0.08


def test_nothing_can_break_the_drawn_hand():
    rng = np.random.default_rng(1)
    for _ in range(40):
        f = R.fit(rng.normal(0, 6, (21, 3)))
        assert np.isfinite(f.pose).all() and (f.pose >= R.LOW - 1e-9).all() and (f.pose <= R.HIGH + 1e-9).all()
        a = R.arm(f.turn)
        assert R.LIFT[0] <= a.lift <= R.LIFT[1] and R.LEAN[0] <= a.lean <= R.LEAN[1] and math.cos(a.pitch) * math.cos(a.yaw) > 0.5
    assert np.isfinite(R.fit(np.zeros((21, 3))).pose).all()


@pytest.mark.parametrize("name,turn", [
    ("palm to the viewer, fingers up", P.PALM), ("back to the viewer, fingers up", np.eye(3)), ("palm down, fingers at the viewer", P.turn(90) @ P.PALM),
    ("palm up, fingers at the viewer", P.turn(90)), ("edge on, thumb up", P.turn(0, 0, 0) @ np.array([[0., -1, 0], [-1, 0, 0], [0, 0, -1]])),
    ("a wave to the left", P.turn(0, 0, 30) @ P.PALM), ("a wave to the right", P.turn(0, 0, -30) @ P.PALM), ("fingers down, palm to the viewer", P.turn(0, 0, 180) @ P.PALM)])
def test_the_palm_looks_where_the_persons_looks(name, turn):
    assert np.linalg.det(turn) == pytest.approx(1)
    got = R.drawn(R.arm(turn))
    off = math.degrees(math.acos(min(max((np.trace(got.T @ turn) - 1) / 2, -1), 1)))
    assert off < 32, (name, off)
    assert math.degrees(math.acos(min(1, got[:, 2] @ turn[:, 2]))) < 32


def test_the_arm_never_jumps_while_a_hand_turns_over():
    last = None
    for deg in range(-60, 200, 2):                                        # palm down, thumb up, palm up
        a = R.arm(P.turn(60) @ P.PALM @ P.turn(0, deg, 0))
        if last is not None:
            assert abs(a.roll - last.roll) < 0.25 and abs(a.pitch - last.pitch) < 0.2 and abs(a.lift - last.lift) < 0.2, deg
        last = a


def test_the_quick_chains_are_the_drawn_skeleton(monkeypatch):
    """Should this fail, stage.mapping.hands has another skeleton: Live hands still works, by trial, but slowly. Bring retarget.chains up to date."""
    assert R.quick_is_right()
    monkeypatch.setattr(R, "STEP", 1e-5)
    rng = np.random.default_rng(3)
    for _ in range(20):
        x = rng.uniform(R.LOW + 0.01, R.HIGH - 0.01)
        want, hold, ask = R._unit(rng.normal(size=(5, 3, 3))), rng.uniform(0, 1, 4), R.TOUCH
        a, g, _ = R._slope(x, want.tolist(), hold.tolist(), ask.tolist())
        r, jac = R._by_trial(x, want, np.where(hold > 0.02, hold, 0), ask)
        assert np.abs(a - jac.T @ jac).max() < 1e-3 * np.abs(a).max() and np.abs(g - jac.T @ r).max() < 1e-3 * max(np.abs(g).max(), 1.0)


def test_with_another_skeleton_it_goes_on_by_trial(monkeypatch):
    p = person(P.touching(1), noise=0.05)
    a = R.fit(p)
    monkeypatch.setattr(R, "quick_is_right", lambda: False)
    b = R.fit(p)
    assert np.abs(a.pose - b.pose).max() < 0.08
