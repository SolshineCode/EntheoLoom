"""The hands' skin bends as skin does: nothing turns over, nothing tears, no joint gets thin. No graphics card."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import skin as K  # noqa: E402
from stage.mapping import hands as H  # noqa: E402


def pose(deg, solo=None):
    """Goals of the four fingers bent by these degrees at their three joints; solo: that finger alone, its neighbours follow by a third, as they do on a person's hand."""
    x = K.posed(1, 0)
    j = x[:15].reshape(5, 3)
    for k in range(1, 5):
        a = np.radians(np.array(deg, float)) * (1 if solo in (None, k) else 0.35 if abs(solo - k) == 1 else 0.1)
        j[k] = (a - H._NIL) / H._PER
    return H.bones(x)[0]


def stretched(b):
    """(triangles turned over, the stretch of every triangle)."""
    rows, tri = H.skin()
    e = lambda p: np.stack([p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]]], 2)
    p, n = K.bent(rows, b)
    q = e(p)
    over = np.einsum("ij,ij->i", np.cross(q[..., 0], q[..., 1]), n[tri].sum(1)) < 0
    return int(over.sum()), np.linalg.svd(q @ np.linalg.pinv(e(rows[:, :3].astype(float))), compute_uv=False)[:, 0]


@pytest.mark.parametrize("deg", [(0, 0, 0), (30, 30, 20), (60, 60, 40), (90, 90, 60)])
def test_a_hand_closes_without_a_fold_or_a_tear(deg):
    over, s = stretched(pose(deg))
    assert over == 0
    assert np.percentile(s, 99.8) < 1.7 and s.max() < 2.0, (np.percentile(s, 99.8), s.max())


@pytest.mark.parametrize("finger", [1, 2, 3, 4])
def test_one_finger_bends_and_its_neighbours_follow_a_little(finger):
    over, s = stretched(pose((60, 90, 60), finger))
    assert over == 0 and np.percentile(s, 99.8) < 1.6 and s.max() < 1.85, (np.percentile(s, 99.8), s.max())


def test_no_joint_gets_thin():
    assert min(r[4] for r in K.measure(*H.skin(), angles=(30, 60, 90))) > 0.85


def test_the_turn_of_a_closed_finger_goes_the_right_way_round():
    b = pose((95, 95, 65))
    p, _ = K.bent(H.skin()[0], b)
    q, _ = K.bent(H.skin()[0], b, dual=False)
    assert np.abs(p - q).max() < 1.5, "both ways of bending agree but for the joints"


def test_every_point_belongs_to_somebody_and_lines_meet_no_edge():
    rows, tri = H.skin()
    on, cuts = H.arcs()
    assert np.allclose(rows[:, 12:16].sum(1), 1.0, atol=1e-6) and cuts.shape == (7, H.CUTS)
    region = np.floor(on[:, 0] / 32).astype(int)
    mixed = (region[tri] != region[tri[:, :1]]).any(1)
    assert on[tri[mixed].ravel(), 1].max() < 0.02, "no line is drawn where two regions meet"
    assert (rows[:, 7] < 0).sum() > 60, "there are nails"


def test_dual_quaternions_say_the_same_as_the_matrices():
    rng = np.random.default_rng(1)
    for _ in range(40):
        q = np.r_[rng.uniform(0, 1.1, 15), rng.uniform(0, 1), rng.uniform(-0.8, 0.8), rng.uniform(-0.3, 0.3), rng.uniform(0, 1)]
        b, p = H.bones(q)[0], rng.normal(size=(17, 3)) * 8
        d = H.duals(b).astype(float)
        v, w, e, f = d[:, 0, :3], d[:, 0, 3:], d[:, 1, :3], d[:, 1, 3:]
        got = p + 2 * np.cross(v, np.cross(v, p) + w * p) + 2 * (w * e - f * v + np.cross(v, e))
        assert np.abs(got - np.einsum("nij,nj->ni", b[:, :3, :3], p) - b[:, :3, 3]).max() < 1e-4


def test_the_lines_and_nails_in_the_file_are_the_ones_that_are_laid():
    """They are worked out by tools/sculpt_hand.py, not when hands first appear: that would hold up the picture."""
    from pathlib import Path
    with np.load(Path(H.__file__).with_name("hand.npz")) as d:
        laid = H.lay_lines(d["pos"], d["nrm"].astype(float), d["tri"])
        assert np.percentile(np.abs(laid - H.arcs()[0]), 99) < 0.05 and np.abs(H.lay_nails(d["pos"].astype(float)) - d["nails"])[d["nails"] < 0.3].max() < 0.05
