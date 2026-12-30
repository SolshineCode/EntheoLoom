"""The branching lines inside a hand (stage.mapping.vessels): inside in every pose, whole, and light flows along them without a jump."""
import numpy as np
import pytest

from stage.mapping import hands as H, mudras as M, vessels as V


@pytest.fixture(scope="module")
def t():
    return V.tree()


def poses():
    """Loose and closed hands with bent wrists and spread fingers, as free hands make them and beyond."""
    rng = np.random.default_rng(2)
    out = [np.r_[H.soft(np.zeros(5)), 0.35, np.zeros(3)], np.r_[H.soft(np.full(5, 0.6)), 0.2, 0.3, 0.0, 0.0]]
    for _ in range(14):
        out.append(np.r_[np.clip(H.soft(np.full(5, rng.uniform(0, 1))) + rng.uniform(-0.05, 0.05, 15), 0, 1), rng.uniform(0, 1), rng.uniform(-0.8, 0.8), rng.uniform(-0.3, 0.3), rng.uniform(0, 1)])
    return np.array(out)


def out_of(points, skin, normal):
    """How far each point lies outside the skin, cm; below 0 inside."""
    who, _ = V._nearest(points, skin, 6)
    return np.median(((points[:, None] - skin[who]) * normal[who]).sum(2), axis=1)


def bent(rows, m):
    p = np.concatenate([rows[:, :3], np.ones((len(rows), 1))], 1)
    b, w = rows[:, 8:12].astype(int), rows[:, 12:16]
    return np.einsum("nk,nkij,nj->ni", w, m[b], p)[:, :3], np.einsum("nk,nkij,nj->ni", w, m[b][:, :, :3, :3], rows[:, 3:6])


def test_it_is_a_tree_that_reaches_every_fingertip(t):
    n = len(t.points)
    assert 900 < n < 6000 and (t.up < np.arange(n)).all() and (t.up < 0).sum() == 3
    tips = [c[-1] for c, _, _ in H._chains()]
    assert all(np.linalg.norm(t.points - q, axis=1).min() < 0.45 for q in tips)
    assert t.points[:, 1].min() < -22 and np.bincount(t.up[t.up >= 0]).max() >= 2 and (np.bincount(t.up[t.up >= 0]) >= 2).sum() > 80, "it branches"


@pytest.mark.parametrize("k", range(16))
def test_it_stays_inside_the_hand_in_every_pose(t, k):
    rows, _ = H.skin()
    m = H.bones(poses()[k])[0]
    s, n = bent(rows, m)
    off = out_of(V.posed(t, m), s, n)
    assert (off > 0.02).mean() < 0.004 and off.max() < 0.12


def test_it_stays_inside_in_every_mudra(t):
    rows, _ = H.skin()
    shapes = M.shapes()
    assert len(shapes) >= 8
    for name, x in shapes.items():
        m = H.bones(np.asarray(x, float))[0]
        s, n = bent(rows, m)
        off = out_of(V.posed(t, m), s, n)
        assert (off > 0.02).mean() < 0.006, name


def test_light_runs_outwards_without_a_jump(t):
    i = np.flatnonzero(t.up >= 0)
    step = t.along[i] - t.along[t.up[i]]
    assert (step > 0).all() and np.percentile(step, 95) < 0.2 and t.along.min() == 0 and t.along.max() <= 1.0 + 1e-6
    ends = np.setdiff1d(np.arange(len(t.up)), t.up)
    assert np.allclose(t.along[ends], 1.0, atol=1e-5), "it gathers at the end of every branch"
    assert (t.wide[i] <= t.wide[t.up[i]] + 1e-6).all(), "no branch is thicker than what it grows from"


def test_pieces_for_the_card(t):
    p = V.pieces(t)
    assert p.dtype == np.float32 and p.shape == (len(t.points) - 3, 26) and np.isfinite(p).all()
    assert np.allclose(p[:, 14:18].sum(1), 1, atol=1e-4) and np.linalg.norm(p[:, 3:6] - p[:, :3], axis=1).max() < 1.2


def test_it_is_there_at_once():
    import time
    V.tree.cache_clear()
    a = time.perf_counter()
    V.tree()
    assert time.perf_counter() - a < 0.5, "grown beforehand (tools/grow_vessels.py), not in the show"
