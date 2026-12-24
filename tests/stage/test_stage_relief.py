"""What a measured form is like at every cell (stage.mapping.relief), on a made-up scene whose truth is known: a slanted wall, a round pot, a flat leaf before it, and a cloth with folds."""
import numpy as np
import pytest

pytest.importorskip("cv2")
from stage.mapping import forms as M, relief as L

W, H, STEP, FOCAL = 960, 540, 3, 1100.0
COLS, ROWS = W // STEP, H // STEP


def scene(noise=0.0, seed=1):
    """(form, truth): nearest of all the surfaces along each cell's ray."""
    x = ((np.arange(COLS) + 0.5) * STEP - W / 2) / FOCAL
    y = ((np.arange(ROWS) + 0.5) * STEP - H / 2) / FOCAL
    X, Y = np.meshgrid(x, y)
    n = np.array([0.15, 0.0, -1.0]) / np.hypot(0.15, 1.0)
    wall = (n @ np.array([0, 0, 1.2])) / (n[0] * X + n[2])
    what, z = np.zeros((ROWS, COLS), int), wall.copy()
    # a pot: an upright cylinder, radius 0.09, its axis at (-0.22, 0.95)
    cx, cz, r = -0.22, 0.95, 0.09
    a, b, c = X * X + 1, -2 * (cx * X + cz), cx * cx + cz * cz - r * r
    d = b * b - 4 * a * c
    t = np.where(d > 0, (-b - np.sqrt(np.maximum(d, 0))) / (2 * a), np.inf)
    pot = np.where(np.abs(Y * t) < 0.13, t, np.inf)
    # a leaf: a flat long ellipse, slanted in depth, that runs from lower left to upper right
    q = np.array([-0.45, -0.1, -1.0]) / np.linalg.norm([-0.45, -0.1, -1.0])
    o = np.array([0.02, 0.0, 0.8])
    leaf = (q @ o) / (q[0] * X + q[1] * Y + q[2])
    u, v = X * leaf - o[0], Y * leaf - o[1]
    s, w = 0.8 * u - 0.6 * v, 0.6 * u + 0.8 * v
    leaf = np.where((s / 0.15) ** 2 + (w / 0.035) ** 2 < 1, leaf, np.inf)
    # a cloth with upright folds, at the right
    fold = 1.02 + 0.018 * np.cos(2 * np.pi * X / 0.055)
    fold = np.where((X > 0.20) & (X < 0.40) & (np.abs(Y) < 0.19), fold, np.inf)
    for k, s_ in ((1, pot), (2, leaf), (3, fold)):
        near = s_ < z
        what[near], z = k, np.where(near, s_, z)
    if noise:
        z = z * (1 + np.random.default_rng(seed).normal(0, noise, z.shape))
    here = np.ones_like(z)
    here[:, :4] = 0
    data = np.stack([z, z, here, 0 * z], -1).astype(np.float32)
    form = M.Form(data, FOCAL, (W / 2, H / 2), (W, H), float(STEP), (0, 0, 1, 1, 1), True)
    P = np.stack([X * z, Y * z, z], -1)
    return form, dict(what=what, P=P, wall=(n, np.array([0, 0, 1.2])), q=q, X=X, Y=Y, pot=(cx, cz, r))


def inner(mask, k=4):
    import cv2
    return cv2.erode(mask.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0


@pytest.fixture(scope="module", params=[0.0, 0.0008])
def made(request):
    form, truth = scene(request.param)
    return form, truth, L.relief(form, [truth["wall"]])


def test_everything_is_there_and_finite(made):
    form, t, r = made
    for a in r:
        assert a.shape[:2] == (ROWS, COLS) and np.isfinite(a).all() and (a[:, :4] == 0).all()
    assert all(a.dtype == np.float32 for a in r[:5]) and r.part.dtype == np.int32


def test_height_is_the_distance_to_the_wall_behind(made):
    form, t, r = made
    n, p = t["wall"]
    true = np.maximum((t["P"] - p) @ n, 0)
    on = inner(form.data[..., 2] > 0.5, 2)
    assert np.abs(r.height - true)[on].max() < 0.02 and np.median(np.abs(r.height - true)[on]) < 0.002
    assert r.height[(t["what"] == 0) & on].max() < 0.012


def test_without_walls_things_still_stand_before_what_is_behind_them():
    form, t = scene()
    r = L.relief(form)
    leaf, wall = inner(t["what"] == 2, 2), inner(t["what"] == 0, 8)
    assert np.median(r.height[leaf]) > 0.25 and np.median(r.height[wall]) < 0.08


def test_normals_follow_each_thing_and_do_not_mix_at_its_edge(made):
    form, t, r = made
    away = lambda a, b: np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))
    leaf, wall, pot = (t["what"] == k for k in (2, 0, 1))
    assert np.median(away(r.normal, t["q"])[leaf]) < 4 and np.percentile(away(r.normal, t["q"])[leaf], 95) < 12, "a leaf stays flat to its very edge"
    assert np.percentile(away(r.normal, t["wall"][0])[wall & (r.normal[..., 2] < 0)], 95) < 8
    cx, cz, rad = t["pot"]
    out = np.stack([t["P"][..., 0] - cx, 0 * cx + 0 * t["P"][..., 0], t["P"][..., 2] - cz], -1) / rad
    assert np.median(away(r.normal, out)[inner(pot, 3)]) < 6
    assert (np.abs(np.linalg.norm(r.normal[leaf], axis=-1) - 1) < 1e-3).all() and (r.normal[leaf][:, 2] < 0).all()


def test_the_flow_runs_along_leaf_pot_and_folds(made):
    form, t, r = made
    way = lambda mask: np.abs(r.flow[mask] / np.maximum(np.linalg.norm(r.flow[mask], axis=-1, keepdims=True), 1e-6))
    leaf, pot, cloth = (inner(t["what"] == k, 3) for k in (2, 1, 3))
    assert np.median(way(pot)[:, 1]) > 0.96, "up and down a pot's side"
    assert np.median(way(cloth)[:, 1]) > 0.96, "down the folds"
    f = r.flow[leaf]
    f = f / np.linalg.norm(f, axis=-1, keepdims=True)
    along = np.abs(f @ np.array([0.8, -0.6]))
    assert np.median(along) > 0.95 and np.abs(np.linalg.norm(f.mean(0))) > 0.9, "the length of the leaf, and the same way all over it"
    assert np.linalg.norm(r.flow, axis=-1).max() <= 1.0 + 1e-5


def test_at_a_step_the_near_side_knows_that_it_is_in_front(made):
    form, t, r = made
    import cv2
    leaf = t["what"] == 2
    rim = leaf & ~inner(leaf, 1)
    ring = (cv2.dilate(leaf.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~leaf
    assert np.median(r.edge[rim]) > 0.75 and np.median(r.edge[ring]) < -0.75
    assert np.abs(r.edge[inner(t["what"] == 0, 12)]).max() == 0.0 and np.abs(r.edge[inner(t["what"] == 3, 8)]).max() < 0.01, "a fold is no edge"


def test_a_leaf_is_thin_and_a_pot_is_fat(made):
    form, t, r = made
    leaf, pot = inner(t["what"] == 2, 3), inner(t["what"] == 1, 6)
    assert np.median(r.thick[leaf]) < 0.03 and 0.08 < np.median(r.thick[pot]) < 0.26
    assert (r.thick <= r.height + 1e-6).all(), "the wall is behind everything"


def test_parts_end_at_steps(made):
    form, t, r = made
    names = [np.bincount(r.part[inner(t["what"] == k, 3)]).argmax() for k in range(4)]
    assert len(set(names[:3])) == 3 and 0 not in names
    assert (r.part[inner(t["what"] == 2, 3)] == names[2]).mean() > 0.98


def test_it_takes_a_moment_and_not_a_minute():
    import time
    form, t = scene(0.0008)
    a = time.process_time()
    L.relief(form, [t["wall"]])
    assert time.process_time() - a < 20
