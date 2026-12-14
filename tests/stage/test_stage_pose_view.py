"""stage.render.models.pose_view: a calibrated 3 x 4 matrix as the model camera's two GL matrices. No GPU: the read-back
test that settles which way up the picture is lives in test_stage_models_pose_gl.py."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage.render import models as M  # noqa: E402
from test_stage_pose import K_TRUE, SIZE, holdout, project, projector, seen_corners  # noqa: E402


def ball(n, seed=0, radius=1.0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True) * rng.uniform(0.0, radius, (n, 1)) ** (1 / 3)


def through_gl(mv, proj, pts, size=SIZE):
    """Model points through the two GL matrices to pixels (origin top left, y down) and their NDC depth."""
    h = np.hstack([pts, np.ones((len(pts), 1))]) @ (np.asarray(proj, np.float64) @ np.asarray(mv, np.float64)).T
    ndc = h[:, :3] / h[:, 3:4]
    return np.stack([(ndc[:, 0] + 1) / 2 * size[0], (1 - ndc[:, 1]) / 2 * size[1]], 1), ndc[:, 2], h[:, 3]


def test_the_gl_matrices_put_every_point_where_the_pose_does():
    p, _, _ = projector()
    probe = ball(2000, 1)
    mv, proj, near, far = M.pose_view(p.ravel().tolist(), SIZE, probe)
    assert mv.shape == (4, 4) and proj.shape == (4, 4)
    pts = ball(500, 2)
    px, z, w = through_gl(mv, proj, pts)
    assert np.abs(px - project(p, pts)).max() < 1e-3
    assert (np.abs(z) < 1).all() and (w > 0).all()
    px32, _, _ = through_gl(mv.astype(np.float32), proj.astype(np.float32), pts)      # as the GPU gets them
    assert np.abs(px32 - project(p, pts)).max() < 0.05


def test_the_pose_is_free_of_the_resolution():
    """The calibration's size only names its pixel grid: the matrices are the same for any target of that shape."""
    p, _, _ = projector()
    half = np.diag([0.5, 0.5, 1.0]) @ p                       # the same projector counted in 640 x 400 pixels
    a = M.pose_view(p.ravel(), SIZE, ball(100))
    b = M.pose_view(half.ravel(), (640, 400), ball(100))
    assert np.allclose(a[0], b[0], atol=1e-9) and np.allclose(a[1], b[1], atol=1e-9)


def test_the_model_view_is_a_rotation_times_one_positive_scale():
    for p in (projector()[0], projector((-0.3, 0.8, -0.5), 30.0, (300.0, 600.0))[0] * -2.5):
        mv = M.pose_view(p.ravel(), SIZE, ball(200))[0]
        m = mv[:3, :3]
        lens = np.linalg.norm(m, axis=0)
        assert lens.min() > 0 and (lens.max() - lens.min()) / lens.max() < 1e-5
        assert np.abs(m.T @ m - np.eye(3) * lens[0] ** 2).max() < 1e-5 * lens[0] ** 2
        assert np.linalg.det(m) > 0
        assert np.allclose(mv[3], [0, 0, 0, 1])


def test_near_and_far_hold_every_probe_point():
    p, _, _ = projector()
    probe = np.vstack([seen_corners(), holdout()])
    mv, proj, near, far = M.pose_view(p.ravel(), SIZE, probe)
    depth = -(np.hstack([probe, np.ones((len(probe), 1))]) @ mv.T)[:, 2]
    assert near >= 1e-3 and near < depth.min() and far > depth.max()
    assert near <= depth.min() / 2 + 1e-9 and far >= depth.max() * 2 - 1e-9          # padded 2 x


def test_a_small_object_far_away_is_not_clipped():
    p, _, _ = projector(dist=60.0)                             # 10 cm across at 3 m is 60 radii: past perspective()'s far
    probe = ball(3000, 4)
    mv, proj, near, far = M.pose_view(p.ravel(), SIZE, probe)
    assert far > 61.0 and near > 20.0
    px, z, w = through_gl(mv, proj, probe)
    assert (np.abs(z) < 1).all() and np.abs(px - project(p, probe)).max() < 1e-3


def test_an_object_the_projector_is_almost_touching_keeps_a_near_plane():
    p, _, _ = projector(dist=1.0005)
    probe = seen_corners()[:1] * 0 + np.array([0.62, 0.48, 0.66]) / np.linalg.norm([0.62, 0.48, 0.66])
    mv, proj, near, far = M.pose_view(p.ravel(), SIZE, probe)
    assert near == 1e-3


def test_a_keystoned_pose_still_lands():
    p, _, _ = projector()
    h = np.array([[1.0, 0.10, 0.0], [0.0, 0.80, 60.0], [0.0, -5.5e-4, 1.0]])
    q = h @ p
    mv, proj, near, far = M.pose_view(q.ravel(), SIZE, ball(500, 5))
    pts = ball(500, 6)
    px, z, _ = through_gl(mv, proj, pts)
    assert np.abs(px - project(q, pts)).max() < 1e-3 and (np.abs(z) < 1).all()
    m = mv[:3, :3]
    assert np.abs(m.T @ m - np.eye(3)).max() < 1e-9            # the keystone went into the projection, not the turn


def test_no_probe_points_uses_the_unit_ball():
    p, _, _ = projector()
    mv, proj, near, far = M.pose_view(p.ravel(), SIZE, None)
    _, z, _ = through_gl(mv, proj, ball(500, 7))
    assert (np.abs(z) < 1).all()
    assert M.pose_view(p.ravel(), SIZE, np.zeros((0, 3))) is not None


def test_a_malformed_pose_gives_none():
    p, _, _ = projector()
    good = p.ravel().tolist()
    probe = ball(50)
    assert M.pose_view(good[:11], SIZE, probe) is None
    assert M.pose_view(good + [1.0], SIZE, probe) is None
    assert M.pose_view(None, SIZE, probe) is None
    assert M.pose_view("nonsense", SIZE, probe) is None
    assert M.pose_view([float("nan")] + good[1:], SIZE, probe) is None
    assert M.pose_view([float("inf")] + good[1:], SIZE, probe) is None
    assert M.pose_view([0.0] * 12, SIZE, probe) is None
    assert M.pose_view(good, (0, 800), probe) is None
    assert M.pose_view(good, (1280,), probe) is None
    inside = projector(dist=0.5)[0]                            # the projector inside the model: points behind it
    assert M.pose_view(inside.ravel(), SIZE, ball(500, 3)) is None
    flat = good[:]
    flat[8:11] = [0.0, 0.0, 0.0]                               # no depth at all
    assert M.pose_view(flat, SIZE, probe) is None


def test_pose_parse_reads_what_rides_on_a_draw():
    p, _, _ = projector()
    good = dict(p=p.ravel().tolist(), size=[1280, 800], rev=3)
    got = M.pose_parse(good)
    assert got is not None and got[0].shape == (3, 4) and got[1] == (1280.0, 800.0)
    for bad in (None, 5, {}, dict(p=good["p"]), dict(p=good["p"][:5], size=[1280, 800]),
                dict(p=good["p"], size=[1280, 0]), dict(p=good["p"], size="big"),
                dict(p=["a"] * 12, size=[1280, 800])):
        assert M.pose_parse(bad) is None
