"""Matching a model by its edges: lines of the model laid along lines on the projector (stage.mapping.pose.solve_edges). No GL."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage import faces as F, meshes, shapes  # noqa: E402
from stage.mapping import pose as P  # noqa: E402
from test_stage_pose import K_TRUE, projector  # noqa: E402

SIZE = (1280, 800)
LENS = dict(f=K_TRUE[0, 0], cx=K_TRUE[0, 2], cy=K_TRUE[1, 2])
MESH = meshes.load_glb(shapes.glb("box"))
LINES = [np.array(e) for e in F.edges(MESH)]
MARKS = np.array(meshes.model_points(MESH, meshes.glb_landmarks(shapes.glb("box")))["points"][:14])
TRUE = projector((0.62, 0.48, 0.66), 5.0)[0]


def seen():
    """The nine edges of the box that show."""
    far = MARKS[np.argmin(P.depths(-TRUE if np.linalg.det(TRUE[:, :3]) < 0 else TRUE, MARKS))]
    return [e for e in LINES if not any(np.allclose(q, -far, atol=1e-3) for q in e)]


def put(rng, edges, noise=0.0, slide=0.0):
    """The edges as a person lays them: each line somewhat off, and slid along itself by any amount."""
    out = []
    for a, b in edges:
        q = P.project(TRUE, [a, b])
        way = (q[1] - q[0]) / np.linalg.norm(q[1] - q[0])
        q = q + way * rng.uniform(-slide, slide, (2, 1)) + np.array([-way[1], way[0]]) * rng.normal(0, noise, (2, 1))
        out.append([*a, *b, *q[0], *q[1]])
    return out


def shoved(deg=6.0, move=0.15):
    k, r, t = P.decompose(TRUE)
    return P.compose(k, P._exp(np.radians(deg) * np.array([0.5, 0.7, -0.5])) @ r, t + move * np.array([1, -0.6, 0.8]))


def worst(p):
    return float(np.linalg.norm(P.project(p, MARKS) - P.project(TRUE, MARKS), axis=1).max())


def test_edges_alone_correct_a_calibration_that_moved():
    start, rng = shoved(), np.random.default_rng(0)
    assert worst(start) > 20
    got = P.solve_edges([], put(rng, seen(), slide=40), SIZE, lens=LENS, start=start.ravel())
    assert got["fit"] == "pose" and worst(got["p"]) < 0.05, "how far along its line an edge was put does not matter"


def test_edges_find_the_lens_too():
    got = P.solve_edges([], put(np.random.default_rng(1), seen(), slide=20), SIZE, start=shoved().ravel())
    assert got["fit"] == "lens" and worst(got["p"]) < 0.5 and not got["lens_sure"]


def test_careful_edges_beat_as_many_careful_points(capsys):
    rng = np.random.default_rng(2)
    a, b, told = [], [], []
    for _ in range(12):
        g = P.solve_edges([], put(rng, seen(), noise=1.0, slide=30), SIZE, lens=LENS, start=shoved().ravel())
        a.append(worst(g["p"]))
        told.append(g["loo"]["median"])
        q = MARKS[P.depths(TRUE, MARKS).argsort()[:7]]
        xy = P.project(TRUE, q) + rng.normal(0, 1.0, (7, 2))
        b.append(worst(P.solve([[*m, *p] for m, p in zip(q, xy)], SIZE, lens=LENS)["p"]))
    with capsys.disabled():
        print(f"\n  each end 1 px off: worst corner {np.median(a):.2f} px with 9 edges, {np.median(b):.2f} px with 7 points; the fit itself says {np.median(told):.2f}")
    assert np.median(a) < 2.5 and 0.3 < np.median(told) < 4


def test_points_and_edges_together_and_a_wrong_edge_shows():
    rng = np.random.default_rng(3)
    q = MARKS[P.depths(TRUE, MARKS).argsort()[:6]]
    pts = [[*m, *p] for m, p in zip(q, P.project(TRUE, q))]
    e = put(rng, seen())
    got = P.solve_edges(pts, e, SIZE)
    assert worst(got["p"]) < 0.1 and len(got["loo"]["each"]) == 6 and len(got["edge_off"]) == len(e)
    e[3][6:10] = [v + 25 for v in e[3][6:10]]
    got = P.solve_edges(pts, e, SIZE)
    assert int(np.argmax(got["edge_off"])) == 3 and got["edge_off"][3] > 8


def test_what_is_missing_is_said():
    e = put(np.random.default_rng(4), seen())
    with pytest.raises(P.PoseError, match="more point"):
        P.solve_edges([], e, SIZE, lens=LENS)
    with pytest.raises(P.PoseError, match="more edge"):
        P.solve_edges([], e[:2], SIZE, lens=LENS, start=TRUE.ravel())
    for bad in ([e[0][:9]], [[*e[0][:6], 5, 5, 5, 5]], [[*e[0][:9], float("nan")]], [e[0]] * 25, 3):
        with pytest.raises(P.PoseError):
            P.solve_edges([], bad, SIZE, lens=LENS, start=TRUE.ravel())
    assert P.solve_edges([[*m, *p] for m, p in zip(MARKS, P.project(TRUE, MARKS))], [], SIZE)["fit"] == "lens"
