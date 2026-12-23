"""Ready-made shapes (stage.shapes) and a model's faces (stage.faces): measurements, orientation, placement. No GL."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage import faces as F, meshes as M, shapes as S  # noqa: E402


def loaded(kind, **dims):
    data = S.glb(kind, dims)
    return M.load_glb(data), M.glb_extras(data)


@pytest.mark.parametrize("kind", list(S.KINDS))
def test_a_shape_has_its_measurements_and_faces_that_look_outwards(kind):
    d = S.clean(kind)
    fs = S.faces(kind)
    p = np.concatenate([f.pos for f in fs])
    size = np.ptp(p, axis=0)
    if kind != "corner":
        want = (d["width"], d.get("height", d["width"]), d.get("depth", d["width"]))
        assert np.allclose(size, want, rtol=2e-3)
    for f in fs:
        t = f.pos.reshape(-1, 3, 3)
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n = n / np.linalg.norm(n, axis=1, keepdims=True)
        assert ((n * f.nrm.reshape(-1, 3, 3).mean(1)).sum(1) > 0.9).all(), "wound the way its normals say"
        assert f.uv.min() >= -1e-9 and f.uv.max() <= 1 + 1e-9
        # across x down points inwards when seen from outside: the picture is not mirrored
        du, dv = f.uv[1::3] - f.uv[::3], f.uv[2::3] - f.uv[::3]
        assert (du[:, 0] * dv[:, 1] - du[:, 1] * dv[:, 0] < 1e-12).all()
        if f.name not in ("top", "bottom", "base", "ball", "dome") and not f.name.startswith("tread"):
            a = np.linalg.lstsq(np.hstack([f.uv, np.ones((len(f.uv), 1))]), f.pos[:, 1], rcond=None)[0]
            assert a[1] < 0 and abs(a[0]) < 1e-6, "down in the picture is down on the thing"


def test_a_picture_is_not_stretched_on_any_face():
    for kind in ("box", "corner", "stairs", "cylinder"):
        for f in S.faces(kind):
            t, uv = f.pos.reshape(-1, 3, 3), f.uv.reshape(-1, 3, 2) * f.size
            for a, b in ((0, 1), (1, 2), (2, 0)):
                real = np.linalg.norm(t[:, a] - t[:, b], axis=1)
                assert np.allclose(np.linalg.norm(uv[:, a] - uv[:, b], axis=1), real, rtol=2e-3), (kind, f.name)


def test_the_file_is_an_ordinary_model_with_named_faces_and_marks():
    m, x = loaded("box", width=300, height=200, depth=150)
    assert m.triangles == 12 and x["stage_shape"] == dict(kind="box", width=300, height=200, depth=150)
    r = math.dist((0, 0, 0), (150, 100, 75))
    assert abs(x["stage_radius_mm"] - r) < 1e-3 and np.allclose(np.abs(m.positions).max(0), np.array([150, 100, 75]) / r, atol=1e-5)
    pts = M.model_points(m, x["stage_landmarks"])
    assert pts["landmarks"] == 14
    f = F.read(m, x)
    assert [q["name"] for q in f["faces"]] == ["front", "right", "back", "left", "top", "bottom"]
    assert np.allclose(f["faces"][0]["normal"], (0, 0, 1)) and np.allclose(f["faces"][0]["w"] / f["faces"][0]["h"], 1.5, atol=1e-3)
    assert len(F.edges(m)) == 12


@pytest.mark.parametrize("kind", list(S.KINDS))
def test_every_shape_loads_the_right_way_out(kind):
    m, x = loaded(kind)
    n = np.asarray(m.normals)
    t = np.asarray(m.positions).reshape(-1, 3, 3)
    own = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    assert ((own * n[::3]).sum(1) > 0).all(), "an open shape (two walls) too"
    f = F.read(m, x)
    assert len(f["faces"]) == len(S.faces(kind)) and set(f["ids"]) == set(range(len(f["faces"])))
    assert all(len(q) == 3 and max(map(abs, q)) <= 1.0001 for q in x["stage_landmarks"])
    assert M.model_name("model:" + S.name_of(kind, S.clean(kind))) is not None


def test_edges_are_whole_lines():
    m, _ = loaded("stairs", steps=3)
    e = F.edges(m)
    ends = {tuple(sorted((tuple(np.round(a, 4)), tuple(np.round(b, 4))))) for a, b in e}
    assert len(ends) == len(e) == 2 * 8 + 8, "an eight-cornered outline on each side, and the lines across"
    long = max(math.dist(a, b) for a, b in e)
    assert abs(long * M.glb_extras(S.glb("stairs"))["stage_radius_mm"] - 900) < 1


# ------------------------------------------------------------------ any other model

def plain(m):
    return m._replace(parts=None, uvs=None)


def test_a_plain_models_faces_are_found_by_its_creases():
    m, x = loaded("box")
    f = F.read(plain(m))
    assert len(f["faces"]) == 6 and sorted(np.bincount(f["ids"])) == [2] * 6
    a, b = F.read(m, x), f
    front = next(k for k, q in enumerate(b["faces"]) if q["name"].endswith("front"))
    c = np.repeat(b["ids"] == front, 3)
    assert np.allclose(b["uv"][c], a["uv"][np.repeat(a["ids"] == 0, 3)], atol=1e-5), "upright, as the shape's own"
    cyl = F.read(plain(loaded("cylinder")[0]))
    assert len(cyl["faces"]) == 3 and abs(cyl["faces"][0]["w"] / cyl["faces"][0]["h"] - math.pi * 300 / 500) < 0.01
    assert len(F.read(plain(loaded("sphere")[0]))["faces"]) == 1


def test_many_faces_are_found_and_capped():
    m, _ = loaded("stairs", steps=20)
    f = F.read(plain(m))
    assert len(f["faces"]) == 20 * 2 + 4 and len(F.read(plain(loaded("box")[0]))["faces"]) == 6
    rng = np.random.default_rng(0)
    soup = rng.random((300, 3, 3)).reshape(-1, 3)
    many = F.read(M.Mesh(soup, soup, soup, 300))
    assert len(many["faces"]) == F.MAX_FACES and many["ids"].max() == F.MAX_FACES - 1


# ------------------------------------------------------------------ what a face shows

def at(face, spec, u, v, aspect=16 / 9):
    m, _ = F.matrix(face, spec, aspect)
    return m @ (u, v, 1)


def test_a_picture_fills_its_face_in_its_own_proportions():
    tall, wide = dict(w=1.0, h=2.0), dict(w=4.0, h=1.0)
    for face in (tall, wide):
        for turn in range(4):
            m, bars = F.matrix(face, dict(turn=turn), 16 / 9)
            # a small step on the face against the step in the picture's own pixels: the same in every direction
            px = np.diag([16 / 9, 1.0]) @ m[:, :2] @ np.diag([1 / face["w"], 1 / face["h"]])
            assert np.allclose(px.T @ px, np.eye(2) * (px.T @ px)[0, 0], atol=1e-9) and not bars
            c = np.array([m @ (u, v, 1) for u in (0, 1) for v in (0, 1)])
            assert c.min() >= -1e-9 and c.max() <= 1 + 1e-9 and np.isclose(np.ptp(c, axis=0).max(), 1), "it fills, and one way is used whole"
            m, bars = F.matrix(face, dict(turn=turn, fit="fit"), 16 / 9)
            c = np.array([m @ (u, v, 1) for u in (0, 1) for v in (0, 1)])
            assert bars and np.allclose(sorted(np.ptp(c, axis=0))[0], 1) and np.ptp(c, axis=0).max() > 1, "all of it is there"


def test_turn_flip_part_and_stretch():
    sq = dict(w=1.0, h=1.0)
    s = dict(fit="stretch")
    assert np.allclose(at(sq, s, 0.2, 0.1), (0.2, 0.1))
    assert np.allclose(at(sq, dict(s, turn=1), 1.0, 0.0), (0.0, 0.0)), "a quarter turn clockwise: the picture's top left is at the top right"
    assert np.allclose(at(sq, dict(s, turn=2), 1.0, 1.0), (0.0, 0.0)) and np.allclose(at(sq, dict(s, turn=3), 0.0, 1.0), (0.0, 0.0))
    assert np.allclose(at(sq, dict(s, flip=True), 0.0, 0.0), (1.0, 0.0))
    assert np.allclose(at(sq, dict(s, rect=[0.5, 0.25, 0.25, 0.5]), 1.0, 1.0), (0.75, 0.75))


@pytest.mark.parametrize("bad", [dict(show="x"), dict(fit=1), dict(turn=4), dict(turn=True), dict(flip=1), dict(bright=2), dict(rect=[0, 0, 1]), dict(rect=[0.5, 0, 0.6, 1]),
                                 dict(rect=[0, 0, 0, 1]), dict(color=[1, 2, 0]), dict(color="red"), dict(bright=float("nan"))])
def test_a_broken_face_is_refused(bad):
    with pytest.raises(ValueError):
        F.clean_face(bad)
    with pytest.raises(ValueError):
        F.clean_wrap({"0": bad})


def test_a_wrap_keeps_only_what_differs():
    assert F.clean_wrap({"3": dict(show="colour", fit="fill", turn=0, nonsense=1), "4": {}}) == {"3": dict(show="colour")}
    for bad in ([], {"x": {}}, {"99": dict(turn=1)}, {"1": 3}):
        with pytest.raises(ValueError):
            F.clean_wrap(bad)
    json.dumps(F.clean_wrap({"1": dict(rect=[0, 0, 0.5, 0.5], color=[1, 0, 0])}))


@pytest.mark.parametrize("kind, dims", [("cube", None), (None, None), ("box", dict(width=0)), ("box", dict(radius=3)), ("box", dict(width=float("inf"))), ("stairs", dict(steps=2.5)),
                                        ("stairs", dict(steps=99)), ("corner", dict(angle=5)), ("box", [1, 2, 3]), ("box", dict(width=True))])
def test_measurements_that_make_no_sense_are_refused(kind, dims):
    with pytest.raises(ValueError):
        S.clean(kind, dims)


# ------------------------------------------------------------------ light that knows the faces

def test_faces_take_turns_softly_and_never_twice_running():
    beats = np.arange(0, 480, 1 / 32)
    got = [F.beat_face(b, 6) for b in beats]
    level = np.array([v for _, v in got])
    assert level.min() == 0.0 and level.max() > 0.99
    lit = np.zeros((6, len(beats)))
    lit[[k for k, _ in got], range(len(beats))] = level
    assert np.abs(np.diff(lit, axis=1)).max() < 0.16, "nothing jumps, not even from one face to the next"
    first = [k for (k, _), b in zip(got, beats) if b % F.BEATS_EACH == 0]
    assert all(a != b for a, b in zip(first, first[1:])) and all(sorted(first[i:i + 6]) == list(range(6)) for i in range(0, len(first) - 6, 6))
    assert F.beat_face(3.3, 1)[0] == 0 and F.beat_face(float("nan"), 6) == (0, 0.0) and F.beat_face(5, 0) == (0, 0.0)


def test_the_sweep_starts_and_ends_out_of_sight():
    assert F.sweep_place(0) < -1.5 and F.sweep_place(7.999) > 1.5 and abs(F.sweep_place(4)) < 1e-9
