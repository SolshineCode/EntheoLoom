"""Morph anchors (stage/anchors.py): three named points per model, the similarity between two sets, rays on triangles."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stage import anchors as an  # noqa: E402

FACE = dict(eye_l=[-0.25, 0.3, 0.6], eye_r=[0.25, 0.3, 0.6], mouth=[0.0, -0.2, 0.65])


def rot(axis, deg):
    return an._rot(np.asarray(axis, float) / np.linalg.norm(axis) * math.radians(deg))


def test_three_good_points_are_taken_in_the_name_set_s_order():
    names, pts = an.clean(dict(mouth=FACE["mouth"], eye_r=FACE["eye_r"], eye_l=FACE["eye_l"]))
    assert names == an.FACE and pts[0].tolist() == FACE["eye_l"] and pts[2].tolist() == FACE["mouth"]
    assert an.clean(dict(a=[0, 0, 0.5], b=[0.5, 0, 0], c=[0, 0.5, 0]))[0] == an.GENERIC


@pytest.mark.parametrize("bad, word", [
    (dict(eye_l=[0, 0, 0], eye_r=[1, 0, 0]), "three"),
    (dict(eye_l=[0, 0, 0], eye_r=[0.3, 0, 0], nose=[0, 0.3, 0]), "names"),
    (dict(a=[0, 0, 0], b=[0.3, 0, 0], mouth=[0, 0.3, 0]), "names"),
    (dict(a=[0, 0, 0], b=[0.3, 0, 0], c=[0.6, 0.001, 0]), "line"),
    (dict(a=[0, 0, 0], b=[0.3, 0, 0], c=[0.3, 0.001, 0]), "same point"),
    (dict(a=[0, 0, 0], b=[0.3, 0, 0], c=[0, 1.4, 0]), "outside"),
    (dict(a=[0, 0, 0], b=[0.3, 0, 0], c=[0, float("nan"), 0]), "finite"),
    (dict(a=[0, 0, 0], b=[0.3, 0, 0], c=[0, 0.3]), "three numbers"),
    (dict(a=[0, 0, 0], b=[0.3, 0, 0], c=[0, True, 0]), "three numbers"),
    ([[0, 0, 0]] * 3, "three"),
])
def test_bad_anchors_are_refused_with_a_reason(bad, word):
    with pytest.raises(an.AnchorError, match=word):
        an.clean(bad)


def test_the_file_round_trips_and_a_broken_one_is_no_anchors(tmp_path):
    assert an.load(tmp_path, "head") is None
    p = an.save(tmp_path, "head", FACE, an.provenance("agent", confidence=0.83, agent="stub", notes=["two views"], date="2026-12-15"))
    assert p.name == "head.anchors.json"
    doc = json.loads(p.read_text("utf-8"))
    assert doc["version"] == 1 and doc["space"] == "stage" and doc["points"]["mouth"] == [0.0, -0.2, 0.65]
    assert doc["provenance"] == dict(method="agent", date="2026-12-15", agent="stub", confidence=0.83, notes=["two views"])
    got = an.load(tmp_path, "head")
    assert got["names"] == an.FACE and np.allclose(got["points"][1], FACE["eye_r"]) and got["provenance"]["method"] == "agent"
    with pytest.raises(an.AnchorError):
        an.save(tmp_path, "head", dict(a=[0, 0, 0], b=[0.3, 0, 0], c=[0.6, 0, 0]))
    assert an.load(tmp_path, "head") is not None                      # a refused save leaves the file as it was
    p.write_text("{not json", "utf-8")
    assert an.load(tmp_path, "head") is None
    p.write_text(json.dumps(dict(points=dict(a=[0, 0, 0], b=[0.3, 0, 0], c=[0.6, 0, 0]))), "utf-8")
    assert an.load(tmp_path, "head") is None
    an.save(tmp_path, "head", None)
    assert not p.exists() and an.save(tmp_path, "head", None) == p     # removing twice is fine
    with pytest.raises(an.AnchorError):
        an.provenance("guess")


def test_solve_finds_the_scale_turn_and_move_between_two_triangles():
    _, src = an.clean(FACE)
    r0, s0, t0 = rot([0.2, 1.0, 0.1], 37.0), 0.7, np.array([0.1, -0.05, 0.02])
    dst = (s0 * (r0 @ src.T)).T + t0
    s, r, t = an.solve(src, dst)
    assert s == pytest.approx(s0) and np.allclose(r, r0, atol=1e-9) and np.allclose(t, t0, atol=1e-9)
    assert np.linalg.det(r) == pytest.approx(1.0)
    with pytest.raises(an.AnchorError):
        an.solve(np.zeros((3, 3)), dst)


def test_two_different_triangles_meet_as_well_as_they_can_and_the_face_keeps_looking_out():
    _, a = an.clean(FACE)
    b = (rot([0, 1, 0], 150.0) @ np.array([[-0.2, 0.35, 0.5], [0.2, 0.35, 0.5], [0.0, -0.3, 0.55]]).T).T      # turned away, another shape
    al = an.align(b, a)
    moved = (al["s"] * (al["r"] @ b.T)).T + al["t"]
    assert not al["clamped"] and al["error"] < 0.08
    assert np.allclose(moved.mean(0), a.mean(0), atol=1e-9)             # the middles meet exactly
    na, nm = np.cross(a[1] - a[0], a[2] - a[0]), np.cross(moved[1] - moved[0], moved[2] - moved[0])
    assert float(na @ nm) / (np.linalg.norm(na) * np.linalg.norm(nm)) > 0.99      # and it faces the same way


def test_a_face_looks_out_of_its_anchors_by_the_naming_rule_and_alignment_never_mirrors():
    _, a = an.clean(FACE)
    assert np.allclose(an.front(a), [0.0, 0.0995, 0.995], atol=0.01)     # out of the face (+Z here), a little up
    assert np.allclose(an.front(a[[1, 0, 2]]), -an.front(a))             # named the other way round: it "looks" backwards
    b = (rot([0, 1, 0], 150.0) @ a.T).T + [0.1, 0.0, 0.0]
    al = an.align(b, a)
    assert "mirrored" not in al and np.linalg.det(al["r"]) == pytest.approx(1.0)
    assert float(al["r"] @ an.front(b) @ an.front(a)) > 0.999            # the incoming face is turned to look the same way


def test_a_wild_scale_is_held_about_the_triangles_middles():
    _, a = an.clean(FACE)
    tiny = a * 0.1
    al = an.align(tiny, a)
    assert al["clamped"] and al["s"] == an.SCALE_RANGE[1]
    moved = (al["s"] * (al["r"] @ tiny.T)).T + al["t"]
    assert np.allclose(moved.mean(0), a.mean(0), atol=1e-9)


def test_the_alignment_eases_to_nothing_evenly():
    _, a = an.clean(FACE)
    b = (0.6 * (rot([0, 1, 0], 80.0) @ a.T)).T + np.array([0.2, 0.1, 0.0])
    al = an.align(b, a)
    pivot = b.mean(0)
    assert np.allclose(an.matrix(al, 0.0, pivot), np.eye(4), atol=1e-12)
    full = an.matrix(al, 1.0, pivot)
    assert np.allclose((full @ np.c_[b, np.ones(3)].T).T[:, :3], a, atol=1e-9)
    half = an.matrix(al, 0.5, pivot)
    assert np.cbrt(np.linalg.det(half[:3, :3])) == pytest.approx(math.sqrt(al["s"]))             # scale by even ratios
    ang = lambda m: math.degrees(math.acos((np.trace(m[:3, :3] / np.cbrt(np.linalg.det(m[:3, :3]))) - 1) / 2))   # noqa: E731
    assert ang(half) == pytest.approx(ang(full) / 2, abs=1e-6)                                  # the turn at an even rate
    mid = (half @ np.r_[pivot, 1.0])[:3]
    assert np.allclose(mid, (pivot + a.mean(0)) / 2, atol=1e-9)                                 # the middle in a straight line
    steps = [(an.matrix(al, w, pivot) @ np.r_[b[0], 1.0])[:3] for w in np.linspace(0, 1, 41)]
    jumps = [np.linalg.norm(q - p) for p, q in zip(steps, steps[1:])]
    assert max(jumps) < 3.0 * (sum(jumps) / len(jumps))                                         # no jump anywhere


def test_half_a_turn_is_interpolated_too():
    al = dict(s=1.0, r=rot([0, 1, 0], 180.0), t=np.zeros(3))
    q = an.matrix(al, 0.5)
    assert np.allclose(q[:3, :3], rot([0, 1, 0], 90.0), atol=1e-6) or np.allclose(q[:3, :3], rot([0, 1, 0], -90.0), atol=1e-6)


def test_both_models_glide_in_one_frame_and_start_and_end_as_themselves():
    _, a = an.clean(FACE)
    b = (0.6 * (rot([0.1, 1, 0], 70.0) @ a.T)).T + np.array([0.15, 0.1, -0.05])
    b[2] += [0.0, -0.04, 0.01]                                          # not the same shape of face
    al = an.align(b, a)
    ta, tb = an.frames(al, b, 0.0)
    assert np.allclose(ta, np.eye(4), atol=1e-9)                        # the change starts on the outgoing model as it is
    ta, tb = an.frames(al, b, 1.0)
    assert np.allclose(tb, np.eye(4), atol=1e-12)                       # and ends on the incoming model as it is
    h = lambda m, p: (m @ np.c_[p, np.ones(3)].T).T[:, :3]            # noqa: E731
    for t in np.linspace(0, 1, 21):
        ta, tb = an.frames(al, b, t)
        assert np.abs(h(ta, a) - h(tb, b)).max() <= al["error"] * max(np.cbrt(np.linalg.det(ta[:3, :3])), 1.0) + 1e-9   # anchors on each other all the way
        assert np.allclose(an.centre(al, b, t), h(tb, b).mean(0))
    path = [an.centre(al, b, t) for t in np.linspace(0, 1, 101)]
    steps = [np.linalg.norm(q - p) for p, q in zip(path, path[1:])]
    assert steps[0] < 0.2 * max(steps) and steps[-1] < 0.2 * max(steps)  # at rest at both ends
    assert an.glide(0.0) == 0.0 and an.glide(1.0) == 1.0 and an.glide(0.5) == 0.5 and an.glide(-3) == 0.0


def test_a_glide_asked_every_frame_gives_what_frames_and_centre_give():
    _, a = an.clean(FACE)
    b = (0.7 * (rot([0.3, 1, 0.2], 55.0) @ a.T)).T + np.array([0.1, -0.1, 0.05])
    al = an.align(b, a)
    g = an.Glide(al, b)
    for t in (0.0, 0.2, 0.5, 0.9, 1.0):
        ta, tb, c = g.at(t)
        fa, fb = an.frames(al, b, t)
        assert np.allclose(ta, fa) and np.allclose(tb, fb) and np.allclose(c, an.centre(al, b, t))
        assert np.allclose(tb, an.matrix(al, 1.0 - an.glide(t), b.mean(0)), atol=1e-12)


# ------------------------------------------------------------------ rays
def ball(n=24, radius=0.8):
    """A sphere of triangles (n x 2n)."""
    tris = []
    for i in range(n):
        for j in range(2 * n):
            def p(a, b):
                th, ph = math.pi * a / n, math.pi * b / n
                return [radius * math.sin(th) * math.cos(ph), radius * math.cos(th), radius * math.sin(th) * math.sin(ph)]
            q = [p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j + 1)]
            tris += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
    return np.array(tris)


def test_a_ray_finds_the_first_surface_it_meets():
    t = ball()
    hit = an.ray_hit(t, [0, 0, 4], [0, 0, -1])
    assert hit[2] == pytest.approx(0.8, abs=0.01) and abs(hit[0]) < 1e-9
    assert an.ray_hit(t, [0, 0, 4], [0, 0, 1]) is None and an.ray_hit(t, [2, 0, 4], [0, 0, -1]) is None


def test_views_put_the_face_s_left_on_the_left_and_a_pixel_goes_back_to_the_surface():
    v = an.views(front=(0, 0, 1))
    f = v["front"]
    assert np.allclose(f.eye, [0, 0, 1]) and np.allclose(f.right, [1, 0, 0]) and np.allclose(f.up, [0, 1, 0])
    assert f.pixel([-0.5, 0.5, 0.0])[0] < f.size / 2 and f.pixel([-0.5, 0.5, 0.0])[1] < f.size / 2      # left and up in the picture
    assert np.allclose(v["side"].eye, [1, 0, 0]) and np.allclose(v["quarter"].eye, np.array([1, 0, 1]) / math.sqrt(2))
    t = ball()
    target = np.array([0.8 * math.sin(1.0) * math.sin(0.5), 0.8 * math.cos(1.0), 0.8 * math.sin(1.0) * math.cos(0.5)])
    for view in v.values():
        px, py = view.pixel(target)
        got = view.pick(t, px, py)
        assert np.linalg.norm(got - target) < 0.02, view.name
    assert f.pick(t, 2, 2) is None                                       # an empty corner of the picture


def test_pixels_in_two_views_give_one_point_and_say_how_well_they_agree():
    t, v = ball(), an.views(front=(0, 0, 1))
    target = np.array([0.8 * math.sin(1.2) * math.sin(0.6), 0.8 * math.cos(1.2), 0.8 * math.sin(1.2) * math.cos(0.6)])
    picks = {n: tuple(v[n].pixel(target)) for n in ("front", "quarter")}
    p, spread = an.triangulate(t, v, picks)
    assert np.linalg.norm(p - target) < 0.02 and spread < 0.03
    off = dict(picks, quarter=(picks["quarter"][0] + 60, picks["quarter"][1]))
    p2, spread2 = an.triangulate(t, v, off)
    assert spread2 > 0.1                                                 # the two views do not mean the same place: it says so
    assert an.triangulate(t, v, dict(front=(1, 1))) is None
    assert an.triangulate(t, v, dict(front=picks["front"]))[1] == 0.0


def test_the_view_of_an_aligned_model_moves_it_and_centres_the_anchors():
    from stage.render.models import anchored_view
    view = np.eye(4, dtype=np.float32)
    view[2, 3] = -3.0
    move = np.eye(4)
    move[:3, 3] = [0.5, 0.2, 0.0]
    same = anchored_view(view, np.eye(4), [0.3, 0.1, 0.0], 0.0)
    assert same.dtype == np.float32 and np.allclose(same, view)
    v = anchored_view(view, move, [0.5, 0.2, 0.0], 0.0)
    assert np.allclose(v @ [0, 0, 0, 1], [0.5, 0.2, -3.0, 1.0])          # the model's middle is where the frame puts it
    v = anchored_view(view, move, [0.5, 0.2, 0.0], 1.0)
    assert np.allclose(v @ [0, 0, 0, 1], [0.0, 0.0, -3.0, 1.0])          # fully centred: the anchors' middle on the axis, no nearer
    v = anchored_view(view, move, [0.5, 0.2, 0.0], 0.5)
    assert np.allclose(v @ [0, 0, 0, 1], [0.25, 0.1, -3.0, 1.0])


def test_saving_over_or_removing_a_file_keeps_the_one_before_as_bak(tmp_path):
    one = dict(a=[0.0, 0.0, 0.0], b=[0.5, 0.0, 0.0], c=[0.0, 0.5, 0.0])
    two = dict(a=[0.0, 0.0, 0.1], b=[0.5, 0.0, 0.1], c=[0.0, 0.5, 0.1])
    path = an.save(tmp_path, "m", one, an.provenance("hand"))
    bak = path.with_name(path.name + ".bak")
    assert not bak.exists()                                          # nothing was there before
    an.save(tmp_path, "m", two, an.provenance("agent", 0.9, "x"))
    was = json.loads(bak.read_text("utf-8"))
    assert was["points"]["a"] == [0.0, 0.0, 0.0] and was["provenance"]["method"] == "hand"
    assert an.load(tmp_path, "m")["provenance"]["method"] == "agent"
    an.save(tmp_path, "m", None)
    assert not path.exists() and json.loads(bak.read_text("utf-8"))["points"]["a"] == [0.0, 0.0, 0.1]
    an.save(tmp_path, "m", None)                                     # removing nothing: the .bak stays
    assert bak.exists()
    with pytest.raises(an.AnchorError):
        an.save(tmp_path, "m", dict(a=[0, 0, 0], b=[0, 0, 0], c=[0, 0, 0]))
    assert json.loads(bak.read_text("utf-8"))["points"]["a"] == [0.0, 0.0, 0.1]     # a refused save touches nothing


def test_a_ray_is_cast_in_pieces_and_says_which_triangle(monkeypatch):
    rng = np.random.default_rng(3)
    far = rng.random((500, 3, 3)) + 5.0
    tri = np.array([[[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]]])
    tris = np.concatenate([far[:300], tri, far[300:]]).astype(np.float32)
    monkeypatch.setattr(an, "RAY_PIECE", 64)                         # several pieces: the answer is the same
    hit, i = an.ray_hit(tris, [0.0, 0.0, 3.0], [0.0, 0.0, -1.0], index=True)
    assert i == 300 and np.allclose(hit, [0.0, 0.0, 0.0], atol=1e-6)
    assert np.allclose(an.ray_hit(tris, [0.0, 0.0, 3.0], [0.0, 0.0, -1.0]), hit)
    assert an.ray_hit(tris, [0.0, 0.0, 3.0], [0.0, 0.0, 1.0]) is None


# ------------------------------------------------------------------ facing the camera (a theme show's chapters)
def _rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return dict(x=np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), y=np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
                z=np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]))[axis]


FACE_ON = np.array([[-0.2, 0.3, 0.5], [0.2, 0.3, 0.5], [0.0, 0.0, 0.5]])         # looks along +z (at the camera), upright


def test_a_face_that_already_looks_at_the_camera_needs_no_turn():
    f = an.facing(FACE_ON)
    assert set(f) == {"turn", "tilt", "roll"} and all(abs(v) < 1e-6 for v in f.values())


@pytest.mark.parametrize("turns", [[("y", 90)], [("y", -135)], [("x", -90)], [("x", 60), ("y", 40)], [("z", 90)], [("z", 170), ("x", 30), ("y", -100)],
                                   [("y", 180)], [("x", 89)]])
def test_facing_gives_the_controls_that_show_any_face_face_on_and_upright(turns):
    """The controls are the 3D model clip's own (`turn` and `roll` in half turns, `tilt` in quarter turns): put through
    the renderer's own view (heading, then tilt, then roll) the face looks at the camera with its eyes above its mouth."""
    from stage.render.models import TILT_MAX, model_view
    r = np.eye(3)
    for axis, deg in turns:
        r = _rot(axis, deg) @ r
    pts = FACE_ON @ r.T
    f = an.facing(pts)
    assert -1.0 <= f["turn"] < 1.0 and -1.0 <= f["tilt"] <= 1.0 and -1.0 <= f["roll"] <= 1.0
    m = model_view(f["turn"] * np.pi, f["tilt"] * TILT_MAX, 1.0, f["roll"] * np.pi)[:3, :3].astype(np.float64)
    seen = pts @ m.T
    front = an.front(seen)
    up = (seen[0] + seen[1]) / 2.0 - seen[2]
    assert np.allclose(front, [0, 0, 1], atol=1e-4), front
    assert abs(up[0]) < 1e-4 and up[1] > 0, up


def test_facing_takes_a_three_quarter_offset_and_refuses_nothing_usable():
    f = an.facing(FACE_ON, offset=0.14)
    assert abs(f["turn"] - 0.14) < 1e-6 and abs(f["tilt"]) < 1e-6
    assert abs(an.facing(FACE_ON @ _rot("y", 170).T, offset=0.14)["turn"]) <= 1.0           # wraps, never out of the control's range
    assert an.facing(None) is None and an.facing([[0, 0, 0]] * 3) is None and an.facing("x") is None
