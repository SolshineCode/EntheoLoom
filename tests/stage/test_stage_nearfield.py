"""stage.mapping.nearfield: distances to the outlines of any mapping. No graphics card."""
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage.mapping import nearfield as N, outputs as O, surfaces as S  # noqa: E402

SIZE = (640, 400)


def mapping(*surfaces):
    st = O.MappingStore(None, program_size=SIZE)
    st.attach_output(None, SIZE)
    if surfaces:
        st.command(dict(cmd="surf", op="replace", surfaces=[dict(S.new_surface(k + 1, SIZE), **s) for k, s in enumerate(surfaces)]))
    return st


def box(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


WALL, SIDE = dict(corners=box(20, 20, 300, 380)), dict(corners=box(300, 20, 620, 380))
LEAF = dict(corners=box(380, 100, 540, 260), cut=dict(rings=[box(400, 120, 520, 240), box(440, 160, 480, 200)]))


def field(st):
    s = st.output().set
    return N.build(s.output, N.rings(s))


def at(f, x, y, kind):
    return f.near[::-1][int(y / N.HALF), int(x / N.HALF), kind]


def test_things_lie_on_walls_and_walls_side_by_side_do_not():
    st = mapping(WALL, SIDE, LEAF)
    assert [(i, k) for i, k, _ in N.rings(st.output().set)] == [(1, "wall"), (2, "wall"), (3, "thing")]
    st.command(dict(cmd="surf", op="set", id=2, enabled=False))
    assert [k for _, k, _ in N.rings(st.output().set)] == ["wall", "wall"], "with nothing under it a leaf is a surface like any other"


@pytest.mark.parametrize("cv2_there", [True, False])
def test_the_distances_are_right_with_and_without_opencv(cv2_there, monkeypatch):
    if cv2_there:
        pytest.importorskip("cv2")
    else:
        monkeypatch.setitem(sys.modules, "cv2", None)
    f = field(mapping(WALL, SIDE, LEAF))
    slack = 2.0 if cv2_there else 6.0
    assert f.near.shape == (200, 320, 2) and f.counts == (1, 2)
    assert abs(at(f, 360, 180, 0) - 40) < slack and abs(at(f, 460, 180, 0) - 20) < slack, "to the leaf, and inside its hole"
    assert abs(at(f, 160, 200, 1) - 140) < slack and at(f, 300, 200, 1) < slack


def test_curved_surfaces_and_no_surface_at_all():
    st = mapping(WALL)
    st.command(dict(cmd="surf", op="warp_shape", id=1, shape="dome", amount=0.6))
    ring = N.outline(st.output().set, st.output().set.surfaces[0])[0]
    assert len(ring) > 40 and max(np.hypot(p[0] - q[0], p[1] - q[1]) for p, q in zip(ring, ring[1:])) < 60
    f = field(mapping())
    for f in (f, field(mapping(dict(corners=box(0, 0, 640, 400))))):
        assert max(at(f, 2, 200, 1), at(f, 637, 200, 1), at(f, 320, 2, 1), at(f, 320, 397, 1)) < 5, "all four sides"
    assert abs(at(f, 320, 200, 1) - 200) < 3 and at(f, 320, 200, 0) == N.FAR, "the picture's own border"


def test_it_is_worked_out_beside_the_show_and_only_when_the_shape_changed(monkeypatch):
    st, f, gate = mapping(WALL, LEAF), N.NearField(), threading.Event()
    real, made = N.build, []
    monkeypatch.setattr(N, "build", lambda *a: (gate.wait(5), made.append(a[2]), real(*a))[-1])
    s = st.output().set
    t = time.perf_counter()
    f.want(s)
    assert time.perf_counter() - t < 0.05 and f.ready() is None, "the frame goes on"
    for x in (30, 40, 50):
        st.command(dict(cmd="surf", op="shift", id=2, dx=x, dy=0))
        f.want(s)
    gate.set()
    end = time.time() + 5
    got = None
    while time.time() < end and (got is None or f._busy):
        got = f.ready() or got
        time.sleep(0.01)
    got = f.ready() or got                                                  # (the last one may come between the look and the question whether it is done)
    assert got.key == N.key_of(s) and len(made) <= 2, "one at a time, and the newest last"
    st.command(dict(cmd="surf", op="set", id=1, opacity=0.5))
    f.want(s)
    assert not f._busy and f.ready() is None and len(made) <= 2, "a dimmer changes no outline"


def test_a_failure_is_told_and_leaves_the_last_one(monkeypatch):
    st, f = mapping(WALL), N.NearField(threaded=False)
    monkeypatch.setattr(N, "build", lambda *a: 1 / 0)
    f.want(st.output().set)
    assert f.ready() is None and "ZeroDivisionError" in f.error


def test_a_wall_that_wraps_round_another_is_no_thing():
    """An L round a cloth: most points of its outline lie along the cloth, none of its area on it."""
    ell = [[20, 20], [620, 20], [620, 80], [310, 80], [306, 100], [304, 140], [302, 180], [300, 220], [300, 260], [300, 300], [300, 340], [300, 380], [20, 380]]
    st = mapping(dict(corners=box(300, 80, 620, 380)), dict(corners=box(20, 20, 620, 380), cut=dict(rings=[ell])))
    assert [k for _, k, _ in N.rings(st.output().set)] == ["wall", "wall"]


def _eyes(st, **kw):
    sset = st.outputs[0].set
    return sset, dict(N.places(sset, N.rings(sset), **kw))


def test_every_eye_is_whole_on_its_own_surface_and_clear_of_what_lies_on_it():
    cv2 = pytest.importorskip("cv2")
    sset, got = _eyes(mapping(WALL, SIDE, LEAF), wide=120.0)
    assert set(got) == {1, 2, 3} and all(got[k] for k in (1, 2))
    leaf = np.array(LEAF["cut"]["rings"][0], np.float32)
    for sid, spots in got.items():
        x0, y0 = sset.surfaces[sid - 1]["corners"][0]
        w, h = S.size(sset.surfaces[sid - 1]["corners"])
        boxes = []
        for u, v, half, number in spots:
            cx, cy, a, b = x0 + u * w, y0 + (1 - v) * h, half * h, 0.5 * half * h
            assert x0 <= cx - a and cx + a <= x0 + w and y0 <= cy - b and cy + b <= y0 + h and 0.0 <= number <= 1.0 and 2 * a <= 121
            if sid == 2:
                assert all(cv2.pointPolygonTest(leaf, (float(cx + a * np.cos(t)), float(cy + b * np.sin(t))), False) < 0 for t in np.linspace(0, 6.28, 24))
            for x, y, A, B in boxes:                                     # an eye is an almond: its rim is outside every other almond
                t = np.linspace(-1, 1, 41)
                for side in (-1, 1):
                    q = (cx + a * t - x) / A
                    assert not np.any((np.abs(q) < 1) & (np.abs(cy + side * b * (1 - t * t) - y) < B * (1 - q * q) - 1)), "no eye lies on another"
            boxes.append((cx, cy, a, b))
        assert [s[2] for s in spots] == sorted((s[2] for s in spots), reverse=True)


def test_many_points_at_once_give_the_same_answer_as_one_by_one():
    import random
    from stage.mapping import nearfield as N
    rnd = random.Random(3)
    for _ in range(120):
        rings = [[(rnd.uniform(0, 100), rnd.uniform(0, 100)) for _ in range(rnd.randint(3, 40))] for _ in range(rnd.randint(1, 3))]
        pts = [(rnd.uniform(-5, 105), rnd.uniform(-5, 105)) for _ in range(40)] + [rings[0][0]]
        assert list(N._which(rings, pts)) == [N._inside(rings, *p) for p in pts]
