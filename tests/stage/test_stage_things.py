"""stage.mapping.things: the real things a picture falls on. No graphics card."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("cv2")
from stage.mapping import blocks as B, things as T  # noqa: E402
from test_stage_room_look import box, store  # noqa: E402

SIZE = (320, 200)


def leaf(x, y, long_, wide, deg, n=40):
    """A leaf that begins at x, y and points deg above the horizon."""
    t = np.linspace(0, 1, n)
    side = 0.5 * wide * np.sin(math.pi * t) ** 0.7
    p = np.concatenate([np.stack([t * long_, side], 1), np.stack([t[::-1] * long_, -side[::-1]], 1)[1:-1]])
    a = math.radians(deg)
    return [[float(x + u * math.cos(a) + v * math.sin(a)), float(y - u * math.sin(a) + v * math.cos(a))] for u, v in p]


def shape(rings, **more):
    xs, ys = [p[0] for r in rings for p in r], [p[1] for r in rings for p in r]
    return dict(corners=box(min(xs) - 1, min(ys) - 1, max(xs) + 1, max(ys) + 1), cut=dict(rings=rings), role="object", **more)


def room():
    """A wall, a table, a pot on it and two leaves out of the pot."""
    return store(dict(corners=box(0, 0, 320, 200), name="Back wall"), dict(corners=box(150, 140, 310, 200), role="object", name="Table"),
                 dict(corners=box(212, 108, 248, 142), role="object", name="Pot"), shape([leaf(232, 112, 90, 26, 50)]), shape([leaf(228, 112, 80, 24, 130)], name="Small leaf"))


@pytest.fixture(scope="module")
def got():
    return T.find(room().output().set)


def test_things_and_walls_are_told_apart_and_known_by_kind(got):
    assert [t.kind for t in got.items] == ["ledge", "pot", "leaf", "leaf"] and [t.kind for t in got.walls] == ["wall"]
    assert [t.n for t in got.all] == [1, 2, 3, 4, 5]
    assert all(t.hides for t in got.items) and not got.walls[0].hides
    assert got.items[2].dark > got.items[1].dark > got.walls[0].dark
    assert got.top(20, 20) is got.walls[0] and got.at(20, 20) == 0
    assert got.top(*got.items[1].centre) is got.items[1], "the middle of a thing is a place where it can be seen"


def test_a_leaf_is_known_from_where_it_is_joined_to_its_tip(got):
    a = got.items[2]
    assert math.degrees(math.acos(np.dot(a.axis, (math.cos(math.radians(50)), -math.sin(math.radians(50)))))) < 6
    assert math.hypot(a.tip[0] - 289.9, a.tip[1] - 43) < 8 and math.hypot(a.foot[0] - 232, a.foot[1] - 112) < 14 and a.long > 2


def test_distance_and_label_name_the_nearest_thing_and_edges_are_exact(got):
    assert got.dist.shape == got.label.shape == (200, 320)
    x, y, nx, ny, d = got.edge(160, 120)
    assert got.label[120, 160] == 1 and (x, y) == pytest.approx((160, 140)) and (nx, ny) == pytest.approx((0, -1)) and d == pytest.approx(20)
    assert abs(got.dist[120, 160] - 20) < 1.0
    assert got.dist[170, 170] < 0 and got.edge(170, 170)[4] == pytest.approx(-20)
    assert got.edge(10, 10, n=2)[4] > 200


def test_the_table_has_an_upper_edge_and_perches(got):
    top = got.items[0].top
    assert top and all(140 <= y <= 142 for _, y in top) and top[0][0] < 160 and top[-1][0] > 300
    p = [q for q in got.perches(16) if q.n == 1]
    assert p and all(abs(q.y - 140) < 1 and q.ny < -0.99 for q in p)
    assert not any(214 < q.x < 246 for q in p), "the pot stands there"


def test_people_name_things_in_words(got):
    assert got.named("the table").n == 1 and got.named("Pot").n == 2 and got.named("big leaf").n == 3 and got.named("small leaf").n == 4
    assert got.named("back wall") is got.walls[0] and got.named(3) is got.items[1] and got.named("left leaf").n == 4
    assert got.named("leaf 4") is got.items[2] and got.named("dragon") is None and got.named("") is None


def test_a_plant_drawn_as_one_shape_knows_its_leaves():
    import cv2
    m = np.zeros((400, 640), np.uint8)
    for d in (35, 90, 145):
        cv2.fillPoly(m, [np.array(leaf(320 + 40 * math.cos(math.radians(d)), 300 - 40 * math.sin(math.radians(d)), 150, 60, d), np.int32)], 1)
        cv2.line(m, (320, 330), (int(320 + 60 * math.cos(math.radians(d))), int(300 - 60 * math.sin(math.radians(d)))), 1, 7)
    c = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float)
    got = T.find(store(dict(corners=box(0, 0, 320, 200)), shape([(c[::3] / 2).tolist()])).output().set)
    t = got.items[0]
    assert t.kind == "plant" and len(t.leaves) == 3
    assert all(math.hypot(l.tip[0] - 160, l.tip[1] - 150) > math.hypot(l.base[0] - 160, l.base[1] - 150) + 30 and 8 < l.width < 45 for l in t.leaves)


def test_without_shapes_there_is_one_wall_and_a_pixel_has_a_place():
    got = T.find(store().output().set)
    assert len(got.walls) == 1 and got.walls[0].area > 0.9
    at, wall = T.place(B.flat(SIZE), 160, 100)
    assert wall == 0 and at == pytest.approx([0, 0, 1])


def test_the_finder_follows_the_mapping_and_never_breaks():
    st, f = room(), T.Finder(threaded=False)
    assert len(f.want(st.output().set).items) == 4
    st.command(dict(cmd="surf", op="rename", id=2, name="Shelf"))
    assert f.want(st.output().set).items[0].name == "Shelf"
    st.command(dict(cmd="surf", op="remove", id=2))
    assert len(f.want(st.output().set).items) == 3 and f.error == ""
