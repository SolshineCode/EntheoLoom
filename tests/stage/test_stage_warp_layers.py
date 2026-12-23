"""What a curved surface can carry beyond its even grid (stage.mapping.warp_layers, warp_edit): the model and the commands. No GL."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage.mapping import coverage as C, outputs as O, surfaces as S, warp as W, warp_layers as L  # noqa: E402
from stage.mapping.warp_edit import handle_places  # noqa: E402

QUAD = [[200.0, 120.0], [900.0, 60.0], [1000.0, 700.0], [150.0, 640.0]]
BOX = [[100, 100], [900, 100], [900, 600], [100, 600]]
T = np.linspace(0, 1, 41)


class Box:
    """One surface behind the real store, refusals and all."""

    def __init__(self, corners=QUAD, **warp):
        self.store = O.MappingStore(None)
        self.store.attach_output(None, (1280, 800))
        self("add")
        self("corners", pts=corners)
        self("warp", mode="grid", **dict(dict(cols=4, rows=4), **warp))

    def __call__(self, op, **kw):
        return self.store.command(dict(kw, cmd="surf", op=op, **({} if op in ("add", "undo", "redo", "warp_forget", "heat") else {"id": 1})))

    @property
    def s(self):
        return self.store.output().set.get(1)

    @property
    def w(self):
        return self.s["warp"]

    def px(self, i, j):
        return np.array(W.point_px(self.s, i, j))

    def shape(self):
        return W.surface_at(self.w, T, T)


def far(a, b):
    return float(np.abs(np.asarray(a, float) - np.asarray(b, float)).max())


# ------------------------------------------------------------------ lines anywhere

def test_uneven_lines_give_the_plain_curve_when_they_are_even():
    b = Box()
    b("warp_shape", shape="dome", amount=0.8)
    w = b.w
    even = dict(w, us=tuple(k / 4 for k in range(5)), vs=tuple(k / 4 for k in range(5)))
    assert far(W.surface_at(w, T, T), W.surface_at(even, T, T)) < 1e-12
    st = np.random.default_rng(0).random((50, 2))
    assert far(W.at_points(w, st), W.at_points(even, st)) < 1e-12


@pytest.mark.parametrize("axis, n", [("col", "cols"), ("row", "rows")])
def test_a_line_can_be_put_anywhere_and_taken_away_and_the_shape_stays(axis, n):
    b = Box()
    b("warp_shape", shape="arch", amount=0.7)
    before, k = b.shape(), b.w[n]
    b("warp_line", do="add", axis=axis, at=0.37)
    key = "us" if axis == "col" else "vs"
    assert b.w[n] == k + 1 and 0.37 in b.w[key] and len(b.w["pts"]) == (b.w["cols"] + 1) * (b.w["rows"] + 1)
    assert far(b.shape(), before) < 0.004
    i = b.w[key].index(0.37)
    b("warp_line", do="move", axis=axis, i=i, at=0.42)
    assert far(b.shape(), before) < 0.006
    b("warp_line", do="remove", axis=axis, i=i)
    assert b.w[n] == k and "us" not in b.w and "vs" not in b.w and far(b.shape(), before) < 1e-6
    for bad in (dict(do="add", axis=axis, at=0.5), dict(do="remove", axis=axis, i=9), dict(do="add", axis=axis, at=0.001)):
        with pytest.raises(ValueError, match="line"):
            b("warp_line", **bad)


def test_a_line_goes_into_the_widest_gap_and_a_new_density_makes_them_even_again():
    b = Box(cols=2, rows=2)
    b("warp_line", do="add", axis="col", at=0.2)
    b("warp_line", do="add", axis="col")
    assert np.allclose(b.w["us"], (0, 0.2, 0.5, 0.75, 1))
    b("warp_points", pts=[[1, 1, 420, 300]])
    before = b.shape()
    b("warp", cols=12, rows=12)
    assert "us" not in b.w and far(b.shape(), before) < 0.01


# ------------------------------------------------------------------ handles

def bezier(p0, c0, c1, p1, t):
    t = t[:, None]
    p0, c0, c1, p1 = (np.array(v, float) for v in (p0, c0, c1, p1))
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * c0 + 3 * (1 - t) * t ** 2 * c1 + t ** 3 * p1


def test_a_line_with_handles_is_the_bezier_curve_they_draw():
    b = Box(corners=BOX, cols=2, rows=1)
    b("warp_handle", i=1, j=0, axis="h", side="out", x=620, y=40, free=True)
    b("warp_handle", i=2, j=0, axis="h", side="in", x=800, y=200, free=True)
    b("warp_handle", i=1, j=0, axis="h", side="in", x=400, y=180, free=True)
    t = np.linspace(0, 1, 30)
    right = W.surface_at(b.w, 0.5 + 0.5 * t, [0.0])[0] * (800, 500) + (100, 100)
    assert far(right, bezier((500, 100), (620, 40), (800, 200), (900, 100), t)) < 1e-5
    left = W.surface_at(b.w, 0.5 * t, [0.0])[0] * (800, 500) + (100, 100)
    h = handle_places(b.s)
    assert far(left, bezier((100, 100), h[(0, 0)]["h"][1], (400, 180), (500, 100), t)) < 1e-5
    assert far(h[(1, 0)]["h"], [[400, 180], [620, 40]]) < 1e-5


def test_the_opposite_handle_turns_along_unless_it_is_freed_and_handles_follow_their_point():
    b = Box(corners=BOX, cols=4, rows=2)

    def arms():
        return [np.array(v) - b.px(2, 1) for v in handle_places(b.s)[(2, 1)]["h"]]
    long0 = np.linalg.norm(arms()[0])
    b("warp_handle", i=2, j=1, axis="h", side="out", x=600, y=250)
    a, c = arms()
    assert abs(a @ c + np.linalg.norm(a) * np.linalg.norm(c)) < 1e-3 and abs(np.linalg.norm(a) - long0) < 25
    b("warp_nudge", sel=[[2, 1]], dx=30, dy=10)
    a2, c2 = arms()
    assert far(a2, a) < 1e-4 and far(c2, c) < 1e-4
    b("warp_line", do="add", axis="col", at=0.1)
    assert [h[:3] for h in b.w["handles"]] == [(3, 1, "h")], "they stay with their point when a line is put before it"
    b("warp_handle", i=3, j=1, clear=True)
    assert "handles" not in b.w
    with pytest.raises(ValueError, match="no line on that side"):
        b("warp_handle", i=0, j=1, axis="h", side="in", x=5, y=5)
    b("warp", curve="straight")
    with pytest.raises(ValueError, match="smooth"):
        b("warp_handle", i=1, j=1, axis="h", side="in", x=5, y=5)


# ------------------------------------------------------------------ fine offsets

def test_fine_offsets_stay_when_the_big_shape_is_changed():
    b = Box()
    b("warp_fine", cols=12, rows=12)
    flat = b.shape()
    b("warp_nudge", layer="fine", sel=[[5, 5]], dx=8, dy=-6)
    bump = b.shape() - flat
    assert 0.004 < np.abs(bump).max() < 0.05 and np.abs(bump[T > 0.8]).max() < 1e-9, "only near the point"
    before = b.shape()
    b("warp_nudge", sel=[[1, 3]], dx=25, dy=0)
    plain = W.surface_at({k: v for k, v in b.w.items() if k != "fine"}, T, T)
    assert far(b.shape() - plain, bump) < 1e-9 and far(b.shape(), before) > 0.01
    b("warp_shape", shape="column", amount=0.6)
    assert "fine" in b.w
    b("warp_fine", cols=16, rows=16)
    before = b.shape()
    b("warp_fine", merge=True)
    assert "fine" not in b.w and far(b.shape(), before) < 0.004


def test_a_point_goes_where_it_is_pulled_with_everything_on_top():
    b = Box()
    b("warp_fine", cols=8, rows=8)
    b("warp_nudge", layer="fine", sel=[[4, 4]], dx=12, dy=5)
    b("warp_pin", do="add", x=600, y=300)
    b("warp_pin", do="nudge", i=0, dx=-15, dy=9)
    b("warp_points", pts=[[2, 2, 610, 420]])
    assert far(b.px(2, 2), (610, 420)) < 1e-3
    b("warp_points", layer="fine", pts=[[3, 5, 450, 500]])
    assert far(W.points_px(b.s, "fine")[5 * 9 + 3], (450, 500)) < 1e-3
    b("warp_reset", layer="fine", sel=[[3, 5]])
    assert b.w["fine"]["pts"][5 * 9 + 3] == (0.0, 0.0)


# ------------------------------------------------------------------ soft edits

def test_a_soft_pull_takes_the_neighbours_along_less_the_further_they_are():
    b = Box(corners=[[100, 100], [900, 100], [900, 700], [100, 700]], cols=8, rows=6)
    was = {(i, j): b.px(i, j) for i in range(9) for j in range(7)}
    b("warp_nudge", sel=[[4, 3]], dx=0, dy=-40, soft=250)
    d = {k: float(v[1] - b.px(*k)[1]) for k, v in was.items()}
    assert abs(d[(4, 3)] - 40) < 1e-3 and 40 > d[(5, 3)] > d[(6, 3)] > 0.5 and abs(d[(7, 3)]) < 1e-3 and abs(d[(5, 3)] - d[(3, 3)]) < 1e-3
    assert abs(d[(5, 3)] - 40 * np.cos(np.pi / 2 * 100 / 250) ** 2) < 1e-3
    assert all(abs(d[k]) < 1e-6 for k in ((0, 0), (8, 0), (8, 6), (0, 6)))


# ------------------------------------------------------------------ pins and a free outline

def test_pins_hold_the_picture_where_they_are_put_and_the_corners_stay():
    b = Box()
    for x, y in ((400, 300), (700, 250), (600, 500)):
        b("warp_pin", do="add", x=x, y=y)
    assert far(b.shape(), W.surface_at({k: v for k, v in b.w.items() if k != "pins"}, T, T)) < 1e-9, "putting a pin moves nothing"
    b("warp_pin", do="move", i=0, x=430, y=270)
    assert far(L.describe(b.s)["pins"], [(430, 270), (700, 250), (600, 500)]) < 0.11
    c = b.shape()
    assert far([c[0, 0], c[0, -1], c[-1, 0], c[-1, -1]], [(0, 0), (1, 0), (0, 1), (1, 1)]) < 1e-6
    b("move_corner", i=2, x=1050, y=720)
    assert far(L.describe(b.s)["pins"][0], (430, 270)) < 25, "a moved corner carries them"
    b("warp_pin", do="remove", i=1)
    assert len(b.w["pins"]) == 2
    with pytest.raises(ValueError, match="on the picture"):
        b("warp_pin", do="add", x=5, y=5)
    with pytest.raises(ValueError, match="pin"):
        b("warp_pin", do="move", i=7, x=5, y=5)
    b("warp_pin", do="clear")
    assert "pins" not in b.w


def test_a_free_outline_is_part_of_the_picture_and_bends_with_it():
    b = Box()
    star = [(550 + (170 if k % 2 else 90) * np.cos(k * np.pi / 5), 380 + (170 if k % 2 else 90) * np.sin(k * np.pi / 5)) for k in range(10)]
    b("warp_cut", pts=[[float(x), float(y)] for x, y in star])
    assert len(b.w["cut"]) == 10 and far(L.describe(b.s)["cut_points"], star) < 0.3
    b("warp_pin", do="add", x=550, y=380)
    b("warp_pin", do="move", i=0, x=600, y=380)
    moved = np.array(L.describe(b.s)["cut_points"]) - star
    assert moved[:, 0].min() > 10, "the outline went along"
    sset = b.store.output().set
    assert sset.pick(600, 380) is not None and sset.pick(300, 160) is None
    with pytest.raises(ValueError, match="cross"):
        b("warp_cut", pts=[[400, 300], [700, 500], [700, 300], [400, 500]])


# ------------------------------------------------------------------ the input side

def test_the_input_side_starts_from_the_part_shown_and_bends():
    b = Box()
    b("set", src="rect", rect=[0.25, 0.1, 0.5, 0.6])
    b("warp_input", cols=2, rows=2)
    st = np.random.default_rng(1).random((40, 2))
    assert far(L.input_points(b.w, st), st * (0.5, 0.6) + (0.25, 0.1)) < 1e-6
    sset = b.store.output().set
    a = C.cell_weights(sset)
    b("warp_points", layer="input", pts=[[1, 1, 0.9, 0.9], [0, 0, 0.0, 0.0]])
    assert far(L.input_points(b.w, [(0.5, 0.5), (0, 0)]), [(0.9, 0.9), (0, 0)]) < 1e-9
    assert np.abs(C.cell_weights(sset) - a).max() > 1e-3, "the limiter's weights follow"
    _, uv = sset.pick(*S.apply_h(W.to_px_matrix(b.s), W.at_points(b.w, [(0.5, 0.5)])[0]))
    assert far(uv, (0.9, 0.9)) < 0.02
    b("warp_reset", layer="input")
    assert far(L.input_points(b.w, st), st * (0.5, 0.6) + (0.25, 0.1)) < 1e-6
    b("warp_input", clear=True)
    b("set", src="span")
    with pytest.raises(ValueError, match="spanned"):
        b("warp_input", cols=2, rows=2)


def test_a_flat_surface_can_bend_its_input_side_too():
    st = O.MappingStore(None)
    st.command(dict(cmd="surf", op="add"))
    st.command(dict(cmd="surf", op="warp_input", id=1, cols=3, rows=3))
    s = st.output().set.get(1)
    assert W.active(s) and (s["warp"]["cols"], s["warp"]["rows"]) == (1, 1) and "input" in s["warp"]


# ------------------------------------------------------------------ even spacing and the stretch map

def lengths(b, n=60):
    H = np.array(W.to_px_matrix(b.s))
    q = np.hstack([W.surface_at(b.w, np.linspace(0, 1, n + 1), [0.5])[0], np.ones((n + 1, 1))]) @ H.T
    return np.hypot(*np.diff(q[:, :2] / q[:, 2:], axis=0).T)


def test_even_spacing_stops_the_picture_from_bunching_up_and_keeps_the_curve(capsys):
    b = Box(corners=BOX, cols=8, rows=2)
    b("warp_shape", shape="column", amount=0.9)
    edge = W.surface_at(b.w, np.linspace(0, 1, 2000), [0.0])[0]
    a = lengths(b)
    b("warp_even")
    c = lengths(b)
    new = W.surface_at(b.w, np.linspace(0, 1, 100), [0.0])[0]
    off = max(np.hypot(*(edge - p).T).min() for p in new) * 800
    with capsys.disabled():
        print(f"\n  equal parts of the picture along a column: longest / shortest {a.max() / a.min():.2f} before, {c.max() / c.min():.2f} after; the edge moved by {off:.2f} px")
    assert a.max() / a.min() > 1.6 and c.max() / c.min() < 1.15 and off < 2.0


def test_the_stretch_map_measures_projector_pixels_per_picture_pixel():
    b = Box(corners=[[0, 0], [1280, 0], [1280, 720], [0, 720]])
    b("heat", on=True)
    b.store.publish(force=True)
    g = json.loads(b.store.api()[1])["outputs"][0]["geometry"]["1"]["stretch"]
    assert np.allclose(g, 1.0, atol=0.01)
    b("set", src="rect", rect=[0.25, 0.25, 0.5, 0.5])
    m = L.stretch(b.s, b.store.output().set.source_matrix(b.s), (1280, 720))
    assert np.allclose(m, 2.0, atol=0.01), "half the picture on the same area: every pixel twice as wide and high"


# ------------------------------------------------------------------ names, clipboard, A and B, undo, files

def test_named_warps_go_to_any_surface_and_are_saved_with_the_room(tmp_path):
    p = tmp_path / "mapping.json"
    st = O.MappingStore(p, now=lambda: 0.0)

    def do(op, **kw):
        return st.command(dict(kw, cmd="surf", op=op))
    do("add")
    with pytest.raises(ValueError, match="no grid"):
        do("warp_save", id=1, name="Dome")
    st.flush()
    assert "warps" not in json.loads(p.read_text())
    do("warp_shape", id=1, shape="dome", amount=0.6)
    do("warp_save", id=1, name="Dome")
    do("add")
    do("warp_load", id=2, name="Dome")
    a, b = (st.output().set.get(k) for k in (1, 2))
    assert a["warp"] == b["warp"] and a["corners"] != b["corners"]
    assert st.flush()
    again = O.MappingStore(p)
    assert list(again.warps) == ["Dome"] and again.warps["Dome"] == a["warp"] and not again.backup_first
    do("undo")
    assert "warp" not in st.output().set.get(2)
    do("warp_forget", name="Dome")
    with pytest.raises(ValueError, match="no warp is called"):
        do("warp_load", id=2, name="Dome")


def test_copy_paste_and_compare():
    b = Box()
    b("warp_shape", shape="wave", amount=0.5)
    with pytest.raises(ValueError, match="nothing was copied"):
        b("warp_paste")
    b("warp_copy")
    b("add")
    b.store.command(dict(cmd="surf", op="warp_paste", id=2))
    assert b.store.output().set.get(2)["warp"] == b.w
    a = b.w
    b("warp_ab", do="keep")
    b("warp_shape", shape="dome", amount=0.5)
    c = b.w
    b("warp_ab", do="swap")
    assert b.w == a and b.s["warp_b"] == c
    b("warp_ab", do="swap")
    assert b.w == c
    b("undo")
    assert b.w == a, "comparing is undoable like everything"
    b("warp_ab", do="drop")
    with pytest.raises(ValueError, match="no B"):
        b("warp_ab", do="swap")


def everything():
    b = Box()
    b("warp_shape", shape="dome", amount=0.4)
    b("warp_line", do="add", axis="col", at=0.33)
    b("warp_handle", i=2, j=2, axis="v", side="in", x=560, y=300)
    b("warp_fine", cols=10, rows=10)
    b("warp_nudge", layer="fine", sel=[[4, 4]], dx=4, dy=4)
    b("warp_pin", do="add", x=700, y=450)
    b("warp_pin", do="nudge", i=0, dx=9, dy=-7)
    b("warp_cut", pts=[[300, 200], [850, 160], [900, 600], [400, 620]])
    b("warp_input", cols=2, rows=2)
    b("warp_ab", do="keep")
    return b


def test_every_layer_survives_the_file_and_is_undone_step_by_step():
    b = everything()
    assert S.clean_surface(json.loads(json.dumps(b.s)), (1280, 800), strict=True) == b.s
    shapes = [json.dumps(b.s, sort_keys=True)]
    for _ in range(10):
        b("undo")
        shapes.append(json.dumps(b.s, sort_keys=True))
    assert len(set(shapes)) == 11
    for k in range(10):
        b("redo")
        assert json.dumps(b.s, sort_keys=True) == shapes[9 - k]


NAN = float("nan")


@pytest.mark.parametrize("key, value", [
    ("us", [0, 0.5, 0.4, 0.6, 0.7, 1]), ("us", [0, 1]), ("vs", "x"), ("handles", [[1, 1, "h", 1]]), ("handles", [[99, 1, "h", 0, 0, 0, 0]]), ("fine", {"cols": 2}),
    ("fine", 3), ("pins", [[2, 0, 0, 0]]), ("pins", [[0.5, 0.5, 0, 0]] * 2), ("cut", [[0, 0], [1, 1]]), ("cut", [[0, 0], [1, 1], [1, 0], [0, 1]]),
    ("input", {"cols": 1, "rows": 1, "pts": [[0, 0]]}), ("input", {"cols": 1, "rows": 1, "pts": [[0, 0], [1, 0], [NAN, 1], [1, 1]]})])
def test_a_broken_layer_is_refused_and_a_file_keeps_the_plain_surface(key, value):
    raw = json.loads(json.dumps(everything().s))
    raw["warp"][key] = value
    with pytest.raises(ValueError):
        S.clean_surface(raw, (1280, 800), strict=True)
    assert "warp" not in S.clean_surface(raw, (1280, 800))


@pytest.mark.parametrize("bad", [
    dict(op="warp_line", do="add"), dict(op="warp_line", do="move", axis="col", i=1), dict(op="warp_handle", i=1, j=1, axis="x", side="in", x=0, y=0),
    dict(op="warp_fine", cols=0, rows=3), dict(op="warp_pin", do="add", x=1), dict(op="warp_pin", do="fly"), dict(op="warp_cut", pts=[[1, 2]]),
    dict(op="warp_input", cols=99, rows=1), dict(op="warp_put", warp=7), dict(op="warp_ab", do="x"), dict(op="warp_save"), dict(op="heat", on=1),
    dict(op="warp_nudge", sel=[[1, 1]], dx=1, dy=1, layer="x"), dict(op="warp_nudge", sel=[[1, 1]], dx=1, dy=1, soft="much")])
def test_malformed_commands_are_refused(bad):
    with pytest.raises(ValueError):
        S.validate_cmd(dict(bad, cmd="surf", id=1))


def test_folds_are_found_through_every_layer():
    b = Box()
    b("warp_pin", do="add", x=500, y=350)
    b("warp_pin", do="add", x=570, y=350)
    assert W.folded(b.w) == []
    b("warp_pin", do="nudge", i=0, dx=200, dy=0)
    assert W.folded(b.w)


def test_a_grid_and_scattered_places_give_the_same_surface():
    w = everything().w
    st = np.stack(np.meshgrid(T, T), axis=2).reshape(-1, 2)
    assert far(W.surface_at(w, T, T).reshape(-1, 2), W.at_points(w, st)) < 1e-9
    assert far(L.input_at(w, T, T).reshape(-1, 2), L.input_points(w, st)) < 1e-9
