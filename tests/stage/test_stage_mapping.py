"""stage.mapping without a GPU: the surface model (ported from tests/test_surfaces.py), outputs and edge blending, the
calibration-aid fades, the venue file store, the limiter weights, and the engine / server / assistant wiring."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage.mapping import coverage as C  # noqa: E402
from stage.mapping import outputs as O  # noqa: E402
from stage.mapping import surfaces as S  # noqa: E402
from stage.render import flashlimit as fl  # noqa: E402

FULL = [[0, 0], [1280, 0], [1280, 800], [0, 800]]


def cmd(op, **kw):
    return S.validate_cmd(dict(kw, cmd="surf", op=op))


def near(a, b, tol=1e-6):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def one():
    """A set holding one full-frame surface (the root program's default)."""
    return S.SurfaceSet((1280, 800), [S.new_surface(1)])


# ------------------------------------------------------------------ geometry (unchanged from the root program)

def test_rectangle_readouts():
    d = S.describe(FULL)
    assert near(d["angles"], [90] * 4) and near(d["edges"], [1280, 800, 1280, 800])
    assert d["rotation"] == 0 and abs(d["skew"]) < 1e-9 and abs(d["aspect"] - 1.6) < 1e-9
    assert near(d["keystone"], [0, 0]) and d["area"] == 1280 * 800 and d["center"] == [640, 400]
    assert d["pct"][2] == [100.0, 100.0]


def test_keystone_trapezoid_angles_and_keystone():
    q = [[250, 0], [750, 0], [1000, 1000], [0, 1000]]
    low = math.degrees(math.atan2(1000, 250))
    assert near(S.interior_angles(q), [180 - low, 180 - low, low, low], 1e-9)
    kh, kv = S.keystone(q)
    assert abs(kh - (500 - 1000) / 750 * 100) < 1e-9 and abs(kv) < 1e-9
    assert abs(S.skew(q)) < 1e-9


def test_rotation_is_clockwise_positive_and_skew_reads_a_lean():
    sq = [[400, 200], [800, 200], [800, 600], [400, 600]]
    r = S.rotate_pts(sq, 10)
    assert abs(S.rotation(r) - 10) < 1e-9 and near(S.interior_angles(r), [90] * 4, 1e-9)
    assert r[1][1] > r[0][1]
    lean = [[500, 200], [900, 200], [800, 600], [400, 600]]
    assert S.skew(lean) > 10 and abs(S.skew(sq)) < 1e-9


def test_concave_polygon_reports_a_reflex_angle():
    arrow = [[0, 0], [100, 0], [100, 100], [50, 50], [0, 100]]
    a = S.interior_angles(arrow)
    assert abs(a[3] - 270) < 1e-9 and abs(sum(a) - 540) < 1e-9
    assert not S.is_convex(arrow) and S.is_simple(arrow)
    assert not S.is_simple([[0, 0], [100, 100], [100, 0], [0, 100]])
    assert S.is_convex(FULL) and S.is_convex(FULL[::-1]) and not S.is_convex([[0, 0], [10, 0], [20, 0], [0, 10]])


def test_square_up_keeps_centre_area_aspect_tilt():
    k = [[128, 80], [1150, 40], [1020, 700], [260, 680]]
    s = S.square_up(k)
    assert near(S.interior_angles(s), [90] * 4, 1e-7)
    assert near(S.centroid(s), S.centroid(k)) and abs(abs(S.signed_area(s)) - abs(S.signed_area(k))) < 1e-6
    lvl = S.square_up(k, level=True)
    assert abs(S.rotation(lvl)) < 1e-9 and lvl[0][1] == lvl[1][1]
    assert S.signed_area(S.square_up([k[1], k[0], k[3], k[2]])) < 0


def test_typed_angle_and_edge_move_one_corner_only():
    a = S.with_angle(FULL, 1, 75)
    assert abs(S.interior_angles(a)[1] - 75) < 1e-6 and a[0] == [0, 0] and a[2] == [1280, 800] and a[3] == [0, 800]
    e = S.with_edge(FULL, 0, 900)
    assert abs(S.edge_lengths(e)[0] - 900) < 1e-9 and e[0] == [0, 0] and e[1] == [900, 0]


def test_homography_maps_the_four_points_and_inverts():
    src = [(100, 50), (900, 120), (840, 700), (60, 640)]
    dst = [(0, 0), (1, 0), (1, 1), (0, 1)]
    H = S.homography(src, dst)
    for p, q in zip(src, dst):
        assert near(S.apply_h(H, p), q, 1e-9)
    Hi = S.invert3(H)
    assert near(S.apply_h(Hi, (0.5, 0.5)), S.apply_h(S.homography(dst, src), (0.5, 0.5)), 1e-7)
    with pytest.raises(ValueError):
        S.homography([(0, 0), (1, 1), (2, 2), (3, 3)], dst)


def test_clip_poly():
    tri = [(640, -200), (1500, 900), (-200, 900)]
    out = S.clip_poly(tri, FULL)
    assert len(out) >= 4 and all(-1e-6 <= x <= 1280 + 1e-6 and -1e-6 <= y <= 800 + 1e-6 for x, y in out)
    assert S.clip_poly([(2000, 2000), (2100, 2000), (2100, 2100)], FULL) == []
    inside = [(100, 100), (200, 100), (150, 200)]
    assert S.clip_poly(inside, FULL) == inside and S.clip_poly(inside, FULL[::-1]) == inside


def test_stage_copy_imports_nothing_from_the_root_program():
    src = (ROOT / "stage" / "mapping" / "surfaces.py").read_text(encoding="utf-8")
    rnd = (ROOT / "stage" / "mapping" / "surface_render.py").read_text(encoding="utf-8")
    assert "Copied from surfaces.py" in src and "2026-12-06" in src and "Copied from surface_render.py" in rnd
    for text in (src, rnd):
        assert "\nimport surfaces" not in text and "import surface_render" not in text
        assert "LayerHub" not in text.split('"""', 2)[2]
        assert "LAYER_SOURCES" not in text.split('"""', 2)[2]
    for f in (ROOT / "stage" / "mapping").glob("*.py"):
        body = f.read_text(encoding="utf-8")
        assert chr(0x2014) not in body, f"no em dashes in {f.name}"


# ------------------------------------------------------------------ the set (Stage: may be empty)

def test_a_new_set_is_empty_and_draws_nothing():
    st = S.SurfaceSet()
    assert st.surfaces == [] and st.sel is None and st.selected() is None and st.render_items(1280, 800) == []


def test_one_full_frame_surface_maps_pixel_centres_to_the_same_texel():
    st = one()
    it = st.render_items(1280, 800)
    assert len(it) == 1 and it[0]["box"] == (0, 0, 1280, 800)
    M = [it[0]["M"][0:3], it[0]["M"][3:6], it[0]["M"][6:9]]
    assert near(S.apply_h(M, (0.5, 0.5)), (0.5 / 1280, 0.5 / 800), 1e-12)
    assert near(S.apply_h(M, (1279.5, 799.5)), (1279.5 / 1280, 799.5 / 800), 1e-12)


def test_list_ops_add_dup_remove_rename_reorder_select_clear():
    st = S.SurfaceSet()
    assert st.apply(cmd("add")) and st.sel == 1
    assert st.apply(cmd("add", name="Box front")) and st.sel == 2 and st.surfaces[1]["name"] == "Box front"
    assert st.apply(cmd("dup", id=2)) and [s["id"] for s in st.surfaces] == [1, 2, 3] and st.sel == 3
    assert st.surfaces[2]["name"] == "Box front copy" and st.surfaces[2]["color"] != st.surfaces[1]["color"]
    assert st.apply(cmd("rename", id=3, name="  Box top \n")) and st.get(3)["name"] == "Box top"
    assert st.apply(cmd("move", id=3, to=0)) and [s["id"] for s in st.surfaces] == [3, 1, 2]
    assert st.apply(cmd("select", id=1)) and st.sel == 1 and not st.apply(cmd("select", id=99))
    assert st.apply(cmd("remove", id=1)) and st.sel in (2, 3) and len(st.surfaces) == 2
    assert st.apply(cmd("remove", id=2)) and st.apply(cmd("remove", id=3)), "Stage: the last surface may go too"
    assert st.surfaces == [] and st.sel is None
    for _ in range(S.MAX_SURFACES + 2):
        st.apply(cmd("add"))
    assert len(st.surfaces) == S.MAX_SURFACES and len({s["id"] for s in st.surfaces}) == S.MAX_SURFACES
    assert st.apply(cmd("clear")) and st.surfaces == [] and not st.apply(cmd("clear"))
    assert st.undo() and len(st.surfaces) == S.MAX_SURFACES, "clear is one undo step"


def test_corner_moves_refuse_to_fold_and_clamp_to_the_overscan():
    st = one()
    assert st.apply(cmd("move_corner", id=1, i=0, x=100, y=50)) and st.surfaces[0]["corners"][0] == [100, 50]
    assert not st.apply(cmd("move_corner", id=1, i=0, x=1279, y=799))
    assert st.apply(cmd("nudge", id=1, i=0, dx=-0.25, dy=1)) and st.surfaces[0]["corners"][0] == [99.75, 51]
    st.apply(cmd("move_corner", id=1, i=2, x=1e9, y=1e9))
    assert st.surfaces[0]["corners"][2] == [1280 * 1.5, 800 * 1.5]
    assert not st.apply(cmd("move_corner", id=7, i=0, x=1, y=1))
    assert st.apply(cmd("corners", id=1, pts=[[10, 10], [500, 20], [480, 300], [20, 310]]))
    assert not st.apply(cmd("corners", id=1, pts=[[10, 10], [500, 20], [20, 310], [480, 300]]))


def test_shift_square_angle_edge_rotate_reset():
    st = one()
    st.apply(cmd("corners", id=1, pts=[[300, 200], [820, 230], [790, 600], [280, 560]]))
    assert st.apply(cmd("shift", id=1, dx=10, dy=-5)) and st.surfaces[0]["corners"][0] == [310, 195]
    assert not st.apply(cmd("shift", id=1, dx=5000, dy=0))
    assert st.apply(cmd("rotate", id=1, deg=0)) and abs(S.rotation(st.surfaces[0]["corners"])) < 1e-9
    assert st.apply(cmd("angle", id=1, i=2, deg=90)) and abs(S.interior_angles(st.surfaces[0]["corners"])[2] - 90) < 1e-5
    assert st.apply(cmd("edge", id=1, i=0, len=400)) and abs(S.edge_lengths(st.surfaces[0]["corners"])[0] - 400) < 1e-9
    assert st.apply(cmd("square", id=1)) and near(S.interior_angles(st.surfaces[0]["corners"]), [90] * 4, 1e-6)
    assert st.apply(cmd("reset", id=1)) and st.surfaces[0]["corners"] == FULL


def test_undo_redo_and_gesture_coalescing():
    st = one()
    for k in range(30):
        st.apply(cmd("move_corner", id=1, i=0, x=k, y=k, g="d1"))
    assert st.surfaces[0]["corners"][0] == [29, 29] and st.state()["undo"] == 1
    st.apply(cmd("move_corner", id=1, i=0, x=50, y=50, g="d2"))
    st.apply(cmd("add"))
    assert st.undo() and len(st.surfaces) == 1
    assert st.undo() and st.surfaces[0]["corners"][0] == [29, 29]
    assert st.undo() and st.surfaces[0]["corners"][0] == [0, 0] and not st.undo()
    assert st.redo() and st.surfaces[0]["corners"][0] == [29, 29]
    st.apply(cmd("move_corner", id=1, i=1, x=1000, y=5))
    assert not st.redo()


def test_undo_depth_is_twenty_and_refused_edits_leave_no_step():
    st = one()
    for k in range(35):
        st.apply(cmd("move_corner", id=1, i=0, x=k + 1, y=0))
    assert st.state()["undo"] == S.UNDO_DEPTH == 20
    st2 = one()
    assert not st2.apply(cmd("move_corner", id=1, i=0, x=1279, y=799)) and st2.state()["undo"] == 0 and st2.rev == 0
    assert not st2.apply(cmd("move_corner", id=1, i=0, x=0, y=0))


def test_mask_points_add_delete_move_and_poly_outline():
    st = one()
    st.apply(cmd("corners", id=1, pts=[[200, 100], [800, 100], [800, 700], [200, 700]]))
    assert st.apply(cmd("mask_add", id=1)) and st.surfaces[0]["shape"] == "poly" and len(st.surfaces[0]["mask"]) == 5
    assert st.apply(cmd("mask", id=1, pts=[[500, 100], [800, 700], [200, 700]]))
    assert st.polygon(st.surfaces[0]) == [(500, 100), (800, 700), (200, 700)]
    assert not st.apply(cmd("mask_del", id=1, i=0))
    assert st.apply(cmd("move_corner", id=1, m=True, i=0, x=500, y=-300))
    assert min(y for _, y in st.polygon(st.surfaces[0])) >= 100 - 1e-6
    assert st.apply(cmd("mask", id=1, pts=[[0, 0], [50, 0], [50, 50]])) and st.polygon(st.surfaces[0]) == []
    assert st.render_items(1280, 800) == []
    assert not st.apply(cmd("mask", id=1, pts=[[300, 200], [700, 600], [700, 200], [300, 600]]))


def test_set_fields_clamp_and_brightness_is_a_dimmer_only():
    st = one()
    assert st.apply(cmd("set", id=1, opacity=2, brightness=1.8, feather=9999, color=[1, 0.5, 2]))
    s = st.surfaces[0]
    assert (s["opacity"], s["brightness"], s["feather"], s["color"]) == (1.0, 1.0, S.MAX_FEATHER, [1.0, 0.5, 1.0])
    assert S.MAX_BRIGHTNESS == 1.0
    assert st.apply(cmd("set", id=1, content="glow")) and st.surfaces[0]["glow"] == 1.0
    assert st.apply(cmd("set", id=1, src="rect", rect=[0.25, 0.5, 0.9, 0.9]))
    assert st.surfaces[0]["source"] == dict(mode="rect", rect=[0.25, 0.5, 0.75, 0.5])
    raw = st.to_dict()
    raw["surfaces"][0]["brightness"] = 2.0                              # a root-program file: clamped on load
    assert S.SurfaceSet.from_dict(raw).surfaces[0]["brightness"] == 1.0


@pytest.mark.parametrize("bad", [
    {}, {"op": "nope"}, {"op": "del", "id": 1}, {"op": "corner", "id": 1, "i": 0, "x": 0, "y": 0},
    {"op": "move_corner", "id": 1, "i": 4, "x": 0, "y": 0}, {"op": "move_corner", "id": 1, "i": 0, "x": "1", "y": 0},
    {"op": "move_corner", "id": 1, "i": 0, "x": float("nan"), "y": 0}, {"op": "move_corner", "id": True, "i": 0, "x": 0, "y": 0},
    {"op": "set", "id": 1}, {"op": "set", "id": 1, "content": "layers"}, {"op": "set", "id": 1, "shape": "mask"},
    {"op": "set", "id": 1, "enabled": 1}, {"op": "rename", "id": 1, "name": "   "}, {"op": "corners", "id": 1, "pts": [[0, 0]]},
    {"op": "mask", "id": 1, "pts": [[0, 0], [1, 1]]}, {"op": "move", "id": 1, "to": -1}, {"op": "add", "g": "x" * 99},
    {"op": "replace", "surfaces": []}, {"op": "grid"}, {"op": "grid", "on": 1}, {"op": "outline", "on": "yes"},
    {"op": "pattern", "kind": "strobe"}, {"op": "blend", "edge": "left"}, {"op": "blend", "edge": "middle", "width": 3},
    {"op": "blend", "edge": "left", "width": float("inf")}, {"op": "undo", "output": 99}, {"op": "overlay", "mode": "all"},
    {"op": "looks"}, {"op": "set_layers", "id": 1, "layers": []}, {"op": "save"},
])
def test_validate_rejects_malformed_commands(bad):
    with pytest.raises(ValueError):
        S.validate_cmd(bad)


def test_validate_normalizes_and_drops_unknown_fields():
    c = S.validate_cmd({"op": "nudge", "id": 3, "i": 2, "dx": 1, "dy": -0.25, "junk": 1, "g": 7})
    assert c == {"cmd": "surf", "op": "nudge", "id": 3, "i": 2, "m": False, "dx": 1.0, "dy": -0.25, "g": 7}
    assert S.validate_cmd({"op": "blend", "edge": "right", "width": 99999, "gamma": 9, "lift": -1}) == dict(
        cmd="surf", op="blend", edge="right", width=S.BLEND_MAX_WIDTH, gamma=4.0, lift=0.0)
    assert S.validate_cmd({"op": "outline", "on": True, "surface_grid": True, "output": 0})["surface_grid"] is True
    assert not one().apply({"op": "move_corner"}), "apply never raises on a short command"


def test_replace_imports_a_whole_layout_as_one_undo_step():
    a = one()
    a.apply(cmd("add")); a.apply(cmd("set", id=2, content="glow"))
    b = S.SurfaceSet()
    assert b.apply(cmd("replace", surfaces=a.to_dict()["surfaces"]))
    assert b.to_dict()["surfaces"] == a.to_dict()["surfaces"]
    assert b.undo() and b.surfaces == []


# ------------------------------------------------------------------ sources / render data

def three_faces():
    st = one()
    st.apply(cmd("corners", id=1, pts=[[200, 300], [500, 300], [500, 600], [200, 600]]))
    st.apply(cmd("add")); st.apply(cmd("corners", id=2, pts=[[500, 300], [700, 200], [700, 500], [500, 600]]))
    st.apply(cmd("add")); st.apply(cmd("corners", id=3, pts=[[200, 300], [500, 300], [700, 200], [400, 200]]))
    return st


def test_span_is_one_continuous_undistorted_picture_at_the_program_aspect():
    st = three_faces()
    st.frame_aspect = 16 / 9                                           # Stage: the program picture's aspect
    for i in (1, 2, 3):
        st.apply(cmd("set", id=i, src="span"))
    x0, y0, cw, ch = st.span_box()
    assert abs(cw / ch - 16 / 9) < 1e-9 and x0 <= 200 and y0 <= 200 and x0 + cw >= 700 and y0 + ch >= 600
    uv = [S.apply_h(st.source_matrix(st.get(i)), (500, 450)) for i in (1, 2)]
    assert near(uv[0], uv[1], 1e-12)
    st.apply(cmd("set", id=3, enabled=False))
    assert st.span_box() == (x0, y0, cw, ch)


def test_full_and_rect_sources_map_corners_to_the_frame_or_the_sub_rect():
    st = three_faces()
    s = st.get(2)
    for p, q in zip(s["corners"], [(0, 0), (1, 0), (1, 1), (0, 1)]):
        assert near(S.apply_h(st.source_matrix(s), p), q, 1e-9)
    st.apply(cmd("set", id=2, src="rect", rect=[0.5, 0.25, 0.5, 0.5]))
    for p, q in zip(st.get(2)["corners"], [(0.5, 0.25), (1, 0.25), (1, 0.75), (0.5, 0.75)]):
        assert near(S.apply_h(st.source_matrix(st.get(2)), p), q, 1e-9)


def test_render_items_are_in_gl_pixels_scaled_to_the_framebuffer():
    st = three_faces()
    st.apply(cmd("set", id=2, enabled=False))
    st.apply(cmd("set", id=3, content="glow", feather=10))
    it = st.render_items(640, 400)
    assert [i["id"] for i in it] == [1, 3] and it[1]["content"] == 2 and it[1]["glow"] == 1.0 and it[1]["feather"] == 5.0
    assert it[0]["poly"] == [(100, 250), (250, 250), (250, 100), (100, 100)]
    assert it[0]["box"] == (99, 99, 251, 251)
    st.apply(cmd("corners", id=1, pts=[[-600, -380], [-100, -380], [-100, -100], [-600, -100]]))
    assert [i["id"] for i in st.render_items(640, 400)] == [3]


def test_pick_and_zero_size_framebuffer():
    st = three_faces()
    s, uv = st.pick(350, 450)
    assert s["id"] == 1 and near(uv, (0.5, 0.5), 1e-9) and st.pick(5, 5) is None
    assert st.render_items(0, 0) == [] and st.render_items(1280, 0) == []


def test_output_gate_falls_back_to_the_direct_picture_and_keeps_retrying():
    g = S.OutputGate()
    for _ in range(50):
        assert g.plan((0, 0), True, True, 1.0) == "skip"
    assert g.fails == 0 and g.plan((1280, 800), True, True, 1.0) == "mapped"
    assert g.plan((1280, 800), False, True, 1.0) == "direct" and g.mode == "direct"
    t = 10.0
    for _ in range(S.OutputGate.MAX_FAILS):
        assert g.plan((1280, 800), True, True, t) == "mapped"
        line = g.failed(t, "boom")
        t += 1 / 60
    assert g.mode == "fallback" and "trying again" in line and "boom" in line
    assert g.plan((1280, 800), True, True, t) == "direct" and g.mode == "fallback"
    assert g.plan((1280, 800), True, True, t + 2.1) == "mapped"
    g.ok()
    assert g.mode == "mapped" and g.fails == 0


# ------------------------------------------------------------------ edge blending

def test_blend_curve_is_symmetric_so_two_overlapping_projectors_add_up():
    for x in np.linspace(0, 1, 41):
        assert abs(O.blend_curve(x) + O.blend_curve(1 - x) - 1.0) < 1e-12
    assert O.blend_curve(0) == 0 and O.blend_curve(1) == 1 and O.blend_curve(0.5) == 0.5
    assert O.blend_curve(-3) == 0 and O.blend_curve(7) == 1
    ys = [O.blend_curve(x) for x in np.linspace(0, 1, 101)]
    assert ys == sorted(ys)


def test_blend_factor_undoes_the_projector_gamma():
    g = 2.2
    for d in (0, 25, 50, 75, 100, 150):
        f = O.blend_factor(d, 100, g)
        light = f ** g                                                 # what the projector emits (linear)
        assert abs(light - O.blend_curve(min(d / 100, 1.0))) < 1e-12
    assert O.blend_factor(10, 0, 2.2) == 1.0 and O.blend_factor(200, 100, 2.2) == 1.0


def test_clean_blend_fills_every_edge_and_clamps():
    b = O.clean_blend({"left": {"width": 120, "gamma": 9, "lift": 0.5}, "right": "junk", "top": {"width": float("nan")}})
    assert set(b) == set(S.EDGES) and b["left"] == dict(width=120.0, gamma=4.0, lift=0.25)
    assert b["right"] == O.EDGE_DEFAULT and b["top"] == O.EDGE_DEFAULT
    assert not O.blend_active(O.clean_blend(None)) and O.blend_active(b)


# ------------------------------------------------------------------ calibration aid fades

def test_an_aid_fades_in_at_its_rate_and_out_again():
    f = O.AidFader(0.25)
    f.set(True)
    lv = [f.step(1 / 60) for _ in range(30)]
    assert lv[0] == 0.0 and 0.0 < lv[5] < 1.0 and lv[-1] == 1.0
    assert sum(1 for v in lv if 0 < v < 1) == pytest.approx(15, abs=1)
    f.set(False)
    for _ in range(60):
        f.step(1 / 60)
    assert f.level == 0.0


def test_an_aid_switched_as_fast_as_possible_flashes_at_most_about_once_a_second():
    for name, fade in O.AID_FADE_S.items():
        f = O.AidFader(fade)
        levels = []
        for i in range(int(10 * 60)):
            f.set(i % 2 == 0)                                          # toggled every frame for 10 s
            levels.append(f.step(1 / 60))
        lv = np.array(levels)
        ups = np.flatnonzero((lv[1:] >= 1.0) & (lv[:-1] < 1.0))       # reached the top
        assert len(ups) <= 10 / (2 * (fade + O.AID_HOLD_S)) + 1, name
        turns = np.diff(np.sign(np.diff(lv))[np.diff(lv) != 0])
        assert np.count_nonzero(turns) <= 2 * len(ups) + 1


def test_the_white_frame_takes_a_second_to_come_up():
    a = O.Aids()
    sw = dict(grid=False, outline=False, pattern="white")
    lv = [a.step(1 / 60, sw)["white"] for _ in range(70)]
    assert lv[30] < 0.6 and lv[-1] == 1.0
    sw["pattern"] = "black"
    for _ in range(100):
        out = a.step(1 / 60, sw)
    assert out["black"] == 1.0 and out["white"] == 0.0


# ------------------------------------------------------------------ the venue file store

def store(tmp_path, clock=None, **kw):
    c = clock if clock is not None else [100.0]
    return O.MappingStore(tmp_path / "mapping.json", now=lambda: c[0], **kw), c


def test_store_starts_with_one_empty_output_and_writes_nothing(tmp_path):
    st, _ = store(tmp_path)
    assert len(st.outputs) == 1 and st.output().set.surfaces == [] and st.output().name == "main"
    assert not (tmp_path / "mapping.json").exists() and st.status == "empty"
    o = st.attach_output("BenQ", (1280, 800))
    assert o.size == (1280, 800) and st.window == (1280, 800)


def test_store_commands_autosave_after_a_quiet_moment_and_round_trip(tmp_path):
    st, clock = store(tmp_path, program_size=(1280, 720))
    st.attach_output(None, (1280, 800))
    assert st.command({"cmd": "surf", "op": "add"}) and st.command({"cmd": "surf", "op": "set", "id": 1, "feather": 12})
    assert st.command({"cmd": "surf", "op": "blend", "edge": "right", "width": 200, "lift": 0.05})
    st.tick()
    assert not (tmp_path / "mapping.json").exists() and st.saved_state() == "pending"
    clock[0] += 2.0
    st.tick()
    raw = json.loads((tmp_path / "mapping.json").read_text())
    assert raw["version"] == 1 and len(raw["outputs"]) == 1 and raw["outputs"][0]["size"] == [1280, 800]
    assert raw["outputs"][0]["surfaces"][0]["feather"] == 12 and raw["outputs"][0]["blend"]["right"]["width"] == 200
    assert "grid" not in json.dumps(raw), "aids are runtime only"
    assert st.saved_state() == "saved" and not list(tmp_path.glob("*.tmp"))
    back, _ = store(tmp_path, program_size=(1280, 720))
    assert back.status == "loaded" and back.file_dict() == st.file_dict()
    assert back.output().set.frame_aspect == pytest.approx(16 / 9)


def test_store_blend_width_is_clamped_to_half_the_output(tmp_path):
    st, _ = store(tmp_path)
    st.attach_output(None, (1000, 600))
    st.command({"cmd": "surf", "op": "blend", "edge": "top", "width": 4000})
    st.command({"cmd": "surf", "op": "blend", "edge": "left", "width": 4000})
    b = st.output().blend
    assert b["top"]["width"] == 300 and b["left"]["width"] == 500
    assert not st.command({"cmd": "surf", "op": "blend", "edge": "left", "width": 4000}), "no change, no edit"


def test_store_refusals_are_errors_and_select_aids_do_not_mark_the_file(tmp_path):
    st, _ = store(tmp_path)
    for bad in ({"cmd": "surf", "op": "remove", "id": 5}, {"cmd": "surf", "op": "undo"}, {"cmd": "surf", "op": "nope"},
                {"cmd": "surf", "op": "grid", "on": True, "output": 3}):
        with pytest.raises(ValueError):
            st.command(bad)
    st.command({"cmd": "surf", "op": "add"})
    with pytest.raises(ValueError, match="fold"):
        st.command({"cmd": "surf", "op": "corners", "id": 1, "pts": [[10, 10], [500, 20], [20, 310], [480, 300]]})
    gen = st._edit_gen
    rev = st.revision
    assert st.command({"cmd": "surf", "op": "grid", "on": True}) and st.aids["grid"]
    assert st.command({"cmd": "surf", "op": "outline", "on": True, "surface_grid": True})
    assert st.command({"cmd": "surf", "op": "pattern", "kind": "white"}) and st.aids["pattern"] == "white"
    assert not st.command({"cmd": "surf", "op": "grid", "on": True})
    assert st._edit_gen == gen and st.revision == rev + 3, "aids change the revision, not the file"


def test_store_failed_writes_are_retried_with_backoff_and_flushed(tmp_path, monkeypatch):
    fail, calls = [True], []
    real = O._atomic_write

    def write(path, text):
        calls.append(1)
        return False if fail[0] else real(path, text)
    monkeypatch.setattr(O, "_atomic_write", write)
    st, clock = store(tmp_path)
    st.command({"cmd": "surf", "op": "add"})
    clock[0] += 1.6
    st.tick()
    st.tick()                                                           # the result of the write is collected here
    assert len(calls) == 1 and st.save_failed and st.saved_state() == "failed" and st.packet()["saved"] == "failed"
    waits = []
    for _ in range(6):
        n, t0 = len(calls), clock[0]
        while len(calls) == n:
            clock[0] += 0.1
            st.tick()
        st.tick()
        waits.append(round(clock[0] - t0, 1))
    assert waits == sorted(waits) and waits[-1] == pytest.approx(O.RETRY_MAX_S, abs=0.3)
    assert st.flush(tries=2) is False
    fail[0] = False
    assert st.flush() is True and json.loads((tmp_path / "mapping.json").read_text())["outputs"][0]["surfaces"]


@pytest.mark.parametrize("junk", ["{not json", "[]", '{"outputs": 5}', '{"version": 99, "outputs": []}',
                                  '{"outputs": ["x"]}'])
def test_corrupt_file_is_moved_aside_and_mapping_starts_empty(tmp_path, junk):
    (tmp_path / "mapping.json").write_text(junk)
    lines = []
    st = O.MappingStore(tmp_path / "mapping.json", log=lines.append)
    assert st.status == "quarantined" and st.output().set.surfaces == [] and lines
    bad = list(tmp_path.glob("mapping.json.*.bad"))
    assert len(bad) == 1 and bad[0].read_text() == junk and not (tmp_path / "mapping.json").exists()


def test_unreadable_file_is_left_alone_and_saving_is_off(tmp_path, monkeypatch):
    f = tmp_path / "mapping.json"
    f.write_text('{"version": 1, "outputs": []}')
    real = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (_ for _ in ()).throw(PermissionError("locked"))
                        if self.name == "mapping.json" else real(self, *a, **k))
    st = O.MappingStore(f)
    assert st.status == "unreadable" and not st.can_save and st.saved_state() == "off"
    st.command({"cmd": "surf", "op": "add"})
    assert st.flush() is True
    monkeypatch.undo()
    assert f.read_text() == '{"version": 1, "outputs": []}'


def test_a_lossy_load_keeps_a_copy_before_the_first_save(tmp_path):
    good = one()
    raw = {"version": 1, "outputs": [{"name": "main", "size": [1280, 800], "surfaces": good.to_dict()["surfaces"]
                                      + [{"corners": [[0, 0], [1, 1]]}]}]}
    f = tmp_path / "mapping.json"
    f.write_text(json.dumps(raw))
    st = O.MappingStore(f)
    assert len(st.output().set.surfaces) == 1 and st.backup_first
    st.command({"cmd": "surf", "op": "add"})
    assert st.flush() and len(list(tmp_path.glob("mapping.json.*.bak"))) == 1


def test_attach_picks_the_output_for_the_display_and_keeps_a_mapped_outputs_pixel_space(tmp_path):
    a, b = O.Output("left", "BenQ A", (1280, 800)), O.Output("right", "BenQ B", (1920, 1080))
    b.set.apply(cmd("add"))
    f = tmp_path / "mapping.json"
    f.write_text(json.dumps({"version": 1, "outputs": [a.to_dict(), b.to_dict()]}))
    st = O.MappingStore(f)
    assert st.attach_output("BenQ B", (1280, 720)) is st.outputs[1] and st.active == 1
    assert st.output().size == (1920, 1080), "surfaces keep their own pixel space"
    assert st.attach_output("nope", (1024, 768)) is st.outputs[0] and st.outputs[0].size == (1024, 768)
    assert st.packet()["outputs"] == [dict(name="left", size=[1024, 768], surfaces=0, blend=False),
                                      dict(name="right", size=[1920, 1080], surfaces=1, blend=False)]


def test_live_key_and_editor_json(tmp_path):
    st, clock = store(tmp_path, program_size=(1280, 720))
    st.attach_output(None, (1280, 800))
    p = st.packet()
    assert set(p) >= {"revision", "selected", "grid", "pattern", "outputs"} and p["selected"] is None
    st.command({"cmd": "surf", "op": "add"})
    st.command({"cmd": "surf", "op": "mask_add", "id": 1})
    clock[0] += 1.0
    st.tick()
    rev, text = st.api()
    d = json.loads(text)
    assert rev == st.revision == d["revision"] and d["program"] == [1280, 720] and d["window"] == [1280, 800]
    o = d["outputs"][0]
    assert o["surfaces"][0]["shape"] == "poly" and len(o["surfaces"][0]["mask"]) == 5 and o["sel"] == 1
    assert set(o["blend"]) == set(S.EDGES) and o["undo"] == 2 and "1" in o["geometry"]
    assert d["limits"]["brightness"] == [0.0, 1.0] and d["limits"]["patterns"] == ["none", "black", "white"]
    assert st.packet()["selected"] == 1 and st.packet()["outputs"][0]["surfaces"] == 1
    big, _ = store(tmp_path / "b")
    for _ in range(S.MAX_SURFACES):
        big.command({"cmd": "surf", "op": "add"})
    assert len(json.dumps(big.packet())) < 600, "the live key stays small whatever the surface count"


def test_the_editor_json_is_published_at_most_ten_times_a_second(tmp_path):
    st, clock = store(tmp_path)
    st.command({"cmd": "surf", "op": "add"})
    st.tick()
    first = st.api()[0]
    for k in range(5):
        st.command({"cmd": "surf", "op": "nudge", "id": 1, "i": 0, "dx": 1, "dy": 0, "g": "d"})
        clock[0] += 0.01
        st.tick()
    assert st.api()[0] == first
    clock[0] += 0.2
    st.tick()
    assert st.api()[0] == st.revision


# ------------------------------------------------------------------ limiter weights

def test_one_full_frame_surface_gives_even_weights():
    w = C.cell_weights(one(), (1280, 720))
    assert w.shape == (fl.CELLS,) and abs(w.sum() - 1.0) < 1e-9
    assert w.max() < 2.5 / fl.CELLS and w.min() > 0.4 / fl.CELLS


def test_a_magnified_corner_gets_all_the_weight():
    st = one()
    st.apply(cmd("set", id=1, src="rect", rect=[0.0, 0.0, 0.1, 0.1]))   # the top-left 10 % x 10 % fills the wall
    w = C.cell_weights(st, (1280, 720))
    assert abs(w.sum() - 1.0) < 1e-9
    top_rows = w.reshape(fl.GRID[1], fl.GRID[0])[fl.GRID[1] - 2:, :4]   # GL rows: the top of the picture is the last row
    assert top_rows.sum() > 0.99


def test_surfaces_that_do_not_show_the_picture_weigh_nothing():
    st = three_faces()
    for i in (1, 2, 3):
        st.apply(cmd("set", id=i, content=("solid", "glow", "black")[i - 1]))
    assert C.cell_weights(st).sum() == 0.0
    assert C.cell_weights(S.SurfaceSet()).sum() == 0.0


def test_the_limiter_engages_on_a_small_flash_that_mapping_magnifies():
    """10 % of the program flashes (under the 25 % area rule); mapped to fill the wall it must engage."""
    cells = np.zeros(fl.CELLS, bool)
    grid = cells.reshape(fl.GRID[1], fl.GRID[0])
    grid[:, :3] = True                                                  # the left 3 of 32 columns: about 9 %
    st = one()
    st.apply(cmd("set", id=1, src="rect", rect=[0.0, 0.0, 0.09, 1.0]))
    for weights, want in ((None, False), (C.cell_weights(st, (1280, 720)), True)):
        lg = fl.LimiterLogic()
        lg.weights = weights
        for i in range(120):
            t = i / 60
            on = math.floor(t * 20) % 2 == 0
            lg.push(t, np.where(cells, 1.0 if on else 0.0, 0.0), np.zeros(fl.CELLS))
            lg.step(1 / 60)
        assert bool(lg.engaged) is want


def test_weights_never_make_the_limiter_engage_later():
    """The real limiter, fed the same flashing cells with and without random weights (1-D and one row per output): with
    weights it is engaged at least whenever it is engaged without them, frame by frame."""
    rng = np.random.default_rng(3)
    for trial in range(12):
        cells = rng.random(fl.CELLS) < rng.uniform(0.05, 0.5)
        w = rng.random(fl.CELLS) * rng.uniform(0.0, 0.004)
        if trial % 2:
            w = np.stack([w, rng.random(fl.CELLS) * rng.uniform(0.0, 0.004)])
        plain, weighted = fl.LimiterLogic(), fl.LimiterLogic()
        weighted.weights = w
        for i in range(90):
            t = i / 60
            on = math.floor(t * 20) % 2 == 0
            lum = np.where(cells, 1.0 if on else 0.0, 0.0)
            for lg in (plain, weighted):
                lg.push(t, lum, np.zeros(fl.CELLS))
            assert weighted.engaged or not plain.engaged, (trial, i)


# ------------------------------------------------------------------ engine, server, assistant

def test_engine_applies_surf_commands_saves_mapping_json_and_publishes(tmp_path):
    from stage.engine import Engine
    lib = tmp_path / "lib"
    (lib / "clips").mkdir(parents=True)
    clock = [10.0]
    eng = Engine(lib, tmp_path / "state", now=lambda: clock[0])
    try:
        assert eng.live()["mapping"]["outputs"][0]["surfaces"] == 0
        eng.submit({"cmd": "surf", "op": "add"})
        eng.submit({"cmd": "surf", "op": "grid", "on": True})
        eng.submit({"cmd": "surf", "op": "remove", "id": 99})
        eng.submit({"cmd": "surf", "op": "bogus"})
        clock[0] += 0.016
        eng.frame(0.016)
        live = eng.live()
        assert live["mapping"]["outputs"][0]["surfaces"] == 1 and live["mapping"]["grid"] is True
        errs = [e for e in live["errors"] if e["cmd"] == "surf"]
        assert len(errs) == 2 and any("no surface 99" in e["error"] for e in errs)
        rev, text = eng.mapping_api()
        assert json.loads(text)["outputs"][0]["surfaces"][0]["id"] == 1
        sr = eng.structure()[0]
        eng.submit({"cmd": "surf", "op": "nudge", "id": 1, "i": 0, "dx": 3, "dy": 0})
        clock[0] += 0.016
        eng.frame(0.016)
        assert not (tmp_path / "state" / "mapping.json").exists(), "not while the operator is still editing"
        clock[0] += 2.0
        eng.frame(0.016)
        eng.flush()
        assert eng.structure()[0] == sr, "mapping is not part of the show structure"
        raw = json.loads((tmp_path / "state" / "mapping.json").read_text())
        assert raw["outputs"][0]["surfaces"][0]["corners"][0][0] == pytest.approx(0.30 * 1280 + 3)
        assert "surf" not in (tmp_path / "state" / "autosave.json").read_text() if (tmp_path / "state" / "autosave.json").exists() else True
    finally:
        eng.close()
    eng2 = Engine(lib, tmp_path / "state", now=lambda: clock[0])
    try:
        assert eng2.live()["mapping"]["outputs"][0]["surfaces"] == 1, "loaded at start"
    finally:
        eng2.close()


def test_engine_flushes_unsaved_mapping_on_close(tmp_path):
    from stage.engine import Engine
    lib = tmp_path / "lib"
    (lib / "clips").mkdir(parents=True)
    eng = Engine(lib, tmp_path / "state")
    eng.submit({"cmd": "surf", "op": "add"})
    eng.frame(0.016)
    eng.close()
    assert json.loads((tmp_path / "state" / "mapping.json").read_text())["outputs"][0]["surfaces"]


def test_the_assistant_may_not_send_surf_commands():
    from stage import assistant as sa
    assert "surf" in sa.COMMANDS and sa.COMMANDS["surf"]["allow"] is False
    assert "surf" not in sa.allowed_commands()
    assert "surf" in sa.handlers()


def test_server_route_answers_the_editor_json_and_unchanged(tmp_path):
    from stage.server import StageServer

    class Eng:
        state_dir = tmp_path

        def mapping_api(self):
            return 7, json.dumps({"revision": 7, "outputs": []})

    srv = StageServer(Eng(), None, ROOT / "stage" / "panel", port=0)
    route = srv.routes()["/api/mapping"]
    assert route[0] == "GET"
    st, ctype, data, _ = route[1](None, {}, b"")
    assert st == 200 and json.loads(data)["revision"] == 7
    st, _, data, _ = route[1](None, {"rev": ["7"]}, b"")
    assert json.loads(data) == {"unchanged": True}
    st, _, data, _ = route[1](None, {"rev": ["6"]}, b"")
    assert json.loads(data)["revision"] == 7
    with pytest.raises(Exception):
        route[1](None, {"rev": ["x"]}, b"")


# ------------------------------------------------------------------ app wiring

def test_program_size_argument():
    from stage import app
    assert app.parse_args([]).program_size == "1280x720"
    assert app._size(app.parse_args(["--program-size", "1920x1080"]).program_size) == (1920, 1080)


def test_the_pipeline_renders_through_the_mapping_once_attached():
    from stage import app

    class Screen:
        def use(self):
            pass

    class Ctx:
        screen = Screen()
        viewport = None

    calls = []

    class Store:
        def attach_output(self, display, size):
            calls.append(("attach", display, size))

    class MO:
        store = Store()

        def render(self, comp, plan, target, fw, fh, dt):
            calls.append(("render", target, fw, fh))
            return "direct"

    class Comp:
        def render(self, plan, target, dt=None):
            calls.append(("comp", target))

    p = app.GlfwPipeline.__new__(app.GlfwPipeline)
    p.ctx, p.comp = Ctx(), Comp()
    p.render({}, 640, 400, 1 / 60)                                     # not attached: exactly the old calls
    assert calls == [("comp", None)]
    calls.clear()
    p.mapping, p.mapping_display = MO(), "BenQ"
    p.render({}, 1280, 800, 1 / 60)
    assert calls == [("attach", "BenQ", (1280, 800)), ("render", Ctx.screen, 1280, 800)]


def test_the_room_look_dresses_everything_and_every_surface_gets_its_own_back():
    st = S.SurfaceSet((1920, 1080))
    for _ in range(4):
        st.apply(cmd("add"))
    a, b, c, d = (s["id"] for s in st.surfaces)
    looks = lambda q=st: [s.get("look", "auto") for s in q.surfaces]
    st.apply(cmd("set", id=b, look="film"))
    st.apply(cmd("set", id=c, look="eyes"))
    assert not st.apply(cmd("dress", on=False)), "nothing to give back"
    assert st.apply(cmd("dress", on=True)) and looks() == ["auto"] * 4
    assert not st.apply(cmd("dress", on=True)), "a second press changes nothing, and forgets nothing"
    again = S.SurfaceSet.from_dict(st.to_dict())                             # saved and read again
    assert looks(again) == ["auto"] * 4 and again.apply(cmd("dress", on=False)) and looks(again) == ["auto", "film", "eyes", "auto"]
    assert st.undo() and looks() == ["auto", "film", "eyes", "auto"] and st.redo()
    st.apply(cmd("set", id=b, look="lines"))                                 # chosen by hand meanwhile: that counts
    assert st.apply(cmd("dress", on=False)) and looks() == ["auto", "lines", "eyes", "auto"]
    assert not any("look_own" in s for s in st.surfaces)
    for bad in ({}, dict(on=1), dict(on="yes")):
        with pytest.raises(ValueError):
            cmd("dress", **bad)
