"""Curved (grid) surfaces, stage.mapping.warp: the model, the `surf` commands, saving, the limiter's weights. No GL."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage.mapping import coverage as C  # noqa: E402
from stage.mapping import objects as OB  # noqa: E402
from stage.mapping import outputs as O  # noqa: E402
from stage.mapping import surfaces as S  # noqa: E402
from stage.mapping import warp as W  # noqa: E402

QUAD = [[200.0, 120.0], [900.0, 60.0], [1000.0, 700.0], [150.0, 640.0]]


def cmd(op, **kw):
    return S.validate_cmd(dict(kw, cmd="surf", op=op))


def one(corners=None):
    return S.SurfaceSet((1280, 800), [S.new_surface(1, (1280, 800), corners=corners)])


def grid(st, **kw):
    assert st.apply(cmd("warp", id=1, mode="grid", **kw))
    return st.get(1)["warp"]


def pos(st, i, j):
    return W.point_px(st.get(1), i, j)


def near(a, b, tol=1e-3):
    return np.abs(np.array(a, float) - np.array(b, float)).max() <= tol


# ------------------------------------------------------------------ the default is untouched

def test_a_surface_has_no_warp_until_asked_and_old_files_load_and_save_unchanged(tmp_path):
    assert "warp" not in S.new_surface(1)
    old = dict(version=1, outputs=[O.Output(size=(1280, 800), surfaces=one(QUAD)).to_dict()])
    p = tmp_path / "mapping.json"
    p.write_text(json.dumps(old))
    st = O.MappingStore(p)
    assert st.status == "loaded" and not st.backup_first
    assert st.file_dict() == old


def test_corners_mode_keeps_the_grid_for_later_and_renders_as_corners():
    st = one(QUAD)
    grid(st, cols=4, rows=4)
    st.apply(cmd("warp_shape", id=1, shape="dome", amount=0.7))
    pts = st.get(1)["warp"]["pts"]
    assert "warp" in st.render_items(1280, 800)[0]
    assert st.apply(cmd("warp", id=1, mode="corners"))
    assert not W.active(st.get(1)) and st.render_items(1280, 800) == one(QUAD).render_items(1280, 800)
    st.apply(cmd("warp", id=1, mode="grid"))
    assert W.active(st.get(1)) and st.get(1)["warp"]["pts"] == pts


# ------------------------------------------------------------------ the curve

@pytest.mark.parametrize("curve", W.CURVES)
@pytest.mark.parametrize("n", [1, 2, 3, 7, 16])
def test_the_curve_passes_through_every_point_and_leaves_a_straight_grid_straight(curve, n):
    B = W.basis(n, np.arange(n + 1) / n, curve)
    assert np.allclose(B, np.eye(n + 1))
    t = np.linspace(0, 1, 50)
    assert np.allclose(W.basis(n, t, curve) @ (np.arange(n + 1) / n), t)


def test_smooth_has_no_kink_at_a_grid_line_and_straight_has():
    p = np.array([0, 0.2, 0.0, 0.3, 0.0])

    def jump(curve):
        e = 1e-5
        a, m, b = (W.basis(4, np.array([0.5 + d]), curve) @ p for d in (-e, 0, e))
        return abs((b - m) - (m - a))[0] / e
    assert jump("smooth") < 0.01 < 1.0 < jump("straight")


def test_three_points_make_a_true_parabola():
    t = np.linspace(0, 1, 33)
    assert np.allclose(W.basis(2, t, "smooth") @ np.array([0, 1.0, 0]), 4 * t * (1 - t))


@pytest.mark.parametrize("kind", ["column", "dome", "arch", "wave"])
@pytest.mark.parametrize("new", [(6, 5), (12, 12), (16, 9)])
def test_changing_the_density_keeps_the_shape(kind, new):
    st = one(QUAD)
    st.apply(cmd("warp_shape", id=1, shape=kind, amount=0.8))
    before = W.dense(st.get(1)["warp"], 65)
    assert st.apply(cmd("warp", id=1, cols=new[0], rows=new[1]))
    w = st.get(1)["warp"]
    assert (w["cols"], w["rows"]) == new and len(w["pts"]) == (new[0] + 1) * (new[1] + 1)
    # six cells across a full wave is coarse: a little more is lost there
    assert np.abs(W.dense(w, 65) - before).max() < (0.025 if kind == "wave" else 0.012)
    assert w["pts"][0] == (0.0, 0.0) and w["pts"][-1] == (1.0, 1.0)


def test_a_flat_grid_stays_flat_at_any_density():
    st = one()
    grid(st, cols=3, rows=2)
    st.apply(cmd("warp", id=1, cols=16, rows=16))
    assert np.allclose(st.get(1)["warp"]["pts"], W.flat(16, 16), atol=1e-6)


# ------------------------------------------------------------------ relative to the corners

def test_points_sit_on_the_quad_and_a_moved_corner_carries_the_curve():
    st = one(QUAD)
    grid(st, cols=4, rows=4)
    H = S.homography(W.UNIT, QUAD)
    assert near(pos(st, 1, 3), S.apply_h(H, (0.25, 0.75)))
    st.apply(cmd("warp_points", id=1, pts=[[2, 2, 600, 300]]))
    assert near(pos(st, 2, 2), (600, 300))
    u = st.get(1)["warp"]["pts"]
    p = pos(st, 2, 2)
    assert st.apply(cmd("move_corner", id=1, i=2, x=1100, y=760))
    assert st.get(1)["warp"]["pts"] == u and not near(pos(st, 2, 2), p, 1)
    st.apply(cmd("shift", id=1, dx=10, dy=-5))
    assert st.get(1)["warp"]["pts"] == u


def test_grid_corner_points_are_the_surface_corners():
    st = one(QUAD)
    grid(st, cols=2, rows=2)
    assert st.apply(cmd("warp_points", id=1, pts=[[2, 0, 950, 40]]))
    assert near(st.get(1)["corners"][1], (950, 40)) and st.get(1)["warp"]["pts"][2] == (1.0, 0.0)


def test_nudging_everything_moves_the_surface_rigidly():
    st = one(QUAD)
    grid(st, cols=3, rows=3)
    st.apply(cmd("warp_shape", id=1, shape="arch", amount=0.5))
    c, r = st.get(1)["warp"]["cols"], st.get(1)["warp"]["rows"]
    every = [[i, j] for j in range(r + 1) for i in range(c + 1)]
    before = [pos(st, i, j) for i, j in every]
    assert st.apply(cmd("warp_nudge", id=1, sel=every, dx=7, dy=-3))
    assert near([pos(st, i, j) for i, j in every], np.array(before) + (7, -3), 0.01)


def test_points_may_leave_the_frame_up_to_the_overscan():
    st = one()
    grid(st, cols=2, rows=2)
    st.apply(cmd("warp_points", id=1, pts=[[1, 0, 640, -5000]]))
    assert near(pos(st, 1, 0), (640, -400))
    assert not st.apply(cmd("shift", id=1, dx=0, dy=-10)), "the whole surface moves, or nothing"


def test_a_corner_move_that_throws_the_grid_out_is_refused():
    st = one([[500, 300], [700, 300], [700, 500], [500, 500]])
    grid(st, cols=2, rows=2)
    st.apply(cmd("warp_points", id=1, pts=[[1, 0, 600, -390]]))
    before = st.to_dict()
    assert not st.apply(cmd("corners", id=1, pts=[[0, 0], [1280, 0], [1280, 800], [0, 800]]))
    assert st.to_dict() == before


# ------------------------------------------------------------------ editing

def test_symmetry_mirrors_edits_and_keeps_the_axis():
    st = one()
    grid(st, cols=4, rows=4)
    st.apply(cmd("warp_nudge", id=1, sel=[[1, 1]], dx=32, dy=-16, sym="lr"))
    assert near(pos(st, 1, 1), (352, 184)) and near(pos(st, 3, 1), (928, 184)) and near(pos(st, 1, 3), (320, 600))
    st.apply(cmd("warp_nudge", id=1, sel=[[2, 1]], dx=50, dy=10, sym="lr"))
    assert near(pos(st, 2, 1), (640, 210))
    st.apply(cmd("warp_reset", id=1))
    st.apply(cmd("warp_nudge", id=1, sel=[[1, 1]], dx=32, dy=-16, sym="both"))
    assert near(pos(st, 3, 3), (928, 616)) and near(pos(st, 1, 3), (352, 616))


def test_reset_a_point_a_row_a_column_and_all():
    st = one()
    grid(st, cols=4, rows=4)

    def bend():
        st.apply(cmd("warp_nudge", id=1, sel=[[1, 1], [2, 1], [1, 2]], dx=20, dy=20))

    def moved():
        return {(k % 5, k // 5) for k, (p, q) in enumerate(zip(st.get(1)["warp"]["pts"], W.flat(4, 4))) if not near(p, q, 1e-8)}
    bend()
    st.apply(cmd("warp_reset", id=1, sel=[[1, 1]]))
    assert moved() == {(2, 1), (1, 2)}
    bend()
    st.apply(cmd("warp_reset", id=1, row=1))
    assert moved() == {(1, 2)}
    bend()
    st.apply(cmd("warp_reset", id=1, col=1))
    assert moved() == {(2, 1)}
    assert st.apply(cmd("warp_reset", id=1)) and moved() == set()


def test_a_drag_is_one_undo_step_and_undo_brings_the_grid_back():
    st = one()
    grid(st, cols=4, rows=4)
    n = len(st._undo)
    for k in range(5):
        st.apply(cmd("warp_points", id=1, pts=[[1, 1, 330 + k, 200]], g="drag"))
    assert len(st._undo) == n + 1
    st.undo()
    assert near(pos(st, 1, 1), (320, 200))
    st.undo()
    assert "warp" not in st.get(1)
    st.redo()
    st.redo()
    assert near(pos(st, 1, 1), (334, 200))


@pytest.mark.parametrize("kind", W.SHAPES)
@pytest.mark.parametrize("amount", [-1.0, -0.4, 0.0, 0.5, 1.0])
def test_starting_shapes_never_fold(kind, amount):
    st = one(QUAD)
    assert st.apply(cmd("warp_shape", id=1, shape=kind, amount=amount))
    w = st.get(1)["warp"]
    assert W.folded(w) == [] and not W.outline_crosses(w)
    is_flat = near(w["pts"], W.flat(w["cols"], w["rows"]), 1e-8)
    assert is_flat == (kind == "flat" or amount == 0)


def test_the_shape_is_remembered_until_a_point_is_moved():
    st = one()
    st.apply(cmd("warp_shape", id=1, shape="column", amount=0.5))
    assert st.get(1)["warp"]["shape"] == dict(kind="column", amount=0.5)
    st.apply(cmd("warp_nudge", id=1, sel=[[1, 1]], dx=1, dy=0))
    assert st.get(1)["warp"]["shape"] is None


def test_folded_and_crossing_grids_are_found():
    st = one()
    w = grid(st, cols=4, rows=4)
    assert W.folded(w) == []
    st.apply(cmd("warp_points", id=1, pts=[[1, 1, 800, 200]]))
    bad = W.folded(st.get(1)["warp"])
    assert [1, 1] in bad and [3, 3] not in bad
    assert st.describe_all()[1]["folded"] == bad
    # nothing folds locally, but the two ends of a strip lie over each other
    ring = [(0.5 + (0.3 + 0.2 * j) * np.cos(a), 0.5 + (0.3 + 0.2 * j) * np.sin(a)) for j in (1, 0) for a in np.linspace(0, 6.8, 17)]
    assert W.outline_crosses(dict(cols=16, rows=1, curve="smooth", pts=W.Points(ring)))
    assert not W.outline_crosses(w)


# ------------------------------------------------------------------ validation and files

@pytest.mark.parametrize("bad", [
    dict(op="warp", id=1), dict(op="warp", id=1, mode="mesh"), dict(op="warp", id=1, cols=0), dict(op="warp", id=1, cols=17),
    dict(op="warp", id=1, curve="nurbs"), dict(op="warp_points", id=1, pts=[]), dict(op="warp_points", id=1, pts=[[0, 0, 1]]),
    dict(op="warp_points", id=1, pts=[[0, 0, float("nan"), 1]]), dict(op="warp_points", id=1, pts=[[17, 0, 1, 1]]),
    dict(op="warp_nudge", id=1, sel=[[0, 0]], dx=1), dict(op="warp_nudge", id=1, sel=[[0, 0]], dx=1, dy=1, sym="x"),
    dict(op="warp_reset", id=1, row=99), dict(op="warp_shape", id=1, shape="ball"), dict(op="warp_shape", id=1, shape="dome", amount="x")])
def test_malformed_warp_commands_are_refused(bad):
    with pytest.raises(ValueError):
        S.validate_cmd(dict(bad, cmd="surf"))


def test_points_outside_the_grid_are_an_error_with_words():
    st = O.MappingStore(None)
    st.command(dict(cmd="surf", op="add"))
    with pytest.raises(ValueError, match="grid"):
        st.command(dict(cmd="surf", op="warp_points", id=1, pts=[[1, 1, 5, 5]]))
    st.command(dict(cmd="surf", op="warp", id=1, mode="grid", cols=2, rows=2))
    with pytest.raises(ValueError, match="grid has"):
        st.command(dict(cmd="surf", op="warp_points", id=1, pts=[[5, 1, 5, 5]]))
    with pytest.raises(ValueError, match="grid has"):
        st.command(dict(cmd="surf", op="warp_nudge", id=1, sel=[[5, 1]], dx=1, dy=1))
    assert st.command(dict(cmd="surf", op="warp_reset", id=1)) is False, "nothing to do is no error"


def test_a_grid_survives_the_file_and_a_broken_one_leaves_the_surface(tmp_path):
    p = tmp_path / "mapping.json"
    st = O.MappingStore(p, now=lambda: 0.0)
    st.command(dict(cmd="surf", op="add"))
    st.command(dict(cmd="surf", op="warp_shape", id=1, shape="wave", amount=0.6))
    st.command(dict(cmd="surf", op="warp", id=1, curve="straight"))
    assert st.flush()
    again = O.MappingStore(p)
    assert again.output().set.surfaces == st.output().set.surfaces and not again.backup_first
    raw = json.loads(p.read_text())
    raw["outputs"][0]["surfaces"][0]["warp"]["pts"].pop()
    p.write_text(json.dumps(raw))
    broken = O.MappingStore(p)
    assert len(broken.output().set.surfaces) == 1 and "warp" not in broken.output().set.surfaces[0]
    assert broken.backup_first, "the file is copied aside before it is overwritten"


def test_replace_dup_and_reset():
    st = one(QUAD)
    st.apply(cmd("warp_shape", id=1, shape="dome", amount=0.5))
    st.apply(cmd("dup", id=1))
    assert st.get(2)["warp"] == st.get(1)["warp"]
    assert st.apply(cmd("replace", surfaces=json.loads(json.dumps(st.to_dict()["surfaces"][:1]))))
    assert W.active(st.get(1))
    st.apply(cmd("reset", id=1))
    assert "warp" not in st.get(1)


def test_at_most_so_many_grids_per_output():
    st = O.MappingStore(None)
    for k in range(W.MAX_WARPED + 1):
        st.command(dict(cmd="surf", op="add"))
        if k < W.MAX_WARPED:
            st.command(dict(cmd="surf", op="warp", id=k + 1, mode="grid"))
    with pytest.raises(ValueError, match="at most"):
        st.command(dict(cmd="surf", op="warp", id=W.MAX_WARPED + 1, mode="grid"))
    with pytest.raises(ValueError, match="at most"):
        st.command(dict(cmd="surf", op="dup", id=1))


# ------------------------------------------------------------------ the rest of mapping

def test_pick_follows_the_curved_outline_and_picture():
    st = one([[300, 300], [900, 300], [900, 700], [300, 700]])
    grid(st, cols=2, rows=2)
    st.apply(cmd("warp_points", id=1, pts=[[1, 0, 600, 200]]))
    s, uv = st.pick(600, 215)
    assert s["id"] == 1 and near(uv, (0.5, 0.0), 0.08)
    assert st.pick(320, 215) is None


def test_limiter_weights_of_a_flat_grid_equal_the_quad_and_follow_the_warp():
    st = one(QUAD)
    a, k = C.cell_weights(st), C.weights_key(st)
    grid(st, cols=4, rows=4)
    assert C.weights_key(st) != k
    b = C.cell_weights(st)
    assert abs(a.sum() - b.sum()) < 0.02 and np.abs(a - b).max() < 0.0015
    st.apply(cmd("warp_nudge", id=1, sel=[[1, 1], [1, 2], [1, 3]], dx=120, dy=0))
    assert np.abs(C.cell_weights(st) - b).max() > 0.0005


def test_a_warped_full_frame_surface_is_not_exact_for_a_calibrated_object():
    st = O.MappingStore(None)
    st.attach_output(None, (1280, 800))
    st.command(dict(cmd="surf", op="add"))
    st.command(dict(cmd="surf", op="reset", id=1))
    assert OB.exactness(st, 0, (1280, 800))[0]
    st.command(dict(cmd="surf", op="warp_shape", id=1, shape="dome", amount=0.5))
    assert not OB.exactness(st, 0, (1280, 800))[0]


# ------------------------------------------------------------------ what it is for: a pillar seen from the side

def test_a_grid_makes_the_picture_straight_on_a_pillar_for_a_viewer_elsewhere():
    from tools import warp_sim as sim
    room = sim.Room()
    st = sim.store()
    sim.pin(room, st)
    corners = sim.errors(room, st.output().set.get(1))
    by_n = {}
    for n in (4, 8, 16):
        sim.fit(room, st, n, n)
        by_n[n] = sim.errors(room, st.output().set.get(1))
    print("\n  viewer's pixels (median, worst): corners", corners, by_n)
    assert corners[1] > 10, "four corners alone are visibly wrong"
    assert by_n[8][1] < 0.5 and by_n[16][1] < 0.1
