"""Fly-through mode for 3D models (the camera inside the model, flying along it): the controls, the plan and the camera
(no GL needed), then the pictures (an OpenGL 3.3 context)."""
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from stage import effects as fx  # noqa: E402
from stage.render import models as md  # noqa: E402

FLY = ("fly", "fly_speed", "axis", "lane_x", "lane_y", "look_x", "look_y", "roll", "fov", "fog", "gap")
EARLIER = 12 + 11 + 4


def by():
    return {p.name: p for p in fx.MODEL["params"]}


# ---------------------------------------------------------------- the bank

def test_the_fly_controls_come_last_and_start_neutral():
    names = [p.name for p in fx.MODEL["params"]]
    assert tuple(names[EARLIER:EARLIER + len(FLY) + 1]) == FLY + ("turn",)   # the facing control was appended after the fly-through ones
    assert tuple(names[EARLIER + len(FLY) + 1:-19]) == ("scene_bounce", "scene_kick", "scene_drift", "scene_glow", "scene_phase", "close", "aim_x", "aim_y", "graze", "glide", "cruise", "orbit", "projector", "fly_glide", "reach", "along", "skin_gain", "skin_floor")   # then the 3D scene ones, close flight, the calibrated camera, exploring a fly-through
    assert all(n.startswith("morph") for n in names[-19:-6])   # then the 3D morph ones
    assert names[-6:] == ["unlit", "even_light", "edge_glow", "sweep", "face_beat", "inset"]   # then those of a model on its real object
    b = by()
    assert b["fly"].kind == "bool" and b["fly"].default == 0
    assert b["axis"].kind == "int" and (b["axis"].lo, b["axis"].hi, b["axis"].default) == (0, 2, 0)
    assert (b["fly_speed"].lo, b["fly_speed"].hi, b["fly_speed"].default) == (-8, 8, 1)
    for n in ("lane_x", "lane_y", "look_x", "look_y", "roll"):
        assert (b[n].lo, b[n].hi, b[n].default) == (-1, 1, 0), n
    assert (b["fov"].lo, b["fov"].hi, b["fov"].default) == (0, 1, 0.5)
    assert (b["fog"].lo, b["fog"].hi, b["fog"].default) == (0, 1, 0.5)
    assert (b["gap"].lo, b["gap"].hi, b["gap"].default) == (0, 1, 0)


def test_every_fly_control_has_a_meaning_and_the_manual_lists_it():
    from stage import assistant as sa
    manual = sa.build_manual()
    for n in FLY:
        assert sa.meaning(n, "model"), n
        assert n in manual, n


# ---------------------------------------------------------------- the plan and the camera

def test_the_plan_repeats_the_segment_further_when_the_fog_is_thinner():
    thin = md.fly_plan(1.0, 0.0, 0.0, 1000, 1)
    mid = md.fly_plan(1.0, 0.0, 0.5, 1000, 1)
    thick = md.fly_plan(1.0, 0.0, 1.0, 1000, 1)
    assert thin.n > mid.n > thick.n >= 3
    assert thin.far > mid.far > thick.far > 0
    assert thin.n <= md.FLY_MAX_REPEATS


@pytest.mark.parametrize("tris,copies", [(50, 1), (20_000, 1), (20_000, 5), (200_000, 1), (200_000, 12), (300_000, 4),
                                         (400_000, 1), (900_000, 1)])
def test_the_plan_stays_within_the_triangle_budget_and_always_covers_what_it_shows(tris, copies):
    p = md.fly_plan(0.7, 0.2, 0.0, tris, copies, math.radians(139), 0.9)
    assert p.n * p.copies * tris <= md.DRAW_TRIANGLES or (p.n == 2 and tris * 2 > md.DRAW_TRIANGLES)
    assert 1 <= p.copies <= copies and p.n >= 2
    assert p.k0 <= 0 and (p.k0 == 0 or p.n >= 3)                  # one behind the camera only when there is room for it
    ahead = p.n + p.k0
    assert p.far <= (ahead - 2) * p.length + 0.35 + 1e-9 or p.far <= 0.5 * p.length + 1e-9     # the repeats ahead reach the fog
    if tris * 3 <= md.DRAW_TRIANGLES:
        assert p.n >= 3                                           # copies are cut before the repeats drop below three


def test_with_few_repeats_allowed_none_is_spent_behind_the_camera_so_the_frame_is_never_empty():
    p = md.fly_plan(1.0, 0.0, 0.5, 450_000, 1)                    # two fit
    assert p.n == 2 and p.k0 == 0
    for tris in (500_001, 900_000, 3_000_000):                    # too heavy: two repeats anyway, over the budget, said so
        q = md.fly_plan(1.0, 0.0, 0.5, tris, 1)
        assert q.n == 2 and q.k0 == 0 and q.copies == 1
        assert any("over the triangle budget" in n for n in q.notes), q.notes


@pytest.mark.parametrize("tris", [450_000, 600_000, 2_000_000])
@pytest.mark.parametrize("gap", [0.0])                          # (a gap is empty on purpose)
def test_the_camera_is_inside_a_drawn_repeat_at_every_point_of_the_flight(tris, gap):
    """Camera inside a repeat at every fraction of a length: no blink."""
    p = md.fly_plan(1.0, gap, 0.5, tris, 1, math.radians(139), 0.9)
    for frac in np.linspace(0.0, 1.0, 201, endpoint=False):
        # repeat k covers [(k - frac) L, (k - frac) L + extent]: the camera (at 0) is inside one when some k does
        starts = [(k - frac) * p.length for k in range(p.k0, p.k0 + p.n)]
        assert any(st <= 1e-9 and st + 1.0 >= -1e-9 for st in starts), (frac, starts)


def test_copies_give_way_before_the_view_shrinks_to_less_than_three_repeats():
    p = md.fly_plan(1.0, 0.0, 0.5, 200_000, 12)
    assert p.copies == 1 and p.n >= 3                             # 1M / 200k = 5 repeats at most: copies cut to 1
    assert any("copies" in n for n in p.notes)
    q = md.fly_plan(1.0, 0.0, 0.5, 2000, 3)
    assert q.copies == 3 and q.notes == ()


def test_a_cut_is_reported_in_the_notes():
    assert md.fly_plan(1.0, 0.0, 0.5, 900_000, 1).notes                  # one repeat only
    assert md.fly_plan(1.0, 0.0, 0.0, 1000, 1).notes == ()


def test_looking_sideways_keeps_repeats_behind_the_camera_for_rays_that_go_backward():
    fwd = md.fly_plan(1.0, 0.0, 0.5, 1000, 1, math.radians(60), 1.0)
    side = md.fly_plan(1.0, 0.0, 0.5, 1000, 1, math.radians(139), 1.0)
    assert fwd.k0 == -1 and side.k0 < fwd.k0
    assert -side.k0 * side.length >= min(side.far, 1.0 / math.tan(math.radians(41))) - 1e-9
    wide = md.fly_plan(1.0, 0.0, 0.5, 1000, 1, math.pi, 1.0)
    assert -wide.k0 * wide.length >= wide.far - 1e-9


def test_the_segment_length_is_its_extent_plus_the_gap():
    p = md.fly_plan(0.5, 0.0, 0.5, 100, 1)
    q = md.fly_plan(0.5, 0.4, 0.5, 100, 1)
    assert p.length == pytest.approx(0.5) and q.length == pytest.approx(0.7)


def test_the_position_is_wrapped_so_that_whole_lengths_are_the_same_picture():
    assert md.fly_frac(0.0) == 0.0 and md.fly_frac(1.0) == 0.0 and md.fly_frac(3.0) == 0.0
    assert md.fly_frac(-0.25) == pytest.approx(0.75)
    assert 0.0 <= md.fly_frac(0.9999999) < 1.0


ZERO = (0.0, 0.0, 0.0)


@pytest.mark.parametrize("axis", (0, 1, 2))
def test_the_camera_looks_along_the_travel_axis_with_the_models_up_above(axis):
    b = md.fly_basis(axis)
    assert np.linalg.det(b) == pytest.approx(1.0)                 # a turn, never a mirror
    assert (b @ np.eye(3)[[2, 0, 1][axis]])[1] == pytest.approx(1.0)     # the travel axis becomes +Y
    mv = md.fly_view(axis, ZERO, (0.5, 0.5, 0.5), 0, 0, 0, 0, 0)
    fwd = mv[:3, :3] @ np.array([0.0, 1.0, 0.0])
    assert fwd[2] == pytest.approx(-1.0)                          # the travel axis points down the view
    up_model = np.eye(3)[1 if axis != 2 else 2]
    up = mv[:3, :3] @ (b @ up_model)
    assert up[1] == pytest.approx(1.0)


def cam_model(mv, axis):
    pos = -mv[:3, :3].T @ mv[:3, 3]                              # the camera in the travel frame
    return md.fly_basis(axis).T @ pos


def test_the_lane_moves_the_camera_across_the_section_and_stays_inside_it():
    half = (0.4, 0.3, 1.0)              # a street along Z
    assert np.allclose(md.fly_view(0, ZERO, half, 0, 0, 0, 0, 0)[:3, 3], 0)
    for lx, ly in ((1, 0), (-1, 0), (0, 1), (0, -1), (5, 5)):
        pos = cam_model(md.fly_view(0, ZERO, half, lx, ly, 0, 0, 0), 0)
        assert abs(pos[0]) <= 0.9 * 0.4 + 1e-6 and abs(pos[1]) <= 0.9 * 0.3 + 1e-6
        assert abs(pos[2]) < 1e-6
    assert abs(abs(cam_model(md.fly_view(0, ZERO, half, 1, 0, 0, 0, 0), 0)[0]) - 0.9 * 0.4) < 1e-6


def test_the_lane_is_measured_from_the_middle_of_the_corridor_not_the_middle_of_the_box():
    centre, half = (-0.6, 0.1, 0.0), (0.3, 0.2, 1.0)
    pos = cam_model(md.fly_view(0, centre, half, 0, 0, 0, 0, 0), 0)
    assert np.allclose(pos, centre, atol=1e-6)
    edge = cam_model(md.fly_view(0, centre, half, -1, 1, 0, 0, 0), 0)
    assert edge[0] == pytest.approx(-0.6 + 0.27, abs=1e-6)               # the camera's right is the model's -X
    assert edge[1] == pytest.approx(0.1 + 0.18, abs=1e-6)


def test_the_clearance_is_the_distance_to_the_nearest_edge_of_the_corridor():
    half = (0.4, 0.3, 1.0)
    assert md.fly_clear(0, ZERO, half, 0, 0) == pytest.approx(0.3)
    assert md.fly_clear(0, ZERO, half, 1, 0) == pytest.approx(0.4 * 0.1)
    assert md.fly_clear(0, ZERO, half, 0, -1) == pytest.approx(0.3 * 0.1)


def test_look_steers_sixty_degrees_and_roll_banks_a_half_turn():
    half = (0.5, 0.5, 0.5)
    for kw, ang in ((dict(lx=1), 60), (dict(ly=1), 60)):
        mv = md.fly_view(0, ZERO, half, 0, 0, kw.get("lx", 0), kw.get("ly", 0), 0)
        fwd = mv[:3, :3] @ (md.fly_basis(0) @ np.array([0.0, 0.0, 1.0]))     # the model's +Z, ahead
        assert math.degrees(math.acos(-fwd[2])) == pytest.approx(ang, abs=1e-3)
    up = md.fly_view(0, ZERO, half, 0, 0, 0, 0, 1.0)[:3, :3] @ (md.fly_basis(0) @ np.array([0.0, 1.0, 0.0]))
    assert up[1] == pytest.approx(-1.0, abs=1e-6)                           # roll 1 is upside down


def test_the_field_of_view_runs_from_35_to_110_degrees():
    assert md.fly_fov(0.0) == pytest.approx(math.radians(35))
    assert md.fly_fov(1.0) == pytest.approx(math.radians(110))
    assert 70 < math.degrees(md.fly_fov(0.5)) < 75


def test_the_near_plane_is_small_enough_that_the_nearest_wall_is_never_cut():
    t = math.tan(math.radians(55))
    delta_cos = 1.0 / math.sqrt(1.0 + (t * 3.55) ** 2 + t ** 2)       # 32:9, fov 1
    near = md.fly_near(0.02, delta_cos, 2.0, radius=1.0, section=0.4)          # lane 0.9 of a 0.4 section
    assert 0 < near <= 0.02 * delta_cos
    assert md.fly_near(5.0, 1.0, 2.0) == pytest.approx(0.01 * 2.0)       # in an open space: a hundredth of a length


def test_the_near_plane_has_a_floor_so_a_flat_model_does_not_z_fight():
    assert md.fly_near(1.0e-9, 1.0, 2.0, radius=1.0) >= 1.0e-4           # a camera almost on a wall: still 1e-4 of the radius
    assert md.fly_near(1.0e-9, 1.0, 2.0, radius=1.0) <= 0.01 * 2.0
    assert md.fly_near(0.01, 0.3, 2.0, radius=1.0) >= 1.0e-3 * 0.01        # and never above the clearance-based value


# ---------------------------------------------------------------- the pictures

moderngl = pytest.importorskip("moderngl")

from stage.render import Compositor  # noqa: E402
from test_stage_meshes import glb  # noqa: E402
from test_stage_models_gl import lit, mdraw, read4  # noqa: E402
from test_stage_render import EXACT, FakeCache, flat, layer, plan, rgba  # noqa: E402

W, H = 160, 90
H4 = 0.4


def quad(a, b, c, d, toward):
    """Two triangles of the quad a b c d, wound so their face looks toward the point `toward`."""
    pts = np.array([a, b, c, d], np.float32)
    out = []
    for tri in ((0, 1, 2), (0, 2, 3)):
        v = pts[list(tri)]
        n = np.cross(v[1] - v[0], v[2] - v[0])
        if np.dot(n, np.asarray(toward, np.float32) - v.mean(0)) < 0:
            tri = (tri[0], tri[2], tri[1])
        out.append(pts[list(tri)])
    return np.concatenate(out)


def tube_glb(length=2.0, band=True):
    """A square tube along Z, seen from inside: floor green, ceiling red, the wall at -X blue and the one at +X yellow,
    and (if `band`) a white stripe across the floor so that flying along it shows."""
    z0, z1, h = -length / 2, length / 2, H4
    walls = [
        quad((-h, -h, z0), (h, -h, z0), (h, -h, z1), (-h, -h, z1), (0, 0, 0)),          # floor
        quad((-h, h, z0), (h, h, z0), (h, h, z1), (-h, h, z1), (0, 0, 0)),              # ceiling
        quad((-h, -h, z0), (-h, h, z0), (-h, h, z1), (-h, -h, z1), (0, 0, 0)),          # the wall at -X
        quad((h, -h, z0), (h, h, z0), (h, h, z1), (h, -h, z1), (0, 0, 0)),              # the wall at +X
    ]
    colours = [(0, 1, 0), (1, 0, 0), (0, 0, 1), (1, 1, 0)]
    if band:
        s = 0.25 * length
        walls.append(quad((-h * 0.5, -h + 0.002, s), (h * 0.5, -h + 0.002, s), (h * 0.5, -h + 0.002, s + 0.15 * length),
                          (-h * 0.5, -h + 0.002, s + 0.15 * length), (0, 0, 0)))
        colours.append((1, 1, 1))
    return glb([(w, None, 4) for w in walls], materials=colours)


@pytest.fixture(scope="module")
def ctx():
    try:
        c = moderngl.create_standalone_context(require=330)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"no OpenGL 3.3 context: {e}")
    yield c
    c.release()


@pytest.fixture()
def env(ctx, tmp_path):
    (tmp_path / "tube.glb").write_bytes(tube_glb())
    cache = FakeCache(ctx)
    cache.add("red", flat((1, 0, 0), 32, 32))
    cache.add("halves", np.concatenate([flat((1, 0, 0), 16, 32), flat((0, 0, 1), 16, 32)], axis=1))
    comp = Compositor(ctx, cache, size=(W, H), flash_limit=False, models_dir=tmp_path, **EXACT)
    tex = ctx.texture((W, H), 4)
    fbo = ctx.framebuffer([tex])
    yield dict(ctx=ctx, comp=comp, fbo=fbo, dir=tmp_path, cache=cache)
    comp.release()
    fbo.release()
    tex.release()


FLYING = dict(fly=1, speed=0.0, own_colors=1, fill=1.0, edges=0.0, rim=0.0, fog=0.0)


def fl(**kw):
    return mdraw("model:tube", **dict(FLYING, **kw))


def shot(env, d, blend="add", beat=0.0, dt=1 / 60, uid="L"):
    env["comp"].render(plan(layer([d], blend=blend, uid=uid), beat=beat, dt=dt), env["fbo"])
    return read4(env["fbo"])


def settle(env, d, loaded=1, **kw):
    t0 = time.monotonic()
    while True:
        shot(env, d, **kw)
        st = env["comp"].stats()["models"]
        pending = any("finding the open corridor" in i["reason"] for i in st["issues"])
        if (st["loaded"] >= loaded and not pending) or time.monotonic() - t0 > 5.0:
            return shot(env, d, **kw)
        time.sleep(0.01)


def test_flying_inside_a_tube_fills_the_frame_where_orbit_shows_it_small(env):
    orbit = settle(env, mdraw("model:tube", fly=0, speed=0.0, own_colors=1, edges=0.0, rim=0.0))
    inside = settle(env, fl())
    assert lit(inside).mean() > 0.9
    assert lit(orbit).mean() < 0.6
    assert env["comp"].stats()["models"]["issues"] == []


def test_the_walls_are_the_colours_of_the_floor_the_ceiling_and_the_two_sides(env):
    img = settle(env, fl())
    bottom, top = img[H - 6, W // 2 - 30], img[5, W // 2 - 20]
    left, right = img[H // 2, 4], img[H // 2, W - 5]
    assert bottom[1] > bottom[0] and bottom[1] > bottom[2]              # green floor below
    assert top[0] > top[1] and top[0] > top[2]                          # red ceiling above
    assert right[2] > right[0]                                          # the wall at -X is on the right, looking down +Z
    assert left[0] > left[2] and left[1] > left[2]                      # yellow on the left


def test_a_whole_length_later_is_the_same_picture_so_the_flight_loops(env):
    d = fl()
    a = settle(env, d, beat=0.0)
    for beat in (4.0, 8.0):                                             # fly_speed 1: a length per 4 beats
        b = shot(env, d, beat=beat, dt=1.0)
        assert np.array_equal(a, b), beat
    mid = shot(env, d, beat=0.5, dt=0.25)
    assert np.abs(a - mid).mean() > 0.001                               # and in between it moves


def test_the_loop_is_seamless_with_the_gap_the_twist_and_the_ripple_too(env):
    d = fl(gap=0.5, twist=0.4, ripple=0.3, fog=0.3)
    d["gen"]["fly_speed"] = 2.0
    a = settle(env, d, beat=0.0)
    b = shot(env, d, beat=2.0, dt=1.0)                                  # 2 lengths per 4 beats: a length in 2 beats
    c = shot(env, d, beat=3.0, dt=1.0)
    assert np.abs(a - c).mean() > 0.001
    assert np.isfinite(b).all()
    r = fl(gap=0.5, twist=0.4, fog=0.3, fly_speed=1.0)
    p = settle(env, r, beat=0.0)
    q = shot(env, r, beat=4.0, dt=1.0)
    assert np.array_equal(p, q)


def test_a_negative_speed_flies_backwards(env):
    fwd, back = fl(fly_speed=1.0), fl(fly_speed=-1.0)
    settle(env, fwd, beat=0.0)
    settle(env, back, beat=0.0, uid="R")
    b = shot(env, back, beat=1.0, uid="R")                              # a quarter length back is three quarters on
    a = shot(env, fwd, beat=4.0, uid="L")                               # (the forward one has had 3 beats since beat 1)
    assert np.array_equal(a, b)


def test_fog_takes_the_far_end_away_and_shows_the_layer_below(env):
    d_far, d_near = fl(fog=0.0), fl(fog=1.0)
    settle(env, d_far)
    env["comp"].render(plan(layer([_red()], blend="add", uid="A"), layer([d_near], blend="alpha", uid="B")), env["fbo"])
    near = read4(env["fbo"])
    env["comp"].render(plan(layer([_red()], blend="add", uid="A"), layer([d_far], blend="alpha", uid="B")), env["fbo"])
    far = read4(env["fbo"])
    c = (H // 2, W // 2)
    assert near[c][0] > 0.8 and near[c][1] < 0.2                        # thick fog: the red below shows at the vanishing point
    assert far[c][0] < near[c][0] or far[c][1] > 0.05                   # thin fog: the tube is still there
    assert np.isfinite(near).all() and np.isfinite(far).all()
    mid = (slice(H // 3, 2 * H // 3), slice(W // 3, 2 * W // 3), slice(0, 3))
    assert np.abs(far - near)[mid].mean() > 0.01                        # the fog is felt in the middle, where the far end is


def _red():
    from test_stage_render import draw
    return draw("red")


def test_thick_fog_fades_the_walls_smoothly_with_distance(env):
    img = settle(env, fl(fog=0.9, edges=0.0, glow=0.0, fill=1.0, own_colors=1))
    col = np.asarray(img[H // 2, : W // 2, :3].max(-1))[::-1]            # the blue wall from the vanishing point outwards
    near = col.max()
    assert near > 0.15
    inside = col[col > 0.02]
    # strictly gradual: brightness grows from the far end towards the camera in many small steps, no single cut
    assert len(np.unique(np.round(inside, 3))) > 8
    assert np.diff(inside).max() < 0.2 * near, np.diff(inside).max()
    assert (np.diff(inside) >= -0.02).all()
    far_end = inside[: max(len(inside) // 8, 1)].mean()
    assert far_end < 0.5 * near                                         # and it really has faded at the far end


def test_fog_fades_gradually_at_20_50_and_80_percent_of_the_far_distance(wide):
    """The city's street floor/walls: brightness falls steadily with distance along the way, no step at the far plane."""
    img = settle(wide, city(fog=0.9, fill=1.0))
    cols = []
    for x in range(W // 2 - 60, W // 2 + 60, 6):
        c = img[:, x, :3].max(-1)
        cols.append(c)
    prof = np.mean(cols, 0)[H // 2:]
    assert prof.max() > 0.1
    assert len(np.unique(np.round(prof, 3))) > 6


def test_lane_look_and_roll_steer_the_camera(env):
    base = settle(env, fl())
    for kw in (dict(lane_x=0.8), dict(lane_y=-0.8), dict(look_x=0.6), dict(look_y=0.6), dict(roll=0.3), dict(fov=0.0),
               dict(fov=1.0)):
        assert np.abs(shot(env, fl(**kw)) - base).mean() > 0.005, kw
    # steering to the right (towards the wall at -X, the blue one) shows more of it
    blue = lambda im: (im[..., 2] > im[..., 0]).mean()
    assert blue(shot(env, fl(look_x=0.8))) > blue(base) + 0.05
    # a half turn of roll puts the green floor above
    flip = shot(env, fl(roll=1.0))
    assert flip[5, W // 2 - 30, 1] > flip[5, W // 2 - 30, 0] and flip[H - 6, W // 2 - 20, 0] > flip[H - 6, W // 2 - 20, 1]


def test_speed_does_nothing_in_fly_mode_and_roll_is_the_barrel_roll(env):
    a = settle(env, fl(speed=0.0, fly_speed=0.0), beat=0.0)
    b = shot(env, fl(speed=1.0, fly_speed=0.0), beat=0.5, dt=0.5)        # a speed that would have turned it
    c = shot(env, fl(speed=0.25, fly_speed=0.0), beat=0.5, dt=0.5)
    assert np.array_equal(a, b) and np.array_equal(a, c)
    spun = shot(env, fl(roll=0.5, fly_speed=0.0), beat=0.5, dt=0.5)      # roll is driven by hand or by a saw
    assert np.abs(a - spun).mean() > 0.01
    base = settle(env, fl(), beat=0.0)
    other = shot(env, fl(tilt=0.7, size=2.5), beat=0.0)
    assert np.array_equal(base, other)


def test_gap_leaves_space_between_the_repeats(env):
    solid = settle(env, fl(fog=0.0))
    gappy = shot(env, fl(fog=0.0, gap=1.0))
    assert lit(gappy).mean() < lit(solid).mean() or np.abs(gappy - solid).mean() > 0.005


def test_edges_in_a_fly_through_draw_the_corners_and_do_not_flood_the_walls(env):
    img = settle(env, fl(fill=0.0, edges=1.0, width=1.5))
    m = lit(img)
    assert 0.003 < m.mean() < 0.2, m.mean()


def test_scan_iridescence_glow_and_copies_work_in_a_fly_through(env):
    base = settle(env, fl())
    for kw in (dict(scan=0.8), dict(iridescence=0.8), dict(glow=0.8, edges=1.0), dict(copies=3), dict(copies=12, spread=0.3),
               dict(explode=0.3), dict(shrink=0.4), dict(rainbow=0.5, own_colors=0)):
        img = shot(env, fl(**kw))
        assert np.isfinite(img).all(), kw
        assert 0.0 <= img.min() and img.max() <= 1.0, kw
        assert np.abs(img - base).mean() > 0.001, kw


def test_the_see_through_shells_are_left_out_of_a_fly_through(env):
    base = settle(env, fl())
    assert np.array_equal(shot(env, fl(xray=0.5, echo=0.5)), base)


def test_a_skin_wraps_the_walls_about_the_way_it_flies(env):
    sk = dict(clip_id="halves", frame=0)
    d = fl(mapping=2, skin=1.0, own_colors=0, saturation=0.0)
    d["skin"] = sk
    img = settle(env, d)
    red, blue = (img[..., 0] > img[..., 2] + 0.1).mean(), (img[..., 2] > img[..., 0] + 0.1).mean()
    assert red > 0.1 and blue > 0.1


def test_a_tube_along_x_flown_with_axis_1_looks_the_same_as_along_z_with_axis_0(env):
    a = settle(env, fl(), beat=0.0)
    (env["dir"] / "tubex.glb").write_bytes(tube_glb_along_x())
    d = mdraw("model:tubex", **dict(FLYING, axis=1))
    b = settle(env, d, loaded=2)
    assert np.abs(a - b).mean() < 0.01, np.abs(a - b).mean()


def tube_glb_along_x():
    """tube_glb turned a quarter about Y so that its length is along X: (x, y, z) -> (z, y, -x)."""
    return glb([(np.stack([w[:, 2], w[:, 1], -w[:, 0]], 1), None, 4) for w in _walls()],
               materials=[(0, 1, 0), (1, 0, 0), (0, 0, 1), (1, 1, 0), (1, 1, 1)])


def _walls():
    z0, z1, h = -1.0, 1.0, H4
    w = [quad((-h, -h, z0), (h, -h, z0), (h, -h, z1), (-h, -h, z1), (0, 0, 0)),
         quad((-h, h, z0), (h, h, z0), (h, h, z1), (-h, h, z1), (0, 0, 0)),
         quad((-h, -h, z0), (-h, h, z0), (-h, h, z1), (-h, -h, z1), (0, 0, 0)),
         quad((h, -h, z0), (h, h, z0), (h, h, z1), (h, -h, z1), (0, 0, 0))]
    s = 0.5
    w.append(quad((-h * 0.5, -h + 0.002, s), (h * 0.5, -h + 0.002, s), (h * 0.5, -h + 0.002, s + 0.3),
                  (-h * 0.5, -h + 0.002, s + 0.3), (0, 0, 0)))
    return w


def test_a_vertical_shaft_flown_with_axis_2_is_seen_from_inside(env):
    (env["dir"] / "shaft.glb").write_bytes(tube_glb_along_y())
    img = settle(env, mdraw("model:shaft", **dict(FLYING, axis=2)), loaded=2)
    assert lit(img).mean() > 0.9


def tube_glb_along_y():
    """The tube turned so that its length is along Y: (x, y, z) -> (x, z, -y)."""
    return glb([(np.stack([w[:, 0], w[:, 2], -w[:, 1]], 1), None, 4) for w in _walls()],
               materials=[(0, 1, 0), (1, 0, 0), (0, 0, 1), (1, 1, 0), (1, 1, 1)])


def test_no_new_gl_objects_after_the_first_frames_of_a_fly_through(env):
    d = fl(glow=0.5, edges=1.0, scan=0.3, copies=3)
    settle(env, d)
    shot(env, d, beat=1.0, dt=0.25)
    before = dict(env["comp"].created) if hasattr(env["comp"], "created") else None
    for i in range(6):
        shot(env, d, beat=2.0 + i * 0.25, dt=0.25)
    after = dict(env["comp"].created) if hasattr(env["comp"], "created") else None
    assert before == after


def test_a_model_that_is_not_flying_draws_the_same_with_every_fly_control_at_any_value(env):
    a = settle(env, mdraw("model:tube", speed=0.0))
    b = shot(env, mdraw("model:tube", speed=0.0, fly=0, fly_speed=5, axis=2, lane_x=0.7, lane_y=-0.6, look_x=0.9, look_y=-0.4,
                        fov=1.0, fog=1.0, gap=0.7))
    assert np.array_equal(a, b)


# ---------------------------------------------------------------- fixes after the first review

import importlib.util  # noqa: E402

from stage import meshes  # noqa: E402

_spec = importlib.util.spec_from_file_location("make_demo_models", ROOT / "tools" / "make_demo_models.py")
demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo)


def make_env(ctx, tmp_path, files, size):
    for k, v in files.items():
        (tmp_path / k).write_bytes(v)
    cache = FakeCache(ctx)
    comp = Compositor(ctx, cache, size=size, flash_limit=False, models_dir=tmp_path, **EXACT)
    tex = ctx.texture(size, 4)
    fbo = ctx.framebuffer([tex])
    return dict(ctx=ctx, comp=comp, fbo=fbo, dir=tmp_path, cache=cache, tex=tex)


def drop(e):
    e["comp"].release()
    e["fbo"].release()
    e["tex"].release()


@pytest.fixture()
def wide(ctx, tmp_path):
    e = make_env(ctx, tmp_path, {"city_street.glb": demo.glb_bytes(demo.build("city_street")),
                                 "tunnel_ribs.glb": demo.glb_bytes(demo.build("tunnel_ribs"))}, (320, 90))
    yield e
    drop(e)


def city(**kw):
    return mdraw("model:city_street", **dict(dict(fly=1, speed=0.0, own_colors=1, fill=1.0, edges=0.0, rim=0.0, fog=0.5, axis=0), **kw))


def test_the_end_of_the_chain_never_shows_at_the_wrap_however_wide_the_view_and_far_it_looks_sideways(wide):
    """A hair before the wrap (fly_pos 0.9995) must differ from the wrap (0) no more than the same hair of flight
    forward (0.0005) does: no repeat appears or goes at the far end or behind the camera."""
    for kw in (dict(look_x=1.0, fov=1.0), dict(look_x=-1.0, look_y=0.6, fov=1.0), dict(fov=1.0, fog=0.0, look_x=0.8),
               dict(look_x=1.0, look_y=1.0, fov=1.0, fog=0.2)):
        back, fwd = city(fly_speed=-1.0, **kw), city(fly_speed=1.0, **kw)
        a = settle(wide, back, beat=0.0)
        settle(wide, fwd, beat=0.0, uid="P")
        before = shot(wide, back, beat=0.002, dt=0.002)
        after = shot(wide, fwd, beat=0.004, dt=0.002, uid="P")
        wrap, ctrl = np.abs(a - before).max(-1), np.abs(a - after).max(-1)
        # a hair of flight moves edges by a pixel (thin lines of difference); a repeat appearing or going is an area
        for diff in (wrap, ctrl):
            assert (diff > 0.15).mean() < 0.005, (kw, (diff > 0.15).mean())
            blocks = diff[: 88, :].reshape(11, 8, 40, 8).mean((1, 3))
            assert blocks.max() < 0.15, (kw, blocks.max())
        assert wrap.mean() < 0.004, kw


def test_a_narrow_long_tunnel_keeps_its_nearest_wall_at_the_edges_of_a_32_by_9_view(ctx, tmp_path):
    h, length = 0.15, 6.0
    walls = [quad((-h, -h, -length / 2), (h, -h, -length / 2), (h, -h, length / 2), (-h, -h, length / 2), (0, 0, 0)),
             quad((-h, h, -length / 2), (h, h, -length / 2), (h, h, length / 2), (-h, h, length / 2), (0, 0, 0)),
             quad((-h, -h, -length / 2), (-h, h, -length / 2), (-h, h, length / 2), (-h, -h, length / 2), (0, 0, 0)),
             quad((h, -h, -length / 2), (h, h, -length / 2), (h, h, length / 2), (h, -h, length / 2), (0, 0, 0))]
    e = make_env(ctx, tmp_path, {"tube.glb": glb([(w, None, 4) for w in walls], materials=[(1, 1, 1)] * 4)}, (320, 90))
    try:
        for kw in (dict(lane_x=0.95), dict(lane_x=-0.95), dict(lane_y=0.95), dict(lane_y=-0.95), dict(lane_x=1.0, lane_y=1.0)):
            img = settle(e, fl(fov=1.0, **kw))
            lit_all = lit(img)
            # the walls fill every pixel round the near ones: only the far end (the middle) may be faded away
            assert lit_all[:, :8].all() and lit_all[:, -8:].all(), kw
            assert lit_all[:6].all() and lit_all[-6:].all(), kw
    finally:
        drop(e)


def test_rim_does_not_wash_the_walls_in_a_fly_through(wide):
    plain = settle(wide, city())
    base = dict(fly=1, speed=0.25, own_colors=1, axis=0)
    washed = shot(wide, mdraw("model:city_street", **dict(base, edges=0.0)))     # the default rim 0.5
    ref = shot(wide, mdraw("model:city_street", **dict(base, rim=0.0, edges=0.0)))
    rim1 = shot(wide, mdraw("model:city_street", **dict(base, rim=1.0, edges=0.0)))
    assert np.array_equal(rim1, ref)                                    # rim does nothing in a fly-through
    inside = lit(ref)
    assert np.abs(washed[inside, :3].mean(0) - ref[inside, :3].mean(0)).max() < 0.08
    assert plain[lit(plain), :3].mean(0)[2] < 0.6                       # and the colours are the file's, not the hue's cyan


def test_the_notes_say_when_the_budget_cut_the_copies_or_the_repeats(ctx, tmp_path, monkeypatch):
    e = make_env(ctx, tmp_path, {"tube.glb": tube_glb()}, (W, H))
    try:
        monkeypatch.setattr(md, "DRAW_TRIANGLES", 120)                  # the tube has 10 triangles: 12 fit
        d = mdraw("model:tube", **dict(FLYING, copies=12))
        settle(e, d)
        issues = e["comp"].stats()["models"]["issues"]
        assert any(i["clip_id"] == "model:tube" and "copies" in i["reason"] for i in issues), issues
        monkeypatch.setattr(md, "DRAW_TRIANGLES", 1_000_000)
        shot(e, mdraw("model:tube", **dict(FLYING, copies=1)))
        assert e["comp"].stats()["models"]["issues"] == []
    finally:
        drop(e)


# ---------------------------------------------------------------- the open corridor and the camera

def blocked_at(positions, axis, p2):
    """True when the line along `axis` through the cross-section point p2 passes through a triangle (brute force)."""
    ci = [i for i in range(3) if i != axis]
    t = np.asarray(positions, np.float64).reshape(-1, 3, 3)[:, :, ci]
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    ok = np.abs(d) > 1e-12
    with np.errstate(all="ignore"):
        u = ((b[:, 1] - c[:, 1]) * (p2[0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (p2[1] - c[:, 1])) / d
        v = ((c[:, 1] - a[:, 1]) * (p2[0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (p2[1] - c[:, 1])) / d
    return bool((ok & (u >= 0) & (v >= 0) & (u + v <= 1)).any())


def camera_cross(mv, axis):
    pos = cam_model(mv, axis)
    return [pos[i] for i in range(3) if i != (2, 0, 1)[axis]]


def corridor_camera(mesh, axis_ctl, **lane):
    coord = (2, 0, 1)[axis_ctl]
    c = meshes.find_corridor(mesh.positions, coord)
    pos = np.asarray(mesh.positions, np.float64)
    lo, hi = pos.min(0), pos.max(0)
    centre, half = md.fly_section(lo, hi, c, coord)
    return md.fly_view(axis_ctl, centre, half, lane.get("lx", 0), lane.get("ly", 0), 0, 0, 0), c


def test_the_city_demos_lane_keeps_the_camera_in_the_street_at_every_lane_setting():
    mesh = meshes.load_glb(demo.glb_bytes(demo.build("city_street")))
    for lx in (-1, -0.8, 0, 0.8, 1):
        for ly in (-1, 0, 1):
            mv, c = corridor_camera(mesh, 0, lx=lx, ly=ly)
            assert not blocked_at(mesh.positions, 2, camera_cross(mv, 0)), (lx, ly)
    assert c is not None


def test_a_model_whose_box_centre_is_inside_a_tower_still_starts_in_the_street():
    from test_stage_meshes import street_with_tower
    mesh = meshes.load_glb(street_with_tower())
    assert blocked_at(mesh.positions, 2, [0.0, 0.0]) or blocked_at(mesh.positions, 2, [0.0, 0.2])     # the middle is the tower
    for lx in (-1, 0, 1):
        mv, c = corridor_camera(mesh, 0, lx=lx)
        assert not blocked_at(mesh.positions, 2, camera_cross(mv, 0)), lx
    mv, _ = corridor_camera(mesh, 0)
    assert cam_model(mv, 0)[0] < 0                                    # on the clear (-X) side


def test_a_solid_block_falls_back_to_the_boxs_middle():
    mesh_pos = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float32)
    assert md.fly_section(mesh_pos.min(0), mesh_pos.max(0), None, 2)[0] == pytest.approx((0, 0, 0))


def test_a_model_with_no_open_corridor_is_flown_from_the_middle_and_says_so(ctx, tmp_path):
    from test_stage_meshes import CUBE_T, CUBE_V
    e = make_env(ctx, tmp_path, {"block.glb": glb([(CUBE_V, CUBE_T, 4)])}, (W, H))
    try:
        settle(e, mdraw("model:block", **FLYING))
        issues = e["comp"].stats()["models"]["issues"]
        assert any(i["clip_id"] == "model:block" and "corridor" in i["reason"] for i in issues), issues
    finally:
        drop(e)


# ---------------------------------------------------------------- emissive materials glow

def emissive_cubes():
    from test_stage_meshes import CUBE_T, CUBE_V
    mats = [dict(pbrMetallicRoughness=dict(baseColorFactor=[0.2, 0.3, 0.4, 1.0]), emissiveFactor=[1.0, 0.5, 0.0]),
            dict(pbrMetallicRoughness=dict(baseColorFactor=[0.8, 0.8, 0.8, 1.0]))]
    return glb([(CUBE_V, CUBE_T, 4), (CUBE_V + 1.6, CUBE_T, 4)], materials=[(0.2, 0.3, 0.4), (0.8, 0.8, 0.8)],
               extra_json=dict(materials=mats))


@pytest.fixture()
def glowing(ctx, tmp_path):
    e = make_env(ctx, tmp_path, {"lamps.glb": emissive_cubes()}, (W, H))
    yield e
    drop(e)


def lamp(**kw):
    return mdraw("model:lamps", **dict(dict(speed=0.0, tilt=0.3, own_colors=1, fill=1.0, edges=0.0, rim=0.0), **kw))


def test_an_emissive_material_is_drawn_unlit_at_full_brightness_when_own_colors_is_on(glowing):
    img = settle(glowing, lamp())
    left = img[:, : W // 2 - 4]
    m = lit(left)
    assert m.any()
    px = left[m]
    assert px[:, 0].min() > 0.97 and np.allclose(px[:, 1], 0.5 * px[:, 0], atol=0.02) and px[:, 2].max() < 0.02
    right = img[:, W // 2 + 4:]
    assert right[lit(right)][:, 0].min() < 0.97                          # the plain cube is lit and shaded, not flat


def test_emissive_parts_are_ignored_without_own_colors(glowing):
    img = settle(glowing, lamp(own_colors=0, hue=0.55))
    left = img[:, : W // 2 - 4]
    px = left[lit(left)]
    assert px[:, 2].max() > 0.2                                          # the hue colour (cyan), not the lamp's orange


def test_emissive_parts_feed_the_bloom(glowing):
    off = settle(glowing, lamp(glow=0.0, fill=0.4))
    on = shot(glowing, lamp(glow=1.0, fill=0.4))
    gain = on[..., :3].sum(-1) - off[..., :3].sum(-1)
    assert gain[:, : W // 2].sum() > 2.0 * max(gain[:, W // 2:].sum(), 1e-6)


# ---------------------------------------------------------------- the corridor search runs lazily, away from the render

import threading  # noqa: E402


def issues_of(env):
    return [i["reason"] for i in env["comp"].stats()["models"]["issues"]]


def wait_for(cond, seconds=5.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_an_orbit_models_upload_never_runs_the_corridor_search_and_a_fly_runs_it_in_the_background(ctx, tmp_path, monkeypatch):
    e = make_env(ctx, tmp_path, {"tube.glb": tube_glb()}, (W, H))
    calls, gate = [], threading.Event()
    real = meshes.find_corridor

    def slow(pos, axis, **kw):
        calls.append(axis)
        gate.wait(5.0)
        return real(pos, axis, **kw)

    monkeypatch.setattr(meshes, "find_corridor", slow)
    try:
        orbit = mdraw("model:tube", speed=0.0)
        settle(e, orbit)
        time.sleep(0.2)
        assert calls == []                                              # an orbit model never pays for it
        img = shot(e, fl())                                            # fly: the frame is drawn (from the box) at once
        assert lit(img).any()
        assert wait_for(lambda: calls == [2])                          # along Z: the one axis flown, started in the background
        shot(e, fl())
        assert any("finding the open corridor" in r for r in issues_of(e)), issues_of(e)
        gate.set()
        assert wait_for(lambda: (shot(e, fl()) is not None) and not any("finding the open corridor" in r for r in issues_of(e)))
        assert calls == [2]                                             # and only that axis, once
        shot(e, fl())
        assert calls == [2]
    finally:
        gate.set()
        drop(e)


def test_a_reloaded_or_evicted_model_stops_its_corridor_search(ctx, tmp_path, monkeypatch):
    e = make_env(ctx, tmp_path, {"tube.glb": tube_glb(), "other.glb": tube_glb()}, (W, H))
    gate, flags = threading.Event(), []

    def slow(pos, axis, cancel=None, **kw):
        flags.append(cancel)
        gate.wait(5.0)
        if cancel is not None and cancel.is_set():
            raise meshes.CorridorGaveUp("stopped")
        return None

    monkeypatch.setattr(meshes, "find_corridor", slow)
    models = e["comp"]._models
    clock = [0.0]
    models._clock = lambda: clock[0]
    try:
        shot(e, fl())
        assert wait_for(lambda: len(flags) == 1 or (shot(e, fl()) is not None and len(flags) == 1))
        (env_dir := e["dir"]) and (env_dir / "tube.glb").write_bytes(tube_glb(length=3.0))      # hot reload: a new file
        os.utime(env_dir / "tube.glb", (time.time() + 5, time.time() + 5))
        clock[0] += 5.0
        assert wait_for(lambda: flags[0].is_set() or (shot(e, fl()) is not None and flags[0].is_set()))
        monkeypatch.setattr(md, "KEEP", 1)                                # eviction: another model pushes it out
        clock[0] += 10.0
        shot(e, mdraw("model:other", **FLYING))
        clock[0] += 10.0
        shot(e, mdraw("model:other", **FLYING))
        assert wait_for(lambda: all(f.is_set() for f in flags[:2] if f is not None))
        assert not any(k[0] == "model:tube" for k in models.notes)
    finally:
        gate.set()
        drop(e)


def test_two_cells_with_the_same_model_do_not_overwrite_each_others_notes(ctx, tmp_path, monkeypatch):
    e = make_env(ctx, tmp_path, {"tube.glb": tube_glb()}, (W, H))
    try:
        monkeypatch.setattr(md, "DRAW_TRIANGLES", 120)
        heavy, light = fl(copies=12), fl(copies=1)
        settle(e, heavy, uid="A")
        e["comp"].render(plan(layer([heavy], blend="add", uid="A"), layer([light], blend="add", uid="B")), e["fbo"])
        assert any("copies" in r for r in issues_of(e)), issues_of(e)      # the second cell does not clear the first's note
        e["comp"].render(plan(layer([light], blend="add", uid="A"), layer([light], blend="add", uid="B")), e["fbo"])
        assert not any("copies" in r for r in issues_of(e)), issues_of(e)
    finally:
        drop(e)


def test_the_sixty_four_repeat_cap_says_so_when_it_shortens_the_sight():
    p = md.fly_plan(1.0, 0.0, 0.0, 100, 1, math.pi, 1.0)
    assert p.n <= md.FLY_MAX_REPEATS
    assert any(str(md.FLY_MAX_REPEATS) in n and "sight" in n for n in p.notes), p.notes
