"""Close flight (object mode): `close` brings the camera up to the surface under the point `aim_x`, `aim_y` picks."""
import math

import numpy as np
import pytest

from stage import effects as fx
from stage.render import models as m

ASPECT = 1.6


def sphere(n=4000):
    i = np.arange(n) + 0.5
    phi, th = np.arccos(1 - 2 * i / n), math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(th), np.cos(phi), np.sin(phi) * np.sin(th)], 1).astype(np.float32)


def seen(points, mv):
    """The points in camera coordinates (the camera is at the origin, looking down -z)."""
    return points @ mv[:3, :3].T + mv[:3, 3]


def view(close, aim=(0.0, 0.0), turn=0.0, tilt=0.0, size=1.0, pts=None):
    return m.close_view(sphere() if pts is None else pts, turn, tilt, size, 0.0, aim[0], aim[1], close)


def test_the_controls_exist_and_rest_at_nothing():
    by = {p.name: p for p in fx.MODEL["params"]}
    for name, lo in (("close", 0.0), ("aim_x", -1.0), ("aim_y", -1.0)):
        assert by[name].lo == lo and by[name].hi == 1.0 and by[name].default == 0.0


def test_at_rest_the_picture_is_exactly_the_old_one():
    mv, near = view(0.0, turn=0.7, tilt=0.2, size=0.85)
    assert np.array_equal(mv, m.model_view(0.7, 0.2, 0.85, 0.0)) and near == 0.05


def test_all_the_way_in_the_surface_is_just_ahead_and_the_camera_is_outside():
    mv, near = view(1.0)
    p = seen(sphere(), mv)
    ahead = p[np.hypot(p[:, 0], p[:, 1]) < 0.1]
    assert ahead[:, 2].max() == pytest.approx(-m.CLOSE_CLEAR, abs=0.03)      # the front of the ball, not its back
    assert near < m.CLOSE_CLEAR and (p[:, 2] < -near).mean() > 0.999


def test_closer_only_ever_means_closer():
    z = [-view(c)[0][2, 3] for c in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert z == sorted(z, reverse=True) and len(set(z)) == 5


def test_the_aim_puts_that_spot_of_the_picture_in_the_middle():
    mv, _ = view(1.0, aim=(0.5, 0.3))
    assert mv[0, 3] == pytest.approx(-0.5) and mv[1, 3] == pytest.approx(-0.3)
    p = seen(sphere(), mv)
    ahead = p[np.hypot(p[:, 0], p[:, 1]) < 0.1]
    assert ahead[:, 2].max() == pytest.approx(-m.CLOSE_CLEAR, abs=0.08)


def test_aim_is_measured_in_the_models_size():
    mv, _ = view(1.0, aim=(0.5, 0.0), size=2.0)
    assert mv[0, 3] == pytest.approx(-1.0)


@pytest.mark.parametrize("aim", [(1.0, 1.0), (-1.0, 0.0), (0.0, -0.95), (0.9, 0.9)])
def test_wherever_it_aims_the_camera_stays_clear_of_the_model(aim):
    mv, near = view(1.0, aim=aim)
    nearest = np.linalg.norm(seen(sphere(), mv), axis=1).min()               # the camera is at the origin
    assert np.isfinite(mv).all() and near > 0 and nearest > m.CLOSE_CLEAR * 0.6


def test_the_surface_is_followed_as_the_model_turns():
    flat = sphere() * np.array([1.0, 1.0, 0.2], np.float32)               # a slab: near the front face, far end on
    face = -view(1.0, pts=flat)[0][2, 3]
    edge = -view(1.0, pts=flat, turn=math.pi / 2)[0][2, 3]
    assert face == pytest.approx(0.2 + m.CLOSE_CLEAR, abs=0.05) and edge == pytest.approx(1.0 + m.CLOSE_CLEAR, abs=0.08)


def test_no_points_at_all_is_not_a_crash():
    mv, near = m.close_view(np.zeros((0, 3), np.float32), 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    assert np.isfinite(mv).all() and near > 0


def test_a_show_with_many_models_keeps_them_loaded():
    assert m.KEEP >= 24          # 12 was too few: a long set reloaded models as scenes changed and froze the picture


# ---- a smooth ride, a grazing view and a near plane that never cuts the model (2026-12-14)
def bumpy(n=m.PROBE_POINTS, seed=3):
    """A ball with lumps a tenth of its radius high: ground rough enough to shake a camera that follows single points."""
    s = sphere(n).astype(np.float64)
    rng = np.random.default_rng(seed)
    r = np.ones(n)
    for _ in range(40):
        c = rng.normal(size=3)
        c /= np.linalg.norm(c)
        r += 0.1 * np.exp(-((1.0 - s @ c) / 0.01))
    return (s * r[:, None]).astype(np.float32)


def _cam(mv):
    s = np.cbrt(np.linalg.det(mv[:3, :3].astype(np.float64)))
    rot = mv[:3, :3].astype(np.float64) / s                      # camera-from-model rotation (turn, tilt, roll, graze)
    return -rot.T @ mv[:3, 3].astype(np.float64)                 # in model axes, scaled


def test_the_graze_control_exists_and_rests_at_nothing():
    by = {p.name: p for p in fx.MODEL["params"]}
    assert by["graze"].lo == 0.0 and by["graze"].hi == 1.0 and by["graze"].default == 0.0


def test_gliding_the_aim_over_rough_ground_never_jolts_the_camera():
    pts = bumpy()
    xs = np.linspace(-0.6, 0.6, 481)
    z = np.array([-view(1.0, aim=(x, 0.1), pts=pts)[0][2, 3] for x in xs])
    step = np.abs(np.diff(z))
    assert step.max() < 0.012                      # a hard "highest point under the aim" jumps by a lump (0.1) at once
    assert np.abs(np.diff(z, 2)).max() < 0.004     # and no sudden change of climb either


def test_turning_rough_ground_under_the_camera_never_jolts_it():
    pts = bumpy()
    z = np.array([-view(1.0, aim=(0.2, 0.0), turn=t, pts=pts)[0][2, 3] for t in np.linspace(0.0, 1.0, 401)])
    assert np.abs(np.diff(z)).max() < 0.012


def test_sliding_off_the_edge_of_the_model_is_smooth_too():
    z = np.array([-view(1.0, aim=(x, 0.0))[0][2, 3] for x in np.linspace(0.8, 1.0, 201)])
    assert np.isfinite(z).all() and np.abs(np.diff(z)).max() < 0.03


def test_graze_at_rest_changes_nothing():
    for kw in (dict(close=0.0), dict(close=0.6, aim=(0.3, -0.2)), dict(close=1.0, turn=0.4, tilt=0.2)):
        a = view(**kw)
        b = m.close_view(sphere(), kw.get("turn", 0.0), kw.get("tilt", 0.0), 1.0, 0.0, *kw.get("aim", (0.0, 0.0)), kw["close"], 0.0)
        assert np.array_equal(a[0], b[0]) and a[1] == b[1]


def test_graze_keeps_the_aimed_spot_in_the_middle_and_looks_along_the_ground():
    mv, near = m.close_view(sphere(), 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0)
    cam = _cam(mv)
    assert cam[1] < -0.05 and abs(cam[0]) < 1e-6                 # the camera has dropped back, below the spot on the screen
    look = -(mv[:3, :3].astype(np.float64))[2]                   # the view direction in model axes
    look /= np.linalg.norm(look)
    assert math.degrees(math.acos(-look[2])) == pytest.approx(m.GRAZE_MAX_DEG, abs=0.5) and look[1] > 0.9
    spot = seen(np.array([[0.0, 0.0, 1.0]], np.float32), mv)[0]  # the top of the ball: where the aim is
    assert abs(spot[0]) < 1e-5 and abs(spot[1] / spot[2]) < 0.25 and spot[2] < 0      # ahead, close to the middle


@pytest.mark.parametrize("graze", [0.25, 0.5, 0.75, 1.0])
@pytest.mark.parametrize("aim", [(0.0, 0.0), (0.4, 0.3), (0.0, 0.9), (-0.7, -0.6), (1.0, 1.0)])
def test_grazing_the_camera_stays_clear_and_the_near_plane_cuts_nothing(graze, aim):
    pts = bumpy()
    mv, near = m.close_view(pts, 0.3, 0.1, 1.0, 0.2, aim[0], aim[1], 1.0, graze)
    d = np.linalg.norm(seen(pts, mv), axis=1)
    assert np.isfinite(mv).all() and d.min() > m.CLOSE_CLEAR * 0.5
    assert 0 < near < d.min()                                     # nothing of the model is nearer than the near plane


def test_the_graze_glides_in():
    pts = bumpy()
    cams = np.array([_cam(m.close_view(pts, 0.0, 0.0, 1.0, 0.0, 0.1, 0.2, 1.0, g)[0]) for g in np.linspace(0.0, 1.0, 201)])
    assert np.abs(np.diff(cams, axis=0)).max() < 0.02


def test_the_near_plane_stays_as_it_was_far_from_the_model():
    assert view(0.3)[1] == pytest.approx(0.03) and view(0.0, aim=(0.2, 0.0))[1] == 0.05


# ---- a real flight: the camera glides in time, cruises on its own and banks (2026-12-14, after watching it jump)
def glide_run(targets, fps=60.0, glide=0.5, state=None):
    """Feed a list of (aim_x, aim_y, close, graze) targets, one per frame; the smoothed values and bank per frame."""
    state = {} if state is None else state
    return np.array([m.glide_step(state, t, 1.0 / fps, glide) for t in targets]), state


def test_the_flight_controls_exist_and_come_last():
    names = [p.name for p in fx.MODEL["params"]]
    i = names.index("close")                                # appended after the scene controls; later banks come after them
    assert names[i:i + 8] == ["close", "aim_x", "aim_y", "graze", "glide", "cruise", "orbit", "projector"]   # then the calibrated camera (exploring a fly-through, the skin's brightness and the morph controls came after)
    assert names[i - 1] == "scene_phase"
    assert (by_name()["orbit"].lo, by_name()["orbit"].hi, by_name()["orbit"].default, by_name()["orbit"].wrap) == (-1.0, 1.0, 0.0, True)
    by = {p.name: p for p in fx.MODEL["params"]}
    assert (by["glide"].lo, by["glide"].hi) == (0.0, 1.0) and 0.2 <= by["glide"].default <= 0.6
    assert (by["cruise"].lo, by["cruise"].hi, by["cruise"].default) == (-4.0, 4.0, 0.0)


def test_at_rest_the_glide_gives_exactly_nothing():
    out, st = glide_run([(0.0, 0.0, 0.0, 0.0)] * 30)
    assert not out.any()                                         # exact zeros: the untouched picture stays the old one


def test_a_stepped_control_is_followed_without_a_jump_and_arrives():
    out, _ = glide_run([(0.0, 0.0, 0.0, 0.0)] * 2 + [(0.6, -0.4, 1.0, 0.8)] * 400)
    step = np.abs(np.diff(out[:, :4], axis=0))
    assert step.max() < 0.02                                     # a knob thrown to its end moves the view 2 % a frame at most
    assert np.abs(np.diff(out[:, :4], 2, axis=0)).max() < 0.002  # it eases in: no sudden speed either
    assert out[-1, :4] == pytest.approx([0.6, -0.4, 1.0, 0.8], abs=1e-3)
    assert (out[:, 2] <= 1.0 + 1e-6).all()                        # and never overshoots


def test_glide_is_the_time_it_takes_whatever_the_frame_rate():
    tgt = (0.5, 0.0, 1.0, 0.0)
    a, _ = glide_run([(0.0,) * 4] + [tgt] * 180, fps=60.0, glide=0.5)
    b, _ = glide_run([(0.0,) * 4] + [tgt] * 90, fps=30.0, glide=0.5)
    assert a[60, 2] == pytest.approx(b[30, 2], abs=0.01) and a[180, 2] == pytest.approx(b[90, 2], abs=0.01)
    secs = m.GLIDE_SECONDS * 0.5
    assert a[int(secs * 60), 2] == pytest.approx(0.9, abs=0.03)   # 90 % of the way after glide x GLIDE_SECONDS
    slow, _ = glide_run([(0.0,) * 4] + [tgt] * 60, glide=1.0)
    assert slow[-1, 2] < a[60, 2]


def test_glide_nothing_follows_at_once_and_a_first_frame_or_a_long_pause_starts_there():
    out, _ = glide_run([(0.0,) * 4, (0.3, 0.2, 1.0, 0.5)], glide=0.0)
    assert list(out[1, :4]) == [0.3, 0.2, 1.0, 0.5]
    st = {}
    assert list(m.glide_step(st, (0.3, 0.2, 1.0, 0.5), 1 / 60, 0.5)[:4]) == [0.3, 0.2, 1.0, 0.5]     # the cell has just started
    m.glide_step(st, (0.0, 0.0, 0.0, 0.0), 1 / 60, 0.5)
    assert list(m.glide_step(st, (0.1, 0.1, 0.4, 0.0), 5.0, 0.5)[:4]) == [0.1, 0.1, 0.4, 0.0]        # it was off for a while


def test_coming_back_to_rest_lands_on_exactly_nothing():
    out, _ = glide_run([(0.4, 0.2, 1.0, 0.6)] + [(0.0,) * 4] * 900)
    assert not out[-1].any()


def test_the_camera_banks_into_a_sideways_move_and_levels_out():
    out, _ = glide_run([(0.0, 0.0, 1.0, 0.5)] * 2 + [(0.8, 0.0, 1.0, 0.5)] * 600)
    bank = out[:, 4]
    assert bank.min() < -math.radians(3.0) and bank.max() <= 1e-9          # moving right: the picture rolls anticlockwise
    assert abs(bank).max() <= math.radians(m.BANK_MAX_DEG) + 1e-9 and abs(bank[-1]) < 1e-4
    assert np.abs(np.diff(bank)).max() < math.radians(1.0)
    far, _ = glide_run([(0.0, 0.0, 0.0, 0.0)] * 2 + [(0.8, 0.0, 0.0, 0.0)] * 60)
    assert not far[:, 4].any()                                               # seen from afar nothing banks


def test_a_wall_arriving_under_the_camera_lifts_it_over_several_frames():
    low, high = sphere() * 0.5, sphere()
    mem = {}
    a = -m.close_view(low, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, mem, 1 / 60)[0][2, 3]
    z = [-m.close_view(high, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, mem, 1 / 60)[0][2, 3] for _ in range(90)]
    assert a == pytest.approx(0.5 + m.CLOSE_CLEAR, abs=0.02) and z[0] - a < 0.12 and np.diff(z).max() < 0.12
    assert z[-1] == pytest.approx(1.0 + m.CLOSE_CLEAR, abs=0.02) and (np.diff(z) >= -1e-9).all()
    same = m.close_view(high, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)[0]     # without a memory: at once, as before
    assert -same[2, 3] == pytest.approx(1.0 + m.CLOSE_CLEAR, abs=0.02)


def cruise_run(state, cruise, beats, fps_beats=60):
    out = []
    for _ in range(int(beats * fps_beats)):
        state = m.cruise_step(state, cruise, 1.0 / fps_beats)
        out.append(state)
    return np.array(out)


def test_cruise_flies_on_over_the_model_and_comes_home_when_let_go():
    assert m.cruise_step((0.0, 0.0), 0.0, 1.0) == (0.0, 0.0)                  # at rest nothing moves, exactly
    go = cruise_run((0.0, 0.0), 1.0, 16)
    assert go[-1, 1] == pytest.approx(1.0 / m.CRUISE_BEATS, rel=1e-3)         # up to speed: once round in CRUISE_BEATS
    assert np.diff(go[:, 1]).min() >= 0 and np.diff(go[:, 1]).max() < 0.002   # and it eases up to it: no kick-off
    assert 0.4 < go[-1, 0] < 0.5
    back = cruise_run((0.1, 0.0), -1.0, 16)
    assert back[-1, 1] == pytest.approx(-1.0 / m.CRUISE_BEATS, rel=1e-3) and back[-1, 0] > 0.5      # backwards wraps
    home = cruise_run(tuple(go[-1]), 0.0, 64)                                 # let go a little short of half way round
    assert tuple(home[-1]) == (0.0, 0.0)
    assert np.abs(np.diff(home[:, 1])).max() < 0.002                          # it slows, turns back and settles: no jolt
    step = np.abs(np.diff(home[:, 0]))
    assert step[step < 0.5].max() < 0.002
    on = cruise_run((0.7, 0.0), 0.0, 64)
    assert tuple(on[-1]) == (0.0, 0.0) and on[60, 0] > 0.7                    # from past half way it goes on round
    a = cruise_run((0.0, 0.0), 2.0, 8, fps_beats=60)[-1]
    b = cruise_run((0.0, 0.0), 2.0, 8, fps_beats=20)[-1]
    assert a[0] == pytest.approx(b[0], abs=0.01)                              # the same flight at any frame rate


def test_cruise_pitches_the_model_under_the_camera():
    a = m.close_view(sphere(), 0.3, 0.2 + 2.0 * math.pi * 0.25, 1.0, 0.0, 0.0, 0.0, 0.0)[0]
    assert np.allclose(a, m.model_view(0.3, 0.2 + math.pi / 2.0, 1.0, 0.0))


def test_one_tap_flights_are_among_the_model_presets():
    flights = [p for p in fx.GEN_PRESETS["model"] if p["id"].startswith("flight_")]
    names = {p.name: p for p in fx.MODEL["params"]}
    assert len(flights) >= 3 and any(p["values"].get("cruise", 0.0) != 0.0 for p in flights)
    home = [p for p in flights if p["values"].get("close") == 0.0 and p["values"].get("cruise") == 0.0 and p["values"].get("graze") == 0.0]
    assert home                                                              # and one tap brings the camera back out
    for p in flights:
        assert p["label"] and set(p["values"]) <= set(names)
        assert all(names[k].lo <= v <= names[k].hi for k, v in p["values"].items())
        assert p["values"].get("fly", 0) == 0


def test_the_assistant_and_the_walkthrough_say_what_the_flight_controls_do():
    from pathlib import Path
    from stage import assistant as a
    text = Path(__file__).resolve().parents[2].joinpath("docs", "WALKTHROUGH.md").read_text(encoding="utf-8")
    for n in ("close", "aim_x", "aim_y", "graze", "glide", "cruise", "orbit"):
        assert a._MEAN.get(f"model.{n}"), n
        assert n.replace("_", " ") in text, n
    assert "Close flight" in text


def test_randomize_look_leaves_the_flight_alone():
    import inspect
    from stage import engine
    src = inspect.getsource(engine.Engine._cmd_slot_randomize_gen)
    for n in ("close", "aim_x", "aim_y", "graze", "glide", "cruise", "orbit"):
        assert f'"{n}"' in src, n


# ---- orbit: the camera goes round the aimed spot, not round the model's middle (2026-12-14: "rotate around her hands")
def by_name():
    return {p.name: p for p in fx.MODEL["params"]}


def orbit_view(orbit, aim=(0.4, 0.2), close=1.0, graze=0.0, pts=None, turn=0.0):
    return m.close_view(sphere() if pts is None else pts, turn, 0.0, 1.0, 0.0, aim[0], aim[1], close, graze, None, None, orbit)


def test_orbit_at_rest_changes_nothing():
    for close, graze in ((0.0, 0.0), (0.7, 0.0), (1.0, 0.6)):
        a = m.close_view(sphere(), 0.3, 0.1, 1.0, 0.0, 0.4, 0.2, close, graze)
        b = m.close_view(sphere(), 0.3, 0.1, 1.0, 0.0, 0.4, 0.2, close, graze, None, None, 0.0)
        assert np.array_equal(a[0], b[0]) and a[1] == b[1]


@pytest.mark.parametrize("close", [0.0, 0.6, 1.0])
@pytest.mark.parametrize("orbit", [0.3, 1.2, -2.0, math.pi])
def test_orbit_keeps_the_aimed_spot_in_the_middle_and_turns_the_model_about_it(orbit, close):
    spot = np.array([[0.4, 0.2, math.sqrt(1.0 - 0.2)]], np.float32)           # on the ball, under the aim
    s = seen(spot, orbit_view(orbit, close=close)[0])[0]
    assert abs(s[0]) < 0.02 and abs(s[1]) < 0.02 and s[2] < 0                  # still dead ahead
    rot = orbit_view(orbit, close=close)[0][:3, :3].astype(np.float64)
    about_y = np.array([[math.cos(orbit), 0, math.sin(orbit)], [0, 1, 0], [-math.sin(orbit), 0, math.cos(orbit)]])
    assert np.allclose(rot, about_y @ m.model_view(0.0, 0.0, 1.0)[:3, :3], atol=1e-5)   # turned about the upright axis


@pytest.mark.parametrize("orbit", np.linspace(-math.pi, math.pi, 9))
@pytest.mark.parametrize("graze", [0.0, 0.6])
def test_orbiting_the_camera_stays_outside_the_model(orbit, graze):
    pts = bumpy()
    mv, near = orbit_view(float(orbit), aim=(-0.5, -0.3), graze=graze, pts=pts)
    d = np.linalg.norm(seen(pts, mv), axis=1)
    assert np.isfinite(mv).all() and d.min() > m.CLOSE_CLEAR * 0.5 and 0 < near < d.min()


def test_a_full_orbit_is_one_smooth_circle():
    pts = bumpy()
    cams = np.array([_cam(orbit_view(float(a), aim=(0.3, 0.1), close=0.8, graze=0.4, pts=pts)[0]) for a in np.linspace(-math.pi, math.pi, 721)])
    step = np.linalg.norm(np.diff(cams, axis=0), axis=1)
    assert step.max() < 0.05 and np.linalg.norm(cams[0] - cams[-1]) < 1e-3     # half a degree a step: no jump, and it closes


def test_orbit_glides_the_short_way_round():
    st = {}
    out = [m.glide_step(st, (0.0, 0.0, 1.0, 0.0, 0.9), 1 / 60, 0.5)]
    out += [m.glide_step(st, (0.0, 0.0, 1.0, 0.0, -0.9), 1 / 60, 0.5) for _ in range(600)]
    o = np.array([q[5] for q in out])
    assert len(out[0]) == 6 and o[0] == 0.9 and o[-1] == pytest.approx(-0.9, abs=1e-3)
    d = np.abs(np.diff(o))
    d = np.minimum(d, 2.0 - d)                                                  # across the wrap at +-1
    assert d.max() < 0.01 and (np.abs(o) >= 0.9 - 1e-6).all()                  # through 1, never back through 0


def test_every_flight_preset_sets_every_flight_control_it_needs_and_home_is_the_usual_view():
    from stage import effects as fx
    presets = {p["id"]: p["values"] for p in fx.GEN_PRESETS[fx.MODEL_BANK] if p["id"].startswith("flight_")}
    assert len(presets) == 4
    for values in presets.values():
        assert values["orbit"] == 0.0            # a knob or LFO left on orbit must not bend the next flight
    home = presets["flight_home"]
    assert all(home[k] == 0.0 for k in ("close", "aim_x", "aim_y", "graze", "orbit", "cruise"))
    assert home["speed"] == 0.25                 # home is the model turning as it started, not standing still


@pytest.mark.parametrize("count,each,left", [(5, 400, 3), (3, 100, 3)])
def test_loaded_models_stay_inside_the_video_memory_budget(monkeypatch, count, each, left):
    import collections
    from stage.render import models as rm
    monkeypatch.setattr(rm, "GPU_BUDGET", 1300)
    bank = object.__new__(rm.Models)
    bank._gpu = collections.OrderedDict((f"m{i}", dict(t_used=0.0, buf_bytes=each, tex_bytes=0)) for i in range(count))
    bank.notes = {}
    monkeypatch.setattr(bank, "_drop_gpu", lambda e: None, raising=False)
    monkeypatch.setattr(bank, "_stop_search", lambda e: None, raising=False)
    bank._evict(now=100.0)
    assert len(bank._gpu) == left and list(bank._gpu)[-1] == f"m{count - 1}"     # the oldest went first
