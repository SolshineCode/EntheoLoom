"""Exploring inside a fly-through: the camera glides to its controls (`fly_glide`), leaves the straight corridor for
side chambers (`reach`) and can be placed along the segment by hand (`along`). No GL for the first part."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from stage import effects as fx  # noqa: E402
from stage.render import models as md  # noqa: E402

NEW = ("fly_glide", "reach", "along")
ZERO = (0.0, 0.0, 0.0)
REST = (0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 1.0)      # lane_x, lane_y, look_x, look_y, roll, fov, along, reach


def by():
    return {p.name: p for p in fx.MODEL["params"]}


def cam_model(mv, axis=0):
    pos = -mv[:3, :3].T @ mv[:3, 3]
    return md.fly_basis(axis).T @ pos


def run(targets, fps=60.0, glide=0.5, state=None):
    state = {} if state is None else state
    return np.array([md.fly_glide_step(state, t, 1.0 / fps, glide) for t in targets]), state


def to(**kw):
    names = ("lane_x", "lane_y", "look_x", "look_y", "roll", "fov", "along", "reach")
    return tuple(kw.get(n, r) for n, r in zip(names, REST))


# ---------------------------------------------------------------- the bank

def test_the_three_controls_are_appended_and_change_nothing_until_used():
    names = [p.name for p in fx.MODEL["params"]]
    i = names.index(NEW[0])
    assert tuple(names[i:i + 3]) == NEW and names[i - 1] == "projector"   # (skin_gain, skin_floor and the morph controls came after)
    b = by()
    assert (b["fly_glide"].lo, b["fly_glide"].hi, b["fly_glide"].default) == (0, 1, 0)     # 0: follows at once, as before
    assert (b["reach"].lo, b["reach"].hi, b["reach"].default) == (1, md.FLY_REACH_MAX, 1)
    assert (b["along"].lo, b["along"].hi, b["along"].default, b["along"].wrap) == (0, 1, 0, True)


def test_the_assistant_the_manual_and_the_guides_say_what_they_do():
    from stage import assistant as sa
    manual = sa.build_manual()
    walk = ROOT.joinpath("docs", "WALKTHROUGH.md").read_text(encoding="utf-8")
    agents = ROOT.joinpath("docs", "AGENTS.md").read_text(encoding="utf-8")
    for n in NEW:
        assert sa.meaning(n, "model"), n
        assert n in manual, n
        assert n.replace("_", " ") in walk, n
        assert f"`{n}`" in agents, n


def test_randomize_look_leaves_them_alone():
    import inspect
    from stage import engine
    src = inspect.getsource(engine.Engine._cmd_slot_randomize_gen)
    for n in NEW:
        assert f'"{n}"' in src, n


def test_one_tap_moves_inside_a_fly_through_are_among_the_presets():
    moves = [p for p in fx.GEN_PRESETS["model"] if p["id"].startswith("fly_")]
    b = by()
    assert len(moves) >= 4
    for p in moves:
        assert p["label"] and set(p["values"]) <= set(b)
        assert all(b[k].lo <= v <= b[k].hi for k, v in p["values"].items())
        assert p["values"].get("fly") == 1 and p["values"].get("fly_glide", 0) > 0        # each is a glide, never a jump
        assert "fly_speed" not in p["values"] and "axis" not in p["values"]              # the flight itself is left alone
    home = [p for p in moves if all(p["values"].get(k, 0) == 0 for k in ("lane_x", "lane_y", "look_x", "look_y", "roll"))
            and p["values"].get("reach") == 1]
    assert home                                                                           # one tap brings it back to the middle
    assert any(p["values"].get("reach", 1) > 1 for p in moves)                           # and one goes into a side chamber


# ---------------------------------------------------------------- reach: out of the corridor

def test_reach_takes_the_lane_past_the_corridors_edge():
    half = (0.4, 0.3, 1.0)
    same = md.fly_view(0, ZERO, half, 1, -1, 0.2, 0.1, 0.3)
    assert np.allclose(md.fly_view(0, ZERO, half, 1, -1, 0.2, 0.1, 0.3, reach=1.0), same)      # 1 is the old camera
    pos = cam_model(md.fly_view(0, ZERO, half, 1, 0, 0, 0, 0, reach=3.0))
    assert abs(pos[0]) == pytest.approx(0.9 * 0.4 * 3.0, abs=1e-6) and abs(pos[1]) < 1e-6
    up = cam_model(md.fly_view(0, ZERO, half, 0, 1, 0, 0, 0, reach=2.0))
    assert up[1] == pytest.approx(0.9 * 0.3 * 2.0, abs=1e-6)
    far = cam_model(md.fly_view(0, ZERO, half, 1, 0, 0, 0, 0, reach=99.0))
    assert abs(far[0]) == pytest.approx(0.9 * 0.4 * md.FLY_REACH_MAX, abs=1e-6)                 # clamped
    near = cam_model(md.fly_view(0, ZERO, half, 1, 0, 0, 0, 0, reach=0.2))
    assert abs(near[0]) == pytest.approx(0.9 * 0.4, abs=1e-6)                                   # never less than the corridor


def test_outside_the_corridor_nothing_is_known_to_be_clear_so_the_near_plane_is_at_its_floor():
    half = (0.4, 0.3, 1.0)
    assert md.fly_clear(0, ZERO, half, 1, 0) == pytest.approx(0.04)
    assert md.fly_clear(0, ZERO, half, 1, 0, reach=1.0) == pytest.approx(0.04)
    assert md.fly_clear(0, ZERO, half, 1, 0, reach=2.0) == 0.0
    assert md.fly_clear(0, ZERO, half, 0.5, 0, reach=2.0) == pytest.approx(0.4 * 0.1)
    near = md.fly_near(0.0, 0.5, 6.0, radius=4.0, section=3.0)
    assert 0 < near <= 0.004                              # a wall a hand's width from the camera is still drawn


# ---------------------------------------------------------------- fly_glide: the camera eases to its controls

def test_without_glide_the_camera_is_where_its_controls_are():
    out, _ = run([REST, to(lane_x=0.7, look_x=-0.4, reach=2.0), to(roll=0.5)], glide=0.0)
    assert np.allclose(out[1, :8], to(lane_x=0.7, look_x=-0.4, reach=2.0)) and np.allclose(out[2, :8], to(roll=0.5))
    assert np.all(out[:, 8] == 0.0)                       # and it does not bank


def test_at_rest_the_glide_gives_exactly_the_controls():
    out, _ = run([REST] * 30)
    assert np.all(out[:, :8] == np.array(REST)) and np.all(out[:, 8] == 0.0)


def test_a_step_of_a_control_never_jumps_the_view_and_arrives_without_overshoot():
    tgt = to(lane_x=0.8, lane_y=-0.5, look_x=0.6, look_y=0.3, fov=0.8, reach=3.0)
    out, _ = run([REST] * 2 + [tgt] * 600)
    for i in (0, 1, 2, 3, 5, 7):
        d = np.abs(np.diff(out[:, i]))
        span = abs(tgt[i] - REST[i])
        assert d.max() < 0.03 * span, i                                    # no frame moves more than 3 % of the way
        assert 0 < d[1] < 0.1 * d.max(), i                                 # and it starts from rest (eases in)
        lo, hi = sorted((REST[i], tgt[i]))
        assert out[:, i].min() >= lo - 1e-9 and out[:, i].max() <= hi + 1e-9, i
    assert np.array_equal(out[-1, :8], np.array(tgt))                      # arrived: exactly the controls


def test_fly_glide_is_the_time_it_takes_whatever_the_frame_rate():
    tgt = to(lane_x=1.0)
    a, _ = run([REST] + [tgt] * 180, fps=60.0, glide=0.5)
    b, _ = run([REST] + [tgt] * 90, fps=30.0, glide=0.5)
    secs = 0.5 * md.GLIDE_SECONDS
    assert a[int(secs * 60), 0] == pytest.approx(0.9, abs=0.03)
    assert a[120, 0] == pytest.approx(b[60, 0], abs=0.01)
    slow, _ = run([REST] + [tgt] * 60, glide=1.0)
    assert slow[60, 0] < a[60, 0]


def test_a_first_frame_or_a_long_pause_starts_on_the_controls():
    st = {}
    tgt = to(lane_x=0.3, look_x=0.2)
    assert md.fly_glide_step(st, tgt, 1 / 60, 0.5)[:8] == tgt
    md.fly_glide_step(st, REST, 1 / 60, 0.5)
    assert md.fly_glide_step(st, tgt, 5.0, 0.5)[:8] == tgt


def test_the_roll_and_the_place_along_go_the_short_way_round():
    out, _ = run([to(roll=0.9)] * 2 + [to(roll=-0.9)] * 400)               # a saw LFO's wrap: 0.2 of a turn, not 1.8
    seen = out[:, 4]
    assert np.all((seen >= 0.9 - 1e-9) | (seen <= -0.9 + 1e-9))
    assert seen[-1] == -0.9
    out, _ = run([to(along=0.9)] * 2 + [to(along=0.1)] * 400)
    seen = out[:, 6]
    assert np.all((seen >= 0.9 - 1e-9) | (seen <= 0.1 + 1e-9)) and np.all((seen >= 0.0) & (seen < 1.0))
    assert seen[-1] == pytest.approx(0.1)


def test_the_camera_banks_into_a_sideways_move_and_levels_out_again():
    out, _ = run([REST] * 2 + [to(lane_x=1.0, reach=2.0)] * 900)
    bank = out[:, 8]
    assert bank.max() > math.radians(2.0) and bank.max() <= math.radians(md.BANK_MAX_DEG) + 1e-9
    assert bank.min() > -1e-6                                               # to the right: it leans right, never left
    assert bank[-1] == 0.0
    left, _ = run([REST] * 2 + [to(lane_x=-1.0, reach=2.0)] * 300)
    assert left[:, 8].min() < -math.radians(2.0)
    # leaning right is a positive roll of the fly camera: what is on the right goes up in the picture
    mv = md.fly_view(0, ZERO, (0.5, 0.5, 0.5), 0, 0, 0, 0, bank.max() / math.pi)
    right = np.linalg.inv(mv)[:3, 0]                                        # the camera's right in the travel frame
    p = mv @ np.array([*(right * 0.3 + np.array([0.0, 1.0, 0.0])), 1.0])    # a point ahead and to the right
    assert p[0] > 0 and p[1] > 0


def test_the_speed_eases_too_so_slowing_down_for_a_look_is_not_a_jolt():
    assert md.fly_speed_step(None, 0.5, 1 / 60, 0.5) == 0.5                 # a first frame flies at its speed
    assert md.fly_speed_step(0.5, 0.0, 1 / 60, 0.0) == 0.0                  # no glide: at once, as before
    v, seen = 0.5, []
    for _ in range(600):
        v = md.fly_speed_step(v, 0.0, 1 / 60, 0.5)
        seen.append(v)
    seen = np.array(seen)
    assert seen[0] > 0.45 and np.all(np.diff(seen) <= 0) and seen[-1] == 0.0
    assert seen[int(0.5 * md.GLIDE_SECONDS * 60)] == pytest.approx(0.05, abs=0.02)      # 90 % of the change in glide x 3 s
    a = b = 0.0
    for _ in range(60):
        a = md.fly_speed_step(a, 1.0, 1 / 60, 0.5)
    for _ in range(30):
        b = md.fly_speed_step(b, 1.0, 1 / 30, 0.5)
    assert a == pytest.approx(b, abs=1e-6)                                  # the same at any frame rate


# ---------------------------------------------------------------- the pictures

from test_stage_models_fly import ctx, env, fl, shot, settle, W, H  # noqa: E402,F401


def test_a_fly_through_draws_the_same_with_the_three_controls_at_rest(env):
    base = settle(env, fl())
    assert np.array_equal(shot(env, fl(fly_glide=0.0, reach=1.0, along=0.0)), base)
    assert np.array_equal(shot(env, fl(reach=3.0)), base)                   # reach alone moves nothing: the lane is 0


def test_along_moves_the_camera_down_the_segment_and_a_whole_length_is_the_same_picture(env):
    base = settle(env, fl(fly_speed=0.0))
    assert np.abs(shot(env, fl(fly_speed=0.0, along=0.37)) - base).mean() > 0.003
    assert np.abs(shot(env, fl(fly_speed=0.0, along=0.999999)) - base).mean() < 0.002


def wait_for_space(env, d):
    import time as _t
    t0 = _t.monotonic()
    while _t.monotonic() - t0 < 20.0:
        shot(env, d)
        e = env["comp"]._models._gpu.get("model:tube")
        fut = (e or {}).get("corr", {}).get(("space", 2))
        if fut is not None and fut.done():
            return fut.result()
        _t.sleep(0.02)
    raise AssertionError("the open space was not found")


def test_reach_never_carries_the_camera_out_through_the_side_of_the_tube(env):
    settle(env, fl())
    at_wall = shot(env, fl(lane_x=1.0, look_x=-0.9))                         # at the wall, looking back across the tube
    far = fl(lane_x=1.0, look_x=-0.9, reach=4.0)
    assert np.abs(shot(env, far) - at_wall).mean() < 0.05                    # the map is not made yet: it stays in the corridor
    assert wait_for_space(env, far) is not None
    held = shot(env, far)                                                    # four half widths asked for: it stops at the wall
    assert np.abs(held - at_wall).mean() < 0.05
    assert (held[..., :3].max(-1) > 0.02).mean() > 0.9                       # still inside: walls all round, no open sky


def test_with_fly_glide_a_thrown_lane_is_a_smooth_move_in_the_picture(env):
    clock = [100.0]
    env["comp"]._models._clock = lambda: clock[0]

    def frame(**kw):
        clock[0] += 1 / 60
        return shot(env, fl(fly_speed=0.0, fly_glide=0.5, **kw))
    settle(env, fl(fly_speed=0.0, fly_glide=0.5))
    base = frame()
    assert np.array_equal(frame(), base)
    first = frame(lane_x=0.9, look_x=0.5)
    jumped = shot(env, fl(fly_speed=0.0, lane_x=0.9, look_x=0.5))           # without the glide: there at once
    assert np.abs(first - base).mean() < 0.1 * np.abs(jumped - base).mean()
    for _ in range(400):
        last = frame(lane_x=0.9, look_x=0.5)
    assert np.abs(last - jumped).mean() < 1e-3                              # and it gets there


def test_the_place_in_the_segment_can_be_read_by_an_agent(env):
    settle(env, fl(fly_speed=0.0, along=0.25))
    fly = env["comp"].stats()["models"]["flying"]
    assert len(fly) == 1 and fly[0]["clip_id"] == "model:tube" and fly[0]["at"] == pytest.approx(0.25, abs=1e-3)
    shot(env, fl(fly=0))
    env["comp"]._models._clock = lambda: 1.0e9                              # long after: it is not flying any more
    assert env["comp"].stats()["models"]["flying"] == []


def test_health_and_the_agents_state_carry_the_place_only_while_something_is_flown(monkeypatch):
    import json
    from stage import safety as sf
    comp = dict(flash_limit={}, models=dict(flying=[dict(clip_id="model:cave", at=0.12345678), "junk"]))
    h = sf.Health(now=lambda: 100.0, log=lambda *_: None)
    h.record(1 / 60)
    snap = h.snapshot(lambda: comp, lambda: {})
    assert snap["flying"] == [dict(clip_id="model:cave", at=0.1235)]
    json.dumps(snap)
    h2 = sf.Health(now=lambda: 100.0, log=lambda *_: None)
    h2.record(1 / 60)
    assert "flying" not in h2.snapshot(lambda: dict(models=dict(flying=[])), lambda: {})

    from stage import mcp_server as ms
    hub = ms.Hub([ms.Stage("main", "http://127.0.0.1:9", "t")], {})
    monkeypatch.setattr(hub, "live", lambda s: dict(health=snap))
    monkeypatch.setattr(hub, "structure", lambda s, live=None: {})
    d = hub.state_dict(hub.stage("main"), palette=False)
    assert d["flying"] == snap["flying"]
    assert "flying through model:cave: at 0.1235 of its segment" in hub.tool_state("main")
    monkeypatch.setattr(hub, "live", lambda s: {})
    assert "flying" not in hub.state_dict(hub.stage("main"), palette=False)


# ---------------------------------------------------------------- open space: the camera never goes through a wall

from stage import meshes as me  # noqa: E402


def quad3(a, b, c, d):
    return [(a, b, c), (a, c, d)]


def hall(door=True):
    """A square hall along z (-2..2), 1 half wide, with a chamber off its +x wall between z = -0.5 and 0.5 that goes
    out to x = 3 (the wall is open there when `door`)."""
    t = []
    for y in (-1.0, 1.0):                                                    # floor and ceiling of the hall and the chamber
        t += quad3((-1, y, -2), (1, y, -2), (1, y, 2), (-1, y, 2))
        t += quad3((1, y, -0.5), (3, y, -0.5), (3, y, 0.5), (1, y, 0.5))
    t += quad3((-1, -1, -2), (-1, 1, -2), (-1, 1, 2), (-1, -1, 2))           # the wall at -x
    for z0, z1 in ((-2.0, -0.5), (0.5, 2.0)) + (() if door else ((-0.5, 0.5),)):
        t += quad3((1, -1, z0), (1, 1, z0), (1, 1, z1), (1, -1, z1))         # the wall at +x, with the doorway
    t += quad3((3, -1, -0.5), (3, 1, -0.5), (3, 1, 0.5), (3, -1, 0.5))       # the chamber's end
    for z in (-0.5, 0.5):
        t += quad3((1, -1, z), (3, -1, z), (3, 1, z), (1, 1, z))             # and its sides
    return np.array(t, np.float64)


def in_the_open(p, slack=1.0e-9):
    x, y, z = p
    hall_ = abs(x) < 1 - slack and abs(y) < 1 - slack
    room = 1 - slack <= x < 3 - slack and abs(y) < 1 - slack and abs(z) < 0.5 - slack
    return hall_ or room


def test_the_map_of_open_space_has_the_walls_and_leaves_the_rooms_free():
    sp = me.occupancy(hall(), 2)
    occ = sp["occ"]
    assert occ.shape == me.SPACE_GRID and sp["length"] == pytest.approx(4.0) and sp["a0"] == pytest.approx(-2.0)
    cell = lambda x, y, z: tuple(int(v) for v in ((x - sp["lo"][0]) / sp["cell"][0], (y - sp["lo"][1]) / sp["cell"][1],
                                                   (z - sp["a0"]) / sp["length"] * occ.shape[2]))
    assert not occ[cell(0, 0, 0)] and not occ[cell(2, 0, 0)] and not occ[cell(0.8, -0.8, 1.5)]
    assert occ[cell(-0.999, 0, 0)] and occ[cell(0.999, 0, 1.5)] and occ[cell(2.999, 0, 0)] and occ[cell(0, 0.999, -1)]
    assert not occ[cell(1.0, 0, 0)]                                           # the doorway is open
    assert me.occupancy(hall(door=False), 2)["occ"][cell(0.999, 0, 0)]


def test_a_wall_of_two_huge_triangles_has_no_hole_in_the_map():
    big = np.array(quad3((0.31, -50, -50), (0.31, 50, -50), (0.31, 50, 50), (0.31, -50, 50))
                   + quad3((-5, -50, -50), (-5, 50, -50), (-5, 50, 50), (-5, -50, 50)), np.float64)
    sp = me.occupancy(big, 2, grid=(48, 48, 48))
    i = min(int((0.31 - sp["lo"][0]) / sp["cell"][0]), 47)
    assert sp["occ"][i].all()


def test_a_broken_empty_or_flat_model_has_no_map_and_a_stopped_search_says_so():
    import threading
    assert me.occupancy(np.zeros((0, 3, 3)), 2) is None
    bad = hall().copy()
    bad[0, 0, 0] = np.nan
    assert me.occupancy(bad, 2) is None
    flat = hall().copy()
    flat[..., 1] = 0.0
    assert me.occupancy(flat, 2) is None
    stop = threading.Event()
    stop.set()
    with pytest.raises(me.CorridorGaveUp):
        me.occupancy(hall(), 2, cancel=stop)
    assert me.reachable(None, (0, 0), (5, 0), 0.0) == 1.0


def test_the_way_out_of_the_corridor_is_clear_through_a_doorway_and_stops_at_a_wall():
    sp = me.occupancy(hall(), 2)
    through = me.reachable(sp, (0.0, 0.0), (3.6, 0.0), 2.0)                   # at z = 0: through the door, to the chamber's end
    assert 2.8 / 3.6 < through < 3.0 / 3.6
    wall = me.reachable(sp, (0.0, 0.0), (3.6, 0.0), 3.5)                      # at z = 1.5: the wall
    assert 0.85 / 3.6 < wall < 1.0 / 3.6
    assert me.reachable(sp, (0.0, 0.0), (0.5, 0.3), 3.5) == 1.0               # in the hall: free
    assert me.reachable(sp, (0.0, 0.0), (0.0, 30.0), 2.0) < 1.0 / 30.0        # the ceiling
    soon = me.reachable(sp, (0.0, 0.0), (3.6, 0.0), 2.0, ahead=0.8)           # in the doorway now, the wall in 0.8
    assert soon == pytest.approx(wall, abs=0.02)
    assert me.reachable(sp, (0.0, 0.0), (3.6, 0.0), 2.0, ahead=-0.8) == pytest.approx(wall, abs=0.02)
    assert me.reachable(sp, (0.0, 0.0), (float("nan"), 0.0), 2.0) == 0.0
    assert me.reachable(sp, (0.0, 0.0), (3.6, 0.0), 6.0, period=8.0) > 0.99   # in the gap between two repeats: nothing there


def test_in_the_corridor_the_camera_is_never_held_back_and_out_of_it_only_by_what_is_there():
    sp = me.occupancy(hall(), 2)
    sec = (np.zeros(3), np.array([0.5, 0.5, 2.0]))                            # a corridor half as wide as the hall
    assert md.fly_room(sp, sec, 0, (1.0, 1.0), 1.0, 3.5, 0.0, 4.0, {}, None) == 1.0
    assert md.fly_room(None, sec, 0, (1.0, 0.0), 4.0, 3.5, 0.0, 4.0, {}, None) == 1.0
    assert md.fly_room(sp, sec, 0, (0.0, 0.0), 4.0, 3.5, 0.0, 4.0, {}, None) == 1.0
    for lanes in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.7, -0.9), (-1.0, 1.0)):
        for reach in (1.5, 2.0, 4.0):
            room = md.fly_room(sp, sec, 0, lanes, reach, 3.5, 0.0, 4.0, {}, None)
            assert 1.0 / reach - 1e-9 <= room <= 1.0
            cam = cam_model(md.fly_view(0, sec[0], sec[1], lanes[0] * room, lanes[1] * room, 0, 0, 0, reach))
            assert in_the_open((cam[0], cam[1], 1.5)), (lanes, reach, cam)
    # the camera's right is the model's -x, so the chamber (at +x) is to its left
    deep = md.fly_room(sp, sec, 0, (-1.0, 0.0), 4.0, 2.0, 0.0, 4.0, {}, None)
    assert deep == 1.0                                                        # 0.9 x 0.5 x 4 = 1.8: inside the chamber


def test_a_wall_coming_up_moves_the_camera_aside_in_good_time_and_it_goes_back_out_after():
    sp = me.occupancy(hall(), 2)
    sec = (np.zeros(3), np.array([0.5, 0.5, 2.0]))
    st, seen = {}, []
    speed = 0.5                                                               # model units a second, towards +z
    for i in range(240):
        at = 2.0 + speed * i / 60.0                                           # from the middle of the doorway
        room = md.fly_room(sp, sec, 0, (-1.0, 0.0), 4.0, at, speed * md.FLY_LOOKAHEAD, 4.0, st, 1 / 60)
        cam = cam_model(md.fly_view(0, sec[0], sec[1], -room, 0, 0, 0, 0, 4.0))
        assert in_the_open((cam[0], cam[1], at - 2.0)), (i, cam)
        seen.append(cam[0])
    seen = np.array(seen)
    assert seen[0] == pytest.approx(1.8) and seen[-1] < 1.0
    assert np.abs(np.diff(seen)).max() < 0.05                                 # it is eased, not thrown, back into the hall


def test_a_long_wild_flight_never_leaves_the_open(tmp_path):
    """Thousands of frames with every control thrown about, fast and slow, forwards and backwards, with and without
    glide and at uneven frame times: the camera is always in the hall or the chamber, never in or behind a wall."""
    rng = np.random.default_rng(7)
    sp = me.occupancy(hall(), 2)
    sec = (np.zeros(3), np.array([0.5, 0.5, 2.0]))
    glide_st, mem = {}, {}
    pos, v, was = 0.0, None, None
    target = list(REST)
    glide, speed = 0.0, 1.0
    for i in range(6000):
        if i % 40 == 0:
            target = [rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1),
                      rng.uniform(0, 1), rng.uniform(0, 1), rng.choice([1.0, 1.5, 2.5, 4.0, 4.0])]
            if i % 400 == 0:
                target[rng.integers(0, 8)] = rng.choice([np.nan, np.inf, -np.inf, 1.0e9])       # a broken value arrives
            glide = rng.choice([0.0, 0.2, 0.7, 1.0])
            speed = rng.choice([0.0, 0.05, 0.4, 2.0, 8.0, -8.0, -0.3])
        dt = rng.choice([1 / 60, 1 / 30, 1 / 24, 0.2])
        v = md.fly_speed_step(v, speed, dt, glide)
        pos = (pos + v * dt * 2.0 / 4.0) % 1.0                                 # 120 bpm: two beats a second
        lx, ly, kx, ky, roll, fov, along, reach, bank = md.fly_glide_step(glide_st, target, dt, glide)
        frac = md.fly_frac(pos + along)
        step = 0.0 if was is None else ((frac - was + 0.5) % 1.0 - 0.5) / dt
        was = frac
        at = (frac * 4.0 + 2.0) % 4.0
        room = md.fly_room(sp, sec, 0, (lx, ly), reach, at, min(max(step * md.FLY_LOOKAHEAD, -1), 1) * 4.0, 4.0, mem, dt)
        mv = md.fly_view(0, sec[0], sec[1], lx * room, ly * room, kx, ky, roll + bank / math.pi, reach)
        assert np.isfinite(mv).all(), i
        cam = cam_model(mv)
        assert in_the_open((cam[0], cam[1], at - 2.0)), (i, cam, at, reach, lx, ly)


def test_broken_control_values_are_taken_as_the_controls_at_rest():
    out = md.fly_glide_step({}, [float("nan")] * 8, 1 / 60, float("nan"))
    assert out[:8] == REST and out[8] == 0.0
    st = {}
    md.fly_glide_step(st, REST, 1 / 60, 0.5)
    out = md.fly_glide_step(st, [float("inf"), 0, 0, 0, float("-inf"), 0.5, float("nan"), 1.0], 1 / 60, 0.5)
    assert np.isfinite(out).all()
    assert md.fly_speed_step(float("nan"), float("inf"), 1 / 60, 0.5) == 0.0
    assert np.isfinite(md.fly_view(0, ZERO, (0.5, 0.5, 0.5), 9, -9, 9, -9, 9, 99)).all()


# --- review of c94ed36: a start inside rock, and the cost of asking -----------------------------------------------
def brute(sp, start, want, at, ahead=0.0, period=None):
    """meshes.reachable the plain way: the whole map flattened over the slices, then the ray."""
    occ, lo, cell = sp["occ"], sp["lo"], sp["cell"]
    ga, gb, gl = occ.shape
    start, want = np.asarray(start, np.float64), np.asarray(want, np.float64)
    length = sp["length"]
    period = max(float(period), length) if period else length
    step = length / gl
    a, b = sorted((float(at), float(at) + float(ahead)))
    a, b = a - step, min(b + step, a - step + period)
    y = (a + np.arange(int(math.ceil((b - a) / (0.5 * step))) + 1) * 0.5 * step) % period
    ks = np.unique(np.floor(y[y < length] / step).astype(np.int64).clip(0, gl - 1))
    if len(ks) == 0:
        return 1.0
    plane = occ[:, :, ks].any(2)
    n = int(math.ceil(float(np.abs((want - start) / cell).max()) * 2.0)) + 1
    t = np.linspace(0.0, 1.0, n + 1)
    c = np.floor((start[None, :] + (want - start)[None, :] * t[:, None] - lo) / cell).astype(np.int64)
    inside = (c[:, 0] >= 0) & (c[:, 0] < ga) & (c[:, 1] >= 0) & (c[:, 1] < gb)
    hit = np.zeros(len(t), bool)
    hit[inside] = plane[c[inside, 0], c[inside, 1]]
    if hit[0]:
        return 0.0
    return 1.0 if not hit.any() else float(t[max(int(np.argmax(hit)) - 1, 0)])


def test_a_start_inside_rock_gives_no_way_out_so_the_camera_stays_in_the_corridor():
    sp = me.occupancy(hall(), 2)
    assert me.reachable(sp, (1.0, 0.0), (3.6, 0.0), 3.5) == 0.0               # the start is in the +x wall
    assert me.reachable(sp, (1.0, 0.0), (0.0, 0.0), 3.5) == 0.0               # even towards open space: nothing is known
    assert me.reachable(sp, (1.0, 0.0), (1.0, 0.0), 3.5) == 0.0
    assert "itself taken gives 0" in " ".join(me.reachable.__doc__.split())
    # no corridor was found, so the section's centre sits in the wall: every reach falls back to the corridor's share
    sec = (np.array([1.0, 0.0, 0.0]), np.array([0.5, 0.5, 2.0]))
    for reach in (1.5, 2.0, 4.0):
        for lanes in ((1.0, 0.0), (-1.0, 0.0), (0.3, -0.8)):
            assert md.fly_room(sp, sec, 0, lanes, reach, 3.5, 0.0, 4.0, {}, None) == pytest.approx(1.0 / reach)
            assert md.fly_room(sp, sec, 0, lanes, reach, 3.5, 0.9, 4.0, {}, 1 / 60) == pytest.approx(1.0 / reach)


def test_the_way_out_is_the_same_as_flattening_the_whole_map_and_only_the_cells_on_the_way_are_read():
    sp = me.occupancy(hall(), 2)
    rng = np.random.default_rng(7)
    for _ in range(300):
        start = rng.uniform((-1.2, -1.2), (3.2, 1.2))
        want = start + rng.uniform(-4.0, 4.0, 2)
        at, ahead = float(rng.uniform(-1.0, 9.0)), float(rng.choice([0.0, 0.0, rng.uniform(-3.0, 3.0)]))
        period = [None, 4.0, 8.0][int(rng.integers(3))]
        assert me.reachable(sp, start, want, at, ahead, period) == brute(sp, start, want, at, ahead, period)

    class Counted(np.ndarray):
        most = 0

        def __getitem__(self, key):
            out = np.asarray(self).__getitem__(key)
            Counted.most = max(Counted.most, int(np.size(out)))
            return out
    seen = dict(sp, occ=sp["occ"].view(Counted))
    ga, gb, gl = sp["occ"].shape
    assert me.reachable(seen, (0.0, 0.0), (3.6, 0.0), 2.0) == me.reachable(sp, (0.0, 0.0), (3.6, 0.0), 2.0)
    assert 0 < Counted.most < ga * gb // 4, Counted.most                     # three slices: a few hundred cells, not 9216
    Counted.most = 0
    assert me.reachable(seen, (0.0, 0.0), (3.6, 0.0), 2.0, ahead=1.5) == me.reachable(sp, (0.0, 0.0), (3.6, 0.0), 2.0, ahead=1.5)
    assert 0 < Counted.most < ga * gb * 2, Counted.most                      # fast flight: never the whole map's worth


def test_a_reach_that_is_not_a_number_is_no_reach():
    for bad in (float("nan"), float("inf"), float("-inf")):
        assert md._reach(bad) == 1.0
    assert md._reach(2.5) == 2.5 and md._reach(99.0) == md.FLY_REACH_MAX and md._reach(0.0) == 1.0
    sp = me.occupancy(hall(), 2)
    sec = (np.zeros(3), np.array([0.5, 0.5, 2.0]))
    assert md.fly_room(sp, sec, 0, (1.0, 0.0), float("nan"), 3.5, 0.0, 4.0, {}, None) == 1.0
