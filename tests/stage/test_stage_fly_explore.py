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
    assert tuple(names[-3:]) == NEW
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


def test_reach_carries_the_camera_out_through_the_side_of_the_tube(env):
    settle(env, fl())
    inside = shot(env, fl(lane_x=1.0, look_x=-0.9))                         # at the wall, looking back across the tube
    outside = shot(env, fl(lane_x=1.0, look_x=-0.9, reach=4.0))            # far outside it, looking back at it
    assert np.abs(outside - inside).mean() > 0.02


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
