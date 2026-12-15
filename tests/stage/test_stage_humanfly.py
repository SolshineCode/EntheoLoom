"""Hands-on flying (stage/humanfly.py): held keys or a pad steer the camera of the playing 3D model or the model."""
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stage import effects as fx  # noqa: E402
from stage import humanfly as hf  # noqa: E402

DEF = {p.name: float(p.default) for p in fx.MODEL["params"]}


def target(fly=False, key="k", **v):
    return dict(key=key, path="clip/0/2/0/gen", name="model:a", fly=fly, values=dict(DEF, **v))


def run(h, seconds, tg, fps=60, t0=0.0):
    """Tick for `seconds`, applying what it returns to the target (as the engine does). Returns every command."""
    out, n = [], int(round(seconds * fps))
    for i in range(n):
        cmds = h.tick(1.0 / fps, t0 + (i + 1) / fps, tg)
        for c in cmds:
            tg["values"][c["path"].rsplit("/", 1)[1]] = c["value"]
        out += cmds
    return out


def on(**c):
    h = hf.HumanFly()
    h.configure(dict(on=True, **c), 0.0)
    return h


def test_keys_make_axes_and_opposites_cancel():
    assert hf.axes_from({"w"}) == dict(x=0, y=0, z=1, lx=0, ly=0)
    assert hf.axes_from({"w", "s", "a"}) == dict(x=-1, y=0, z=0, lx=0, ly=0)
    assert hf.axes_from({"left", "j"})["lx"] == -1 and hf.axes_from({"i", "up", "e"}) == dict(x=0, y=1, z=0, lx=0, ly=1)
    assert hf.axes_from({"x", "1"}) == dict.fromkeys(hf.AXES, 0.0)
    assert {hf.KEY_TOGGLE, hf.KEY_MODE, hf.KEY_STOP, hf.KEY_RESET}.isdisjoint(hf.KEYS)


def test_every_mapped_control_is_in_the_model_bank_with_its_limits():
    names = {p.name for p in fx.MODEL["params"]}
    for view, m in hf.MAP.items():
        assert set(m) == set(hf.AXES)
        assert all(n in names and rate > 0 for n, rate in m.values()), view
    assert hf.LIMITS["turn"] == (-1.0, 1.0, True) and hf.LIMITS["along"][2] and not hf.LIMITS["lane_x"][2]
    assert max(r for m in hf.MAP.values() for _, r in m.values()) * hf.FAST <= 2.0        # nothing whips round


def test_off_it_does_nothing_and_holds_nothing():
    h = hf.HumanFly()
    assert h.packet(0.0)["on"] is False and h.packet(0.0)["label"] is None and not h.holding(0.0)
    h.configure(dict(axes=dict(z=1.0)), 0.0)                     # keys while off are not kept
    assert run(h, 0.5, target(fly=True)) == [] and not h.holding(0.1)


def test_camera_in_a_fly_through_moves_along_across_and_looks():
    h, tg = on(axes=dict(z=1.0)), target(fly=True)
    cmds = run(h, 1.0, tg)
    assert {c["path"] for c in cmds} == {"clip/0/2/0/gen/along"} and all(c["cmd"] == "set" and c["g"] == "humanfly" for c in cmds)
    assert 0.15 < tg["values"]["along"] < 0.25                   # nearly a second at 0.25 a second, less the run-up
    h.configure(dict(axes=dict(z=0.0, x=1.0, y=-1.0, lx=1.0, ly=1.0)), 1.0)
    run(h, 1.0, tg, t0=1.0)
    v = tg["values"]
    assert v["lane_x"] > 0.3 and v["lane_y"] < -0.3 and v["look_x"] > 0.4 and v["look_y"] > 0.4
    assert v["turn"] == DEF["turn"] and v["size"] == DEF["size"]  # the model itself is not touched


def test_camera_round_an_object_comes_closer_and_orbits():
    h, tg = on(axes=dict(z=1.0, x=1.0)), target(fly=False)
    run(h, 1.0, tg)
    assert tg["values"]["close"] > 0.2 and tg["values"]["orbit"] > 0.1 and tg["values"]["lane_x"] == DEF["lane_x"]
    assert h.packet(1.0)["view"] == "object" and h.packet(1.0)["label"] == "FLY: CAMERA"


def test_the_toggle_gives_the_same_keys_to_the_model():
    h, tg = on(mode="model", axes=dict(x=1.0, z=1.0, ly=1.0, y=1.0)), target(fly=False)
    run(h, 1.0, tg)
    v = tg["values"]
    assert v["turn"] > 0.1 and v["size"] > DEF["size"] + 0.2 and v["tilt"] > DEF["tilt"] + 0.2 and v["roll"] > 0.1
    assert v["close"] == DEF["close"] and v["orbit"] == DEF["orbit"]
    assert h.packet(1.0)["label"] == "FLY: MODEL" and h.packet(1.0)["view"] == "model"
    h.configure(dict(mode="camera"), 1.0)                        # switching mode carries no speed over
    h.configure(dict(axes=dict.fromkeys(hf.AXES, 0.0)), 1.0)
    assert run(h, 0.5, tg, t0=1.0) == []


def test_speed_builds_up_and_dies_away_with_no_jump():
    h, tg = on(axes=dict(x=1.0)), target(fly=True)
    xs = [tg["values"]["lane_x"]]
    for i in range(30):
        run(h, 1 / 60, tg, t0=i / 60)
        xs.append(tg["values"]["lane_x"])
    steps = [b - a for a, b in zip(xs, xs[1:])]
    assert all(b >= a - 1e-12 for a, b in zip(steps, steps[1:])) and steps[0] < 0.25 * steps[-1]   # eases in
    assert max(b - a for a, b in zip(steps, steps[1:])) < 0.002                                    # no jerk
    h.configure(dict(axes=dict(x=0.0)), 0.5)
    after = run(h, 1.5, tg, t0=0.5)
    assert 5 < len(after) < 80                                    # it coasts for about a second, then is still
    assert run(h, 0.5, tg, t0=2.0) == [] and not h.moving()


@pytest.mark.parametrize("fps", [24, 30, 144])
def test_the_move_is_the_same_at_any_frame_rate(fps):
    a, b = target(fly=True), target(fly=True)
    run(on(axes=dict(x=1.0, lx=-1.0)), 1.0, a, fps=60)
    run(on(axes=dict(x=1.0, lx=-1.0)), 1.0, b, fps=fps)
    assert b["values"]["lane_x"] == pytest.approx(a["values"]["lane_x"], abs=0.012)
    assert b["values"]["look_x"] == pytest.approx(a["values"]["look_x"], abs=0.016)


def test_a_stalled_frame_does_not_throw_the_camera():
    h, tg = on(axes=dict(x=1.0)), target(fly=True)
    run(h, 0.5, tg)
    x = tg["values"]["lane_x"]
    for c in h.tick(5.0, 6.0, tg):
        tg["values"]["lane_x"] = c["value"]
    assert tg["values"]["lane_x"] - x <= 0.6 * hf.MAX_DT + 1e-9


def test_shift_is_faster_and_ctrl_slower():
    n, f, s = target(fly=True), target(fly=True), target(fly=True)
    run(on(axes=dict(x=1.0)), 0.6, n)
    run(on(axes=dict(x=1.0), fast=True), 0.6, f)
    run(on(axes=dict(x=1.0), slow=True), 0.6, s)
    assert f["values"]["lane_x"] > 1.8 * n["values"]["lane_x"] and s["values"]["lane_x"] < 0.4 * n["values"]["lane_x"]


def test_a_control_stops_at_its_end_and_a_heading_goes_round():
    h, tg = on(axes=dict(x=1.0), fast=True), target(fly=True)
    run(h, 4.0, tg)
    assert tg["values"]["lane_x"] == 1.0
    assert run(h, 0.2, tg, t0=4.0) == []                         # held against the end: nothing more is sent
    h.configure(dict(axes=dict(x=-1.0)), 4.2)
    assert run(h, 0.1, tg, t0=4.2)                               # and it comes straight back off it
    m, tm = on(mode="model", axes=dict(x=1.0), fast=True), target(turn=0.9)
    run(m, 1.0, tm)
    assert -1.0 <= tm["values"]["turn"] < 0.0                     # past 1 it is -1: the same heading


def test_space_stops_and_r_puts_back_what_the_hand_moved():
    h, tg = on(axes=dict(x=1.0, lx=1.0)), target(fly=True, lane_y=0.3)
    run(h, 1.0, tg)
    h.configure(dict(stop=True), 1.0)
    assert run(h, 0.5, tg, t0=1.0) == [] and tg["values"]["lane_x"] > 0.3
    h.configure(dict(reset=True), 1.5)
    cmds = run(h, 1 / 60, tg, t0=1.5)
    assert {c["path"].rsplit("/", 1)[1] for c in cmds} == {"lane_x", "look_x"}
    assert tg["values"]["lane_x"] == DEF["lane_x"] and tg["values"]["look_x"] == DEF["look_x"] and tg["values"]["lane_y"] == 0.3


def test_the_hand_holds_the_controls_until_idle_s_after_the_last_input():
    h = on(idle_s=5.0)
    assert not h.holding(0.0)                                    # switched on, nothing touched yet: the pilot may fly
    h.configure(dict(axes=dict(x=1.0)), 10.0)
    tg = target(fly=True)
    run(h, 0.5, tg, t0=10.0)
    assert h.holding(10.5) and h.packet(10.5)["active"] and h.packet(10.5)["moving"]
    h.configure(dict(axes=dict(x=0.0)), 10.5)
    run(h, 1.5, tg, t0=10.5)
    assert h.holding(15.4) and not h.packet(15.4)["moving"]       # (idle is counted from when the key was let go, at 10.5)
    assert not h.holding(15.6)
    h.configure(dict(on=False), 16.0)
    assert not h.holding(16.0)


def test_another_clip_coming_on_starts_from_rest():
    h, a = on(axes=dict(x=1.0)), target(fly=True)
    run(h, 1.0, a)
    b = target(fly=True, key="other")
    first = h.tick(1 / 60, 1.02, b)
    assert first and first[0]["value"] < 0.002                   # no speed carried onto the new clip
    h.configure(dict(reset=True), 2.0)
    h.tick(1 / 60, 2.02, b)
    assert a["values"]["lane_x"] > 0.3                            # reset never reaches back to the clip that left
    assert h.tick(1 / 60, 3.0, None) == []


@pytest.mark.parametrize("bad", [dict(mode="plane"), dict(on="yes"), dict(idle_s=0.2), dict(idle_s=float("nan")), dict(axes=dict(x=2.0)),
                                 dict(axes=dict(w=1.0)), dict(axes=[1]), dict(fast=1), dict(speed=3), dict(stop="now")])
def test_a_bad_command_changes_nothing(bad):
    h = on(mode="model", idle_s=20.0)
    with pytest.raises(ValueError):
        h.configure(dict(dict(on=True, mode="camera", idle_s=3.0), **bad), 1.0)
    assert h.mode == "model" and h.idle_s == 20.0 and h.on


def test_toggle_flips_on_and_the_mode():
    h = hf.HumanFly()
    h.configure(dict(toggle="on"), 0.0)
    assert h.on and h.mode == "camera"
    h.configure(dict(toggle="mode"), 0.0)
    assert h.mode == "model"
    h.configure(dict(toggle="mode"), 0.0)
    h.configure(dict(toggle="on"), 0.0)
    assert not h.on and h.mode == "camera"
    with pytest.raises(ValueError):
        h.configure(dict(toggle="everything"), 0.0)


def test_held_axes_let_go_by_themselves_when_nobody_repeats_them():
    """A panel that lost its connection, or a window that lost the focus, must not leave the camera flying."""
    h, tg = on(axes=dict(x=1.0)), target(fly=True)
    run(h, 1.0, tg)                                              # inside HOLD_S
    assert h.axes["x"] == 1.0
    h.configure(dict(axes=dict(x=1.0)), 1.0)                     # the sender says it again: held on
    run(h, 1.0, tg, t0=1.0)
    assert h.axes["x"] == 1.0
    run(h, hf.HOLD_S, tg, t0=2.0)
    assert h.axes["x"] == 0.0                                    # nothing for HOLD_S: let go
    x = tg["values"]["lane_x"]
    run(h, 2.0, tg, t0=2.0 + hf.HOLD_S)
    assert tg["values"]["lane_x"] - x < 0.12 and not h.moving()


def test_for_s_flies_for_that_long_then_lets_go():
    h, tg = on(axes=dict(z=1.0), for_s=3.0), target(fly=True)
    run(h, 2.9, tg)
    assert h.axes["z"] == 1.0 and tg["values"]["along"] > 0.45
    run(h, 0.2, tg, t0=2.9)
    assert h.axes["z"] == 0.0
    for bad in (0.0, 31.0, "long", True):
        with pytest.raises(ValueError):
            h.configure(dict(axes=dict(z=1.0), for_s=bad), 4.0)
    with pytest.raises(ValueError):
        h.configure(dict(for_s=2.0), 4.0)                        # for_s is how long the axes of the same command hold


def test_close_up_the_same_keys_turn_slower():
    """On the surface, or with a model that fills the picture, a turn sweeps far more of the screen: it is slowed."""
    far, near = target(close=0.0), target(close=1.0)
    run(on(axes=dict(x=1.0)), 1.0, far)
    run(on(axes=dict(x=1.0)), 1.0, near)
    assert near["values"]["orbit"] == pytest.approx(far["values"]["orbit"] * (1 - hf.NEAR), rel=0.02)
    small, big = target(size=0.85), target(size=2.55)
    run(on(mode="model", axes=dict(x=1.0)), 1.0, small)
    run(on(mode="model", axes=dict(x=1.0)), 1.0, big)
    assert big["values"]["turn"] == pytest.approx(small["values"]["turn"] / 3, rel=0.02)
    assert hf.near_scale("fly", "look_x", dict(close=1.0)) == 1.0 and hf.near_scale("object", "close", dict(close=1.0)) == 1.0


def test_the_fastest_turn_is_72_degrees_a_second():
    m, tg = on(mode="model", axes=dict(x=1.0), fast=True), target()
    run(m, 1.0, tg)
    a = tg["values"]["turn"]
    m.configure(dict(axes=dict(x=1.0)), 1.0)                       # still held (said again, as the senders do)
    run(m, 1.0, tg, t0=1.0)
    assert (tg["values"]["turn"] - a) * 180 == pytest.approx(72, abs=1.0)        # at full speed, a second of it (turn 1 = 180 degrees)
    assert hf.MAP["model"]["x"][1] * hf.FAST * 180 == pytest.approx(72)


def test_shift_gives_less_and_less_as_the_camera_nears_the_ends_of_close_aim_and_graze():
    """Review 2026-12-14: at the ends of close, aim and graze the lens scrapes the surface; Shift must not speed that up."""
    assert hf.fast_scale("object", dict(close=0.0, aim_x=0.0, aim_y=0.0, graze=0.0)) == hf.FAST
    assert hf.fast_scale("object", dict(close=0.5, aim_x=-0.5, aim_y=0.2, graze=0.3)) == hf.FAST
    assert 1.0 < hf.fast_scale("object", dict(close=0.7, aim_x=0.0, aim_y=0.0, graze=0.0)) < hf.FAST
    for end in (dict(close=1.0), dict(aim_x=-0.95), dict(aim_y=0.9), dict(graze=1.0)):
        assert hf.fast_scale("object", dict(dict(close=0.0, aim_x=0.0, aim_y=0.0, graze=0.0), **end)) == 1.0, end
    assert hf.fast_scale("fly", dict(close=1.0)) == hf.FAST and hf.fast_scale("model", dict(close=1.0)) == hf.FAST
    plain, shift = target(close=1.0, graze=1.0, aim_x=1.0, aim_y=1.0), target(close=1.0, graze=1.0, aim_x=1.0, aim_y=1.0)
    run(on(axes=dict(x=1.0)), 1.0, plain)
    run(on(axes=dict(x=1.0), fast=True), 1.0, shift)
    assert shift["values"]["orbit"] == pytest.approx(plain["values"]["orbit"])


def test_in_the_corner_the_camera_creeps():
    """Close, graze and an aim all at their ends: a small orbit sweeps a whole surface across the lens, so it creeps."""
    mid, corner = target(close=1.0), target(close=1.0, graze=1.0, aim_x=1.0, aim_y=1.0)
    run(on(axes=dict(x=1.0)), 1.0, mid)
    run(on(axes=dict(x=1.0)), 1.0, corner)
    assert corner["values"]["orbit"] == pytest.approx(mid["values"]["orbit"] * (1 - hf.CORNER), rel=0.03)
    assert corner["values"]["orbit"] * 180 < 2.0                  # under 2 degrees in the first second
