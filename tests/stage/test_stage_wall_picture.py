"""The `blocks` transition as it looks (stage.mapping.blocks, output_pass, render.wallover): no holes, no jump at either end, dark in a blackout. Small and off screen."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage import walltrans as wt  # noqa: E402
from stage.mapping import blocks as B, room as R  # noqa: E402
from test_stage_blocks import THING, WALL, blocks, room_file  # noqa: E402,F401
from test_stage_render import draw, env, layer, plan, shot  # noqa: E402,F401
from test_stage_room_look import ON, SIZE, Show, box, ctx, store  # noqa: E402,F401

BEAT = B.Beat().step({}, 0.03, 1.0)


def at(phase, shows=False, **more):
    return dict(dict(phase=phase, shows=shows, soft=0.35, x=0.0, y=0.0, dir=1), **more)


def frame(b, g, run, size=(320, 180), rays=1, n=1, rise=1.0, **v):
    x = dict(R.DEFAULTS, room_blink=0.0, room_ripple=0.0, **v)
    for _ in range(n):
        s = B.settings(x, g, 1.0, 1 / 30, BEAT, rays=rays, run=run, rise=rise)
        b.draw(g, size, s, run=run)
    return np.frombuffer(b.target[1].read(components=4), np.uint8).reshape(size[1], size[0], 4)[::-1].astype(int)


@pytest.fixture(params=["flat", "wide", "tall", "room"])
def place(request, tmp_path):
    return dict(flat=lambda: B.flat((320, 180)), wide=lambda: B.flat((960, 180)), tall=lambda: B.flat((180, 320)), room=lambda: B.load(room_file(tmp_path)))[request.param]()


@pytest.mark.parametrize("cell", [0.015, 0.04, 0.15])
def test_every_block_lands_before_the_push_and_is_gone_at_the_end(place, cell):
    f = B.Flights(place, B.viewer(place, 0, 0, 0, 0), cell)
    land, leave = f.land[f.seen], f.leave[f.seen]
    assert len(land) > 4 and land.min() >= B.LAND - 1e-6 and land.max() <= wt.SWEEP + 1e-6 and leave.min() >= wt.BREAK - 1e-6 and leave.max() + B.LEAVE <= 1 + 1e-6
    assert len(f.flying(0.0)) == 0 and len(f.flying(0.4)) == 0 and len(f.flying(1.0)) == 0 and not f.there(0.0).any() and f.there(0.4).all() and not f.there(0.999).any()
    for p in np.linspace(0, 1, 60):                                  # a block is in the wall, on its way, or not there: never two of them
        fly = f.flying(p)
        there = f.there(p)
        assert not there[fly[:, 1].astype(int), fly[:, 0].astype(int)].any()


def test_it_breaks_open_where_the_shape_is():
    g = B.flat((320, 180))
    for at_ in ((0.2, 0.05), (-0.25, -0.1)):
        f = B.Flights(g, np.zeros(3), 0.02, at_)
        y, x = np.argwhere(f.leave < wt.BREAK + 0.03).mean(0) - B.GRID / 2
        assert abs(x * 0.02 - at_[0]) < 0.05 and abs(y * 0.02 - at_[1]) < 0.05


def test_nothing_at_both_ends_and_no_hole_between(blocks, place):  # noqa: F811
    size = (320, 180)
    for p in (0.0, 1.0):
        assert frame(blocks, place, at(p), size).max() == 0, "the scene alone"
    for p in (0.301, 0.4, 0.4999):
        a = frame(blocks, place, at(p), size, rays=2, n=20, room_shape=1.0, room_depth=0.2)
        assert (a[..., 3] == 255).all() and a[..., :3].max() > 60, "the scenes change behind a whole wall"
    half = frame(blocks, place, at(0.75), size)
    assert 0.02 < (half[..., 3] == 255).mean() < 0.98
    assert ((half[..., 3] > 20) & (half[..., 3] < 250) & (half[..., :3].max(-1) == 0)).sum() > 20, "blocks throw their shadow on the next scene"


def test_the_whole_wall_of_a_transition_is_the_living_wall_itself(blocks, tmp_path):  # noqa: F811
    g = B.load(room_file(tmp_path))
    look = dict(room_shape=1.0, room_depth=0.15, room_seen=1.0, room_vy=0.3)
    a = frame(blocks, g, None, rays=2, n=90, **look)
    b = frame(blocks, g, at(0.301, True), rays=2, **look)
    assert np.abs(a - b).max() <= 2, "so nothing jumps when it starts from a wall that is there"


def test_no_step_of_it_jumps(blocks):  # noqa: F811
    g, was, moved, most = B.flat((320, 180)), None, None, (0.0, 0)
    for p in np.linspace(0, 1, 480):                                  # 8 seconds at 60 frames
        a = frame(blocks, g, at(p))
        if was is not None:
            now = (np.abs(a - was).mean(), abs(a.mean() - was.mean()))      # how much moves, and how much brighter or darker it gets
            if moved is not None:
                most = max(most, (abs(now[0] - moved[0]) + now[1], round(p, 4)))
            moved = now
        was = a
    assert most[0] < 4.0, most


def test_on_the_mapped_walls_the_thing_stays_free_and_a_blackout_is_black(ctx):  # noqa: F811
    show = Show(ctx, store(WALL, THING), grey=90)
    run = lambda p, **k: dict(at(p, **k), room=True)
    base = show.frame()
    assert (show.frame(wall=run(0.0)) == base).all() and (show.frame(wall=run(1.0)) == base).all()
    a = show.frame(wall=run(0.4), dt=0.03)
    assert (a[70:130, 130:190] == 90).all(), "the thing goes on showing the film"
    assert not (np.abs(a[20:50, 20:100] - 90).max(-1) < 3).mean() > 0.2
    show.st.dark = True
    for p in (0.1, 0.4, 0.75):
        assert show.frame(wall=run(p), dark=True).max() == 0
    show.st.dark = False
    assert show.frame(wall=run(0.4), master=0.0).max() == 0
    show.st.room.lean = "simple"
    assert (show.frame(wall=run(0.4)) == base).all(), "not in Lean Mode: the scenes fade"


def test_a_wall_that_was_there_does_not_come_back(ctx):  # noqa: F811
    show = Show(ctx, store(WALL), grey=90)
    on = dict(ON, room_kind=2.0, room_strength=2.0)
    for _ in range(12):
        wall = show.frame(values=on, dt=0.05)
    first = show.frame(values=on, wall=dict(at(wt.SWEEP, True), room=True))
    assert np.abs(first - wall).max() <= 3
    assert (show.frame(values=on, wall=dict(at(1.0, True), room=True))[30:170, 30:290] == 90).all()
    show.st.room.gone = True
    assert (show.frame(values=on)[30:170, 30:290] == 90).all(), "though the look is still on"
    show.frame(values=dict(on, room_on=0.0))
    assert not show.st.room.gone and np.abs(show.frame(values=on, dt=0.05)[30:170, 30:290] - 90).max() > 30


def test_over_the_whole_picture_without_a_measured_room(env):  # noqa: F811
    look = lambda p_: np.rint(np.asarray(shot(env, p_), float)[..., :3] * (255 if np.asarray(shot(env, p_)).max() <= 1.001 else 1)).astype(int)
    p = lambda phase, **k: dict(plan(layer([draw("red")]), **k), wall=at(phase), room={})
    red = look(plan(layer([draw("red")])))
    assert np.abs(look(p(0.0)) - red).max() <= 1 and np.abs(look(p(1.0)) - red).max() <= 1
    a = look(p(0.4))
    assert (np.abs(a - red).max(-1) > 8).mean() > 0.97, "covered"
    assert look(p(0.4, master=0.0)).max() == 0
    assert np.abs(look(dict(p(0.4), wall=dict(at(0.4), room=True))) - red).max() <= 1, "the mapped walls show it instead"
    assert env["comp"].stats()["last_error"] in (None, "")


# ------------------------------------------------------------------ Rise

def test_a_rise_comes_up_stays_and_sinks_without_a_jump():
    st, v = R.State(), dict(room_on=1.0, room_kind=2.0, room_rise_s=2.0, room_rise_hold=1.0)
    st.frame(v, 1 / 60)
    st.raise_("go")
    seen = [st.rise]
    for _ in range(60 * 8):
        st.frame(v, 1 / 60)
        seen.append(st.rise)
    step = np.abs(np.diff(seen))
    assert step.max() < 0.03 and min(seen[:130]) < 0.01 and max(seen[200:330]) == 1.0 and seen[-1] == 0.0, "it sinks first, then rises, and ends flat"
    st.raise_("stop")
    for _ in range(150):
        st.frame(v, 1 / 60)
    assert st.rise == 1.0


def test_again_and_again_by_its_control_alone_and_reset_when_the_look_goes_off():
    st, v = R.State(), dict(room_on=1.0, room_kind=2.0, room_rise_s=0.5, room_rise_hold=0.2, room_rise_again=1.0)
    seen = []
    for _ in range(60 * 10):
        st.frame(v, 1 / 60)
        seen.append(st.rise)
    ups = ((np.array(seen[1:]) >= 1.0) & (np.array(seen[:-1]) < 1.0)).sum()
    assert ups >= 4 and np.abs(np.diff(seen)).max() < 0.08
    for _ in range(60):
        st.frame(dict(v, room_rise_again=0.0), 1 / 60)
    assert st.rise == 1.0
    st.raise_("go")
    st.frame(v, 0.3)
    st.frame(dict(v, room_on=0.0), 1 / 60)
    assert st.rise == 1.0 and st._rise is None


def test_the_command_starts_a_rise():
    st = store(WALL)
    st.command(dict(cmd="surf", op="wall", rise="go"))
    assert st.room._rise is not None
    with pytest.raises(ValueError):
        st.command(dict(cmd="surf", op="wall", rise="maybe"))
