"""Play to the end through the engine: each automatic driver (the Full show, the co-pilot, the flight pilot, the
assistant and other AI senders) leaves a protected clip or the stable layer alone until the clip ends; a hand
replaces it at once."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from stage import engine as se  # noqa: E402
from stage import flightpilot as fp  # noqa: E402
from stage.clock import Clock  # noqa: E402
from stage.audio import FEATURE_KEYS  # noqa: E402


class FakeNow:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


class FakeAnalyzer:
    def __init__(self):
        self.f = {k: 0.0 for k in FEATURE_KEYS}

    def features(self):
        return dict(self.f)


@pytest.fixture
def env(tmp_path):
    now = FakeNow()
    an = FakeAnalyzer()
    root = tmp_path / "lib"
    root.mkdir()
    eng = se.Engine(root, tmp_path / "state", analyzer=an, clock=Clock(bpm=120.0, now=now), now=now)
    eng.now, eng.an = now, an
    yield eng
    eng.close()


def run(eng, seconds, dt=1 / 30):
    for _ in range(int(round(seconds / dt))):
        eng.now.t += dt
        eng.an.f["level"] = 0.6
        eng.an.f["kick_n"] = float(math.floor(eng.clock.state().beat))
        eng.frame(dt)


def film(seconds=20.0, play="once_hold"):
    return dict(id="film", name="Film", beats=seconds * 2, frames=int(seconds * 30), fps=30.0, kind="long", play=play,
                protect=True)


def loop(i):
    return dict(id=f"c{i}", name=f"Loop {i}", beats=4, frames=48, fps=24)


def fill(eng, long_seconds=20.0, play="once_hold"):
    eng.submit(dict(cmd="slot_set", deck=0, layer=0, column=0, clip=film(long_seconds, play)))
    for c in range(1, 4):
        eng.submit(dict(cmd="slot_set", deck=0, layer=0, column=c, clip=loop(c)))
    for c in range(4):
        eng.submit(dict(cmd="slot_set", deck=0, layer=1, column=c, clip=loop(10 + c)))
    run(eng, 0.1)


def layer_cell(eng, layer):
    p = eng.transport.state()["playing"].get(str(layer))
    return tuple(p["cell"]) if p and p.get("cell") else None


def start_film(eng):
    eng.submit(dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), source="panel")
    eng.submit(dict(cmd="launch_cell", deck=0, layer=1, column=0, unit="now"), source="panel")
    run(eng, 0.2)
    assert layer_cell(eng, 0) == (0, 0)


def test_the_full_show_composes_around_a_protected_clip_until_it_ends(env):
    fill(env, long_seconds=40.0)
    start_film(env)
    env.submit(dict(cmd="showpilot", on=True, style="flow", scene_bars=4))
    seen1 = set()
    for _ in range(38):                                     # 38 s of the 40 s film (a scene every 4 bars = 8 s)
        run(env, 1.0)
        assert layer_cell(env, 0) == (0, 0), "the Full show cut the protected clip"
        seen1.add(layer_cell(env, 1))
    assert len(seen1) >= 2                                   # the other layer did change
    assert 0 in env.showpilot.protect
    changed = False
    for _ in range(20):                                      # after its end the Full show may take the layer again
        run(env, 1.0)
        changed = changed or layer_cell(env, 0) != (0, 0)
    assert changed


def test_the_assistant_launch_waits_and_a_hand_launch_does_not(env):
    fill(env, long_seconds=6.0)
    start_film(env)
    env.submit(dict(cmd="launch_cell", deck=0, layer=0, column=1, unit="now"), source="assistant")
    run(env, 0.5)
    assert layer_cell(env, 0) == (0, 0)
    assert env.transport.state()["pending"]["unit"] == "end"
    run(env, 5.0)                                            # 5.7 s of the 6 s film
    assert layer_cell(env, 0) == (0, 0)
    run(env, 0.6)
    assert layer_cell(env, 0) == (0, 1)
    env.submit(dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), source="assistant")
    run(env, 0.3)
    assert layer_cell(env, 0) == (0, 0)                      # nothing protected played: no wait
    env.submit(dict(cmd="launch_cell", deck=0, layer=0, column=2, unit="now"), source="mcp")
    run(env, 0.3)
    assert layer_cell(env, 0) == (0, 0)
    env.submit(dict(cmd="launch_cell", deck=0, layer=0, column=3, unit="now"), source="panel")   # the performer
    run(env, 0.2)
    assert layer_cell(env, 0) == (0, 3)


def test_an_automatic_slot_edit_over_the_playing_protected_clip_waits_for_its_end(env):
    fill(env, long_seconds=4.0)
    start_film(env)
    env.submit(dict(cmd="slot_set", deck=0, layer=0, column=0, clip=loop(99)), source="agent")
    run(env, 2.0)
    assert env.comp.decks[0].slots[(0, 0)].clip_id == "film" and layer_cell(env, 0) == (0, 0)
    run(env, 2.3)
    assert env.comp.decks[0].slots[(0, 0)].clip_id == "c99"
    env.submit(dict(cmd="slot_set", deck=0, layer=1, column=1, clip=loop(98)), source="agent")   # not protected
    run(env, 0.1)
    assert env.comp.decks[0].slots[(1, 1)].clip_id == "c98"


def test_the_stable_layer_is_left_alone_by_the_full_show(env):
    for c in range(4):
        env.submit(dict(cmd="slot_set", deck=0, layer=0, column=c, clip=loop(c)))
        env.submit(dict(cmd="slot_set", deck=0, layer=1, column=c, clip=loop(10 + c)))
    env.submit(dict(cmd="layer_set", layer=0, stable=True))
    run(env, 0.1)
    start = dict(cmd="launch_cell", deck=0, layer=0, column=2, unit="now")
    env.submit(start, source="panel")
    env.submit(dict(cmd="showpilot", on=True, style="flow", scene_bars=4))
    run(env, 0.1)
    assert 0 in env.showpilot.protect
    # a 4-beat loop at 120 BPM ends every 2 s: an automatic change of the stable layer may only land on those lines
    env.submit(dict(cmd="launch_cell", deck=0, layer=0, column=1, unit="now"), source="assistant")
    started, cell, t, changes = 0.0, layer_cell(env, 0), 0.0, []
    for _ in range(int(40 * 30)):
        run(env, 1 / 30)
        t += 1 / 30
        now = layer_cell(env, 0)
        if now != cell:
            changes.append(t - started)
            started, cell = t, now
    assert changes, "the waiting change never landed"
    for gap in changes:
        assert abs(gap / 2.0 - round(gap / 2.0)) * 2.0 < 0.1, changes


def test_the_copilot_never_proposes_a_change_on_a_protected_layer(env):
    fill(env, long_seconds=30.0)
    start_film(env)
    env.submit(dict(cmd="copilot", on=True, every_bars=4))
    cued_layers = set()
    for _ in range(24):
        run(env, 1.0)
        cued_layers |= set(env.transport.state()["cued"])
        cued_layers |= set(map(str, env.transport.state()["cued_stops"]))
    assert "0" not in cued_layers
    assert 0 in env.copilot.brain.protect


def test_the_flight_pilot_only_moves_cameras_and_never_replaces_a_clip():
    pilot = fp.FlightPilot(seed=3)
    models = [dict(key="m", path="clip/0/0/0/gen", name="m", layer=0, playing=True,
                   values=dict(close=0.0, aim_x=0.0, aim_y=0.0, orbit=0.0, graze=0.0, glide=0.0, fly=0.0))]
    cmds = []
    for i in range(64 * 30):
        cmds += pilot.tick(i / 30.0 * 2.0, 4.0, models, active=True)
    assert cmds and {c["cmd"] for c in cmds} == {"set"}
