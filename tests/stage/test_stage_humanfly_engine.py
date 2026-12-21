"""Hands-on flying in the engine: the `humanfly` command, the playing model as its target, and the pilots standing by."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_stage_engine import env, errors, run, send  # noqa: E402,F401  (env is a fixture)
from test_stage_meshes import cube_glb  # noqa: E402

from stage import engine as se  # noqa: E402
from stage import obs  # noqa: E402


@pytest.fixture
def flying(env):
    d = env.root / "models"
    d.mkdir()
    (d / "cube.glb").write_bytes(cube_glb())
    send(env, dict(cmd="slot_from_model", deck=0, layer=0, column=0, model="cube"))
    send(env, dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now", transition=dict(kind="cut")))
    run(env, 2)
    assert errors(env) == []
    return env


def val(env, name, column=0):
    return env.comp.slot(0, 0, column).gen.base(name)


def test_the_live_packet_says_it_is_off_until_asked(env):
    run(env, 1)
    h = env.live()["humanfly"]
    assert h["on"] is False and h["mode"] == "camera" and h["active"] is False and h["label"] is None and h["on_output"] is False


def test_held_keys_turn_the_playing_model_and_the_camera_goes_round_it(flying):
    env = flying
    turn, orbit = val(env, "turn"), val(env, "orbit")
    send(env, dict(cmd="humanfly", on=True, mode="model", axes=dict(x=1.0)))
    run(env, 60)
    assert errors(env) == [] and val(env, "turn") > turn + 0.1 and val(env, "orbit") == orbit
    h = env.live()["humanfly"]
    assert h["on"] and h["active"] and h["moving"] and h["label"] == "FLY: MODEL" and h["target"] == "model:cube" and h["view"] == "model"
    send(env, dict(cmd="humanfly", mode="camera", axes=dict(x=1.0)))
    t = val(env, "turn")
    run(env, 60)
    assert val(env, "orbit") > orbit + 0.05 and val(env, "turn") == t and env.live()["humanfly"]["view"] == "object"
    send(env, dict(cmd="humanfly", stop=True))
    o = val(env, "orbit")
    run(env, 30)
    assert val(env, "orbit") == o
    send(env, dict(cmd="humanfly", reset=True), frames=3)
    assert val(env, "orbit") == orbit                               # the camera's own moves are put back (the model's were another mode's)


def test_with_no_model_playing_nothing_moves_and_nothing_fails(env):
    send(env, dict(cmd="humanfly", on=True, axes=dict(z=1.0)))
    run(env, 30)
    assert errors(env) == [] and env.live()["humanfly"]["target"] is None


def test_a_bad_command_is_an_error_line_and_changes_nothing(flying):
    env = flying
    send(env, dict(cmd="humanfly", on=True, mode="sideways"))
    assert "mode must be camera or model" in errors(env)[-1]["error"] and env.live()["humanfly"]["on"] is False


def test_flying_by_hand_does_not_pause_the_full_show(flying):
    env = flying
    assert "humanfly" in se.PILOT_NOT_OPERATOR
    before = env._pilot_ops
    send(env, dict(cmd="humanfly", on=True, axes=dict(x=1.0)))
    run(env, 30)
    assert env._pilot_ops == before                                  # neither the command nor the moves it makes count


def test_the_flight_pilot_stands_by_while_the_hand_has_it_and_comes_back_after_idle_s(flying, monkeypatch):
    env = flying
    ticks, resets = [], []
    monkeypatch.setattr(env.flight, "tick", lambda *a, **k: ticks.append(k.get("active")) or [])
    real_reset = env.flight.reset
    monkeypatch.setattr(env.flight, "reset", lambda: resets.append(1) or real_reset())
    env.showpilot.flight, env.showpilot.on, env.showpilot.paused = True, True, False
    monkeypatch.setattr(env, "_showpilot_frame", lambda *a, **k: None)
    run(env, 5)
    assert ticks and all(ticks)                                      # the pilot flies
    send(env, dict(cmd="humanfly", on=True, idle_s=2.0, axes=dict(x=1.0)))
    ticks.clear()
    run(env, 30)
    assert ticks == [] and env.live()["humanfly"]["active"]         # a hand on the keys: the pilot writes nothing
    assert 0 in env.showpilot.keep and 0 in env.live()["flight"]["holding"]    # and the Full show keeps that layer's model on
    send(env, dict(cmd="humanfly", axes=dict(x=0.0)))
    run(env, 60)                                                     # coasting, then inside idle_s
    assert ticks == [] and resets == []
    run(env, 150)                                                    # 2.5 s more: past idle_s
    assert ticks and resets == [1] and not env.live()["humanfly"]["active"]     # it starts again from where the hand left it


def test_taking_and_letting_go_are_in_the_session_log_as_the_hand_s(flying):
    env = flying
    log = obs.SessionLog(env.tmp / "state" / "sessions", clock=env.now, thread=False)
    env.attach_obs(log)

    def lines():
        log.flush()
        return [json.loads(ln) for p in sorted(Path(log.folder).glob("session_*.jsonl")) for ln in p.read_text("utf-8").splitlines()]

    env.submit(dict(cmd="humanfly", on=True, idle_s=1.0, axes=dict(x=1.0)), source="keyboard")
    run(env, 30)
    env.submit(dict(cmd="humanfly", axes=dict(x=0.0)), source="keyboard")
    run(env, 200)
    ev = [ln for ln in lines() if ln.get("kind") == "humanfly"]
    assert [e["what"] for e in ev] == ["took", "released"]
    assert ev[0]["actor"]["kind"] == "human" and ev[0]["actor"]["via"] == "keyboard"
    assert ev[0]["mode"] == "camera" and ev[0]["target"] == "model:cube" and ev[0]["view"] == "object"
    assert ev[1]["moved"]["orbit"] == pytest.approx(env.comp.slot(0, 0, 0).gen.base("orbit"), abs=1e-3)
    cmds = [ln for ln in lines() if ln.get("kind") == "cmd"]
    assert [c["cmd"] for c in cmds] == [dict(cmd="humanfly", on=True, idle_s=1.0, axes=dict(x=1.0))]
    # (the 60 steps a second are not written, and neither is a command that is only key state: axes, fast, slow, for_s)
    n = len(cmds)
    for c in (dict(axes=dict(z=1.0), fast=True), dict(axes=dict(z=0.0), slow=False), dict(axes=dict(x=0.5), for_s=1.0), dict(fast=False)):
        env.submit(dict(c, cmd="humanfly"), source="panel")
    env.submit(dict(cmd="humanfly", stop=True), source="panel")
    env.submit(dict(cmd="humanfly", axes=dict(x=7.0)), source="panel")          # a refused one is still written
    run(env, 3)
    more = [ln for ln in lines() if ln.get("kind") == "cmd"][n:]
    assert [(c["cmd"], c["ok"]) for c in more] == [(dict(cmd="humanfly", stop=True), True), (dict(cmd="humanfly", axes=dict(x=7.0)), False)]


def test_an_ai_cannot_move_what_the_hand_is_flying_but_the_human_s_own_slider_can(flying):
    env = flying
    send(env, dict(cmd="humanfly", on=True, idle_s=5.0, axes=dict(x=1.0)))
    run(env, 20)
    path = env.live()["humanfly"]["path"]
    assert path == "clip/0/0/0/gen"
    send(env, dict(cmd="humanfly", stop=True))
    orbit = val(env, "orbit")
    env.submit(dict(cmd="set", path=path + "/orbit", value=-0.5), source="mcp")
    env.submit(dict(cmd="set", path=path + "/close", value=0.9), source="assistant")
    run(env, 2)
    assert val(env, "orbit") == orbit and val(env, "close") != 0.9
    assert [e["error"] for e in errors(env)][-2:] == ["a human is flying this model by hand: its camera and pose are theirs until they let go"] * 2
    env.submit(dict(cmd="set", path=path + "/hue", value=0.3), source="mcp")       # a control the hand does not fly: free
    env.submit(dict(cmd="set", path=path + "/orbit", value=-0.5), source="panel")  # the human's own slider is the human
    n = len(errors(env))
    run(env, 2)
    assert len(errors(env)) == n and val(env, "orbit") == -0.5 and val(env, "hue") == pytest.approx(0.3)
    run(env, 60 * 6)                                                 # idle_s over: the model is anyone's again
    assert env.live()["humanfly"]["active"] is False
    env.submit(dict(cmd="set", path=path + "/orbit", value=0.25), source="mcp")
    run(env, 2)
    assert val(env, "orbit") == 0.25 and len(errors(env)) == n


def test_what_was_flown_is_one_undo_step_and_is_in_the_saved_show(flying):
    env = flying
    before = val(env, "orbit")
    send(env, dict(cmd="humanfly", on=True, axes=dict(x=1.0)))
    run(env, 45)
    send(env, dict(cmd="humanfly", stop=True))
    flown = val(env, "orbit")
    assert flown > before + 0.05
    saved = env.comp.to_json()
    saved = saved if isinstance(saved, str) else json.dumps(saved)
    again = type(env.comp).from_json(json.loads(saved) if not isinstance(env.comp.to_json(), str) else saved)
    assert again.slot(0, 0, 0).gen.base("orbit") == pytest.approx(flown)      # the flown value is the clip's value: a save holds it
    send(env, dict(cmd="undo"))
    assert val(env, "orbit") == before and errors(env) == []           # one undo puts the whole flight back


def test_with_two_models_playing_the_one_on_the_higher_layer_is_flown(flying):
    env = flying
    send(env, dict(cmd="slot_from_model", deck=0, layer=1, column=0, model="cube"))
    send(env, dict(cmd="launch_cell", deck=0, layer=1, column=0, unit="now", transition=dict(kind="cut")))
    run(env, 2)
    low = env.comp.slot(0, 0, 0).gen.base("orbit")
    send(env, dict(cmd="humanfly", on=True, axes=dict(x=1.0)))
    run(env, 30)
    assert errors(env) == [] and env.live()["humanfly"]["path"] == "clip/0/1/0/gen"
    assert env.comp.slot(0, 1, 0).gen.base("orbit") > 0.02 and env.comp.slot(0, 0, 0).gen.base("orbit") == low


@pytest.mark.parametrize("cmd", [
    dict(cmd="set", path="clip/0/00/0/gen/orbit", value=-0.5),                                  # another spelling of the same cell
    dict(cmd="set", path="clip/00/0/000/gen/close", value=0.9),
    dict(cmd="batch", owner="clip/0/0/0", cmds=[dict(cmd="set", path="clip/0/0/0/gen/hue", value=0.2),
                                                dict(cmd="set", path="clip/0/0/0/gen/orbit", value=-0.5)]),
    dict(cmd="slot_gen_preset", deck=0, layer=0, column=0, preset="flight_home"),
    dict(cmd="slot_randomize_gen", deck=0, layer=0, column=0, seed=3),
    dict(cmd="driver_add", path="clip/0/0/0/gen/orbit", spec=dict(kind="lfo", shape="sine", rate=1.0, mode="add", amount=0.5)),
    dict(cmd="driver_add", path="clip/0/00/0/gen/turn", spec=dict(kind="lfo", shape="sine", rate=1.0, mode="add", amount=0.5)),
    dict(cmd="set", path="clip/0/0/0/gen/orbit", value=-0.5, adjust="next"),
    dict(cmd="undo"),
    dict(cmd="redo"),
    dict(cmd="tl_add", kind="point", path="clip/0/0/0/gen/orbit", beat=4, value=-0.5),          # a timeline lane on a flown control
    dict(cmd="tl_add", kind="point", path="clip/0/00/0/gen/close", beat=0, value=0.9),
    dict(cmd="tl_undo"),
])
@pytest.mark.parametrize("source", ["mcp", "agent", "assistant"])
def test_an_ai_cannot_move_what_the_hand_is_flying_by_any_door(flying, cmd, source):
    """Review 2026-12-14: other spellings of the path, a batch, a preset, a randomize, a driver and undo all got through."""
    env = flying
    lanes0 = list(env.arr.lane_paths())
    send(env, dict(cmd="humanfly", on=True, idle_s=5.0, axes=dict(x=1.0)))
    run(env, 20)
    send(env, dict(cmd="humanfly", stop=True))
    gen = env.comp.slot(0, 0, 0).gen
    before = {n: gen.base(n) for n in se._humanfly.CONTROLS}, {n: len(gen._specs[n]) for n in se._humanfly.CONTROLS}, gen.base("hue")
    n = len(errors(env))
    env.submit(dict(cmd), source=source)
    run(env, 2)
    after = {n: gen.base(n) for n in se._humanfly.CONTROLS}, {n: len(gen._specs[n]) for n in se._humanfly.CONTROLS}, gen.base("hue")
    assert after == before and list(env.arr.lane_paths()) == lanes0
    assert [e["error"] for e in errors(env)][n:] == ["a human is flying this model by hand: its camera and pose are theirs until they let go"]


def test_the_same_commands_from_the_human_and_on_other_cells_go_through(flying):
    env = flying
    send(env, dict(cmd="slot_from_model", deck=0, layer=1, column=1, model="cube"))
    send(env, dict(cmd="humanfly", on=True, idle_s=5.0, axes=dict(x=1.0)))
    run(env, 20)
    send(env, dict(cmd="humanfly", stop=True))
    n = len(errors(env))
    env.submit(dict(cmd="set", path="clip/0/1/1/gen/orbit", value=0.4), source="mcp")           # another model: free
    env.submit(dict(cmd="slot_gen_preset", deck=0, layer=1, column=1, preset="flight_home"), source="mcp")
    env.submit(dict(cmd="batch", owner="clip/0/0/0", cmds=[dict(cmd="set", path="clip/0/0/0/gen/hue", value=0.2)]), source="mcp")   # no flown control in it
    env.submit(dict(cmd="slot_gen_preset", deck=0, layer=0, column=0, preset="flight_home"), source="panel")   # the human's own preset
    run(env, 3)
    assert errors(env)[n:] == [] and env.comp.slot(0, 0, 0).gen.base("hue") == pytest.approx(0.2)


def test_flying_by_hand_does_not_turn_the_flash_limiter_on_by_itself(flying):
    env = flying
    assert env.flash_limit_state() == dict(on=False, setting=False, auto=False, by=None)
    send(env, dict(cmd="humanfly", on=True, idle_s=2.0))
    send(env, dict(cmd="humanfly", axes=dict(x=1.0)))
    run(env, 5)
    assert env.flash_limit_state() == dict(on=False, setting=False, auto=False, by="humanfly")   # reported, not forced
    assert env.flash_limit_in_force() is False
    send(env, dict(cmd="humanfly", axes=dict(x=0.0)))
    run(env, 60 * 4)
    assert env.flash_limit_state() == dict(on=False, setting=False, auto=False, by=None)


def test_with_the_auto_setting_the_flash_limiter_is_in_force_while_the_hand_holds(flying):
    env = flying
    send(env, dict(cmd="settings", flash_limit_auto=True))
    send(env, dict(cmd="humanfly", on=True, idle_s=2.0))
    assert env.flash_limit_state()["on"] is False                    # switched on, nothing touched: nothing is limited
    send(env, dict(cmd="humanfly", axes=dict(x=1.0)))
    run(env, 5)
    assert env.flash_limit_state() == dict(on=True, setting=False, auto=True, by="humanfly")
    assert env.flash_limit_in_force() is True
    send(env, dict(cmd="humanfly", axes=dict(x=0.0)))
    run(env, 60 * 4)
    assert env.flash_limit_state() == dict(on=False, setting=False, auto=True, by=None)


def test_the_assistant_touches_flying_by_hand_only_when_asked():
    """Review 2026-12-14: like the autopilot, the Full show and the co-pilot (it changes what Space and R do)."""
    from stage import assistant as sa
    for text in ("let me fly the camera by hand", "switch FLY on", "fly-by-hand please", "I want WASD control", "hands-on flying, model mode",
                 "fly the model yourself for 3 seconds", "let me steer it", "steer the camera left a bit", "I'll steer the model",
                 "fly it manually", "let me fly the camera manually", "manual flight", "manual flying please"):
        assert sa.asks_for_fly(text), text
    for text in ("make it fly through the tunnel", "a slow flight over the face", "switch the co-pilot on", "play the full show",
                 "steer the full show toward calm", "steer the mood toward calm",
                 "set the tempo manually", "I cue manually tonight", "manual tempo please", "a manual for the fly-through", "", None):
        assert not sa.asks_for_fly(text), text
    for c in (dict(cmd="humanfly", on=True), dict(cmd="humanfly", toggle="on"), dict(cmd="humanfly", axes=dict(x=1.0), for_s=2.0),
              dict(cmd="humanfly", mode="model"), dict(cmd="humanfly", reset=True), dict(cmd="humanfly", idle_s=20),
              dict(cmd="humanfly", stop=True, on=True), dict(cmd="humanfly", stop=True, axes=dict(x=1.0))):
        assert sa.fly_needs_ask(c), c
    for c in (dict(cmd="humanfly", on=False), dict(cmd="humanfly", stop=True), dict(cmd="humanfly", stop=True, g="g12"),
              dict(cmd="set", path="comp/master", value=1)):
        assert not sa.fly_needs_ask(c), c
    src = (ROOT / "stage" / "assistant.py").read_text("utf-8")
    assert "fly_needs_ask(c) and not asks_for_fly(entry.get(\"text\", \"\"))" in src       # and the answer loop applies it


def hold(env, idle_s=30.0):
    send(env, dict(cmd="humanfly", on=True, idle_s=idle_s, axes=dict(x=-1.0)))
    run(env, 20)
    send(env, dict(cmd="humanfly", stop=True))


REFUSED = "a human is flying this model by hand: its camera and pose are theirs until they let go"


@pytest.mark.parametrize("cmd", ["look_apply", "preset_apply"])
@pytest.mark.parametrize("to", ["clip/0/0/0", "clip/0/00/0"])
def test_an_ai_cannot_put_a_saved_look_on_the_flown_cell(flying, cmd, to):
    """Re-review 2026-12-14: look_apply comes back from the worker as an internal look_ready, which is nobody's: the
    saved camera landed on the cell under the hand. It is refused at the door instead."""
    import time
    env = flying
    send(env, dict(cmd="set", path="clip/0/0/0/gen/orbit", value=0.4))
    send(env, dict(cmd="look_save", kind="clip", **{"from": "clip/0/0/0"}, name="cam", tags=[]))
    for _ in range(100):
        run(env, 2)
        if env.looks.list_looks():
            break
        time.sleep(0.02)
    lid = env.looks.list_looks()[0]["id"]
    hold(env)
    orbit, n = val(env, "orbit"), len(errors(env))
    assert abs(orbit - 0.4) > 0.02
    env.submit(dict(cmd=cmd, id=lid, to=to), source="mcp")
    for _ in range(30):
        run(env, 2)
        time.sleep(0.01)
    assert val(env, "orbit") == orbit and [e["error"] for e in errors(env)][n:] == [REFUSED]
    if cmd == "look_apply":                                           # the human's own Apply still works
        env.submit(dict(cmd=cmd, id=lid, to="clip/0/0/0"), source="panel")
        for _ in range(100):
            run(env, 2)
            if val(env, "orbit") == pytest.approx(0.4):
                break
            time.sleep(0.02)
        assert val(env, "orbit") == pytest.approx(0.4) and len(errors(env)) == n + 1


def test_an_ai_cannot_play_or_edit_a_timeline_lane_on_a_flown_control(flying):
    env = flying
    send(env, dict(cmd="tl_add", kind="point", path="clip/0/0/0/gen/orbit", beat=0, value=0.8))       # the human's own lane
    send(env, dict(cmd="tl_add", kind="point", path="layer/0/opacity", beat=0, value=1.0))
    pid = [i for i, path in env.arr._pt_index.items() if path.endswith("orbit")][0]
    other = [i for i, path in env.arr._pt_index.items() if path.endswith("opacity")][0]
    hold(env)
    orbit, n = val(env, "orbit"), len(errors(env))
    for c in (dict(cmd="tl_play"), dict(cmd="tl_seek", beat=0), dict(cmd="tl_set", id=pid, value=-0.9), dict(cmd="tl_move", id=pid, beat=2),
              dict(cmd="tl_remove", id=pid), dict(cmd="tl_redo")):
        env.submit(c, source="mcp")
    run(env, 4)
    assert [e["error"] for e in errors(env)][n:] == [REFUSED] * 6 and val(env, "orbit") == orbit
    assert env.arr.get(pid)["value"] == 0.8 and not env.live()["timeline"]["playing"]
    env.submit(dict(cmd="tl_set", id=other, value=0.5), source="mcp")                                 # a lane the hand does not fly
    env.submit(dict(cmd="tl_stop"), source="mcp")                                                     # stopping is always allowed
    run(env, 2)
    assert len(errors(env)) == n + 6 and env.arr.get(other)["value"] == 0.5


def test_an_ai_may_play_a_timeline_that_has_no_lane_on_a_flown_control(flying):
    env = flying
    send(env, dict(cmd="tl_add", kind="point", path="layer/0/opacity", beat=0, value=1.0))
    hold(env)
    n = len(errors(env))
    env.submit(dict(cmd="tl_play"), source="mcp")
    run(env, 2)
    assert errors(env)[n:] == [] and env.live()["timeline"]["playing"]


def test_ai_undo_is_refused_for_every_cell_while_the_hand_holds_and_free_again_after(flying):
    """Undo is one stack for the whole show: there is no undoing "another cell" without risking the flight."""
    env = flying
    send(env, dict(cmd="set", path="layer/0/opacity", value=0.5))
    hold(env, idle_s=2.0)
    n = len(errors(env))
    env.submit(dict(cmd="undo"), source="assistant")
    run(env, 2)
    assert [e["error"] for e in errors(env)][n:] == [REFUSED]
    run(env, 60 * 3)
    env.submit(dict(cmd="undo"), source="assistant")
    run(env, 2)
    assert len(errors(env)) == n + 1
