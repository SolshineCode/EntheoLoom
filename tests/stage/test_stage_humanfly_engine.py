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
    assert [c["cmd"]["cmd"] for c in cmds] == ["humanfly", "humanfly"]          # the 60 steps a second are not written one by one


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
