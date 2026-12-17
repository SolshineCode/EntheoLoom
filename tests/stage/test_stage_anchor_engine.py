"""Morph anchors in the engine: the `anchors` command, the live packet, and models joining a chain."""
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_stage_anchor_agent import Finder, write_model  # noqa: E402
from test_stage_anchor_find import head  # noqa: E402
from test_stage_engine import env, errors, run, send  # noqa: E402,F401  (env is a fixture)

from stage import anchor_agent as ag  # noqa: E402
from stage import anchors as an  # noqa: E402
from stage import assistant  # noqa: E402
from stage import engine as se  # noqa: E402

FACE = dict(eye_l=[-0.25, 0.3, 0.6], eye_r=[0.25, 0.3, 0.6], mouth=[0.0, -0.2, 0.65])


@pytest.fixture
def faces(env, monkeypatch):
    monkeypatch.setattr(ag, "PANEL", 160)
    monkeypatch.setattr(ag, "VIEW", 224)
    d = env.root / "models"
    t = head(40)
    for n in ("alpha", "beta", "gamma"):
        write_model(d, n, t)
    env.dir = d
    return env


def settle(env, s=60.0):
    """Until the file worker and the desk have nothing left to do, then a fresh live packet."""
    t0, calm = time.monotonic(), 0
    while calm < 2:
        run(env, 1)
        env.flush(5.0)
        calm = calm + 1 if env.anchor_desk.idle() else 0
        assert time.monotonic() - t0 < s
        time.sleep(0.01)
    env.flush(5.0)
    env.now.advance(0.3)
    run(env, 1)


def test_anchors_are_set_and_cleared_by_command_and_the_live_packet_says_so(faces):
    env = faces
    assert env.live()["anchors"] == dict(agent=None, auto=False, busy=None, queued=0, recent=[], auto_used=0, auto_limit=15)
    env.submit(dict(cmd="anchors", model="alpha", op="set", points=FACE), source="panel")
    settle(env)
    assert errors(env) == [] and an.load(env.dir, "alpha")["provenance"]["method"] == "hand"
    assert env.live()["anchors"]["recent"][-1] == dict(model="alpha", status="placed", method="hand")
    send(env, dict(cmd="anchors", model="alpha", op="clear"))
    settle(env)
    assert an.load(env.dir, "alpha") is None
    send(env, dict(cmd="anchors", model="nope", op="clear"))
    env.now.advance(0.3)
    run(env, 1)
    assert "must be a 3D model" in str(errors(env)[-1])


def test_setting_anchors_does_not_take_the_full_show_from_its_pilot_and_is_no_undo_step(faces):
    env = faces
    assert "anchors" in se.PILOT_NOT_OPERATOR and "anchors" in se._ENGINE_CMDS
    edit = env._edit
    send(env, dict(cmd="anchors", model="alpha", op="set", points=FACE))
    assert env._edit == edit                                         # the show is not changed: anchors belong to the model's file


def test_a_model_joining_a_morph_chain_gets_anchors_in_the_background(faces):
    env = faces
    env.anchor_desk.agent = Finder()
    env.anchor_desk.agent.folder = env.dir
    env.anchor_desk.auto = True                                      # --anchor-agent on
    an.save(env.dir, "beta", FACE)
    send(env, dict(cmd="slot_from_model", deck=0, layer=0, column=0, model="alpha"))
    send(env, dict(cmd="slot_morph", deck=0, layer=0, column=0, models=["beta", "gamma"]))
    env.now.advance(1.5)
    settle(env)
    assert errors(env) == []
    got = {n: an.load(env.dir, n) for n in ("alpha", "beta", "gamma")}
    assert got["alpha"]["provenance"]["method"] == "agent" and got["gamma"]["provenance"]["method"] == "agent"
    assert got["beta"]["provenance"]["method"] == "hand"             # what is there is left alone
    st = env.live()["anchors"]
    assert st["agent"] == "finder" and st["auto_used"] == 2 and {r["model"] for r in st["recent"]} == {"alpha", "gamma"}
    calls = env.anchor_desk.agent.calls
    env.now.advance(5.0)
    settle(env)
    assert env.anchor_desk.agent.calls == calls                      # once: not asked again every second


def test_by_default_nothing_is_placed_unasked_and_no_agent_is_called(faces):
    env = faces
    env.anchor_desk.agent = Finder()
    env.anchor_desk.agent.folder = env.dir
    send(env, dict(cmd="slot_from_model", deck=0, layer=0, column=0, model="alpha"))
    send(env, dict(cmd="slot_morph", deck=0, layer=0, column=0, models=["beta"]))
    env.now.advance(1.5)
    settle(env)
    assert an.load(env.dir, "alpha") is None and an.load(env.dir, "beta") is None
    assert env.live()["anchors"]["auto"] is False and env.anchor_desk.agent.calls == 0


def test_the_in_app_assistant_may_not_send_it_and_agents_reach_it_by_their_own_tool(faces):
    e = assistant.COMMANDS["anchors"]
    assert e["allow"] is False and "stage_anchors" in e["why"]


def test_allowing_more_agent_placings_is_a_panel_command_with_a_confirming_yes(faces):
    env = faces
    env.submit(dict(cmd="anchors", op="more", confirm=True), source="agent")
    env.submit(dict(cmd="anchors", op="more"), source="panel")
    settle(env)
    assert env.live()["anchors"]["auto_limit"] == 15 and len(errors(env)) == 2
    assert "operator" in str(errors(env)[0]) and "confirm" in str(errors(env)[1])
    env.submit(dict(cmd="anchors", op="more", confirm=True), source="panel")
    settle(env)
    assert env.live()["anchors"]["auto_limit"] == 30 and len(errors(env)) == 2
    assert env.live()["anchors"]["recent"][-1]["status"] == "allowed"


def test_an_ai_s_command_over_anchors_placed_by_hand_is_refused_by_the_stage_itself(faces):
    env = faces
    env.submit(dict(cmd="anchors", model="alpha", op="set", points=FACE), source="panel")
    settle(env)
    for c in (dict(cmd="anchors", model="alpha", op="clear"), dict(cmd="anchors", model="alpha", op="find")):
        env.submit(c, source="agent")
    settle(env)
    assert len(errors(env)) == 2 and all("placed by hand" in str(e) for e in errors(env))
    assert an.load(env.dir, "alpha")["provenance"]["method"] == "hand"
