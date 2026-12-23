"""stage/changes.py: who changed what, for the panel; and the Full show's pause (TAKE OVER)."""
import json
import sys
from pathlib import Path

import pytest

from stage import changes, showpilot

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_stage_engine import env, run  # noqa: E402,F401


def test_a_hand_an_ai_a_playlist_and_an_unknown_program_are_told_apart():
    c = changes.Changes()
    c.note("panel", None, dict(cmd="go"), True, 1.0)
    c.note("agent", dict(client=dict(name="claude-code", version="1")), dict(cmd="cue_column", deck=0, column=2), True, 2.0)
    c.note("autopilot", None, dict(cmd="launch_cell", deck=0, layer=1, column=2), True, 3.0)
    c.note(None, dict(via="http"), dict(cmd="go"), True, 4.0)
    assert [(e["by"], e["name"]) for e in c.packet(4.0)] == [("you", "panel"), ("ai", "claude-code"), ("playlist", "autopilot"), ("other", "http")]
    assert [e["ago"] for e in c.packet(4.0)] == [3.0, 2.0, 1.0, 0.0]


def test_a_drag_is_one_change_and_a_new_hand_is_a_new_one():
    c = changes.Changes()
    for i in range(20):
        c.note("panel", None, dict(cmd="set", path="layer/1/opacity", value=i / 20), True, i * 0.1)
    c.note("assistant", None, dict(cmd="set", path="layer/1/opacity", value=0.1), True, 2.1)
    p = c.packet(2.1)
    assert len(p) == 2 and p[0]["cmd"]["value"] == 0.95 and p[1]["by"] == "ai"
    assert p[1]["n"] > p[0]["n"]


def test_two_faders_moved_at_once_are_two_changes():
    c = changes.Changes()
    for i in range(30):
        c.note("panel", None, dict(cmd="set", path=f"layer/{i % 2}/opacity", value=i / 30), True, i * 0.05)
    assert [e["cmd"]["path"] for e in c.packet(1.5)] == ["layer/0/opacity", "layer/1/opacity"]


def test_the_engine_reports_the_panel_midi_and_a_refused_agent(env):  # noqa: F811
    eng = env
    eng.submit(dict(cmd="set", path="comp/master", value=0.5), source="panel")
    eng.submit(dict(cmd="layer_remove", layer=99), source="agent", who=dict(client=dict(name="claude-code")))
    run(eng, 2)
    eng._midi_emit(dict(cmd="set", path="comp/crossfade", value=0.25))
    run(eng, 2)
    got = [(e["by"], e["name"], e["ok"]) for e in eng.live()["changes"]]
    assert got == [("you", "panel", True), ("ai", "claude-code", False), ("you", "midi", True)], got
    assert not eng._who


def test_it_is_short_and_holds_no_free_text():
    c = changes.Changes()
    for i in range(50):
        c.note("panel", None, dict(cmd="slot_text", deck=0, layer=0, column=i, text="a private sentence", font="x" * 500), True, float(i))
    c.note("panel", None, dict(cmd="show_save", name="a private name"), True, 60.0)
    text = json.dumps(c.packet(60.0))
    assert "private" not in text and len(c.packet(60.0)) == changes.KEEP and len(text) < 1500


def test_looking_around_and_the_small_moves_of_the_full_show_are_not_changes():
    c = changes.Changes()
    c.note("panel", None, dict(cmd="select", layer=1), True, 0.0)
    c.note("showpilot", None, dict(cmd="set", path="layer/0/opacity", value=0.9), True, 0.0)
    c.note("startup", None, dict(cmd="autopilot", on=False), True, 0.0)
    c.note("panel", None, "nonsense", True, 0.0)
    assert c.packet(0.0) == []
    c.note("agent", None, dict(cmd="go"), False, 0.0)
    assert c.packet(0.0)[0]["ok"] is False                      # what an AI tried and was refused is shown too


def test_the_full_show_pauses_on_request_without_moving_anything():
    sp = showpilot.ShowPilot(seed=0)
    sp.configure(dict(cmd="showpilot", on=True))
    assert sp.configure(dict(cmd="showpilot", on=True, pause=True)) == []
    assert sp.packet()["paused_by_operator"] is True
    sp.configure(dict(cmd="showpilot", on=True, style="calm"))
    assert sp.packet()["paused_by_operator"] is True            # a setting is not a hand-back
    sp.configure(dict(cmd="showpilot", on=True, resume=True))
    assert sp.packet()["paused_by_operator"] is False
    off = showpilot.ShowPilot(seed=0)
    off.configure(dict(cmd="showpilot", on=False, pause=True))
    assert off.packet()["on"] is False                          # pausing never starts it
    with pytest.raises(ValueError):
        sp.configure(dict(cmd="showpilot", on=True, pause="yes"))
