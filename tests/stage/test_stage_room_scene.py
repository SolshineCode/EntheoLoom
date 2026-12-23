"""A Room look as the next scene: brought along by a column or by `room_go`, and put on behind the wall of blocks, or within another transition."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage import walltrans as wt  # noqa: E402
from stage.mapping import room as R  # noqa: E402
from test_stage_engine import env, errors, run, send, slot_cell  # noqa: E402,F401
from test_stage_room_look import ON, Show, WALL, ctx, store  # noqa: E402,F401

EYES = dict(room_on=1.0, room_kind=1.0, room_hue=0.4)
BLOCKS = dict(kind="blocks", unit="seconds", seconds=1.0, beats=8)
base = lambda e, k: e.comp.bank.base(k)


def test_a_look_is_checked():
    assert R.clean_look(None) is None and R.clean_look(dict(room_on=1, room_hue=7, model="jaguar_face")) == dict(room_on=1.0, room_hue=1.0, model="jaguar_face")
    for bad in ({}, 3, dict(room_vx=1), dict(master=1), dict(room_on="1"), dict(room_on=float("nan")), dict(model="../x"), dict(room_on=True)):
        with pytest.raises(ValueError):
            R.clean_look(bad)


def test_one_command_changes_the_look_behind_the_wall(env):  # noqa: F811
    send(env, dict(cmd="room_go", look=dict(EYES), unit="now", transition=dict(BLOCKS)), frames=2)
    assert errors(env) == [] and env._plan["wall"] is not None and base(env, "room_on") == 0
    changed = None
    for i in range(70):
        run(env)
        if changed is None and base(env, "room_on") == 1:
            changed = env._plan["wall"]["phase"]
            assert env.mapping.room.fade < 0.35, "at its darkest moment"
    assert wt.SWAP[0] <= changed <= wt.BREAK
    assert env._plan["wall"] is None and base(env, "room_kind") == 1 and base(env, "room_hue") == pytest.approx(0.4) and env.mapping.room.fade == 1.0
    assert not env.mapping.room.gone, "the look stays on after the wall has gone"


def test_from_the_living_wall_to_another_look(env):  # noqa: F811
    send(env, dict(cmd="set", path="comp/room_kind", value=2.0), dict(cmd="set", path="comp/room_on", value=1.0), frames=3)
    send(env, dict(cmd="room_go", look=dict(EYES), unit="now", transition=dict(BLOCKS)), frames=3)
    assert env._plan["wall"]["shows"] and env.mapping.room.wall["values"]["room_kind"] == 2
    run(env, 40)
    assert base(env, "room_hue") == pytest.approx(0.4) and env.mapping.room.wall["values"]["room_hue"] == 0, "the wall keeps the colours it had"
    run(env, 40)
    assert env._plan["wall"] is None and base(env, "room_on") == 1 and base(env, "room_kind") == 1 and not env.mapping.room.gone


def test_a_column_brings_its_look_along_and_one_without_leaves_it(env):  # noqa: F811
    for col in (0, 1, 2):
        slot_cell(env, 0, col)
    send(env, dict(cmd="column_set", deck=0, column=1, room=dict(EYES)), dict(cmd="column_set", deck=0, column=2, room=dict(room_on=0)), frames=2)
    assert env.mapping.room.soon, "what it needs is made beforehand"
    go = lambda c, **k: send(env, dict(cmd="cue_column", deck=0, column=c), dict(cmd="go", unit="now", **k), frames=2)
    go(0, transition=dict(BLOCKS))
    run(env, 70)
    assert base(env, "room_on") == 0
    go(1, transition=dict(BLOCKS))
    run(env, 70)
    assert base(env, "room_on") == 1
    go(0, transition=dict(kind="cut", beats=0))
    assert base(env, "room_on") == 1
    go(2, transition=dict(kind="fade", beats=1))
    assert base(env, "room_on") == 1
    run(env, 60)
    assert base(env, "room_on") == 0 and errors(env) == []


def test_it_is_saved_with_the_show_and_taken_back_like_other_column_options(env):  # noqa: F811
    send(env, dict(cmd="column_set", deck=0, column=1, room=dict(EYES, model="owl_face")))
    d = env.comp.to_json()["decks"][0]["column_opts"]
    assert d["1"]["room"]["model"] == "owl_face"
    send(env, dict(cmd="undo"))
    assert "1" not in env.comp.to_json()["decks"][0]["column_opts"]


@pytest.mark.parametrize("at", [5, 24, 30, 45])
def test_another_look_in_the_middle_of_it(env, at):  # noqa: F811
    send(env, dict(cmd="room_go", look=dict(EYES), unit="now", transition=dict(BLOCKS)), frames=at)
    was = env._plan["wall"]["phase"]
    send(env, dict(cmd="room_go", look=dict(room_hue=0.8), unit="now", transition=dict(BLOCKS)), frames=1)
    for _ in range(200):
        phase = (env._plan["wall"] or dict(phase=was))["phase"]
        assert abs(phase - was) < 0.05 or phase > 0.97
        was = phase
        run(env)
    assert env._plan["wall"] is None and base(env, "room_hue") == pytest.approx(0.8) and env.mapping.room.fade == 1.0


def test_the_wall_lies_over_the_old_look_then_over_the_new_one(ctx):  # noqa: F811
    show = Show(ctx, store(WALL), grey=90)
    run_ = lambda p: dict(phase=p, shows=False, soft=0.35, x=0.0, y=0.0, dir=1, room=True)
    lines = dict(ON, room_strength=1.5)
    old = show.frame(values=lines)
    assert (show.frame(values=lines, wall=run_(0.0)) == old).all()
    whole = show.frame(values=lines, wall=run_(0.45))
    new = dict(ON, room_kind=1.0, room_hue=0.5)
    assert np.abs(show.frame(values=new, wall=run_(0.45)) - whole).max() <= 2, "behind the whole wall nothing shows"
    eyes = show.frame(values=new, wall=run_(1.0))
    assert (eyes == show.frame(values=new)).all() and np.abs(eyes - old).mean() > 5
