"""Hand play through the engine: the command `hands_play`, what is saved, and what agents read."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage.mapping import things as T  # noqa: E402
from test_stage_engine import env, errors, run, send  # noqa: E402,F401
from test_stage_things import room  # noqa: E402


def furnished(env):  # noqa: F811
    m = env.mapping
    rows, (w, h) = json.loads(json.dumps(room().output().set.surfaces)), m.output().size
    for s in rows:                                                       # as large as this output: beside the mapped surfaces no hand plays
        s["corners"] = [[x * w / 320, y * h / 200] for x, y in s["corners"]]
        if "cut" in s:
            s["cut"]["rings"] = [[[x * w / 320, y * h / 200] for x, y in r] for r in s["cut"]["rings"]]
    m.command(dict(cmd="surf", op="replace", surfaces=rows))
    m.room.things = T.Finder(threaded=False)
    m.room.things.want(m.output().set)
    return m


def test_switched_on_asked_and_chosen_by_one_command(env):  # noqa: F811
    m = furnished(env)
    m.room.play.threaded = False                                         # this test runs faster than time
    send(env, dict(cmd="hands_play", on=True, do="knock", at="back wall"))
    base = env.comp.bank.base
    assert base("room_play") == 1.0 and base("room_on") == 1.0 and base("room_kind") == 6.0 and errors(env) == []
    for _ in range(900):
        run(env)
        if m.room.play.log:
            break
    assert m.room.play.log, (m.room.play.error, m.room.play.plans, m.room.play.asked, [o.x[18] for o in m.room.sweeps.hands.each])
    assert m.room.play.log[0][1] == "knock" and m.room.play.log[0][2] == 1
    assert "hands play with the room" in m.packet()["facing"] and "Back wall" in m.packet()["facing"]
    send(env, dict(cmd="hands_play", things=["pot", "small leaf"]))
    assert m.room.play.only == (3, 5) and m.file_dict()["play_with"] == [3, 5] and m.api_dict()["play_with"] == [3, 5]
    send(env, dict(cmd="hands_play", things=[]))
    assert m.room.play.only == () and "play_with" not in m.file_dict()
    send(env, dict(cmd="set", path="comp/room_kind", value=2.0))
    send(env, dict(cmd="hands_play", on=False))
    assert base("room_play") == 0.0 and base("room_kind") == 2.0


def test_what_is_wrong_is_said_and_changes_nothing(env):  # noqa: F811
    furnished(env)
    for bad in (dict(), dict(on=1), dict(do="knock"), dict(on=True, do="dance"), dict(on=True, do="knock", at="dragon"), dict(things=["dragon"]), dict(things="pot")):
        n = len(errors(env))
        send(env, dict(cmd="hands_play", **bad))
        assert len(errors(env)) == n + 1, bad
        assert env.comp.bank.base("room_play") == 0.0, bad


def test_the_assistants_rules_let_the_whole_command_through_and_nothing_strange():
    import pytest
    from stage import assistant as A
    for k, v in dict(on=True, things=["big leaf", 3], do="knock", at="back wall", when="bar", hand="left").items():
        assert A._field_check("hands_play", k, v) == v, k
    for bad in ("pot", [True], [1.5], ["x" * 200], [{}]):
        with pytest.raises(A._Bad):
            A._field_check("hands_play", "things", bad)


def test_a_thing_can_be_picked_and_asked_for_before_the_things_are_known_and_undo_takes_the_play_off_first(env):  # noqa: F811
    m = furnished(env)
    m.room.things = T.Finder(threaded=False)
    send(env, dict(cmd="hands_play", things=[3]))
    send(env, dict(cmd="hands_play", on=True, do="knock", at=1))
    assert errors(env) == [] and m.room.play.only == (3,) and m.room.play.asked == [("knock", 1, "bar", None)]
    send(env, dict(cmd="undo"))
    base = env.comp.bank.base
    assert (base("room_play"), base("room_on")) == (0.0, 1.0)
    send(env, dict(cmd="undo"), dict(cmd="undo"))
    assert (base("room_on"), base("room_kind")) == (0.0, 0.0)
