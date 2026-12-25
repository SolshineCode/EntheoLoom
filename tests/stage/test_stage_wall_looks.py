"""Ready-made wall looks: one word sets a whole Room look with its extra light, whatever was there before; it can be cued; what a person set on a surface stays theirs."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage import assistant as A, assistant_context as C, mcp_server as MS, midi as M  # noqa: E402
from stage.mapping import room as R, surfaces as S, wall_looks as W  # noqa: E402
from test_stage_engine import env, errors, run, send, slot_cell  # noqa: E402,F401
from test_stage_room_look import SIZE, Show, WALL, ctx, store  # noqa: E402,F401

PANEL = Path(__file__).resolve().parents[2] / "stage" / "panel"
CUT = dict(kind="cut", beats=0)
base = lambda e, k: e.comp.bank.base(k)
room_values = lambda e: {k: base(e, k) for k in R.NAMES if k not in R.PLACE}


# ------------------------------------------------------------------ the looks themselves

def test_every_look_has_words_and_names_every_control_so_that_nothing_is_left_from_before():
    assert W.NAMES == ("eye", "mandala", "mandala_hands", "sanctuary", "off")
    span = {c[0]: c[1:3] for c in R.CONTROLS}
    for n in W.NAMES:
        look = W.LOOKS[n]
        assert look.hint and look.label and look.says.endswith(".") and "\n" not in look.says
        v = W.values(n)
        assert set(v) == set(R.NAMES) - set(R.PLACE), "all of them, but not where people sit"
        assert all(span[k][0] <= x <= span[k][1] for k, x in v.items())
        assert {k: float(x) for k, x in v.items()} == {k: x for k, x in R.clean_look(v).items()}, "nothing is out of range"
        assert (v["room_on"] == 1.0) == (n != "off") and v["room_play"] == 0.0
    assert W.values("mandala_hands")["room_hands"] == 2 and W.values("mandala")["room_hands"] == 0
    assert W.values("off")[W.CLOTH] == 0 and W.values("off")[W.REST] == 0, "every surface has its own light again"
    for bad in ("", "Eye", "disco", None, 3, ["eye"]):
        with pytest.raises(ValueError, match="eye, mandala"):
            W.values(bad)


def test_the_look_that_is_on_is_known_by_its_values():
    of = lambda v: W.which(v.__getitem__)
    v = {**R.DEFAULTS, **W.values("mandala")}
    assert of(v) == "mandala" and of({**v, "room_vx": 0.7}) == "mandala", "where people sit does not count"
    assert of({**v, "room_strength": 0.3}) == "" and of(dict(R.DEFAULTS)) == "off"
    assert all(of({**R.DEFAULTS, **W.values(n)}) == n for n in W.NAMES)


def test_while_no_ready_look_is_on_hardly_anything_is_asked():
    asked = []
    get = lambda v: lambda k: asked.append(k) or v[k]
    assert W.which(get(dict(R.DEFAULTS))) == "off" and len(asked) == 1
    asked.clear()
    assert W.which(get({**R.DEFAULTS, "room_on": 1.0, "room_kind": 7.0})) == "" and len(asked) <= 1 + len(W.NAMES)


def test_what_is_a_cloth():
    s = lambda **k: dict(S.new_surface(1, SIZE), **k)
    assert W.is_cloth(s(role="cloth", name="Surface 1")) and W.is_cloth(s(name="Cloth")) and W.is_cloth(s(name="the old curtain 2"))
    assert not W.is_cloth(s(name="Wall")) and not W.is_cloth(s(name="Clothes stand")) and not W.is_cloth(s(name=""))
    assert not W.is_cloth(s(name="Cloth", role="wall")), "what a person or a scan said counts more than a name"


def test_a_room_look_may_be_a_ready_one_with_changes():
    assert R.clean_look(dict(ready="eye")) == dict(ready="eye")
    look = R.clean_look(dict(ready="eye", room_hue=0.1))
    assert W.whole(look) == {**W.values("eye"), "room_hue": 0.1} and W.whole(dict(room_on=1.0)) == dict(room_on=1.0)
    with pytest.raises(ValueError, match="ready"):
        R.clean_look(dict(ready="disco"))


# ------------------------------------------------------------------ on the wall

def test_one_word_and_the_result_never_depends_on_what_was_there(env):  # noqa: F811
    after = {}
    for order in (("eye", "mandala_hands", "sanctuary", "mandala"), ("mandala", "eye", "sanctuary", "mandala_hands")):
        send(env, *[dict(cmd="set", path="comp/" + k, value=v) for k, v in dict(room_shape=2, room_pattern=3, room_things=1, room_play=1, room_vx=0.4, room_seen=1).items()], frames=2)
        for n in order:
            send(env, dict(cmd="wall_look", name=n, unit="now", transition=CUT), frames=3)
            assert room_values(env) == pytest.approx(W.values(n)), n
            assert env.mapping.packet()["wall_look"] == n
            assert after.setdefault(n, room_values(env)) == room_values(env)
    assert base(env, "room_vx") == pytest.approx(0.4) and base(env, "room_seen") == 1, "where people sit stays"
    send(env, dict(cmd="wall_look", name="off", unit="now", transition=CUT), frames=3)
    assert base(env, "room_on") == 0 and base(env, "room_hands") == 0 and env.mapping.packet()["wall_look"] == "off" and errors(env) == []


def test_it_changes_at_the_dark_moment_and_nothing_jumps(env):  # noqa: F811
    send(env, dict(cmd="wall_look", name="eye", unit="now", transition=CUT), frames=3)
    send(env, dict(cmd="wall_look", name="mandala", unit="now"), frames=1)
    fades, at = [], None
    for k in range(180):
        run(env)
        fades.append(env.mapping.room.fade)
        if at is None and base(env, "room_kind") == 6:
            at = fades[-1]
    assert at is not None and at < 0.05 and max(abs(np.diff(fades))) < 0.05 and fades[-1] == 1.0
    assert env._plan["wall"] is None, "it comes by dimming: the wall of blocks only when it is asked for"
    send(env, dict(cmd="wall_look", name="eye", unit="now", transition=dict(kind="blocks", unit="seconds", seconds=1.0, beats=8)), frames=2)
    assert env._plan["wall"] is not None and errors(env) == []


def test_it_waits_for_its_beat_and_a_wrong_name_changes_nothing(env):  # noqa: F811
    send(env, dict(cmd="wall_look", name="eye", unit="bar", transition=CUT), frames=2)
    assert base(env, "room_on") == 0
    run(env, 125)
    assert base(env, "room_on") == 1
    was = room_values(env)
    send(env, dict(cmd="wall_look", name="disco"), dict(cmd="wall_look"), frames=2)
    assert len(errors(env)) == 2 and "eye, mandala" in str(errors(env)[0]) and room_values(env) == was


def test_a_held_gesture_of_the_hands_is_let_go(env):  # noqa: F811
    send(env, dict(cmd="mudra", names=["gyan"]), frames=2)
    assert env.mapping.room.mudras.names
    send(env, dict(cmd="wall_look", name="mandala_hands", unit="now", transition=CUT), frames=3)
    assert not env.mapping.room.mudras.names


# ------------------------------------------------------------------ the extra light, and whose it is

def two():
    return store(dict(WALL, name="Wall", boost=1.5), dict(WALL, name="Cloth", boost=2.5))


def test_the_extra_light_goes_with_the_look_and_a_surfaces_own_is_never_touched(ctx):  # noqa: F811
    st = two()
    show = Show(ctx, st)
    own = json.dumps(st.output().set.to_dict(), sort_keys=True)
    light = lambda: [show.out.surf.light_of(dict(id=i, boost=b)) for i, b in ((1, 1.5), (2, 2.5))]
    show.frame(values=dict(R.DEFAULTS))
    assert light() == [1.5, 2.5], "no look: as a person set it"
    show.frame(values={**R.DEFAULTS, **W.values("eye")})
    want = W.values("eye")
    assert light() == pytest.approx([want[W.REST], want[W.CLOTH]])
    st.room.change({}, 1.0)
    seen = []
    for _ in range(22):
        show.frame(values={}, dt=0.05)
        seen.append(light()[1])
    assert max(abs(np.diff([want[W.CLOTH]] + seen))) < 0.35 and min(seen) < 2.8, "it goes and comes with the look, in small steps"
    show.frame(values={**R.DEFAULTS, **W.values("off")})
    assert light() == [1.5, 2.5] and json.dumps(st.output().set.to_dict(), sort_keys=True) == own


def test_a_surface_that_does_not_show_the_look_keeps_its_light(ctx):  # noqa: F811
    st = store(dict(WALL, name="Cloth", boost=2.0, look="film"))
    show = Show(ctx, st)
    show.frame(values={**R.DEFAULTS, **W.values("eye")})
    assert show.out.surf.light_of(dict(id=1, boost=2.0)) == 2.0


def test_sanctuary_finds_a_cloth_that_is_only_called_so():
    from stage.mapping import illusion_room as Q
    assert set(Q.outlines(two().output().set, SIZE)) == {"auto", "cloth"}


# ------------------------------------------------------------------ cueing

def test_a_cued_look_waits_for_go(env):  # noqa: F811
    was = room_values(env)
    send(env, dict(cmd="cue_look", name="eye"))
    for _ in range(400):
        run(env)
        assert room_values(env) == was and env.mapping.room.fade == 1.0 and env._plan["wall"] is None and env.transport.state()["look_waits"] is None, "nothing on the output changes by itself"
    assert env.transport.state()["cued_look"] == "eye"
    send(env, dict(cmd="go", unit="now"), frames=200)
    assert room_values(env) == pytest.approx(W.values("eye")) and env.transport.state()["cued_look"] is None and errors(env) == []


def test_cancel_a_whole_scene_or_nothing_takes_it_out_of_the_cue(env):  # noqa: F811
    slot_cell(env, 0, 0)
    for out in (dict(cmd="cancel"), dict(cmd="cue_look", name=None), dict(cmd="cue_column", deck=0, column=0), dict(cmd="cue_only", deck=0, layer=0, column=0)):
        send(env, dict(cmd="cue_look", name="eye"), out, frames=2)
        assert env.transport.state()["cued_look"] is None, out
    send(env, dict(cmd="cue_column", deck=0, column=0), dict(cmd="cue_look", name="mandala"), dict(cmd="go", unit="now", transition=CUT), frames=3)
    assert base(env, "room_kind") == 6 and "0" in env.transport.state()["playing"], "a scene and a look go together"
    send(env, dict(cmd="cue_look", name="disco"), frames=2)
    assert "eye, mandala" in str(errors(env)[-1])


def test_a_column_can_carry_a_ready_look(env):  # noqa: F811
    slot_cell(env, 0, 0)
    send(env, dict(cmd="column_set", deck=0, column=0, room=dict(ready="sanctuary")), dict(cmd="cue_column", deck=0, column=0), frames=2)
    assert base(env, "room_on") == 0
    send(env, dict(cmd="go", unit="now", transition=CUT), frames=3)
    assert room_values(env) == pytest.approx(W.values("sanctuary"))
    send(env, dict(cmd="cue_column", deck=0, column=0), dict(cmd="cue_look", name="eye"), dict(cmd="go", unit="now", transition=CUT), frames=3)
    assert room_values(env) == pytest.approx(W.values("eye")), "the look that was cued by itself counts more"


# ------------------------------------------------------------------ who may do what

def test_agents_know_both_and_only_the_cue_is_free():
    for c in (dict(cmd="wall_look", name="eye"), dict(cmd="cue_look", name="eye")):
        assert A.check_command(c) == c
    assert A.next_refusal(dict(cmd="cue_look", name="eye")) == "" and "output" in A.next_refusal(dict(cmd="wall_look", name="eye"))
    assert "cue_look" in MS.PREVIEW_CMDS and "wall_look" not in MS.PREVIEW_CMDS
    assert "wall_look" in A.build_manual() and "mandala_hands" in A.build_manual()


def test_the_mcp_tool_that_cues_names_the_looks():
    text = Path(MS.__file__).read_text("utf-8")
    assert all(n in text.split("stage_command cue_look, name")[1][:120] for n in W.NAMES)


def test_a_red_picture_check_holds_them_back_for_pilots_but_not_off(env):  # noqa: F811
    for n in W.NAMES:
        for cmd in ("wall_look", "cue_look"):
            assert env._starts_mapping_scene(dict(cmd=cmd, name=n)) is (n != "off")
    assert not env._starts_mapping_scene(dict(cmd="cue_look", name=None))


def commands(text):
    return [json.loads(m) for m in re.findall(r'^[^{\n]*: +(\{"cmd".*?\})(?:   \(.*)?$', text, re.M)]


def test_the_small_local_model_is_offered_each_look_as_a_whole_command_to_cue(env):  # noqa: F811
    text = lambda **k: C.build(env.structure()[1], env.live(), **k)
    assert "wall look" not in text(target="next"), "nothing is mapped"
    send(env, dict(cmd="surf", op="add"), frames=10)
    offered = [c for c in commands(text(target="next")) if c["cmd"] in ("wall_look", "cue_look")]
    assert offered == [dict(cmd="cue_look", name=n) for n in W.NAMES], "one line a look, only as a cue"
    assert all(A.next_refusal(A.check_command(c)) == "" for c in commands(text(target="next")))
    assert "until the operator presses GO" in text(target="next") and '"commands":[{"cmd":"cue_look","name":"eye"}]' in text(target="next"), "and one is worked out as an example"
    live = [c for c in commands(text(target="live")) if c["cmd"] in ("wall_look", "cue_look")]
    assert live == [dict(cmd="wall_look", name=n) for n in W.NAMES]


def test_a_pad_can_hold_a_look():
    assert all(M.target_kind("wall_look:" + n) == "action" for n in W.NAMES) and M.target_kind("wall_look:disco") is None
    assert "wall_look:<name>" in M.__doc__ and M.target_label("wall_look:eye") == "Wall look: Eye"


def test_the_panel_has_the_same_looks_and_words():
    js = (PANEL / "room_words.js").read_text("utf-8").split("WALL_LOOKS = [")[1].split("];")[0]
    got = [(a, b.replace("\\'", "'"), c.replace("\\'", "'")) for a, b, c in re.findall(r"\['(\w+)', '((?:[^'\\]|\\.)*)', '((?:[^'\\]|\\.)*)'\]", js)]
    assert got == [(n, W.LOOKS[n].label, W.LOOKS[n].says) for n in W.NAMES]
