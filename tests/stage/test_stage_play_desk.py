"""Figures in Stage: the cell, NEXT, the way to the wall, who may do what (stage/play/desk.py, the engine's side). No graphics."""
import copy
import json
import time

import pytest

pytest.importorskip("cv2")
from stage import model as md
from stage.play import scene as Sc, testroom

PEEK = dict(name="One", figures=[dict(kind="wisp")], rules=[dict(when=dict(on="bars", every=1), act="peek", to=dict(kind="leaf"), beats=3)])


@pytest.fixture()
def eng(tmp_path):
    from stage.clock import Clock
    from stage.engine import Engine
    t = [100.0]
    e = Engine(tmp_path / "lib", tmp_path / "state", clock=Clock(now=lambda: t[0]), now=lambda: t[0])

    def go(*cmds, frames=3, source="panel"):
        for c in cmds:
            e.submit(c, source=source)
        for _ in range(frames):
            t[0] += 1 / 60
            e.frame(1 / 60)
        return e
    e.go = go
    yield e
    e.close()


def F(op, **k):
    return dict(cmd="figures", op=op, **k)


def errors(e):
    return [x["error"] for x in e.live()["errors"]]


def shown(e):
    return [d["figures"] for l in e._plan["layers"] for d in l["draws"] if "figures" in d and l["opacity"] > 0]


def wait(e, until, s=30):
    end = time.time() + s
    while not until() and time.time() < end:
        time.sleep(0.02)
        e.go()
    assert until(), errors(e)


def map_test_room(e):
    e.go(dict(cmd="surf", op="replace", surfaces=testroom.surfaces()))


def test_a_scene_is_saved_with_the_show_and_a_broken_one_is_dropped():
    c = md.Composition.new(layers=1, columns=2)
    assert c.apply(dict(cmd="slot_figures", deck=0, layer=0, column=1, scene=PEEK)) == (0, 0, 1)
    raw = json.loads(json.dumps(c.to_json()))
    s = md.Composition.from_json(raw).slot(0, 0, 1)
    assert s.figures == Sc.clean(copy.deepcopy(PEEK)) and s.name == "One"
    raw["decks"][0]["slots"]["0:1"]["figures"]["rules"] = 7
    assert md.Composition.from_json(raw).slot(0, 0, 1).figures is None
    del raw["decks"][0]["slots"]["0:1"]["figures"]
    assert md.Composition.from_json(raw).slot(0, 0, 1).figures is None
    assert c.undo() and c.slot(0, 0, 1) is None


def test_from_the_tab_to_the_wall_and_changed_there(eng):
    eng.go(F("set", scene=PEEK), F("wall", unit="now"))
    assert errors(eng) == [] and eng.comp.layers[-1].name == "Figures" and eng.live()["figures"]["wall"]
    wait(eng, lambda: shown(eng))
    assert shown(eng)[0]["mapped"] is False and len(shown(eng)[0]["show"].figures) == 1      # nothing mapped: one plain wall, in the picture itself
    new = copy.deepcopy(PEEK)
    new["figures"][0]["hue"] = 0.8
    eng.go(F("set", scene=new))
    assert shown(eng)[0]["show"].figures[0].hue == 0.12                                      # the wall waits until it is told to
    eng.go(F("wall"))
    assert shown(eng)[0]["show"].figures[0].hue == 0.8 and sum(l.name == "Figures" for l in eng.comp.layers) == 1
    eng.go(F("off"), frames=300)
    assert errors(eng) == [] and shown(eng) == [] and not eng.live()["figures"]["wall"]


def test_the_tab_knows_what_plays_whatever_it_shows(eng):
    eng.go(F("set", scene=PEEK, tag="a1"), F("wall", unit="now"), F("ready", name="knock"))
    eng.figures.watch()
    eng.go(F("dance", tag="a2"))
    d = eng.figures.api()
    assert d["playing"] == ["One"] and d["wall"] is False and d["tag"] == "a1"
    eng.go(F("say", text="nonsense", tag="a3"))
    assert eng.figures.api()["tag"] == "a3" and eng.figures.scene["name"] == "Who knocks?"
    eng.go(F("off"), frames=300)
    assert eng.figures.playing() == []
    eng.go(F("wall", unit="phrase"))
    assert eng.live()["figures"]["waiting"] is True


def test_on_a_mapped_room_the_output_pass_gets_it(eng):
    map_test_room(eng)
    eng.go(F("set", scene=PEEK), F("wall", unit="now"))
    wait(eng, lambda: eng.mapping.room.over)
    show, much = eng.mapping.room.over[0].source["show"], eng.mapping.room.over[0].much
    assert much > 0.9 and {t.kind for t in show.things.items} >= {"leaf", "pot"}
    wait(eng, lambda: any(m.how == "brush" for x in eng.mapping.room.over for m in x.source["show"].marks))
    eng.go(dict(cmd="blackout", op="on"))
    assert eng.mapping.dark is True


def test_a_film_above_figures_is_named_in_the_live_packet(eng):
    map_test_room(eng)
    eng.go(F("set", scene=PEEK), F("wall", unit="now"))
    wait(eng, lambda: eng.mapping.room.over)
    layer = eng.mapping.room.over[0].layer
    assert eng.live()["mapping"]["below"] == []
    if layer + 1 >= len(eng.comp.layers):
        eng.go(dict(cmd="layer_add"))
    eng.go(dict(cmd="slot_from_generator", deck=0, layer=layer + 1, column=0, generator="noise"), dict(cmd="launch_cell", deck=0, layer=layer + 1, column=0, unit="now"))
    wait(eng, lambda: eng.mapping.room.below)
    assert eng.mapping.room.below == ((layer + 1, layer, "figures"),) and errors(eng) == []
    wait(eng, lambda: eng.live()["mapping"]["below"])
    assert eng.live()["mapping"]["below"] == [[layer + 1, layer, "figures"]]


def test_with_the_neon_look_on_its_own_lines_answer(eng):
    map_test_room(eng)
    eng.go(dict(cmd="set", path="comp/room_on", value=1.0), dict(cmd="set", path="comp/room_kind", value=6), F("set", scene=PEEK), F("wall", unit="now"))
    wait(eng, lambda: eng.mapping.room.over)
    told = []
    was = eng.mapping.room.touches.touched
    eng.mapping.room.touches.touched = lambda *a, **k: (told.append(a), was(*a, **k))[1]
    wait(eng, lambda: told)
    touch, answer = told[0]
    assert touch.how == "brush" and answer == "own" and all(x.source["show"].marks == () for x in eng.mapping.room.over) and errors(eng) == []


def test_undo_redo_own_scenes_and_the_file(eng, tmp_path):
    a = eng.figures.scene
    eng.go(F("set", scene=PEEK, g="drag"), F("set", scene=dict(PEEK, name="Two"), g="drag"))
    eng.go(F("undo"))
    assert eng.figures.scene == a                                                              # one gesture, one step
    eng.go(F("redo"), F("save", name="Mine"), F("new"), F("load", name="Mine"))
    assert errors(eng) == [] and eng.figures.scene["name"] == "Mine"
    eng.go(F("undo"), F("undo"))
    f = tmp_path / "state" / "figures.json"
    wait(eng, lambda: f.exists() and "Mine" in json.loads(f.read_text("utf-8"))["own"])
    from stage.play.desk import Desk
    again = Desk(eng, tmp_path / "state" / "figures.json")
    assert "Mine" in again.own


def test_next_and_go(eng):
    eng.go(dict(cmd="slot_figures", deck=0, layer=0, column=0, scene=PEEK), dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"))
    wait(eng, lambda: shown(eng))
    eng.go(dict(cmd="slot_figures", deck=0, layer=0, column=0, scene=dict(PEEK, figures=[dict(kind="wisp", hue=0.6)]), adjust="next"))
    assert errors(eng) == [] and shown(eng)[0]["show"].figures[0].hue == 0.12
    ahead = [d for l in eng._plan["preview"] for d in l["draws"] if "figures" in d]
    assert ahead and ahead[0]["figures"]["show"].figures[0].hue == 0.6
    eng.go(dict(cmd="adjust_commit"))
    assert shown(eng)[0]["show"].figures[0].hue == 0.6


def test_a_cell_with_something_else_is_not_overwritten(eng):
    eng.go(dict(cmd="slot_from_generator", deck=0, layer=0, column=0, generator="solid"), F("keep", deck=0, layer=0, column=0))
    assert "choose an empty one" in errors(eng)[-1] and eng.comp.slot(0, 0, 0).clip_id == "gen:solid"
    eng.go(F("keep", deck=0, layer=0, column=1), F("new"), F("open", deck=0, layer=0, column=1))
    assert eng.figures.scene["name"] == eng.comp.slot(0, 0, 1).name


@pytest.mark.parametrize("bad", [F("set"), F("set", scene=3), F("dance"), F("fire", rule="r99"), F("open", deck=0, layer=0, column=0), F("open"), F("keep"), F("load", name=[]), F("accept", n=4), F("key", key="x"),
                                 F("_put"), dict(cmd="figures"), dict(cmd="slot_figures"), dict(cmd="slot_figures", deck=0, layer=0, column=0, scene=dict(figures=9))])
def test_nonsense_is_refused_with_a_reason(eng, bad):
    was = eng.figures.scene
    eng.go(bad)
    assert errors(eng) and eng.figures.scene is was


def test_an_ai_suggests_and_the_person_decides(eng):
    was = eng.figures.scene
    eng.go(F("set", scene=PEEK, why="the leaves are free"), source="mcp")
    assert errors(eng) == [] and eng.figures.scene is was and [i["why"] for i in eng.figures.ideas] == [""] or eng.figures.ideas
    eng.go(F("wall"), F("undo"), F("allow", on=True), F("accept", n=1), source="mcp")
    assert len(errors(eng)) == 4 and eng.figures.scene is was
    eng.go(F("accept", n=eng.figures.ideas[-1]["n"]))
    assert eng.figures.scene["name"] == "One" and eng.figures.ideas == []
    eng.go(F("undo"))
    assert eng.figures.scene == was


def test_an_ai_that_may_still_gives_way_to_the_person(eng):
    d = eng.figures
    eng.go(F("allow", on=True))
    eng.go(F("set", scene=PEEK, base=d.rev), source="assistant")
    assert d.scene["name"] != "One" and d.ideas                                                # the person did something a moment ago
    d.touched -= 60
    eng.go(F("set", scene=PEEK, base=d.rev - 1), source="assistant")
    assert d.scene["name"] != "One"                                                            # it had not read the newest scene
    eng.go(F("set", scene=PEEK, base=d.rev), source="assistant")
    assert d.scene["name"] == "One"


def test_a_figure_breaks_through_onto_the_next_scene(eng):
    for c in (0, 2):
        eng.go(dict(cmd="slot_from_generator", deck=0, layer=0, column=c, generator="solid"))
    eng.go(dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), F("new"), F("say", text="only when I tell it to a wisp breaks through onto the next scene from the biggest wall"), F("wall", unit="now"))
    assert errors(eng) == []
    wait(eng, lambda: shown(eng))
    eng.go(F("fire", rule="r1"), frames=30)
    assert eng.transport.wall is None                                          # tried in the preview: the show stays
    eng.go(F("fire", rule="r1", where="wall"), frames=30)
    assert eng.transport.wall is not None and errors(eng) == []
    eng.go(frames=600)
    playing = eng.live()["transport"]["playing"]
    assert playing["0"]["cell"] == [0, 2] and len(shown(eng)) == 1              # the next column that has clips; the scene itself plays on


def test_hands_touch_with_their_fingertips_and_the_scene_hears_of_it(eng):
    eng.go(F("new"), F("say", text="Only when I tell it to a pair of hands knocks on the biggest wall for 4 bars and it glows"), F("wall", unit="now"))
    assert errors(eng) == []
    wait(eng, lambda: shown(eng))
    eng.go(frames=120)
    eng.go(F("fire", rule="r1", where="wall"))
    seen = []
    for _ in range(1500):                                                # the hands go into the wall, and one comes out where it can reach; that is thought out in a thread, which takes real time
        if seen:
            break
        time.sleep(0.004)
        eng.go(frames=1)
        seen += [m for m in shown(eng)[0]["show"].marks if m.age == 0.0]
    assert seen and all(m.how == "knock" and m.answer == "glow" and 0 < m.x < 1 for m in seen)
    assert all(t.play.threaded for t in shown(eng)[0]["show"].troupes.values())           # on the wall nobody waits for the thinking


def test_said_changed_and_dropped_in_words(eng):
    d = eng.figures
    eng.go(F("new"), F("say", text="Make a fairy hide behind the big plant whenever the bass drops"))
    assert errors(eng) == [] and d.lines() == ["1. When the bass drops the fairy hides behind the biggest plant for 1 bar."]
    eng.go(F("say", text="then she waves"), F("change", rule=1, text="when it gets loud the fairy peeks out from behind a leaf"))
    assert errors(eng) == [] and d.lines()[0].startswith("1. When it gets loud") and d.scene["rules"][1]["when"] == dict(on="after", rule="r1")
    eng.go(F("change", rule=9, text="a fairy waves"), F("say", text="a fairy eats the plant"), F("drop", rule=1))
    assert len(errors(eng)) == 2 and len(d.scene["rules"]) == 1 and "What shall it do" in errors(eng)[1]
    eng.go(F("say", text="a wisp knocks on the wall"), source="assistant")
    assert len(d.scene["rules"]) == 1 and len(d.ideas) == 1 and len(d.ideas[0]["scene"]["rules"]) == 2
    eng.go(F("undo"), F("undo"), F("undo"), F("undo"))
    assert d.scene["rules"] == []


def test_what_the_panel_reads(eng):
    eng.figures_api()
    wait(eng, lambda: json.loads(eng.figures_api()[1]).get("room"))
    d = json.loads(eng.figures_api()[1])
    assert d["room"]["real"] is False and any(t["kind"] == "leaf" for t in d["room"]["things"])
    assert d["words"][0]["words"][0][0] == "when" and {"wisp", "model"} <= {f["kind"] for f in d["catalogue"]["figures"]}
    assert len(eng.figures_api()[1]) < 60000
    map_test_room(eng)
    wait(eng, lambda: (json.loads(eng.figures_api()[1])["room"] or {}).get("real"))
    assert len(json.dumps(eng.live()["figures"])) < 1500
    eng.go(F("fire", rule=eng.figures.scene["rules"][0]["id"]))
    assert eng.figures.show is not None and any(eng.live()["figures"]["now"].values())


def test_room_looks_in_the_running_show_each_keep_their_own_memory(eng):
    """Through the program itself, from the click to what is drawn: two cells must never be taken for one, or each frame begins both anew and hands never come out of the wall."""
    for k, kind in enumerate(("neon", "blocks", "hands")):
        eng.go(dict(cmd="slot_from_generator", deck=0, layer=k, column=0, generator="room_" + kind), dict(cmd="launch_cell", deck=0, layer=k, column=0, unit="now"))
    eng.go(frames=10)
    before = {x.kind: x.source["cell"] for x in eng.mapping.room.over}
    assert set(before) == {"neon", "blocks", "hands"} and len({x.uid for x in eng.mapping.room.over}) == 3 and None not in {x.uid for x in eng.mapping.room.over}
    eng.go(frames=170)
    after = {x.kind: x.source["cell"] for x in eng.mapping.room.over}
    assert all(after[k] is before[k] for k in before) and after["neon"].t > 2.0
    hands = after["hands"].sweeps.hands
    assert hands.on and all(o.x[18] > 0.5 for o in hands.each), "both hands are out of the wall after three seconds"
    assert errors(eng) == []


def launch(kind, layer=0, column=0, **k):
    return [dict(cmd="slot_from_generator", deck=0, layer=layer, column=column, generator=kind), dict(cmd="launch_cell", deck=0, layer=layer, column=column, unit="now", **k)]


@pytest.mark.parametrize("kind", ["fade", "dive", "iris", "aperture"])
def test_in_every_transition_the_old_look_goes_gently_and_does_not_come_back(eng, kind):
    eng.go(*launch("room_blocks"), frames=10)
    eng.go(*launch("noise", column=1, transition=dict(kind=kind, beats=1)), frames=0)
    much = []
    for _ in range(40):
        eng.go(frames=1)
        much.append(max((x.much for x in eng.mapping.room.over), default=0.0))
    assert errors(eng) == [] and much[-1] == 0.0
    steps = [a - b for a, b in zip([1.0] + much, much)]
    assert min(steps) > -1e-6 and max(steps) < 0.2, much


def test_a_freeze_holds_the_looks_too(eng):
    eng.go(*launch("room_neon"), *launch("room_hands", 1), frames=30)
    held = eng.mapping.room.over
    t = held[0].source["cell"].t
    eng.go(dict(cmd="freeze", op="on"), frames=2)
    eng.go(dict(cmd="set", path="layer/0/opacity", value=0.2), *launch("room_blocks", 2), frames=20)
    assert [(x.kind, x.much) for x in eng.mapping.room.over] == [("neon", 1.0), ("hands", 1.0)] and held[0].source["cell"].t == t
    eng.go(dict(cmd="freeze", op="off"), frames=30)
    assert [(x.kind, round(x.much, 1)) for x in eng.mapping.room.over] == [("neon", 0.2), ("hands", 1.0), ("blocks", 1.0)]


def test_a_cast_reaches_the_hands_in_the_grid_and_a_gesture_brings_no_second_pair(eng):
    eng.go(*launch("room_hands"), frames=200)
    assert len(eng.mapping.room.cells.hands()) == 1
    eng.go(dict(cmd="mudra", names=["gyan"]), frames=3)
    assert eng.comp.bank.base("room_hands") < 0.5 and errors(eng) == []


def test_the_tab_hears_what_no_arm_can_do(eng):
    eng.figures.player.troupes["hands"] = type("T", (), dict(cannot={"r1": "No arm could reach the pot from the wall like this", "gone": "x"}))()
    eng.figures.player.scene = dict(eng.figures.player.scene, rules=[dict(id="r1")])
    assert eng.figures.player.cannot() == {"r1": "No arm could reach the pot from the wall like this"}
