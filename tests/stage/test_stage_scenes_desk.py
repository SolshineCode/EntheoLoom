"""Room scenes in the running program (stage/scenes/desk.py): save, put on another room, back to before. No graphics."""
import copy
import json
import time

import pytest

pytest.importorskip("cv2")
from stage.play import testroom
from test_stage_play_desk import eng, errors  # noqa: F401
from test_stage_scenes_pack import box, surf


def cmd(op, **k):
    return dict(cmd="scene_pack", op=op, **k)


def settle(e, s=30):
    end = time.time() + s
    e.go()
    while e.scenes.busy and time.time() < end:
        time.sleep(0.01)
        e.go()
    assert not e.scenes.busy
    return e


def clip(e, deck, layer, column, gen="rings", **ctl):
    e.go(dict(cmd="slot_from_generator", deck=deck, layer=layer, column=column, generator=gen))
    e.go(*(dict(cmd="set", path=f"clip/{deck}/{layer}/{column}/gen/{k}", value=v) for k, v in ctl.items()))


def playing(e):
    return {(int(l), *p["cell"]): p["name"] for l, p in e.transport.state()["playing"].items() if p["cell"]}


STUDIO = [surf(1, "Wall", "wall", box(0, 0, 1280, 800), content="glow"), surf(2, "Cloth", "cloth", box(300, 60, 560, 700), source=dict(mode="rect", rect=[0.1, 0.05, 0.5, 0.9]))]


@pytest.fixture()
def studio(eng):  # noqa: F811
    """A scene on a wall and a cloth, two clips, a Room look, 104 BPM: saved as "One"."""
    eng.go(dict(cmd="surf", op="replace", surfaces=copy.deepcopy(STUDIO)))
    clip(eng, 0, 0, 0, count=7)
    clip(eng, 0, 1, 0, "grid")
    eng.go(dict(cmd="set", path="layer/1/opacity", value=0.35), dict(cmd="layer_set", layer=1, blend="screen"), dict(cmd="set", path="comp/room_hue", value=0.8), dict(cmd="set", path="comp/room_on", value=1.0))
    eng.clock.set_bpm(104.0)
    eng.go(dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"), dict(cmd="launch_cell", deck=0, layer=1, column=0, unit="now"), frames=6)
    assert errors(eng) == [] and len(playing(eng)) == 2
    settle(eng.go(cmd("save", name="One")))
    assert errors(eng) == [] and list(eng.scenes.packs) == ["one"]
    return eng


def elsewhere(e):
    """Another room, another evening: other shapes, another clip, another look, 120 BPM."""
    e.go(dict(cmd="surf", op="replace", surfaces=testroom.surfaces((1280, 800))))
    clip(e, 0, 2, 3, "noise")
    e.go(dict(cmd="stop_layer", layer=0, unit="now"), dict(cmd="stop_layer", layer=1, unit="now"), dict(cmd="launch_cell", deck=0, layer=2, column=3, unit="now"), dict(cmd="set", path="comp/room_on", value=0.0),
         dict(cmd="set", path="comp/room_hue", value=0.1), frames=6)
    e.clock.set_bpm(120.0)
    e.go(frames=90)
    assert playing(e) == {(2, 0, 3): e.comp.decks[0].slots[(2, 3)].name}
    return e


def shape(e):
    return copy.deepcopy(e.mapping.outputs[0].set.surfaces)


def grid(e):
    d = e.comp.to_json()
    return json.loads(json.dumps(dict(layers=d["layers"], decks=d["decks"], params=d["params"])))


def test_put_on_another_room_and_back_to_before(studio):
    e = elsewhere(studio)
    was, was_grid, on = shape(e), grid(e), playing(e)
    settle(e.go(cmd("put", id="one", main=3))).go(frames=90)                                # the cloth, as somebody would tap it; by itself it takes the much larger wall
    assert errors(e) == []
    d = next(i for i, k in enumerate(e.comp.decks) if k.name == "Room scenes")
    now = playing(e)
    assert len(now) == 2 and all(k[1] == d for k in now)                                  # its own deck; what played has stopped
    assert grid(e)["decks"][0] == was_grid["decks"][0]                                    # nothing in the grid was replaced
    low, high = sorted(k[0] for k in now)
    assert low >= 4 and e.comp.layers[high].blend == "screen" and e.comp.layers[high].bank.base("opacity") == 0.35
    assert e.comp.decks[d].slots[(low, 0)].gen.base("count") == 7
    assert e.comp.bank.base("room_on") == 1.0 and e.comp.bank.base("room_hue") == 0.8 and e.clock.bpm == pytest.approx(104.0)
    cloth = next(s for s in shape(e) if s["name"] == "Cloth")
    assert cloth["source"]["mode"] == "rect" and cloth["cut"] == next(s for s in was if s["name"] == "Cloth")["cut"]
    assert e.live()["scenes"]["on"] == "One" and any('"Cloth" shows the main picture' in t for t in e.live()["scenes"]["says"])

    e.go(cmd("back"), frames=90)
    assert errors(e) == []
    assert shape(e) == was and grid(e) == was_grid and playing(e) == on and e.clock.bpm == pytest.approx(120.0)
    said = e.live()["scenes"]["says"][0]
    assert said.startswith("Back to before: the mapping with 14 shapes; what played, from its beginning: ") and "120 BPM" in said
    e.go(cmd("back"))
    assert any("nothing to go back to" in x for x in errors(e))


def test_putting_it_on_twenty_times_still_leads_back_to_the_beginning(studio):
    e = elsewhere(studio)
    was, was_grid = shape(e), grid(e)
    for _ in range(20):
        settle(e.go(cmd("put", id="one")))
    assert errors(e) == [] and len(e.scenes.before) == 10 and len(e.comp.layers) == 6
    d = next(k for k in e.comp.decks if k.name == "Room scenes")
    assert {c for _, c in d.slots} == {0}                                                 # the same scene takes the same column
    for _ in range(10):
        e.go(cmd("back"))
    assert errors(e) == [] and shape(e) == was and grid(e) == was_grid


def test_the_way_back_survives_a_crash(studio, tmp_path):
    from stage.scenes.desk import Desk
    e = elsewhere(studio)
    was = shape(e)
    settle(e.go(cmd("put", id="one"))).go(frames=10)
    end = time.time() + 10
    while not list((tmp_path / "state" / "scenes" / "before").glob("*.json")) and time.time() < end:
        time.sleep(0.02)
    again = Desk(e, tmp_path / "state" / "scenes")
    assert len(again.before) == 1 and again.before[0][1]["surfaces"] == was and list(again.packs) == ["one"]


def test_an_undo_takes_the_whole_scene_out_of_the_grid(studio):
    e = elsewhere(studio)
    was = grid(e)
    settle(e.go(cmd("put", id="one")))
    e.go(dict(cmd="undo"))
    assert grid(e) == was


def test_the_tempo_belongs_to_whoever_sets_it(studio):
    e = elsewhere(studio)
    e.go(dict(cmd="bpm", value=98))
    settle(e.go(cmd("put", id="one")))
    assert e.clock.bpm == pytest.approx(98)
    e.go(dict(cmd="bpm", value=99), cmd("back"))
    assert e.clock.bpm == pytest.approx(99)


def test_blackout_stays_dark(studio):
    e = elsewhere(studio)
    e.go(dict(cmd="blackout", op="on"))
    settle(e.go(cmd("put", id="one"))).go(frames=20)
    assert e.safety_state()["blackout"] and e.comp.bank.base("master") == 0.0
    e.go(cmd("back"), frames=20)
    assert e.safety_state()["blackout"] and e.comp.bank.base("master") == 0.0


def test_what_cannot_be_is_refused_and_changes_nothing(studio):
    e = elsewhere(studio)
    was, was_grid = shape(e), grid(e)
    for c in (cmd("put", id="nobody"), cmd("put", id=7), cmd("nonsense"), cmd("put", id="one", unit="soon")):
        n = len(errors(e))
        e.go(c)
        assert len(errors(e)) > n, c
    settle(e.go(cmd("put", id="one", main=999)))
    assert errors(e)[-1] == "that surface is not there any more" and e.live()["scenes"]["says"] == [errors(e)[-1]]
    e.go(cmd("put", id="one"), source="assistant")
    settle(e)
    assert "for a person" in errors(e)[-1]
    assert shape(e) == was and grid(e) == was_grid and e.scenes.before == []
    for name in ("scene_put", "scene_back", "_scene_put"):                                # not for anybody but the desk: the way back would be missing
        e.go(dict(cmd=name, layers=[], room={}, comp={}), source="mcp")
        assert name in errors(e)[-1] and grid(e) == was_grid


def test_a_mapping_that_changes_meanwhile_is_not_overwritten(studio):
    e = elsewhere(studio)
    e.go(cmd("put", id="one"), frames=0)
    e.go(dict(cmd="surf", op="nudge", id=3, i=0, dx=3, dy=0), frames=0)
    was = None
    settle(e)
    was = shape(e)
    assert e.scenes.before == [] or e.scenes.before[0][1]["surfaces"][2]["corners"] != testroom.surfaces((1280, 800))[2]["corners"]      # it saw the change, or refused
    assert was


def test_names_and_files(studio, tmp_path):
    e = studio
    settle(e.go(cmd("save", name="One")))
    assert sorted(e.scenes.packs) == ["one", "one-2"]
    e.go(cmd("rename", id="one-2", name="Two"), cmd("remove", id="one"))
    end = time.time() + 10
    f = tmp_path / "state" / "scenes"
    while ((f / "one.json").exists() or not (f / "one-2.json").exists() or "Two" not in (f / "one-2.json").read_text("utf-8")) and time.time() < end:
        time.sleep(0.02)
    assert not (f / "one.json").exists() and json.loads((f / "one-2.json").read_text("utf-8"))["name"] == "Two"
    d = json.loads(e.scenes_api()[1])
    assert [s["name"] for s in d["scenes"]] == ["Two"] and d["scenes"][0]["private"] is True


def test_a_look_before_changes_nothing_and_follows_the_mapping(studio):
    from stage.scenes import picture as V
    e = elsewhere(studio)
    was, was_grid = shape(e), grid(e)

    def looked(n):
        end = time.time() + 20
        while not (e.scenes.seen and e.scenes.seen["n"] >= n and e.scenes.jpg) and time.time() < end:
            time.sleep(0.02)
            e.go()
        return json.loads(e.scenes_api()[1])["look"]
    e.go(cmd("look", id="one"))
    d = looked(1)
    assert d["choices"][0]["part"] >= d["choices"][1]["part"] and d["main"] == d["choices"][0]["id"] and any("shows the main picture" in t for t in d["says"])
    assert V.unpack_jpg(e.scenes.picture()).shape == (450, 720, 3)
    e.go(cmd("look", id="one", main=3))
    assert looked(2)["main"] == 3 and "Cloth" in looked(2)["says"][0]
    assert shape(e) == was and grid(e) == was_grid and e.scenes.before == []
    time.sleep(0.6)
    e.go(dict(cmd="surf", op="remove", id=3))
    assert looked(3)["main"] != 3                                                         # what was chosen is gone: it says what it takes instead
    e.go(cmd("look", id=None))
    assert json.loads(e.scenes_api()[1])["look"] is None and e.scenes.picture() is None and errors(e) == []


def test_the_picture_that_was_there_is_kept_with_the_scene(studio, tmp_path):
    import numpy as np
    from stage.scenes import picture as V
    e = studio
    jpg = V.pack_jpg(np.full((270, 480, 3), (200, 40, 90), np.uint8))
    e.monitor_jpeg_at = lambda name: (jpg, 0.1) if name == "output" else None
    settle(e.go(cmd("save", name="Pink")))
    f = tmp_path / "state" / "scenes" / "pink.jpg"
    end = time.time() + 10
    while not f.exists() and time.time() < end:
        time.sleep(0.02)
    assert f.read_bytes() == jpg == e.scenes.picture("pink")
    out = V.draw(V.unpack_jpg(jpg), e.scenes.packs and shape(e), (1280, 800), 2)
    assert np.abs(out[225, 330].astype(int) - (200, 40, 90)).max() < 12 and out[225, 40].max() < 12      # the cloth shows it, the wall beside it only glows at its edge
    e.go(cmd("remove", id="pink"))
    assert e.scenes.picture("pink") is None


def test_a_recording_of_something_private_gets_a_note_beside_it_and_no_other_does(studio, tmp_path):
    from stage.recorder import Recorder
    e, notes = elsewhere(studio), []
    e.recorder_state = lambda: dict(active=True, file="take1.mp4")
    e.recorder_private = lambda name, lines: notes.append((name, lines))
    e.scenes.noted_at = 0.0
    e.go()
    assert notes == []                                                                    # nothing of a room scene plays
    settle(e.go(cmd("put", id="one"))).go(frames=20)
    e.scenes.noted_at = 0.0
    e.go()
    e.scenes.noted_at = 0.0
    e.go()
    assert len(notes) == 1 and notes[0][0] == "take1.mp4" and '"One"' in notes[0][1][0] and "private" in notes[0][1][0]
    e.go(cmd("share", id="one", private=False))
    e.recorder_state = lambda: dict(active=True, file="take2.mp4")
    e.scenes.noted_at = 0.0
    e.go()
    assert len(notes) == 1
    rec = Recorder.__new__(Recorder)
    rec.dir, rec.start_async = tmp_path, False
    rec.private_note("take1.mp4", ["x"])
    assert (tmp_path / "take1.private.txt").read_text("utf-8") == "x\n"


def test_giving_away_asks_a_person_twice_and_an_ai_never(studio, tmp_path):
    from stage.scenes import files as F
    e = studio
    settle(e.go(cmd("files", id="one")))
    d = json.loads(e.scenes_api()[1])["files"]
    assert d["rows"] == [] and "is private" in d["no"]
    settle(e.go(cmd("export", id="one")))
    assert "is private" in errors(e)[-1] and e.scenes.archive("one") is None and not (tmp_path / "state" / "scenes" / "out").exists()
    for c in (cmd("share", id="one", private=False), cmd("mark", sha="x", private=False), cmd("export", id="one"), cmd("files", id="one")):
        for who in ("mcp", "assistant"):
            e.go(c, source=who)
            assert "for a person" in errors(e)[-1] and e.scenes.packs["one"]["private"] is True
    settle(e.go(cmd("share", id="one", private=False)))
    settle(e.go(cmd("export", id="one")))
    f = e.scenes.archive("one")
    pack, _, files = F.read(f)
    assert pack["name"] == "One" and files == []
    assert e.scenes.take(f) == "One"
    e.go()
    assert e.scenes.packs["one-2"]["private"] is True                                     # somebody else's now
    settle(e.go(cmd("share", id="one", private=True)))
    assert e.scenes.archive("one") is None                                                # and what was made is no longer handed out


def test_a_second_picture_on_the_same_shapes_is_quick_and_the_first_one_can_be_stopped(studio, monkeypatch):
    from stage.mapping import things as T
    e = elsewhere(studio)
    was, was_grid, real, calls = shape(e), grid(e), T.find, []

    def slow(sset):
        calls.append(1)
        time.sleep(1.0)
        return real(sset)
    monkeypatch.setattr(T, "find", slow)
    e.go(dict(cmd="surf", op="nudge", id=3, i=0, dx=3, dy=0))                              # shapes that nobody has looked at yet
    was = shape(e)
    e.go(cmd("put", id="one"))
    d = json.loads(e.scenes_api()[1])
    assert d["busy"] and d["about"] >= 1 and shape(e) == was                              # said at once; what is there stays
    e.go(cmd("stop"))
    assert json.loads(e.scenes_api()[1])["says"] == ["Stopped. Nothing was changed."]
    time.sleep(2.5)
    e.go(frames=5)
    assert shape(e) == was and grid(e) == was_grid and e.scenes.before == []               # what was stopped does not come after all
    n, t = len(calls), time.time()
    settle(e.go(cmd("put", id="one")))
    settle(e.go(cmd("put", id="one")))
    assert errors(e) == [] and len(calls) == n and time.time() - t < 5                     # other pictures on the same shapes: nothing is looked for again


def test_opening_the_list_gets_the_shapes_ready(studio):
    e = elsewhere(studio)
    e.scenes.known = (None, {})
    e.go(cmd("open"))
    end = time.time() + 30
    while (e.scenes.known[0] is None or e.scenes.warming) and time.time() < end:
        time.sleep(0.02)
        e.go()
    assert len(e.scenes.known[1]) == 14 and not e.scenes.busy and errors(e) == []


def test_what_an_agent_saves_is_private_whatever_it_says(studio):
    settle(studio.go(cmd("save", name="Mine", private=False), source="mcp"))
    assert studio.scenes.packs["mine"]["private"] is True and errors(studio) == []
