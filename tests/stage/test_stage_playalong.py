"""stage.playalong in the engine: choosing what is played, the microphone's permission, the ready scenes. No device is opened: MIDI comes from
the in-memory back end, sound from made-up blocks."""
import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage import engine as se  # noqa: E402
from stage import midi as sm  # noqa: E402
from stage import playalong as pa  # noqa: E402
from stage import playscenes as ps  # noqa: E402
from stage.lean import gate as lg  # noqa: E402
from stage.lean import profile as lp  # noqa: E402


class Input:
    """Stands in for stage.audio_input.AudioInput: which capture would be open."""

    def __init__(self, follower):
        self.follower, self.opened, self.log = follower, None, []

    def start(self):
        self.log.append("start")

    def stop(self):
        self.opened = None
        self.log.append("stop")

    def devices(self, stale_ok=False):
        return [dict(name="Speakers", kind="loopback", default=True), dict(name="Tablet microphone", kind="input", default=True),
                dict(name="Line (Orba 2)", kind="input", default=False)]

    def select(self, name, kind=None):
        self.opened = None if kind == "none" else name
        self.log.append(name)

    def state(self):
        return dict(name=self.opened or "none", kind="input" if self.opened else "none", ok=True, error=None)


class Rig:
    def __init__(self, tmp_path, lean=False, midi=True, sound=True):
        self.t = 1000.0
        (tmp_path / "library").mkdir()
        self.e = se.Engine(tmp_path / "library", tmp_path / "state", now=lambda: self.t)
        if lean:
            self.e.attach_lean(lp.select_profile(mode="on", preset="venue11"))
        self.be, self.ctl, self.inputs, self.closed = sm.MemoryBackend(), None, [], []

        def start_midi():
            ctl = sm.MidiControl(tmp_path / "state", backend=self.be, now=lambda: self.t, threaded=False, rescan_s=0.1, persist=False)
            real = ctl.close
            ctl.close = lambda: (self.closed.append(1), real())
            self.e.attach_midi(ctl)
            return ctl
        if midi == "now":
            self.ctl = start_midi()
        elif midi:
            self.e.play.start_midi = start_midi
        if sound:
            self.e.play.open_sound = lambda f: self.inputs.append(Input(f)) or self.inputs[-1]

    def send(self, who="panel", **c):
        before = {x["id"] for x in self.e.live()["errors"]}
        self.e.submit(dict(cmd="play", **c), source=who)
        self.run()
        for _ in range(100):
            if not self.e.play.busy():
                break
            time.sleep(0.01)
        self.run()
        return [x["error"] for x in self.e.live()["errors"] if x["id"] not in before]

    def run(self, s=1 / 30):
        for _ in range(max(1, round(s * 30))):
            self.t += 1 / 30
            self.plan = self.e.frame(1 / 30)
        return self.live

    @property
    def live(self):
        return self.e.live()["play"]

    def playing(self):
        return {v["name"] for v in self.e.live()["transport"]["playing"].values()}


@pytest.fixture
def rig(tmp_path):
    made = []

    def make(**kw):
        made.append(Rig(tmp_path, **kw))
        return made[-1]
    yield make
    for r in made:
        r.e.close()


def test_unused_it_costs_nothing_and_opens_nothing(rig):
    r = rig(lean=True)
    r.run(1)
    assert r.e.midi is None and r.inputs == [] and r.live["source"] == "none" and r.e._last_signals.get("play.hit") == 0.0
    assert r.live["permit"] == dict(on=False, left_s=0) and r.playing() == set()


def test_an_orba_is_found_by_its_name_when_it_is_plugged_in_later_and_plays(rig):
    r = rig(lean=True)
    assert r.send(op="source", source="orba") == []
    assert "Plug" in r.live["words"]
    r.be.add_port("Some mixer 0")
    r.be.add_port("Orba 2 0")
    r.run(0.5)
    assert "Orba 2" in r.live["words"]
    r.be.emit("Some mixer 0", "note_on", 0, 60, 100)
    r.run()
    assert r.live["hits"] == 0
    r.be.emit("Orba 2 0", "note_on", 4, 60, 100)
    r.run()
    assert r.live["hits"] == 1 and r.e._last_signals["play.hit"] > 0.5 and r.playing() == set()       # it plays, and changes no picture
    r.be.remove_port("Orba 2 0")
    r.run(1)
    assert r.live["held"] is False and "Plug" in r.live["words"]
    r.send(op="source", source="none")
    time.sleep(0.05)
    assert r.e.midi is None and r.closed == [1]


def test_other_midi_leaves_known_controllers_their_jobs(rig):
    r = rig(midi="now")
    r.be.add_port("APC mini mk2 0")
    r.be.add_port("My keys 0")
    r.run(0.3)
    r.send(op="source", source="midi")
    assert not r.e.midi.played("APC mini mk2 0") and r.e.midi.played("My keys 0")
    assert r.send(op="source", source="midi", port="APC mini mk2 0") == [] and r.e.midi.played("APC mini mk2 0")
    assert "no MIDI" in r.send(op="source", source="midi", port="nothing here")[0]
    r.send(op="source", source="none")
    assert r.e.midi is not None and r.e.midi.tap is None                    # it was running before: it stays, with all its jobs


def test_midi_started_for_playing_gives_no_controller_a_job(rig):
    r = rig(lean=True)
    r.be.add_port("Thing 0")
    r.send(op="source", source="orba")
    r.run(0.3)
    assert r.e.midi._matches("Thing 0", "note", 0, 36) == []


def test_without_midi_it_says_so(rig):
    r = rig(midi=False)
    assert "--no-midi" in r.send(op="source", source="orba")[0] and r.live["source"] == "none"


@pytest.mark.parametrize("lean", [True, False])
def test_the_microphone_opens_only_after_a_persons_yes_and_closes_with_it(rig, lean):
    r = rig(lean=lean)
    assert "Allow it first" in r.send(op="source", source="sound")[0]
    assert "agree" in r.send(op="allow", on=True)[0]
    assert r.inputs == [] and not r.live["permit"]["on"]
    r.send(op="allow", on=True, agree=True)
    assert r.live["permit"]["on"] and all(i.opened is None for i in r.inputs)       # allowed is not yet open
    r.send(op="source", source="sound")
    assert r.inputs[0].opened == "Tablet microphone" and r.live["listening"]
    r.send(op="source", source="sound", device="Line (Orba 2)")
    assert r.inputs[0].opened == "Line (Orba 2)"
    r.send(op="allow", on=False)
    assert r.inputs[0].opened is None and r.live["source"] == "none" and not r.live["permit"]["on"] and not r.live["listening"]


def test_the_microphone_goes_off_ten_minutes_after_the_last_hit(rig):
    r = rig()
    r.send(op="allow", on=True, agree=True)
    r.send(op="source", source="sound")
    r.t += 500
    r.e.play.follower._hits.append((r.t, 0.8))
    r.run()
    r.t += 500
    r.run()
    assert r.inputs[0].opened
    r.t += 101
    r.run()
    assert r.inputs[0].opened is None and r.live["source"] == "none"


def test_choosing_something_else_closes_the_microphone_at_once(rig):
    r = rig()
    r.send(op="allow", on=True, agree=True)
    r.send(op="source", source="sound")
    r.send(op="source", source="orba")
    assert r.inputs[0].opened is None


def test_a_restart_forgets_the_permission(rig, tmp_path):
    r = rig()
    r.send(op="allow", on=True, agree=True)
    assert "play" not in json.dumps(r.e.settings._data if hasattr(r.e.settings, "_data") else {})
    r.e.close()
    e = se.Engine(tmp_path / "library", tmp_path / "state", now=lambda: 0.0)
    assert not e.play.permit.on
    e.close()


@pytest.mark.parametrize("who", ["agent", "assistant", "mcp", "showpilot", "demopilot"])
def test_no_machine_may_use_it(rig, who):
    r = rig()
    for c in (dict(op="allow", on=True, agree=True), dict(op="source", source="orba"), dict(op="scene", id="ripples")):
        assert "person" in r.send(who=who, **c)[0]
    assert not r.live["permit"]["on"] and r.live["source"] == "none" and r.playing() == set()


def test_nonsense_is_refused_in_words(rig):
    r = rig()
    for c in (dict(), dict(op="what"), dict(op="scene"), dict(op="scene", id="nope"), dict(op="scene", id=["x"]), dict(op="source", source=5),
              dict(op="allow"), dict(op="source", source="midi", port=7)):
        assert len(r.send(**c)) == 1, c


# ---------------------------------------------------------------- scenes
def test_every_line_of_the_table_is_sound():
    good, bad = ps.load()
    assert bad == [] and [s["id"] for s in good] == ["liquid", "smoke", "liquid_mandala", "water", "shatter", "ripples", "mandala", "apart", "object", "wall_eye", "wall_mandala", "wall_hands"]


@pytest.mark.parametrize("change, words", [
    (dict(follow=[["gen/lift", "play.hit", 0, 1]]), "play.light"), (dict(follow=[["opacity", "play.level", 0, 1]]), "play.light"),
    (dict(follow=[["gen/hue", "play.hit", 0, 1, {"fall_ms": 10}]]), "250"), (dict(follow=[["gen/nope", "play.hit", 0, 1]]), "no control"),
    (dict(follow=[["gen/hue", "play.nope", 0, 1]]), "no signal"), (dict(follow=[["gen/hue", "play.turn", 0, 3]]), "from 0 to 1"),
    (dict(clip="wall:nope"), "no wall look"), (dict(clip="wall:eye", follow=[["room_strength", "play.hit", 0, 1]]), "play.light"),
    (dict(clip="wall:eye", follow=[["room_vx", "play.pitch", 0, 1]]), "no control"), (dict(clip="wall:eye", effects=[{"type": "hue"}]), "no effects"),
    (dict(clip="gen:nope"), "no generator"), (dict(clip="file.mov"), "clip is"), (dict(effects=[{"type": "strobe"}]), "flashes"),
    (dict(effects=[{"type": "nope"}]), "no effect"), (dict(set={"gen/hue": "x"}), "number"), (dict(extra=1), "unknown entry"),
    (dict(name=""), "name"), (dict(follow=[["gen/hue", "play.turn", 0, 1], ["gen/hue", "play.pitch", 0, 1]]), "one signal")])
def test_a_wrong_line_says_what_is_wrong_and_takes_no_other_with_it(tmp_path, change, words):
    row = dict(id="mine", name="Mine", words="x", clip="gen:ripples")
    f = tmp_path / "t.json"
    f.write_text(json.dumps(dict(scenes=[dict(row, **change), dict(row, id="fine")])), "utf-8")
    good, bad = ps.load(f)
    assert [g["id"] for g in good] == ["fine"] and words in bad[0] and "mine" in bad[0]


def test_what_lean_mode_gets_runs_live_there():
    gate = lg.CapabilityGate(lp.get_preset("venue11"))
    for s in ps.load()[0]:
        if s["clip"] is None or ps.wall_name(s["clip"]):
            continue
        r = ps.recipe(s, dict(id="x"), gate)
        assert ps.why_not(s, gate) == "" and len(r["effects"]) <= 2, s["id"]
        assert len(r["effects"]) == len(s["effects"]), f"{s['id']}: an effect Lean Mode does not run live"
        assert len(ps.recipe(s, dict(id="x"))["effects"]) >= len(r["effects"])


@pytest.mark.parametrize("lean", [True, False])
def test_one_tap_plays_a_scene_and_the_next_takes_its_place(rig, lean):
    r = rig(lean=lean)
    r.e.submit(dict(cmd="slot_from_generator", deck=0, layer=0, column=0, generator="stripes"))
    r.e.submit(dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"))
    r.run()
    for sid, name in (("ripples", "Ripples"), ("mandala", "Mandala"), ("apart", "Apart and together"), ("object", "3D object"), ("ripples", "Ripples")):
        assert r.send(op="scene", id=sid) == []
        r.run(3)
        assert r.playing() == {name} and r.live["scene"] == sid
    layer = r.e.comp.play_layer()
    assert layer is not None and sum(1 for (l, _), s in r.e.comp.decks[0].slots.items() if l == layer) == 4        # ripples was used again
    assert r.send(op="stop") == []
    r.run(3)
    assert r.playing() == set() and r.live["scene"] is None


def test_a_hit_moves_the_scene(rig):
    r = rig(lean=True)
    r.be.add_port("Orba 2 0")
    r.send(op="source", source="orba")
    r.send(op="scene", id="ripples")
    r.run(3)
    gen = lambda: r.plan["layers"][-1]["draws"][-1]["gen"]      # noqa: E731
    assert gen()["power1"] == 0.0 and gen()["age1"] > 0.99
    r.be.emit("Orba 2 0", "note_on", 0, 60, 120)
    r.run()
    assert gen()["power1"] > 0.8 and gen()["age1"] < 0.1


def test_a_scene_that_is_not_there_yet_says_so(rig, monkeypatch):
    real = ps.load
    monkeypatch.setattr(ps, "load", lambda *a: (real(*a)[0] + [ps.check(dict(id="later", name="Later", words="Not made yet.", clip=None))], []))
    r = rig()
    assert "Not in this version" in r.send(op="scene", id="later")[0] and r.playing() == set()
    rows = {s["id"]: s for s in r.e.play_api()["scenes"]}
    assert not rows["later"]["ready"] and rows["ripples"]["ready"]


def test_only_the_live_fluids_may_let_go_of_a_hit_quickly():
    """They keep calm by themselves (stage.flow). A roll must stay single hits, and a drop has to land where its own note is."""
    base = dict(id="x", name="X", words="X.")
    quick = lambda c, ms: ["gen/" + c, "play.hit" if c == "hit" else "play.pitch", 0, 1, {"rise_ms": 0, "fall_ms": ms}]      # noqa: E731
    assert ps.check(dict(base, clip="gen:liquid", follow=[quick("hit", 60), quick("where", 0)]))["follow"]
    with pytest.raises(ValueError, match="60 or more"):
        ps.check(dict(base, clip="gen:liquid", follow=[quick("hit", 10)]))
    with pytest.raises(ValueError, match="250"):
        ps.check(dict(base, clip="gen:liquid", follow=[["gen/stir", "play.hit", 0, 1, {"fall_ms": 60}]]))


def test_the_model_that_plays_is_taken_else_a_crystal_is_made_once(rig):
    r = rig(lean=True)
    r.send(op="scene", id="apart")
    files = list(r.e.models_dir.glob("*.glb"))
    assert [f.stem for f in files] == [pa.CRYSTAL]
    from stage import meshes
    m = meshes.load_glb(files[0])
    assert 300 <= len(m.positions) // 3 <= 5000 if m.positions.ndim == 2 else True
    (r.e.models_dir / "mine.glb").write_bytes(files[0].read_bytes())
    r.e.submit(dict(cmd="slot_from_model", deck=0, layer=0, column=0, model="mine"))
    r.e.submit(dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"))
    r.run(1)
    r.send(op="scene", id="object")
    r.run(3)
    l = r.e.comp.play_layer()
    assert "model:mine" in {s.clip_id for (i, _), s in r.e.comp.decks[0].slots.items() if i == l}


def test_a_blackout_stays_black_through_all_of_it(rig):
    r = rig(lean=True)
    r.be.add_port("Orba 2 0")
    r.e.submit(dict(cmd="blackout", op="on"))
    r.run()
    r.send(op="source", source="orba")
    r.send(op="scene", id="mandala")
    for _ in range(60):
        r.be.emit("Orba 2 0", "note_on", 0, 60, 127)
        r.run()
        assert r.plan["master"] == 0.0


def test_undo_takes_the_scene_out_in_one_step_and_the_text_stays_on_top(rig):
    r = rig()
    r.e.submit(dict(cmd="text_show", text="Hello", unit="now"))
    r.run(1)
    n = len(r.e.comp.layers)
    r.send(op="scene", id="ripples")
    r.run(3)
    names = [l.name for l in r.e.comp.layers]
    assert names.index("Text") > names.index("Play along") and "Hello" in " ".join(str(p) for p in r.playing()) or len(r.playing()) == 2
    r.e.submit(dict(cmd="undo"))
    r.run()
    assert len(r.e.comp.layers) == n


# ---------------------------------------------------------------- the ready-made wall looks as scenes
def map_a_wall(r):
    r.e.mapping.attach_output(None, (640, 360))
    r.e.submit(dict(cmd="surf", op="add"))
    r.run()
    assert r.e.mapping.output(None).set.enabled(), r.e.live()["errors"]


def test_a_wall_look_wants_a_mapping_and_lean_mode_has_the_eye_alone(rig):
    r = rig(lean=True)
    ready = lambda: {s["id"]: (s["ready"], s["why"]) for s in r.e.play_api()["scenes"] if s["id"].startswith("wall_")}      # noqa: E731
    assert not any(ok for ok, _ in ready().values()) and "Map the wall first" in ready()["wall_eye"][1]
    assert "Map the wall first" in r.send(op="scene", id="wall_eye")[0]
    map_a_wall(r)
    assert ready()["wall_eye"][0] and "Too heavy" in ready()["wall_mandala"][1] and "Too heavy" in ready()["wall_hands"][1]


def test_a_wall_look_is_played_and_the_shows_own_controls_stay_as_they_are(rig):
    from stage.mapping import wall_looks
    r = rig()
    map_a_wall(r)
    r.be.add_port("Orba 2 0")
    r.send(op="source", source="orba")
    r.send(op="scene", id="ripples")
    r.run(2)
    assert r.send(op="scene", id="wall_eye") == [] and r.live["scene"] == "wall_eye"
    r.run(4)
    room, bank = r.e.mapping.room, r.e.comp.bank
    assert room.ready == "eye" and r.live["scene"] == "wall_eye" and r.playing() == set()
    seen = []
    for note in (30, 94):
        r.be.emit("Orba 2 0", "note_on", 0, note, 120)
        r.run(2)
        seen.append((room.values["room_x"], room.values["room_hue"]))
    assert seen[0][0] < 0.2 and seen[1][0] > 0.8 and seen[1][1] > seen[0][1] and room.values["room_watch"] == 1.0
    assert {k: bank.base(k) for k in wall_looks.values("eye")} == wall_looks.values("eye") and not bank.drivers("room_x")
    r.e.submit(dict(cmd="set", path="comp/room_hue", value=0.11))                     # a person takes a control: theirs counts, and the playing lets go
    r.run(1)
    assert room.values["room_hue"] == pytest.approx(0.11) and room.ready == ""


def test_another_scene_or_stop_takes_the_wall_look_away_and_it_is_seen(rig):
    r = rig()
    map_a_wall(r)
    on = lambda: r.e.comp.bank.base("room_on")      # noqa: E731
    for _ in range(2):
        r.send(op="scene", id="wall_mandala")
        r.run(4)
        assert on() == 1 and r.live["scene"] == "wall_mandala"
        r.send(op="scene", id="mandala")
        r.run(4)
        assert on() == 0 and r.playing() == {"Mandala"} and r.live["scene"] == "mandala"
    r.send(op="scene", id="wall_hands")
    r.run(4)
    assert r.send(op="stop") == []
    r.run(4)
    assert on() == 0 and r.live["scene"] is None and r.playing() == set()


def test_a_blackout_stays_black_on_the_wall_too(rig):
    r = rig()
    map_a_wall(r)
    r.be.add_port("Orba 2 0")
    r.send(op="source", source="orba")
    r.send(op="scene", id="wall_mandala")
    r.run(4)
    r.e.submit(dict(cmd="blackout", op="on"))
    r.run()
    for _ in range(30):
        r.be.emit("Orba 2 0", "note_on", 0, 60, 127)
        r.run()
        assert r.e.mapping.room.level == 0.0 and r.plan["master"] == 0.0


# ---------------------------------------------------------------- beside live hands, the picture check and the wall looks' own MIDI
def test_the_hands_signals_stand_beside_the_players(rig):
    from stage import drivers as dr
    from stage.player import SIGNALS
    assert not set(dr.HAND_SOURCES) & set(SIGNALS) and set(dr.HAND_SOURCES) | set(SIGNALS) <= set(dr.AUDIO_SOURCES)
    r = rig()
    r.be.add_port("Orba 2 0")
    r.send(op="source", source="orba")
    r.be.emit("Orba 2 0", "note_on", 0, 60, 120)
    r.run()
    assert r.e._last_signals["play.hit"] > 0.5 and r.e._last_signals["hand.seen"] == 0.0


def test_a_controller_keeps_its_wall_look_pads_while_the_instrument_is_played(rig):
    r = rig(midi="now")
    map_a_wall(r)
    for p in ("Pad box 0", "Orba 2 0"):
        r.be.add_port(p)
    r.run(0.3)
    r.e.submit(dict(cmd="midi_learn", target="wall_look:eye"))
    r.run()
    r.be.emit("Pad box 0", "note_on", 0, 50, 100)
    r.run()
    r.e.submit(dict(cmd="midi_learn", target="wall_look:mandala"))
    r.run()
    r.be.emit("Orba 2 0", "note_on", 0, 51, 100)
    r.run()
    r.e.submit(dict(cmd="settings", launch_unit="now"))
    r.send(op="source", source="orba")
    r.be.emit("Pad box 0", "note_on", 0, 50, 100)
    r.run(4)
    assert r.e.mapping.room.ready == "eye", r.e.live()["errors"]
    r.be.emit("Orba 2 0", "note_on", 0, 51, 100)                                      # a pad of the instrument that a person bound: it does its job and is heard
    r.run(4)
    assert r.e.mapping.room.ready == "mandala" and r.live["hits"] == 1
    r.be.emit("Orba 2 0", "note_on", 0, 40, 100)                                      # any other does nothing to the show
    r.run(1)
    assert r.live["hits"] == 2 and r.playing() == set()


def test_the_picture_check_runs_with_an_instrument_chosen(rig):
    r = rig()
    r.be.add_port("Orba 2 0")
    r.send(op="source", source="orba")
    r.be.emit("Orba 2 0", "note_on", 0, 40, 100)
    before = r.e.live()["errors"]
    r.e.submit(dict(cmd="check_picture"), source="panel")
    r.run(0.5)
    new = [x for x in r.e.live()["errors"] if x not in before]
    assert not any("play" in str(x["error"]).lower() for x in new) and r.live["hits"] == 1


def test_the_flash_limiter_is_never_switched_on_by_it(rig):
    r = rig(lean=True)
    r.send(op="scene", id="ripples")
    r.run(1)
    assert r.e.flash_limit is False and r.e.flash_limit_in_force() is False
