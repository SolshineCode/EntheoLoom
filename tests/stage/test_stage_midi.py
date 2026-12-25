"""stage.midi: ports and hot-plug, bindings and modes, controller profiles, generic default, touch-to-assign setup,
learn, LED feedback, MIDI clock, floods and malformed input, engine integration. No real device: every test uses
the in-memory port back end."""
import json
import math
import random
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage import engine as se  # noqa: E402
from stage import midi as sm  # noqa: E402
from stage.clock import Clock  # noqa: E402

CLIP = {"id": "clip-a", "name": "Clip A", "beats": 4, "frames": 48, "fps": 24}
GEN = "Mystery Pad 3"                      # an unknown controller
APC = "APC mini mk2 1"


class FakeNow:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


class FakeAnalyzer:
    def features(self):
        return {}


class Rig:
    """An engine with a MidiControl on an in-memory back end, driven frame by frame."""

    def __init__(self, tmp_path, ports=(GEN,), layers=4, fill=False, state=None, **kw):
        self.now = FakeNow()
        self.tmp = tmp_path
        self.state = state or (tmp_path / "state")
        self.be = sm.MemoryBackend()
        for p in ports:
            self.be.add_port(p)
        root = tmp_path / "lib"
        root.mkdir(exist_ok=True)
        self.eng = se.Engine(root, self.state, analyzer=FakeAnalyzer(), clock=Clock(bpm=120.0, now=self.now), now=self.now)
        self.ctl = sm.MidiControl(self.state, backend=self.be, now=self.now, threaded=False, **kw)
        self.eng.attach_midi(self.ctl)
        for _ in range(layers - 4):
            self.eng.submit(dict(cmd="layer_add"))
        if fill:
            for l in range(layers):
                for c in range(8):
                    self.eng.submit(dict(cmd="slot_set", deck=0, layer=l, column=c, clip=CLIP))
        self.frames(2)

    def frames(self, n=1, dt=1 / 60):
        for _ in range(n):
            self.now.advance(dt)
            self.eng.frame(dt)

    def cmd(self, *cmds, frames=1):
        for c in cmds:
            self.eng.submit(c)
        self.frames(frames)

    def send(self, kind, ch, num, val, port=GEN, frames=1):
        self.be.emit(port, kind, ch, num, val)
        if frames:
            self.frames(frames)

    def cc(self, num, val, ch=0, port=GEN):
        self.send("cc", ch, num, val, port)

    def press(self, num, port=GEN, ch=0, vel=100):
        self.send("note_on", ch, num, vel, port)

    def release(self, num, port=GEN, ch=0):
        self.send("note_off", ch, num, 0, port)

    def opacity(self, l):
        return self.eng.comp.layers[l].bank.base("opacity")

    def master(self):
        return self.eng.comp.bank.base("master")

    def packet(self):
        return self.eng.live()["midi"]

    def errors(self):
        return self.eng.live()["errors"]

    def close(self):
        self.eng.close()
        self.ctl.close()


@pytest.fixture
def rig(tmp_path):
    r = Rig(tmp_path)
    yield r
    r.close()


@pytest.fixture
def full(tmp_path):
    r = Rig(tmp_path, fill=True)
    yield r
    r.close()


# ================================================================== pure pieces
def test_port_key_ignores_the_changing_index():
    assert sm.port_key("APC mini mk2 1") == sm.port_key("APC mini mk2 0") == "apc mini mk2"
    assert sm.port_key("APC mini mk2:APC mini mk2 MIDI 1 24:0") == "apc mini mk2"
    assert sm.port_key("  LPX MIDI  ") == "lpx midi"
    assert sm.port_key(None) == "" and sm.port_key(5) == ""


@pytest.mark.parametrize("name,pid", [
    ("APC mini mk2 0", "apc_mini_mk2"), ("APC mini mk2:APC mini mk2 MIDI 1 20:0", "apc_mini_mk2"),
    ("APC40 mkII 1", "apc40_mk2"), ("MIDIIN2 (APC40 mkII) 3", "apc40_mk2"),
    ("Launchpad Mini MK3 LPMiniMK3 MIDI In 0", "launchpad"), ("LPX MIDI 2", "launchpad"), ("MIDIIN2 (LPProMK3 MIDI) 1", "launchpad"),
    ("Launchpad X:Launchpad X LPX MIDI 28:1", "launchpad"),
    ("Launch Control XL 0", "launch_control_xl"), ("Launch Control XL:Launch Control XL MIDI 1 20:0", "launch_control_xl"),
    ("Midi Fighter Twister 1", "midi_fighter_twister"),
    ("nanoKONTROL2 1", "nanokontrol2"), ("nanoKONTROL2:nanoKONTROL2 nanoKONTROL2 _ CTRL 28:0", "nanokontrol2"),
    ("LPD8 0", "lpd8"),
    ("Keystation 49 MK3 0", "keyboard"), ("MPK mini 3 1", "keyboard"), ("USB MIDI Keyboard 0", "keyboard"),
    ("Mystery Pad 3", "generic"), ("APC mini 0", "generic"), ("LPD8 mk2 0", "generic"), ("", "generic"),
    ("loopMIDI Port 1", "generic"),
])
def test_profile_is_chosen_by_port_name(name, pid):
    assert sm.identify(name).id == pid


def test_daw_and_system_ports_are_ignored():
    assert sm.is_ignored_port("LPX DAW 4")
    assert sm.is_ignored_port("MIDIIN3 (LPProMK3 DAW) 2")
    assert sm.is_ignored_port("Microsoft GS Wavetable Synth 0")
    assert sm.is_ignored_port("Midi Through:Midi Through Port-0 14:0")
    assert not sm.is_ignored_port("LPX MIDI 2") and not sm.is_ignored_port(GEN)


def test_every_profile_states_its_confidence_and_basis():
    need = {"apc_mini_mk2", "apc40_mk2", "launchpad", "launch_control_xl", "midi_fighter_twister", "nanokontrol2", "lpd8",
            "keyboard", "generic"}
    assert need <= set(sm.PROFILES)
    for p in sm.PROFILES.values():
        assert p.confidence in ("verified", "unverified", "generic"), p.id
        assert p.basis and p.label, p.id
        assert not hasattr(p, "sysex") and not getattr(p, "init_messages", None)
    assert sm.PROFILES["generic"].confidence == "generic"


def test_every_default_binding_is_well_formed():
    for p in sm.PROFILES.values():
        assert p.bindings or p.id == "instrument", p.id           # an instrument is played: its notes launch nothing
        ids = set()
        for b in p.bindings:
            c = sm.clean_binding(b)
            assert c is not None, (p.id, b)
            assert sm.valid_target(c["target"]), (p.id, b)
            i = sm.binding_id(c)
            assert i not in ids, (p.id, "duplicate source", i)
            ids.add(i)


def test_target_grammar():
    ok = ["go", "cancel", "tap", "resync", "nudge+", "nudge-", "blackout", "cue_column:3", "launch_cell:1:2", "stop_layer:0",
          "select_layer:2", "deck:1", "deck_next", "deck_prev", "undo", "redo", "rec", "adjust_toggle", "macro:7",
          "layer/2/opacity", "comp/master", "comp/crossfade", "comp/macro3", "clip/0/1/2/speed", "clip/0/1/2/fx/0/amount",
          "selected_layer/opacity", "selected_clip/speed", "selected_layer/fx/0/amount", "selected_clip/fx/1/amount",
          "layer/0/fx/2/sel/lo", "grid_pad:12"]
    for t in ok:
        assert sm.valid_target(t), t
    bad = ["", None, 5, "macro:8", "macro:-1", "cue_column:x", "launch_cell:1", "layer/x/opacity", "comp/", "../etc",
           "selected_layer/", "selected_thing/opacity", "blackout:1", "layer/01/opacity", "x" * 200, "go ", "GO"]
    for t in bad:
        assert not sm.valid_target(t), t
    assert sm.target_kind("layer/2/opacity") == "continuous" and sm.target_kind("macro:3") == "continuous"
    assert sm.target_kind("go") == "action" and sm.target_kind("cue_column:2") == "action"


def test_relative_decoding_both_encodings():
    assert [sm.decode_relative(v, "twos") for v in (1, 2, 63, 127, 126, 65)] == [1, 2, 63, -1, -2, -63]
    assert [sm.decode_relative(v, "offset64") for v in (65, 66, 127, 63, 62, 1, 64)] == [1, 2, 63, -1, -2, -63, 0]
    assert sm.decode_relative(0, "twos") == 0


def test_relative_detector_locks_onto_the_encoding():
    d = sm.RelativeDetector()
    out = [d.feed(v) for v in (1, 1, 2, 127, 127, 1)]
    assert d.enc == "twos" and [x for x in out] == [1, 1, 2, -1, -1, 1]
    d = sm.RelativeDetector()
    out = [d.feed(v) for v in (65, 66, 63, 64, 62, 65)]
    assert d.enc == "offset64" and out == [1, 2, -1, 0, -2, 1]
    d = sm.RelativeDetector("twos")                      # an encoding set by hand is not second-guessed
    assert d.feed(65) == -63 and d.enc == "twos"


def test_curves_and_range():
    assert sm.apply_curve(0.5, "linear") == 0.5
    assert sm.apply_curve(0.5, "fine") == pytest.approx(0.25)
    assert sm.apply_curve(0.0, "fine") == 0.0 and sm.apply_curve(1.0, "fine") == 1.0
    assert sm.apply_curve(0.5, "linear", 0.2, 0.8) == pytest.approx(0.5)
    assert sm.apply_curve(0.0, "linear", 0.2, 0.8) == pytest.approx(0.2)
    assert sm.apply_curve(1.0, "linear", 0.2, 0.8) == pytest.approx(0.8)
    assert sm.apply_curve(0.0, "linear", 1.0, 0.0) == pytest.approx(1.0)      # an inverted range
    assert sm.apply_curve(2.0, "linear") == 1.0 and sm.apply_curve(-1.0, "linear") == 0.0
    assert sm.apply_curve(float("nan"), "linear") == 0.0


def test_pickup_waits_until_the_knob_passes_the_value():
    p = sm.Pickup()
    cur = 0.5
    assert [p.accept(m, cur) for m in (0.0, 0.2, 0.4)] == [False, False, False]
    assert p.accept(0.6, cur) is True                    # crossed 0.5 on the way up
    assert p.accept(0.7, 0.6) is True and p.accept(0.3, 0.7) is True        # follows once picked
    assert p.accept(0.31, 0.9) is False                  # the value was moved elsewhere (the panel): pick up again
    assert p.accept(0.6, 0.9) is False and p.accept(0.95, 0.9) is True
    p = sm.Pickup()
    assert p.accept(0.51, 0.5) is True                   # already on the value


def test_pickup_crossing_downward_and_exact_hit():
    p = sm.Pickup()
    assert p.accept(1.0, 0.5) is False and p.accept(0.7, 0.5) is False and p.accept(0.4, 0.5) is True
    p = sm.Pickup()
    assert p.accept(0.0, 0.0) is True


# ================================================================== inbox: coalescing and floods
def test_inbox_coalesces_continuous_and_keeps_every_press():
    box = sm.Inbox()
    for i in range(5000):
        box.push("p", "cc", 0, i % 10, i % 128, float(i))
    for n in range(30):
        box.push("p", "note_on", 0, n, 100, 1.0)
        box.push("p", "note_off", 0, n, 0, 1.0)
    out = box.drain()
    assert box.drain() == []
    cc = [m for m in out if m.kind == "cc"]
    assert len(cc) == 10 and {m.num for m in cc} == set(range(10))
    last = {m.num: m.val for m in cc}
    assert last[9] == 4999 % 128 and last[0] == 4990 % 128
    assert len([m for m in out if m.kind == "note_on"]) == 30 and len([m for m in out if m.kind == "note_off"]) == 30


def test_inbox_keeps_recent_relative_values_per_control():
    box = sm.Inbox()
    for v in (1, 1, 127, 2):
        box.push("p", "cc", 0, 5, v, 0.0)
    (m,) = box.drain()
    assert m.val == 2 and m.vals == (1, 1, 127, 2)
    for v in range(1000):
        box.push("p", "cc", 0, 5, v % 128, 0.0)
    (m,) = box.drain()
    assert len(m.vals) <= sm.MAX_VALS and m.vals[-1] == 999 % 128


def test_inbox_rejects_malformed_messages_without_raising():
    box = sm.Inbox()
    bad = [("p", "bogus", 0, 0, 0), ("p", "cc", 99, 0, 0), ("p", "cc", -1, 0, 0), ("p", "cc", 0, 500, 0), ("p", "cc", 0, 0, None),
           ("p", "cc", 0, 0, "x"), ("p", "cc", 0, float("nan"), 0), (None, "cc", 0, 0, 0), ("p", None, 0, 0, 0),
           ("p", "cc", True, 0, 0), ("p", "cc", 0, 0, float("inf")), ("p", "program", 0, 200, 0)]
    for args in bad:
        box.push(*args, 1.0)
    assert box.drain() == []
    box.push("p", "cc", 0, 1, 300, 1.0)                   # an out of range value is clamped, not refused
    box.push("p", "cc", 0, 2, 64.0, 1.0)
    out = {m.num: m.val for m in box.drain()}
    assert out == {1: 127, 2: 64}


def test_inbox_flood_is_bounded():
    box = sm.Inbox()
    rnd = random.Random(1)
    t0 = time.perf_counter()
    for i in range(10000):
        box.push("p", "cc", rnd.randrange(16), rnd.randrange(128), rnd.randrange(128), 0.0)
    for i in range(50):
        box.push("p", "note_on", 0, i, 90, 0.0)
    out = box.drain()
    assert time.perf_counter() - t0 < 2.0
    assert len(out) <= 2048 + 50 + 10
    assert len([m for m in out if m.kind == "note_on"]) == 50
    for i in range(sm.MAX_EVENTS * 3):                    # clock ticks and presses past the cap: bounded, never raises
        box.push("p", "clock", 0, 0, 0, float(i))
    assert len(box.drain()) <= sm.MAX_EVENTS


# ================================================================== device layer: ports, hot-plug
def mk_input(be, **kw):
    now = FakeNow()
    inp = sm.MidiInput(be, now=now, threaded=False, **kw)
    return inp, now


def test_input_opens_every_port_and_reports_them():
    be = sm.MemoryBackend()
    be.add_port("A 0")
    be.add_port("B 1")
    be.add_port("LPX DAW 2")
    inp, _ = mk_input(be)
    inp.scan()
    assert sorted(p["name"] for p in inp.ports()) == ["A 0", "B 1"]       # the DAW port is not opened
    assert all(p["connected"] for p in inp.ports())
    be.emit("A 0", "cc", 0, 1, 5)
    be.emit("B 1", "note_on", 0, 40, 90)
    got = {(m.port, m.kind) for m in inp.drain()}
    assert got == {("A 0", "cc"), ("B 1", "note_on")}


def test_input_hot_plug_in_and_out_never_raises():
    be = sm.MemoryBackend()
    inp, _ = mk_input(be)
    inp.scan()
    assert inp.ports() == []
    be.add_port("New 0")
    inp.scan()
    assert [p["name"] for p in inp.ports() if p["connected"]] == ["New 0"]
    be.emit("New 0", "cc", 0, 1, 5)
    assert len(inp.drain()) == 1
    be.remove_port("New 0")
    inp.scan()                                                     # unplugged mid-show
    assert [p["connected"] for p in inp.ports()] == [False]
    be.add_port("New 0")
    inp.scan()
    be.emit("New 0", "cc", 0, 1, 6)
    assert [p["connected"] for p in inp.ports()] == [True] and inp.drain()[0].val == 6


def test_input_survives_a_back_end_that_fails():
    be = sm.MemoryBackend()
    be.add_port("Busy 0")
    be.fail_open.add("Busy 0")
    inp, _ = mk_input(be)
    inp.scan()
    assert inp.ports() == []                                        # busy: not opened, retried later
    be.fail_open.clear()
    inp.scan()
    assert [p["name"] for p in inp.ports()] == ["Busy 0"]
    be.fail_list = True
    inp.scan()                                                      # listing itself fails: nothing raises
    be.fail_list = False
    inp.close()
    inp.close()


def test_input_without_a_midi_library_reports_how_to_install():
    class Missing(sm.MidoBackend):
        def __init__(self):
            raise ImportError("no mido")
    inp = sm.MidiInput(None, threaded=False, backend_factory=Missing)
    inp.scan()
    assert inp.available is False and "pip install mido python-rtmidi" in inp.error
    assert inp.ports() == [] and inp.drain() == []


def test_input_thread_rescans_by_itself():
    be = sm.MemoryBackend()
    inp = sm.MidiInput(be, rescan_s=0.02)
    try:
        be.add_port("Late 0")
        end = time.time() + 3
        while time.time() < end and not inp.ports():
            time.sleep(0.01)
        assert [p["name"] for p in inp.ports()] == ["Late 0"]
        be.emit("Late 0", "cc", 0, 1, 9)
        assert inp.drain()[0].val == 9
    finally:
        inp.close()


def test_open_outputs_only_for_profiles_with_leds():
    be = sm.MemoryBackend()
    be.add_port(APC)
    be.add_port(GEN)
    inp, _ = mk_input(be, wants_output=lambda name: sm.identify(name).led is not None)
    inp.scan()
    assert be.outputs_open == [APC]
    inp.send(APC, "note_on", 6, 0, 5)
    assert be.out_log[APC] == [("note_on", 6, 0, 5)]
    inp.send(GEN, "note_on", 0, 0, 5)                                # no output there: nothing happens, nothing raised


# ================================================================== LED output
def test_led_out_sends_only_changes():
    log = []
    now = FakeNow()
    led = sm.LedOut(lambda k, v: log.append((k, v)), now=now)
    led.update({"a": 1, "b": 2})
    now.advance(0.1)
    led.flush()
    assert sorted(log) == [("a", 1), ("b", 2)]
    log.clear()
    led.update({"a": 1, "b": 2})
    now.advance(0.1)
    led.flush()
    assert log == []
    led.update({"a": 1, "b": 3})
    now.advance(0.1)
    led.flush()
    assert log == [("b", 3)]


def test_led_out_is_limited_to_30_passes_a_second():
    log = []
    now = FakeNow()
    led = sm.LedOut(lambda k, v: log.append((now(), k, v)), now=now)
    for i in range(600):                                             # 600 frames in 2 seconds, a change in each
        led.update({"a": i})
        led.flush()
        now.advance(2 / 600)
    assert 0 < len(log) <= 61
    assert max(v for _, _, v in log) >= 580                          # and the newest value does get out


def test_led_out_caps_messages_per_pass_and_repaints_on_reset():
    log = []
    now = FakeNow()
    led = sm.LedOut(lambda k, v: log.append(k), now=now, per_pass=16)
    led.update({i: 1 for i in range(40)})
    led.flush()
    assert len(log) == 16
    now.advance(0.05)
    led.flush()
    now.advance(0.05)
    led.flush()
    assert sorted(log) == list(range(40))                           # the rest follows on the next passes
    log.clear()
    led.reset()                                                     # a controller was just plugged in: repaint all
    now.advance(0.1)
    led.update({i: 1 for i in range(40)})
    for _ in range(4):
        led.flush()
        now.advance(0.05)
    assert len(log) == 40


def test_led_send_failure_does_not_raise():
    now = FakeNow()

    def boom(k, v):
        raise OSError("unplugged")
    led = sm.LedOut(boom, now=now)
    led.update({"a": 1})
    now.advance(0.1)
    led.flush()


# ================================================================== store
def test_store_round_trip_and_atomic(tmp_path):
    st = sm.MidiStore(tmp_path / "midi.json")
    st.load()
    st.add_binding("mystery pad", dict(type="cc", ch=2, num=21, target="comp/master", mode="abs", pickup=True))
    st.settings["follow_clock"] = "never"
    assert st.save()
    raw = json.loads((tmp_path / "midi.json").read_text())
    assert raw["version"] == 1 and raw["settings"]["follow_clock"] == "never"
    assert list(raw["ports"]) == ["mystery pad"]
    assert not list(tmp_path.glob("*.tmp"))
    st2 = sm.MidiStore(tmp_path / "midi.json")
    assert st2.load() and st2.settings["follow_clock"] == "never"
    assert st2.port("mystery pad")["bindings"][0]["target"] == "comp/master"


def test_store_tolerates_garbage(tmp_path):
    p = tmp_path / "midi.json"
    p.write_text("{ not json", encoding="utf-8")
    st = sm.MidiStore(p)
    assert st.load() is False
    assert list(tmp_path.glob("midi.json.*.bad"))                    # kept for a post-mortem
    st.save()
    assert json.loads(p.read_text())["version"] == 1
    p.write_text(json.dumps(dict(version=1, settings=dict(follow_clock="sideways", launch_unit=7),
                                 global_=3, ports=dict(a=dict(bindings=[dict(type="cc", num=1, target="comp/master"), 5,
                                                                         dict(type="cc", num=999, target="comp/master"),
                                                                         dict(type="cc", num=2, target="nonsense")],
                                                              removed="x"), b=7))), encoding="utf-8")
    st = sm.MidiStore(p)
    assert st.load()
    assert st.settings["follow_clock"] == "auto" and st.settings["launch_unit"] == "bar"
    assert [b["num"] for b in st.port("a")["bindings"]] == [1]


def test_store_never_overwrites_a_newer_file(tmp_path):
    p = tmp_path / "midi.json"
    p.write_text(json.dumps(dict(version=99, ports={})), encoding="utf-8")
    st = sm.MidiStore(p)
    assert st.load() is False
    assert st.save() is False
    assert json.loads(p.read_text())["version"] == 99


def test_store_without_persistence_writes_nothing(tmp_path):
    st = sm.MidiStore(tmp_path / "midi.json", persist=False)
    st.add_binding("x", dict(type="cc", ch="any", num=1, target="comp/master"))
    assert st.save() is False and not (tmp_path / "midi.json").exists()


# ================================================================== engine integration: modes
def test_packet_shape_with_nothing_plugged_in(tmp_path):
    r = Rig(tmp_path, ports=())
    p = r.packet()
    assert p["ports"] == [] and p["learning"] is None and p["setup"] is None and p["clock"] is False
    assert p["last"] is None and p["available"] is True and p["follow_clock"] == "auto" and p["adjust"] == "live"
    json.dumps(r.eng.live())
    r.close()


def test_packet_without_a_controller_attached(tmp_path):
    now = FakeNow()
    (tmp_path / "lib").mkdir()
    eng = se.Engine(tmp_path / "lib", tmp_path / "state", analyzer=FakeAnalyzer(), clock=Clock(now=now), now=now)
    eng.frame(0.016)
    assert eng.live()["midi"]["available"] is False and eng.live()["midi"]["ports"] == []
    assert eng.midi_api()["available"] is False
    eng.submit(dict(cmd="midi_learn", target="go"))
    eng.frame(0.016)
    assert any(e["cmd"] == "midi_learn" for e in eng.live()["errors"])
    eng.close()


def test_packet_lists_the_port_and_its_profile(tmp_path):
    r = Rig(tmp_path, ports=(APC, GEN))
    ports = {p["name"]: p for p in r.packet()["ports"]}
    assert ports[APC]["profile"] == "apc_mini_mk2" and ports[APC]["confidence"] == "unverified" and ports[APC]["connected"]
    assert ports[GEN]["profile"] == "generic" and ports[GEN]["needs_setup"] is True and ports[APC]["needs_setup"] is False
    r.cc(5, 64)
    assert r.packet()["last"]["port"] == GEN and "cc 5" in r.packet()["last"]["text"] and r.packet()["last"]["age"] >= 0
    r.close()


def test_generic_static_default_faders_and_master(rig):
    rig.cmd(dict(cmd="set", path="layer/0/opacity", value=0.0), dict(cmd="set", path="layer/1/opacity", value=0.0),
            dict(cmd="set", path="comp/master", value=0.0))
    rig.cc(1, 127)                                       # cc 1 on any channel -> layer 1 opacity
    assert rig.opacity(0) == pytest.approx(0.0)          # pickup: the knob has not passed 0.0 yet from a far start
    rig.cc(1, 0)
    rig.cc(1, 127, ch=5)
    assert rig.opacity(0) == pytest.approx(1.0)
    rig.cc(2, 0)
    rig.cc(2, 64, ch=9)
    assert rig.opacity(1) == pytest.approx(64 / 127, abs=1e-3)
    rig.cc(7, 0)
    rig.cc(7, 100)
    assert rig.master() == pytest.approx(100 / 127, abs=1e-3)       # cc 7 is master, not layer 7


def test_generic_static_default_notes_launch_the_grid_row_by_row(full):
    full.cmd(dict(cmd="midi_settings", launch_unit="now"))
    full.press(36)                                        # layer 0, column 0
    full.press(36 + 8 + 3)                                # layer 1, column 3
    full.press(36 + 24 + 7)                               # layer 3, column 7
    full.frames(2)
    play = full.eng.live()["transport"]["playing"]
    assert play["0"]["cell"] == [0, 0] and play["1"]["cell"] == [0, 3] and play["3"]["cell"] == [0, 7]
    full.press(36 + 40)                                   # layer 5 does not exist: ignored quietly
    assert full.errors() == []
    full.press(35)                                        # below 36: nothing
    assert full.errors() == []


def test_grid_follows_the_current_deck_and_its_width(tmp_path):
    r = Rig(tmp_path)
    r.cmd(dict(cmd="deck_add"), dict(cmd="midi_settings", launch_unit="now"))
    r.cmd(dict(cmd="slot_set", deck=1, layer=1, column=0, clip=CLIP), dict(cmd="deck_select", deck=1))
    r.press(36 + 8 * 1)                                   # row by row: with 8 columns that is layer 1 column 0 of deck 1
    r.frames(2)
    assert r.eng.live()["transport"]["playing"]["1"]["cell"] == [1, 0]
    r.close()


def test_pickup_through_the_engine(rig):
    rig.cmd(dict(cmd="set", path="layer/0/opacity", value=0.5))
    for v in (0, 20, 50):                                  # below 0.5 (63.5): the control does not move
        rig.cc(1, v)
        assert rig.opacity(0) == pytest.approx(0.5)
    rig.cc(1, 80)
    assert rig.opacity(0) == pytest.approx(80 / 127, abs=1e-3)           # passed it: follows
    rig.cc(1, 30)
    assert rig.opacity(0) == pytest.approx(30 / 127, abs=1e-3)
    rig.cmd(dict(cmd="set", path="layer/0/opacity", value=0.9))          # moved from the panel: pick up again
    rig.cc(1, 60)
    assert rig.opacity(0) == pytest.approx(0.9)
    rig.cc(1, 127)
    assert rig.opacity(0) == pytest.approx(1.0)


def learn(rig, target, kind, num, val=100, ch=0, port=GEN, **fields):
    rig.cmd(dict(cmd="midi_learn", target=target, **fields))
    assert rig.packet()["learning"] == target
    rig.send(kind, ch, num, val, port)
    assert rig.packet()["learning"] is None
    return sm.binding_id(dict(port=sm.port_key(port), type="note" if kind.startswith("note") else kind, ch=ch, num=num))


def test_absolute_jump_mode(rig):
    bid = learn(rig, "layer/1/opacity", "cc", 30, 64)
    rig.cmd(dict(cmd="midi_edit", id=bid, pickup=False))
    rig.cc(30, 32, ch=0)
    assert rig.opacity(1) == pytest.approx(32 / 127, abs=1e-3)
    rig.cc(30, 127)
    assert rig.opacity(1) == pytest.approx(1.0)


def test_relative_twos_complement(rig):
    bid = learn(rig, "layer/0/opacity", "cc", 40, 64)
    rig.cmd(dict(cmd="midi_edit", id=bid, mode="rel", step=0.01), dict(cmd="set", path="layer/0/opacity", value=0.5))
    for v in (1, 1, 1):
        rig.cc(40, v)
    assert rig.opacity(0) == pytest.approx(0.53, abs=1e-6)
    rig.cc(40, 127)
    assert rig.opacity(0) == pytest.approx(0.52, abs=1e-6)
    rig.cc(40, 120)                                         # -8
    assert rig.opacity(0) == pytest.approx(0.44, abs=1e-6)


def test_relative_offset_64_is_detected(rig):
    bid = learn(rig, "layer/0/opacity", "cc", 41, 64)
    rig.cmd(dict(cmd="midi_edit", id=bid, mode="rel", step=0.01), dict(cmd="set", path="layer/0/opacity", value=0.5))
    for v in (65, 65, 66, 63):
        rig.cc(41, v)
    assert rig.opacity(0) == pytest.approx(0.5 + 0.01 + 0.01 + 0.02 - 0.01, abs=1e-6)


def test_relative_deltas_in_one_frame_all_count(rig):
    bid = learn(rig, "layer/0/opacity", "cc", 40, 64)
    rig.cmd(dict(cmd="midi_edit", id=bid, mode="rel", step=0.01, enc="twos"), dict(cmd="set", path="layer/0/opacity", value=0.5))
    for v in (1, 1, 1, 1, 1):
        rig.send("cc", 0, 40, v, frames=0)
    rig.frames(1)
    assert rig.opacity(0) == pytest.approx(0.55, abs=1e-6)


def test_relative_clamps_at_the_ends(rig):
    bid = learn(rig, "layer/0/opacity", "cc", 40, 64)
    rig.cmd(dict(cmd="midi_edit", id=bid, mode="rel", step=0.1, enc="twos"))
    for _ in range(5):
        rig.cc(40, 5)
    assert rig.opacity(0) == pytest.approx(1.0)
    for _ in range(5):
        rig.cc(40, 120)
    assert rig.opacity(0) == pytest.approx(0.0)


def test_curve_and_range_on_a_binding(rig):
    bid = learn(rig, "layer/0/opacity", "cc", 31, 10)
    rig.cmd(dict(cmd="midi_edit", id=bid, pickup=False, curve="fine", lo=0.0, hi=0.5))
    rig.cc(31, 127)
    assert rig.opacity(0) == pytest.approx(0.5)
    rig.cc(31, 64)
    assert rig.opacity(0) == pytest.approx(0.5 * (64 / 127) ** 2, abs=1e-3)


def test_pitchbend_binds_and_scales_14_bit(rig):
    bid = learn(rig, "comp/crossfade", "pitchbend", 0, 8192)
    rig.cmd(dict(cmd="midi_edit", id=bid, pickup=False))
    rig.send("pitchbend", 0, 0, 16383)
    assert rig.eng.comp.bank.base("crossfade") == pytest.approx(1.0)
    rig.send("pitchbend", 0, 0, 0)
    assert rig.eng.comp.bank.base("crossfade") == pytest.approx(0.0)
    rig.send("pitchbend", 0, 0, 4096)
    assert rig.eng.comp.bank.base("crossfade") == pytest.approx(4096 / 16383, abs=1e-4)


def test_program_change_binds_to_an_action(tmp_path):
    r = Rig(tmp_path)
    r.cmd(dict(cmd="deck_add"), dict(cmd="deck_add"))
    learn(r, "deck:2", "program", 5, 0)
    r.send("program", 0, 5, 0)
    assert r.eng.comp.deck == 2
    r.send("program", 0, 6, 0)
    assert r.eng.comp.deck == 2
    r.close()


def test_button_modes_on_a_continuous_control(rig):
    rig.cmd(dict(cmd="set", path="layer/0/opacity", value=0.3))
    bid = learn(rig, "layer/0/opacity", "note_on", 50, 100)
    assert rig.opacity(0) == pytest.approx(0.3)           # the learning press itself is only used to bind
    rig.cmd(dict(cmd="midi_edit", id=bid, mode="momentary"))
    rig.press(50)
    assert rig.opacity(0) == pytest.approx(1.0)
    rig.release(50)
    assert rig.opacity(0) == pytest.approx(0.0)
    rig.cmd(dict(cmd="midi_edit", id=bid, mode="toggle"))
    rig.cmd(dict(cmd="set", path="layer/0/opacity", value=0.3))
    rig.press(50)
    rig.release(50)
    assert rig.opacity(0) == pytest.approx(1.0)
    rig.press(50)
    rig.release(50)
    assert rig.opacity(0) == pytest.approx(0.0)
    rig.cmd(dict(cmd="midi_edit", id=bid, mode="trigger"))
    rig.press(50)
    rig.release(50)
    assert rig.opacity(0) == pytest.approx(1.0)


def test_cc_button_press_is_an_edge_not_a_stream(rig):
    learn(rig, "tap", "cc", 20, 127)
    n0 = rig.ctl.stats["presses"]
    for v in (127, 127, 127):
        rig.cc(20, v)
    assert rig.ctl.stats["presses"] == n0 + 1
    rig.cc(20, 0)
    rig.cc(20, 127)
    assert rig.ctl.stats["presses"] == n0 + 2


# ================================================================== actions
def test_go_cancel_and_cue_column(full):
    full.cmd(dict(cmd="midi_settings", launch_unit="bar"))
    learn(full, "cue_column:2", "note_on", 60)
    learn(full, "go", "note_on", 61)
    learn(full, "cancel", "note_on", 62)
    full.press(60)
    assert full.eng.live()["transport"]["cued"] == {str(l): [0, 2] for l in range(4)}
    full.press(62)
    assert full.eng.live()["transport"]["cued"] == {}
    full.press(60)
    full.press(61)
    t = full.eng.live()["transport"]
    assert t["cued"] == {} and t["pending"] is not None


def spy_commands(rig):
    """Every command MIDI hands the engine, by name (the engine's own dispatch is still called)."""
    seen = []
    real = rig.eng._dispatch

    def spy(cid, c, ts):
        if isinstance(c, dict):
            seen.append(dict(c))
        return real(cid, c, ts)
    rig.eng._dispatch = spy
    return seen


def test_the_default_midi_launch_unit_is_still_bar_and_panel_is_a_valid_choice(full):
    assert full.packet()["launch_unit"] == "bar"
    full.cmd(dict(cmd="midi_settings", launch_unit="panel"))
    assert full.packet()["launch_unit"] == "panel" and full.errors() == []
    full.cmd(dict(cmd="midi_settings", launch_unit="whenever"))
    assert any(e["cmd"] == "midi_settings" for e in full.errors()) and full.packet()["launch_unit"] == "panel"


def test_midi_panel_unit_is_kept_in_the_file_and_junk_still_reads_as_bar(tmp_path):
    p = tmp_path / "midi.json"
    p.write_text(json.dumps(dict(version=1, settings=dict(follow_clock="auto", launch_unit="panel"), ports={})), encoding="utf-8")
    st = sm.MidiStore(p)
    assert st.load() and st.settings["launch_unit"] == "panel"
    st.settings["launch_unit"] = "panel"
    st.save()
    assert json.loads(p.read_text())["settings"]["launch_unit"] == "panel"


def test_a_midi_go_set_to_follow_the_panel_sends_no_unit_and_waits_for_the_engines_launch_unit(full):
    full.cmd(dict(cmd="midi_settings", launch_unit="panel"), dict(cmd="settings", launch_unit="phrase"))
    learn(full, "cue_column:2", "note_on", 60)
    learn(full, "go", "note_on", 61)
    seen = spy_commands(full)
    full.press(60)
    full.press(61)
    gos = [c for c in seen if c.get("cmd") == "go"]
    assert gos == [dict(cmd="go")]
    assert full.eng.live()["transport"]["pending"]["unit"] == "phrase"
    full.cmd(dict(cmd="settings", launch_unit="beat"), dict(cmd="cancel"))
    full.press(60)
    full.press(61)
    assert full.eng.live()["transport"]["pending"]["unit"] == "beat"          # follows the panel's selector as it changes


def test_midi_launch_cell_stop_layer_and_grid_pads_follow_the_panel_too(full):
    full.cmd(dict(cmd="midi_settings", launch_unit="panel"), dict(cmd="settings", launch_unit="4bars"))
    learn(full, "launch_cell:1:2", "note_on", 70)
    learn(full, "stop_layer:0", "note_on", 71)
    seen = spy_commands(full)
    full.press(70)
    full.press(71)
    full.press(36 + 3)                                                          # a grid pad of the generic default
    sent = [c for c in seen if c.get("cmd") in ("launch_cell", "stop_layer")]
    assert len(sent) == 3 and all("unit" not in c for c in sent)
    assert {p["unit"] for p in full.eng.live()["transport"]["pending_all"]} == {"4bars"}


def test_a_fixed_midi_launch_unit_ignores_the_panel_setting(full):
    full.cmd(dict(cmd="midi_settings", launch_unit="beat"), dict(cmd="settings", launch_unit="phrase"))
    learn(full, "cue_column:2", "note_on", 60)
    learn(full, "go", "note_on", 61)
    seen = spy_commands(full)
    full.press(60)
    full.press(61)
    assert [c for c in seen if c.get("cmd") == "go"] == [dict(cmd="go", unit="beat")]
    assert full.eng.live()["transport"]["pending"]["unit"] == "beat"


def test_launch_cell_stop_layer_use_the_current_deck(tmp_path):
    r = Rig(tmp_path)
    r.cmd(dict(cmd="deck_add"), dict(cmd="midi_settings", launch_unit="now"))
    r.cmd(dict(cmd="slot_set", deck=1, layer=2, column=3, clip=CLIP), dict(cmd="deck_select", deck=1))
    learn(r, "launch_cell:2:3", "note_on", 70)
    learn(r, "stop_layer:2", "note_on", 71)
    r.press(70)
    r.frames(2)
    assert r.eng.live()["transport"]["playing"]["2"]["cell"] == [1, 3]
    r.press(71)
    r.frames(2)
    assert r.eng.live()["transport"]["playing"] == {}
    r.close()


def test_select_layer_and_deck_actions(tmp_path):
    r = Rig(tmp_path)
    r.cmd(dict(cmd="deck_add"), dict(cmd="deck_add"))
    learn(r, "select_layer:2", "note_on", 80)
    learn(r, "deck_next", "note_on", 81)
    learn(r, "deck_prev", "note_on", 82)
    r.press(80)
    assert r.eng.live()["selected"]["layer"] == 2
    r.press(81)
    r.press(81)
    assert r.eng.comp.deck == 2
    r.press(81)
    assert r.eng.comp.deck == 0                           # wraps
    r.press(82)
    assert r.eng.comp.deck == 2
    r.close()


def test_a_pad_presses_the_key_a_scene_of_figures_waits_for(tmp_path):
    r = Rig(tmp_path)
    got, was = [], r.eng.figures.command
    r.eng.figures.command = lambda c, *a, **k: (got.append((c.get("op"), c.get("key"))), was(c, *a, **k))[1]
    learn(r, "figures_key:3", "note_on", 84)
    r.press(84)
    assert got == [("key", "3")]
    assert sm.target_label("figures_key:3") == "Figures: key 3" and not sm.valid_target("figures_key:33")
    r.close()


def test_tempo_actions(rig):
    for t, n in (("tap", 90), ("resync", 91), ("nudge+", 92), ("nudge-", 93)):
        learn(rig, t, "note_on", n)
    rig.press(92)
    assert rig.eng.clock.nudge_rate == pytest.approx(0.08)      # same size as the panel's nudge button
    rig.release(92)
    assert rig.eng.clock.nudge_rate == 0.0
    rig.press(93)
    assert rig.eng.clock.nudge_rate == pytest.approx(-0.08)
    rig.release(93)
    assert rig.eng.clock.nudge_rate == 0.0
    rig.frames(30)
    e0 = rig.eng.clock.epoch
    rig.press(91)
    assert rig.eng.clock.epoch == e0 + 1 and rig.eng.clock.beat < 1.0
    rig.press(90)
    rig.frames(20)
    rig.press(90)
    rig.frames(2)
    assert rig.errors() == []


def test_undo_redo_and_rec(rig):
    learn(rig, "undo", "note_on", 94)
    learn(rig, "redo", "note_on", 95)
    learn(rig, "rec", "note_on", 96)
    rig.cmd(dict(cmd="set", path="layer/0/opacity", value=0.2))
    rig.press(94)
    assert rig.opacity(0) == pytest.approx(1.0)
    rig.press(95)
    assert rig.opacity(0) == pytest.approx(0.2)
    calls = []
    rig.eng.recorder_command = calls.append
    rig.press(96)
    assert calls == [dict(cmd="rec", op="toggle")]


def test_macro_target(rig):
    bid = learn(rig, "macro:3", "cc", 22, 5)
    rig.cmd(dict(cmd="midi_edit", id=bid, pickup=False))
    rig.cc(22, 127)
    assert rig.eng.comp.bank.base("macro3") == pytest.approx(1.0)


def test_blackout_follows_the_panel_rules(rig):
    learn(rig, "blackout", "note_on", 97)
    rig.cmd(dict(cmd="set", path="comp/master", value=0.7))
    rig.press(97)
    assert rig.master() == 0.0 and rig.packet()["blackout"] is True
    rig.press(97)
    assert rig.master() == pytest.approx(0.7) and rig.packet()["blackout"] is False
    rig.cmd(dict(cmd="set", path="comp/master", value=0.0))
    rig.press(97)                                          # master already dark and nothing stored: a press never raises it
    assert rig.master() == 0.0
    rig.cmd(dict(cmd="set", path="comp/master", value=0.8))    # moved while blacked out: it stays dark
    assert rig.master() == 0.0 and rig.packet()["blackout"] is True
    rig.cmd(dict(cmd="set", path="comp/master", value=0.3))
    rig.press(97)
    assert rig.master() == pytest.approx(0.3)              # the press restores, to the level set meanwhile, not to 0.8


def test_blackout_momentary_restores_on_release(rig):
    bid = learn(rig, "blackout", "note_on", 98)
    rig.cmd(dict(cmd="midi_edit", id=bid, mode="momentary"))
    rig.press(98)
    assert rig.master() == 0.0
    rig.release(98)
    assert rig.master() == pytest.approx(1.0)


def test_adjust_toggle_sends_layer_edits_to_next(rig):
    learn(rig, "adjust_toggle", "note_on", 99)
    bid = learn(rig, "layer/0/opacity", "cc", 35, 5)
    rig.cmd(dict(cmd="midi_edit", id=bid, pickup=False))
    rig.cmd(dict(cmd="slot_set", deck=0, layer=0, column=0, clip=CLIP), dict(cmd="midi_settings", launch_unit="now"),
            dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"))
    rig.frames(3)
    rig.press(99)
    assert rig.packet()["adjust"] == "next"
    rig.cc(35, 32)
    assert rig.opacity(0) == pytest.approx(1.0)            # the live look has not moved
    assert rig.eng.comp.pending_count() == 1
    rig.press(99)
    assert rig.packet()["adjust"] == "live"
    rig.cc(35, 32)
    assert rig.opacity(0) == pytest.approx(32 / 127, abs=1e-3)


def test_master_is_live_even_on_next(rig):
    learn(rig, "adjust_toggle", "note_on", 99)
    bid = learn(rig, "comp/master", "cc", 36, 5)
    rig.cmd(dict(cmd="midi_edit", id=bid, pickup=False))
    rig.press(99)
    rig.cc(36, 64)
    assert rig.master() == pytest.approx(64 / 127, abs=1e-3)
    assert rig.eng.comp.pending_count() == 0


def test_fader_sweep_is_one_undo_step(rig):
    bid = learn(rig, "layer/0/opacity", "cc", 37, 5)
    rig.cmd(dict(cmd="midi_edit", id=bid, pickup=False))
    for v in range(127, 20, -9):
        rig.cc(37, v)
    low = rig.opacity(0)
    assert low < 0.3
    rig.cmd(dict(cmd="undo"))
    assert rig.opacity(0) == pytest.approx(1.0)            # the whole sweep, one step
    for v in (100, 90):
        rig.cc(37, v)
    rig.frames(120)                                        # a pause, then a new gesture
    for v in (50, 40):
        rig.cc(37, v)
    rig.cmd(dict(cmd="undo"))
    assert rig.opacity(0) == pytest.approx(90 / 127, abs=1e-3)


def test_selected_targets_follow_the_selection(full):
    for i, (t, n) in enumerate((("selected_layer/opacity", 10), ("selected_clip/speed", 11),
                                ("selected_layer/fx/0/amount", 12))):
        bid = learn(full, t, "cc", n, 5)
        full.cmd(dict(cmd="midi_edit", id=bid, pickup=False))
    full.cmd(dict(cmd="fx_add", target="layer/2", type="glow"), dict(cmd="fx_add", target="layer/0", type="glow"))
    full.cmd(dict(cmd="select", layer=2, cell=[0, 2, 5]))
    full.cc(10, 32)
    assert full.opacity(2) == pytest.approx(32 / 127, abs=1e-3) and full.opacity(0) == pytest.approx(1.0)
    full.cc(11, 127)
    assert full.eng.comp.decks[0].slots[(2, 5)].bank.base("speed") == pytest.approx(4.0)
    full.cc(12, 127)
    assert full.eng.comp.layers[2].effects[0].bank.base("amount") == pytest.approx(1.0)
    full.cmd(dict(cmd="select", layer=0, cell=[0, 0, 1]))                  # the selection moves: so do the controls
    full.cc(10, 64)
    full.cc(11, 0)
    full.cc(12, 0)
    assert full.opacity(0) == pytest.approx(64 / 127, abs=1e-3) and full.opacity(2) == pytest.approx(32 / 127, abs=1e-3)
    assert full.eng.comp.decks[0].slots[(0, 1)].bank.base("speed") == pytest.approx(-4.0)
    assert full.eng.comp.layers[0].effects[0].bank.base("amount") == pytest.approx(0.0)


def test_selected_targets_with_no_selection_do_nothing_quietly(rig):
    bid = learn(rig, "selected_clip/speed", "cc", 11, 5)
    rig.cmd(dict(cmd="midi_edit", id=bid, pickup=False))
    rig.cc(11, 127)
    assert rig.errors() == []


def test_a_pickup_does_not_carry_over_to_a_new_selection(full):
    learn(full, "selected_layer/opacity", "cc", 10, 5)
    full.cmd(dict(cmd="select", layer=1), dict(cmd="set", path="layer/1/opacity", value=0.5),
             dict(cmd="set", path="layer/2/opacity", value=0.2))
    full.cc(10, 30)
    full.cc(10, 90)                                        # passed 0.5 on layer 1: picked up
    assert full.opacity(1) == pytest.approx(90 / 127, abs=1e-3)
    full.cmd(dict(cmd="select", layer=2))
    full.cc(10, 100)                                       # layer 2 is at 0.2 and the knob is far above it: waits
    assert full.opacity(2) == pytest.approx(0.2)
    full.cc(10, 10)
    full.cc(10, 40)
    assert full.opacity(2) == pytest.approx(40 / 127, abs=1e-3)


# ================================================================== learn, unbind, clear, reset
def test_learn_replaces_the_old_binding_of_that_source(rig):
    rig.cmd(dict(cmd="set", path="comp/master", value=0.0))
    learn(rig, "comp/master", "cc", 1, 100)                # cc 1 was layer 1 opacity by default
    n = rig.packet()["notice"]
    assert "comp/master" in n["text"] and "cc 1" in n["text"] and n["id"] >= 1
    rig.cc(1, 0)
    rig.cc(1, 127)
    assert rig.master() == pytest.approx(1.0) and rig.opacity(0) == pytest.approx(1.0)


def test_learn_message_does_nothing_else(full):
    full.cmd(dict(cmd="midi_learn", target="go"))
    full.press(36)                                          # would launch a clip by the static default
    full.frames(2)
    assert full.eng.live()["transport"]["playing"] == {} and full.eng.live()["transport"]["pending"] is None
    full.release(36)
    full.press(36)                                          # now bound to go (nothing cued): still no launch
    assert full.eng.live()["transport"]["playing"] == {}


def test_learn_ignores_releases_clock_and_can_be_cancelled(rig):
    rig.cmd(dict(cmd="midi_learn", target="go"))
    rig.release(40)
    rig.send("clock", 0, 0, 0)
    assert rig.packet()["learning"] == "go"
    rig.cmd(dict(cmd="midi_learn", target=None))
    assert rig.packet()["learning"] is None
    rig.cmd(dict(cmd="midi_learn", target="nonsense/path"))
    assert rig.packet()["learning"] is None and any(e["cmd"] == "midi_learn" for e in rig.errors())


def test_learn_times_out(rig):
    rig.cmd(dict(cmd="midi_learn", target="go"))
    rig.now.advance(sm.LEARN_TIMEOUT_S + 1)
    rig.frames(2)
    assert rig.packet()["learning"] is None


def test_unbind_by_target_and_by_id_including_defaults(rig):
    rig.cmd(dict(cmd="set", path="layer/0/opacity", value=0.0))
    rig.cmd(dict(cmd="midi_unbind", target="layer/0/opacity"))        # the default cc 1 -> layer 1
    rig.cc(1, 0)
    rig.cc(1, 127)
    assert rig.opacity(0) == pytest.approx(0.0)
    bid = learn(rig, "go", "note_on", 44)
    rig.cmd(dict(cmd="midi_unbind", id=bid))
    api = rig.eng.midi_api()
    flat = [b for p in api["ports"] for b in p["bindings"]]
    assert not any(b["id"] == bid for b in flat)


def test_reset_restores_the_profile_defaults_and_clear_empties(full):
    learn(full, "comp/master", "cc", 1, 100)
    full.cmd(dict(cmd="midi_unbind", target="layer/1/opacity"), dict(cmd="set", path="layer/1/opacity", value=0.0),
             dict(cmd="set", path="layer/2/opacity", value=0.0))
    full.cc(2, 0)
    full.cc(2, 64)
    assert full.opacity(1) == pytest.approx(0.0)           # unbound
    full.cmd(dict(cmd="midi_reset", port=GEN))
    full.cc(2, 0)
    full.cc(2, 64)
    assert full.opacity(1) == pytest.approx(64 / 127, abs=1e-3)
    full.cmd(dict(cmd="midi_clear", port=GEN))
    full.cc(3, 0)
    full.cc(3, 64)
    full.press(36)
    full.frames(2)
    assert full.opacity(2) == pytest.approx(0.0) and full.eng.live()["transport"]["playing"] == {}
    full.cmd(dict(cmd="midi_reset", port=GEN))
    full.cc(3, 0)
    full.cc(3, 64)
    assert full.opacity(2) == pytest.approx(64 / 127, abs=1e-3)


def test_settings_validation(rig):
    rig.cmd(dict(cmd="midi_settings", follow_clock="never", launch_unit="phrase"))
    p = rig.packet()
    assert p["follow_clock"] == "never" and p["launch_unit"] == "phrase"
    rig.cmd(dict(cmd="midi_settings", follow_clock="sideways"))
    assert any(e["cmd"] == "midi_settings" for e in rig.errors())
    assert rig.packet()["follow_clock"] == "never"


def test_bindings_persist_and_survive_a_restart(tmp_path):
    r = Rig(tmp_path)
    learn(r, "comp/master", "cc", 14, 5)
    r.cmd(dict(cmd="midi_settings", follow_clock="never"))
    r.close()
    r2 = Rig(tmp_path)
    assert r2.packet()["follow_clock"] == "never"
    r2.cmd(dict(cmd="set", path="comp/master", value=0.0))
    r2.cc(14, 0)
    r2.cc(14, 127)
    assert r2.master() == pytest.approx(1.0)
    r2.close()


# ================================================================== profiles through the engine
def test_apc_mini_mk2_defaults(tmp_path):
    r = Rig(tmp_path, ports=(APC,), fill=True)
    r.cmd(dict(cmd="midi_settings", launch_unit="now"))
    r.cmd(dict(cmd="set", path="comp/master", value=0.0))
    r.cc(56, 0, port=APC)
    r.cc(56, 127, port=APC)                                # fader 9 is the master
    assert r.master() == pytest.approx(1.0)
    r.press(8 * 2 + 5, port=APC)                           # pad row 3 (layer 2), column 6
    r.frames(2)
    assert r.eng.live()["transport"]["playing"]["2"]["cell"] == [0, 5]
    r.press(100 + 3, port=APC)                             # track button 4 selects layer 4
    assert r.eng.live()["selected"]["layer"] == 3
    r.press(112 + 1, port=APC)                             # scene button 2 stops layer 2
    r.frames(2)
    assert "1" not in r.eng.live()["transport"]["playing"]
    r.close()


def test_launchpad_programmer_layout_defaults(tmp_path):
    r = Rig(tmp_path, ports=("LPX MIDI 2", "LPX DAW 3"), fill=True)
    assert [p["name"] for p in r.packet()["ports"]] == ["LPX MIDI 2"]
    r.cmd(dict(cmd="midi_settings", launch_unit="now"))
    r.press(11 + 10 * 1 + 2, port="LPX MIDI 2")            # layer 1, column 2
    r.frames(2)
    assert r.eng.live()["transport"]["playing"]["1"]["cell"] == [0, 2]
    r.close()


def test_nanokontrol2_and_lpd8_defaults(tmp_path):
    r = Rig(tmp_path, ports=("nanoKONTROL2 1", "LPD8 0"), fill=True)
    n = "nanoKONTROL2 1"
    r.cmd(dict(cmd="midi_settings", launch_unit="now"), dict(cmd="cue_column", deck=0, column=1))
    r.press(0, port="LPD8 0")                              # no binding on note 0: nothing
    r.cc(41, 127, port=n)                                  # play = GO
    r.cc(41, 0, port=n)
    r.frames(2)
    assert len(r.eng.live()["transport"]["playing"]) == 4 and r.errors() == []
    r.cc(0, 0, port=n)
    r.cc(0, 127, port=n)                                   # fader 1 = layer 1 opacity
    assert r.opacity(0) == pytest.approx(1.0)
    r.close()


def test_twister_defaults_include_encoders_and_pushes(tmp_path):
    tw = "Midi Fighter Twister 1"
    r = Rig(tmp_path, ports=(tw,), fill=True)
    r.cmd(dict(cmd="set", path="comp/master", value=0.0))
    r.cc(8, 0, port=tw)
    r.cc(8, 127, port=tw)                                  # encoder 9 = master
    assert r.master() == pytest.approx(1.0)
    r.close()


def test_no_default_binding_aims_past_the_default_comp(tmp_path):
    """Every profile default either resolves on the default 4 x 8 composition or names a layer or column that does not
    exist there (an 8-fader controller on a 4-layer show): the second kind is ignored quietly."""
    r = Rig(tmp_path, ports=(GEN,), fill=True)
    for p in sm.PROFILES.values():
        for b in p.bindings:
            t = b["target"]
            if t.startswith(("layer/", "comp/", "clip/")):
                if r.ctl.host.control(t) is None:
                    assert t.startswith("layer/") and int(t.split("/")[1]) >= 4, (p.id, t)
    r.close()


# ================================================================== touch to assign
def test_setup_assigns_in_the_order_of_first_touch(tmp_path):
    r = Rig(tmp_path, fill=True)
    r.cmd(dict(cmd="midi_setup", port=GEN))
    s = r.packet()["setup"]
    assert s["port"] == GEN and s["next"]["continuous"]["target"] == "comp/master" and s["next"]["button"]["target"] == "go"
    r.cc(74, 10)
    r.cc(74, 100)                                          # the same control again: not a new assignment
    r.cc(71, 10, ch=2)
    r.send("pitchbend", 0, 0, 100)
    s = r.packet()["setup"]
    assert [a["target"] for a in s["assigned"]] == ["comp/master", "comp/crossfade", "layer/0/opacity"]
    assert s["next"]["continuous"]["target"] == "layer/1/opacity"
    r.press(40)
    r.press(41)
    r.press(42)
    r.press(43)
    r.press(44)
    r.press(45)
    r.release(45)
    s = r.packet()["setup"]
    assert [a["target"] for a in s["assigned"]][3:] == ["go", "cancel", "tap", "blackout", "launch_cell:0:0", "launch_cell:0:1"]
    assert s["next"]["button"]["target"] == "launch_cell:0:2"
    assert r.eng.live()["transport"]["playing"] == {}      # nothing fired while setting up
    r.cmd(dict(cmd="midi_setup_done"))
    assert r.packet()["setup"] is None
    r.cmd(dict(cmd="midi_settings", launch_unit="now"), dict(cmd="set", path="comp/master", value=0.0))
    r.cc(74, 0)
    r.cc(74, 100)
    assert r.master() == pytest.approx(100 / 127, abs=1e-3)
    r.press(44)                                            # now cell (0, 0) instead of the static default for note 44
    r.frames(2)
    assert r.eng.live()["transport"]["playing"]["0"]["cell"] == [0, 0]
    r.close()


def test_setup_plan_is_the_documented_one(tmp_path):
    r = Rig(tmp_path, fill=True)
    plan = sm.setup_plan(r.ctl.host)
    assert plan["continuous"][:2] == ["comp/master", "comp/crossfade"]
    assert plan["continuous"][2:6] == [f"layer/{i}/opacity" for i in range(4)]
    assert plan["continuous"][6:14] == [f"comp/macro{i}" for i in range(8)]
    assert plan["continuous"][14:] == [f"selected_clip/{n}" for n in ("speed", "scrub", "opacity", "scale", "x", "y", "rotate")]
    assert plan["button"][:4] == ["go", "cancel", "tap", "blackout"]
    assert plan["button"][4:] == [f"launch_cell:{l}:{c}" for l in range(4) for c in range(8)]
    r.close()


def test_setup_skip_and_back(tmp_path):
    r = Rig(tmp_path)
    r.cmd(dict(cmd="midi_setup", port=GEN))
    r.cc(10, 5)                                            # master
    r.cmd(dict(cmd="midi_setup_skip", kind="continuous"))  # skip the crossfader
    assert r.packet()["setup"]["next"]["continuous"]["target"] == "layer/0/opacity"
    r.cc(11, 5)
    assert r.packet()["setup"]["assigned"][-1]["target"] == "layer/0/opacity"
    r.cmd(dict(cmd="midi_setup_back"))                     # undo that assignment
    assert r.packet()["setup"]["next"]["continuous"]["target"] == "layer/0/opacity"
    assert len(r.packet()["setup"]["assigned"]) == 1
    r.cc(11, 5)                                            # the same control may be assigned again after back
    assert r.packet()["setup"]["assigned"][-1]["target"] == "layer/0/opacity"
    r.cmd(dict(cmd="midi_setup_skip", kind="button"))
    assert r.packet()["setup"]["next"]["button"]["target"] == "cancel"
    r.cmd(dict(cmd="midi_setup_back"), dict(cmd="midi_setup_back"), dict(cmd="midi_setup_back"), dict(cmd="midi_setup_back"))
    assert r.packet()["setup"]["assigned"] == [] and r.errors() == []
    r.close()


def test_setup_ends_by_itself_and_saves(tmp_path):
    r = Rig(tmp_path)
    r.cmd(dict(cmd="midi_setup", port=GEN))
    r.cc(21, 5)
    r.now.advance(sm.SETUP_IDLE_S + 1)
    r.frames(2)
    assert r.packet()["setup"] is None
    assert r.packet()["notice"]["text"].lower().startswith("setup finished")
    r.close()
    r2 = Rig(tmp_path)
    r2.cmd(dict(cmd="set", path="comp/master", value=0.0))
    r2.cc(21, 0)
    r2.cc(21, 127)
    assert r2.master() == pytest.approx(1.0)
    assert r2.packet()["ports"][0]["needs_setup"] is False
    r2.close()


def test_setup_ends_when_the_plan_is_used_up(tmp_path):
    r = Rig(tmp_path)
    plan = sm.setup_plan(r.ctl.host)
    r.cmd(dict(cmd="midi_setup", port=GEN))
    for i in range(len(plan["continuous"])):
        r.cc(i + 1, 5)
    for i in range(len(plan["button"])):
        r.press(i + 50)
    assert r.packet()["setup"] is None
    r.close()


def test_setup_needs_a_connected_port(rig):
    rig.cmd(dict(cmd="midi_setup", port="No Such Port 9"))
    assert any(e["cmd"] == "midi_setup" for e in rig.errors()) and rig.packet()["setup"] is None
    rig.cmd(dict(cmd="midi_setup_skip"))
    assert rig.packet()["setup"] is None


def test_other_ports_keep_working_during_setup(tmp_path):
    r = Rig(tmp_path, ports=(GEN, "Other Box 2"))
    r.cmd(dict(cmd="midi_setup", port=GEN), dict(cmd="set", path="layer/0/opacity", value=0.0))
    r.cc(1, 0, port="Other Box 2")
    r.cc(1, 127, port="Other Box 2")
    assert r.opacity(0) == pytest.approx(1.0)
    r.close()


# ================================================================== hot-plug through the engine
def test_a_controller_plugged_in_mid_show_just_works(tmp_path):
    r = Rig(tmp_path, ports=())
    r.be.add_port(APC)
    r.frames(int(sm.RESCAN_S * 60) + 5)
    assert [p["name"] for p in r.packet()["ports"]] == [APC] and r.packet()["ports"][0]["connected"]
    r.cc(56, 0, port=APC)
    r.cmd(dict(cmd="set", path="comp/master", value=0.0))
    r.cc(56, 127, port=APC)
    assert r.master() == pytest.approx(1.0)
    r.be.remove_port(APC)
    r.frames(int(sm.RESCAN_S * 60) + 5)
    assert r.packet()["ports"][0]["connected"] is False and r.errors() == []
    r.be.add_port(APC)
    r.frames(int(sm.RESCAN_S * 60) + 5)
    assert r.packet()["ports"][0]["connected"] is True
    r.close()


# ================================================================== LED feedback through the engine
def led_notes(be, port):
    return {(n): (ch, v) for k, ch, n, v in be.out_log[port] if k == "note_on"}


def test_apc_pads_show_empty_filled_cued_and_playing(tmp_path):
    r = Rig(tmp_path, ports=(APC,))
    r.cmd(dict(cmd="slot_set", deck=0, layer=0, column=0, clip=CLIP), dict(cmd="slot_set", deck=0, layer=0, column=1, clip=CLIP))
    r.frames(10)
    led = sm.PROFILES["apc_mini_mk2"].led
    col = led.colors
    notes = led_notes(r.be, APC)
    assert notes[0][1] == col["filled"] and notes[1][1] == col["filled"] and notes[2][1] == col["empty"]
    assert notes[0][0] == led.channel
    r.cmd(dict(cmd="cue_cell", deck=0, layer=0, column=1))
    r.frames(10)
    assert led_notes(r.be, APC)[1][1] == col["cued"]
    r.cmd(dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"))
    r.frames(10)
    assert led_notes(r.be, APC)[0][1] == col["playing"]
    assert col["cued"] != col["playing"] != col["filled"]
    assert all(k in ("note_on", "cc") for k, *_ in r.be.out_log[APC])      # never SysEx
    r.close()


def test_pending_pad_blinks_on_the_beat(tmp_path):
    r = Rig(tmp_path, ports=(APC,))
    r.cmd(dict(cmd="slot_set", deck=0, layer=0, column=0, clip=CLIP))
    r.cmd(dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="phrase"))
    seen = []
    for _ in range(240):                                   # 4 seconds = 8 beats at 120 bpm
        r.frames(1)
        n = led_notes(r.be, APC)
        seen.append(n[0][1])
    col = sm.PROFILES["apc_mini_mk2"].led.colors
    assert col["pending"] in seen and col["pending_off"] in seen
    flips = sum(1 for a, b in zip(seen, seen[1:]) if a != b)
    assert 6 <= flips <= 20
    r.close()


def test_led_updates_are_only_changes_and_rate_limited(tmp_path):
    r = Rig(tmp_path, ports=(APC,))
    r.frames(30)
    n0 = len(r.be.out_log[APC])
    assert n0 > 0
    r.frames(120)                                          # nothing changed: nothing sent
    assert len(r.be.out_log[APC]) == n0
    p0 = r.ctl.led.passes
    for i in range(32):                                    # a new filled pad in every frame
        r.cmd(dict(cmd="slot_set", deck=0, layer=i % 4, column=i // 4, clip=CLIP))
    sent = len(r.be.out_log[APC]) - n0
    assert 0 < sent <= 32 and r.ctl.led.passes - p0 <= 17      # 32 frames is about half a second: 30 a second at most
    r.close()


def test_unknown_controllers_get_no_output(tmp_path):
    r = Rig(tmp_path, ports=(GEN,), fill=True)
    r.frames(30)
    assert r.be.outputs_open == [] and r.be.out_log == {}
    r.close()


def test_unplugging_a_led_controller_never_raises(tmp_path):
    r = Rig(tmp_path, ports=(APC,))
    r.frames(10)
    r.be.fail_send = True
    r.cmd(dict(cmd="slot_set", deck=0, layer=0, column=0, clip=CLIP))
    r.frames(10)
    r.be.fail_send = False
    r.be.remove_port(APC)
    r.frames(int(sm.RESCAN_S * 60) + 5)
    assert r.errors() == []
    r.be.add_port(APC)
    r.frames(int(sm.RESCAN_S * 60) + 20)
    assert APC in r.be.out_log and len(r.be.out_log[APC]) > 0
    r.close()


def test_launchpad_round_buttons_use_cc_and_pads_use_notes(tmp_path):
    lp = "LPX MIDI 2"
    r = Rig(tmp_path, ports=(lp,))
    r.cmd(dict(cmd="slot_set", deck=0, layer=1, column=2, clip=CLIP), dict(cmd="select", layer=1))
    r.frames(10)
    log = r.be.out_log[lp]
    assert any(k == "note_on" and n == 11 + 10 * 1 + 2 for k, _, n, _ in log)
    assert {k for k, *_ in log} <= {"note_on", "cc"}
    r.close()


# ================================================================== MIDI clock
def feed_ticks(r, bpm, n, jitter=0.0, port=GEN, seed=3):
    """Ticks on a steady grid, each arriving up to `jitter` seconds early or late (USB and driver timing noise)."""
    rnd = random.Random(seed)
    dt = 60.0 / bpm / 24.0
    grid = r.now.t
    for i in range(n):
        grid += dt
        r.now.t = grid + rnd.uniform(-jitter, jitter)
        r.be.emit(port, "clock", 0, 0, 0)
        r.now.t = grid
        if i % 3 == 2:
            r.eng.frame(0.0)


@pytest.mark.parametrize("bpm", [128.0, 174.0])
def test_midi_clock_is_followed_with_jitter(tmp_path, bpm):
    r = Rig(tmp_path)
    r.send("start", 0, 0, 0)
    feed_ticks(r, bpm, 24 * 6, jitter=0.002)
    r.eng.frame(0.0)
    assert r.eng.clock.source == "midi"
    assert r.eng.clock.bpm == pytest.approx(bpm, abs=1.0)
    assert r.packet()["clock"] is True
    r.close()


def test_midi_clock_start_stop_continue(tmp_path):
    r = Rig(tmp_path)
    r.send("start", 0, 0, 0)
    feed_ticks(r, 120.0, 24 * 3)
    r.eng.frame(0.0)
    assert r.eng.clock.source == "midi"
    r.send("stop", 0, 0, 0)
    r.frames(2)
    assert r.eng.clock.source == "internal" and r.packet()["clock"] is False
    r.send("continue", 0, 0, 0)
    feed_ticks(r, 120.0, 24 * 2)
    r.eng.frame(0.0)
    assert r.eng.clock.source == "midi"
    r.send("songpos", 0, 0, 32)
    assert r.errors() == []
    r.close()


def test_midi_clock_can_be_switched_off(tmp_path):
    r = Rig(tmp_path)
    r.cmd(dict(cmd="midi_settings", follow_clock="never"))
    feed_ticks(r, 128.0, 24 * 4)
    r.eng.frame(0.0)
    assert r.eng.clock.source == "internal" and r.eng.clock.bpm == pytest.approx(120.0)
    r.cmd(dict(cmd="midi_settings", follow_clock="auto"))
    feed_ticks(r, 128.0, 24 * 4)
    r.eng.frame(0.0)
    assert r.eng.clock.source == "midi"
    r.close()


def test_a_second_clock_port_does_not_double_the_tempo(tmp_path):
    r = Rig(tmp_path, ports=(GEN, "Other Box 2"))
    dt = 60.0 / 120.0 / 24.0
    r.send("start", 0, 0, 0)
    for i in range(24 * 4):
        r.now.advance(dt)
        r.be.emit(GEN, "clock", 0, 0, 0)
        r.be.emit("Other Box 2", "clock", 0, 0, 0)
        if i % 3 == 2:
            r.eng.frame(0.0)
    r.eng.frame(0.0)
    assert r.eng.clock.bpm == pytest.approx(120.0, abs=1.0)
    r.close()


# ================================================================== floods and malformed input through the engine
def test_a_flood_in_one_frame_is_bounded_and_never_raises(full):
    rnd = random.Random(7)
    full.cmd(dict(cmd="midi_settings", launch_unit="now"))
    t0 = time.perf_counter()
    for i in range(10000):
        full.be.emit(GEN, "cc", rnd.randrange(16), rnd.randrange(128), rnd.randrange(128))
    for n in range(36, 56):
        full.be.emit(GEN, "note_on", 0, n, 100)
        full.be.emit(GEN, "note_off", 0, n, 0)
    full.be.emit(GEN, "cc", 0, 2, 33)
    full.be.emit(GEN, "cc", 0, 2, 99)
    p0 = full.ctl.stats["presses"]
    full.eng.frame(1 / 60)
    assert time.perf_counter() - t0 < 5.0
    assert full.ctl.stats["presses"] - p0 == 20             # every press arrived
    assert full.ctl.stats["frame_msgs"] <= 4096 + 100
    assert full.errors() == []


def test_malformed_messages_through_the_back_end_are_ignored(rig):
    for args in [("bogus", 0, 0, 0), ("cc", 99, 1, 5), ("cc", 0, 300, 5), ("cc", 0, 1, None), ("cc", 0, 1, "x"),
                 ("note_on", -3, 4, 5), ("pitchbend", 0, 0, float("nan")), (None, 0, 0, 0)]:
        rig.be.emit(GEN, *args)
    rig.be.emit(None, "cc", 0, 1, 5)
    rig.be.emit("Ghost 0", "cc", 0, 1, 5)
    rig.be.raise_in_callback(GEN)
    rig.be.emit(GEN, "cc", 0, 1, 5)
    rig.frames(3)
    assert rig.errors() == [] and rig.opacity(0) == pytest.approx(1.0)


def test_a_binding_to_a_missing_layer_is_ignored_quietly(rig):
    for _ in range(50):
        rig.cc(8, 100)                                      # the default maps cc 8 to layer 8; the show has 4 layers
    assert rig.errors() == []


# ================================================================== server route
def test_midi_api_shape(tmp_path):
    r = Rig(tmp_path, ports=(APC, GEN))
    a = r.eng.midi_api()
    assert a["available"] is True and a["settings"]["follow_clock"] == "auto"
    ids = {p["id"] for p in a["profiles"]}
    assert {"apc_mini_mk2", "apc40_mk2", "launchpad", "launch_control_xl", "midi_fighter_twister", "nanokontrol2", "lpd8",
            "keyboard", "generic"} <= ids
    apc = next(p for p in a["ports"] if p["name"] == APC)
    assert apc["profile"] == "apc_mini_mk2" and apc["connected"] and apc["bindings"]
    b = apc["bindings"][0]
    assert {"id", "type", "ch", "num", "target", "mode", "pickup", "curve", "lo", "hi", "origin"} <= set(b)
    assert b["origin"] == "default"
    assert "go" in a["targets"]["actions"] and a["generic_plan"]["button"][:4] == ["go", "cancel", "tap", "blackout"]
    json.dumps(a)
    r.close()


def test_blackout_is_the_engines_shared_state_so_midi_keys_and_panel_agree(rig):
    learn(rig, "blackout", "note_on", 97)
    rig.press(97)
    assert rig.master() == 0.0 and rig.eng.live()["safety"]["blackout"] is True and rig.packet()["blackout"] is True
    rig.cmd(dict(cmd="blackout", op="toggle"))                  # a key in the output window (or the panel) restores it
    assert rig.master() == pytest.approx(1.0) and rig.packet()["blackout"] is False
    rig.cmd(dict(cmd="blackout", op="toggle"))                  # ... and the pad restores what the key blacked out
    assert rig.master() == 0.0
    rig.cmd(dict(cmd="freeze", op="on"))
    rig.press(97)
    assert rig.master() == pytest.approx(1.0) and rig.eng.frozen is False       # the pad's press also released the freeze
    assert rig.errors() == []


def test_a_momentary_launch_pad_sends_op_down_and_up_for_gate_clips(rig):
    bid = learn(rig, "launch_cell:0:1", "note_on", 61)
    rig.cmd(dict(cmd="midi_edit", id=bid, mode="momentary"))
    sent = []
    orig = rig.eng._dispatch

    def spy(cid, c, ts):
        if isinstance(c, dict) and c.get("cmd") == "launch_cell":
            sent.append(c.get("op"))
        return orig(cid, c, ts)
    rig.eng._dispatch = spy
    rig.press(61)
    rig.release(61)
    assert sent == ["down", "up"]
    rig.cmd(dict(cmd="midi_edit", id=bid, mode="trigger"))
    sent.clear()
    rig.press(61)
    rig.release(61)
    assert sent == ["down", "up"]                          # review M17: the default pad mode releases gate clips too


def test_a_default_profile_pad_releases_a_gate_clip(rig):
    learn(rig, "launch_cell:0:2", "note_on", 62)           # learned clip pads default to trigger, as profile pads do
    rig.cmd(dict(cmd="slot_set", deck=0, layer=0, column=2, clip=dict(id="g1", name="g", beats=4, frames=8, fps=30)))
    rig.cmd(dict(cmd="slot_opts", deck=0, layer=0, column=2, trigger="gate"))
    rig.cmd(dict(cmd="settings", launch_unit="now"))
    rig.cmd(dict(cmd="midi_settings", launch_unit="now"))
    rig.press(62)
    for _ in range(3):
        rig.eng.frame(1 / 60)
    assert "0" in rig.eng.live()["transport"]["playing"]
    rig.release(62)
    for _ in range(3):
        rig.eng.frame(1 / 60)
    assert "0" not in rig.eng.live()["transport"]["playing"]


def test_momentary_blackout_sends_on_and_off_to_the_engine(rig):
    bid = learn(rig, "blackout", "note_on", 98)
    rig.cmd(dict(cmd="midi_edit", id=bid, mode="momentary"))
    sent = []
    orig = rig.eng._dispatch

    def spy(cid, c, ts):
        if isinstance(c, dict) and c.get("cmd") == "blackout":
            sent.append(c["op"])
        return orig(cid, c, ts)
    rig.eng._dispatch = spy
    rig.press(98)
    rig.release(98)
    assert sent == ["on", "off"] and rig.master() == pytest.approx(1.0)


def test_copilot_skip_and_next_actions(rig):
    from stage import midi as sm
    assert sm.target_kind("copilot_skip") == "action" and sm.target_kind("copilot_next") == "action"
    learn(rig, "copilot_skip", "note_on", 94)
    learn(rig, "copilot_next", "note_on", 95)
    rig.press(95)
    rig.press(94)
    rig.frames(4)
    pk = rig.eng.live()["copilot"]
    assert pk["nexts"] == 0 and pk["skipped"] == 0       # off: both are harmless
    assert rig.errors() == []


def test_a_blackout_with_the_master_at_0_lights_the_pad_and_the_next_press_ends_it(rig):
    learn(rig, "blackout", "note_on", 97)
    rig.cmd(dict(cmd="set", path="comp/master", value=0.0))
    light = lambda: rig.ctl._led_state("blackout", rig.ctl.host.led_view())
    assert light() == "off"
    for on in (True, False, True, False):
        rig.press(97)
        assert rig.master() == 0.0 and rig.packet()["blackout"] is on and light() == ("on" if on else "off")
        assert rig.eng.live()["safety"]["blackout"] is on
