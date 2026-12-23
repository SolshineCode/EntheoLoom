"""The show-day safety net, pure logic: the blackout rule, the output-window keys, the settings file, the sound input
switch, the fallback loop and the health readout. No window, no sound card (every device is a fake)."""
import json
import random
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage import audio_input as ai  # noqa: E402
from stage import keys as sk  # noqa: E402
from stage import safety as sf  # noqa: E402
from stage import settings as ss  # noqa: E402


# ------------------------------------------------------------------ the blackout rule (the panel's, one sentence each)
@pytest.mark.parametrize("stored,master,op,expect_set,expect_stored", [
    (None, 0.8, "toggle", 0.0, 0.8),          # a press on BLACKOUT stores master and sets it to 0
    (0.8, 0.0, "toggle", 0.8, None),          # the next press restores the stored value
    (0.8, 0.5, "toggle", 0.0, 0.5),           # master raised by other means in between: the next press blacks out again
    (None, 0.0, "toggle", None, 0.0),         # a press on a dark master is a blackout too, and never raises it...
    (0.0, 0.0, "toggle", 0.0, None),          # ... the next one ends it and leaves the master where it was
    (0.0, 0.0, "off", 0.0, None),
    (0.3, 0.0005, "toggle", 0.3, None),       # a dark master (<= 0.001) counts as dark
    (None, 0.8, "on", 0.0, 0.8),
    (0.8, 0.0, "on", None, 0.8),              # already black: stays black, keeps what to restore
    (None, 0.0, "on", None, 0.0),
    (0.0, 0.0, "on", None, 0.0),
    (0.8, 0.0, "off", 0.8, None),
    (None, 0.8, "off", None, None),           # nothing to restore: a lit master is left alone
    (0.8, 0.6, "off", None, None),            # lit by other means: the stale value is forgotten, never applied
])
def test_blackout_rule(stored, master, op, expect_set, expect_stored):
    assert sf.blackout_step(stored, master, op) == (expect_set, expect_stored)


def test_a_press_can_never_raise_master_above_the_stored_value_nor_a_dark_master_without_one():
    rnd = random.Random(7)
    for _ in range(2000):
        stored = rnd.choice([None, rnd.random()])
        master = rnd.choice([0.0, 0.0004, rnd.random()])
        op = rnd.choice(["toggle", "on", "off"])
        new, kept = sf.blackout_step(stored, master, op)
        if new is not None and new > master:                       # a raise: only ever to the stored value
            assert stored is not None and new == stored and master <= sf.DARK
        if stored is None and master <= sf.DARK:
            assert new is None


def test_blackout_ops_are_checked():
    for bad in (None, "flip", 1, ["on"]):
        with pytest.raises(ValueError):
            sf.safety_op(bad)
    assert sf.safety_op("toggle") == "toggle" and sf.safety_op("on") == "on" and sf.safety_op("off") == "off"


# ------------------------------------------------------------------ keys in the output window
class G:
    PRESS, RELEASE, REPEAT = 1, 0, 2
    MOD_SHIFT, MOD_CONTROL, MOD_ALT, MOD_SUPER = 1, 2, 4, 8
    KEY_ESCAPE, KEY_SPACE, KEY_BACKSPACE, KEY_ENTER, KEY_KP_ENTER = 256, 32, 259, 257, 335
    KEY_B, KEY_F, KEY_T, KEY_R, KEY_H = 66, 70, 84, 82, 72
    KEY_LEFT_BRACKET, KEY_RIGHT_BRACKET = 91, 93
    KEY_0, KEY_1, KEY_2, KEY_3, KEY_4, KEY_5, KEY_6, KEY_7, KEY_8, KEY_9 = range(48, 58)
    KEY_KP_0, KEY_KP_1 = 320, 321


DECK = lambda: (1, 3)                                              # noqa: E731  (deck 1 of 3)

KEY_TABLE = [
    (G.KEY_B, [dict(cmd="blackout", op="toggle")]),
    (G.KEY_F, [dict(cmd="freeze", op="toggle")]),
    (G.KEY_SPACE, [dict(cmd="go")]),
    (G.KEY_BACKSPACE, [dict(cmd="cancel")]),
    (G.KEY_ENTER, [dict(cmd="go", unit="now")]),
    (G.KEY_KP_ENTER, [dict(cmd="go", unit="now")]),
    (G.KEY_T, [dict(cmd="tap")]),
    (G.KEY_R, [dict(cmd="resync")]),
    (G.KEY_LEFT_BRACKET, [dict(cmd="deck_select", deck=0)]),
    (G.KEY_RIGHT_BRACKET, [dict(cmd="deck_select", deck=2)]),
    (G.KEY_1, [dict(cmd="cue_column", deck=1, column=0)]),
    (G.KEY_9, [dict(cmd="cue_column", deck=1, column=8)]),
    (G.KEY_0, [dict(cmd="cue_column", deck=1, column=9)]),
    (G.KEY_KP_1, [dict(cmd="cue_column", deck=1, column=0)]),
    (G.KEY_ESCAPE, []),
    (G.KEY_H, []),                                                 # help is not an engine command
    (300, []),
]


@pytest.mark.parametrize("key,expect", KEY_TABLE)
def test_key_to_command_table(key, expect):
    assert sk.key_commands(key, G.PRESS, 0, G, DECK) == expect


def test_every_digit_is_a_column_and_only_a_press_counts():
    for n in range(1, 10):
        assert sk.key_commands(getattr(G, f"KEY_{n}"), G.PRESS, 0, G, DECK) == [dict(cmd="cue_column", deck=1, column=n - 1)]
    for action in (G.RELEASE, G.REPEAT):
        for key, _ in KEY_TABLE:
            assert sk.key_commands(key, action, 0, G, DECK) == []


def test_ctrl_alt_and_super_never_make_a_command_and_shift_is_allowed():
    for mods in (G.MOD_CONTROL, G.MOD_ALT, G.MOD_SUPER, G.MOD_CONTROL | G.MOD_ALT):
        for key, _ in KEY_TABLE:
            assert sk.key_commands(key, G.PRESS, mods, G, DECK) == []
    assert sk.key_commands(G.KEY_B, G.PRESS, G.MOD_SHIFT, G, DECK) == [dict(cmd="blackout", op="toggle")]


def test_deck_keys_wrap_and_need_to_know_the_deck():
    assert sk.key_commands(G.KEY_LEFT_BRACKET, G.PRESS, 0, G, lambda: (0, 3)) == [dict(cmd="deck_select", deck=2)]
    assert sk.key_commands(G.KEY_RIGHT_BRACKET, G.PRESS, 0, G, lambda: (2, 3)) == [dict(cmd="deck_select", deck=0)]
    assert sk.key_commands(G.KEY_1, G.PRESS, 0, G, None) == []
    assert sk.key_commands(G.KEY_RIGHT_BRACKET, G.PRESS, 0, G, lambda: (0, 0)) == []

    def boom():
        raise RuntimeError("engine gone")
    assert sk.key_commands(G.KEY_1, G.PRESS, 0, G, boom) == []
    assert sk.key_commands(G.KEY_B, G.PRESS, 0, G, boom) == [dict(cmd="blackout", op="toggle")]    # no deck needed


def test_a_glfw_without_some_key_constants_still_works():
    class Thin:
        PRESS, MOD_CONTROL, MOD_ALT, MOD_SUPER, KEY_B = 1, 2, 4, 8, 66
    assert sk.key_commands(66, 1, 0, Thin, DECK) == [dict(cmd="blackout", op="toggle")]


def test_help_is_held_or_toggled():
    t = [0.0]
    h = sk.HelpState(now=lambda: t[0], hold_s=0.4)
    assert not h.visible
    h.press()
    assert h.visible
    t[0] = 0.1
    h.release()                                                    # a quick tap: stays up (toggled)
    assert h.visible
    t[0] = 5.0
    h.press()                                                      # the second press hides it
    assert not h.visible
    h.release()
    t[0] = 6.0
    h.press()
    t[0] = 7.0
    h.release()                                                    # held for a second: gone on release
    assert not h.visible


def test_help_text_lists_the_keys_in_the_table():
    text = "\n".join(sk.HELP_LINES)
    for needle in ("B", "F", "Space", "Backspace", "Enter", "1", "T", "R", "Ctrl+R", "[", "]", "H"):
        assert needle in text
    assert "—" not in text and ";" not in text


# ------------------------------------------------------------------ settings.json
def test_settings_default_when_missing_and_roundtrip(tmp_path):
    p = tmp_path / "settings.json"
    s = ss.Settings(p)
    assert s.get("fallback_clip") is None and s.get("audio_input") is None and s.get("window") is None and s.error is None
    s.update(fallback_clip="abc-1", audio_input=dict(name="Line In", kind="input"),
             window=dict(x=10, y=20, w=800, h=450), monitor=dict(index=1, name="DELL", w=1920, h=1080))
    assert s.flush()
    again = ss.Settings(p)
    assert again.get("fallback_clip") == "abc-1" and again.get("audio_input") == dict(name="Line In", kind="input")
    assert again.get("window") == dict(x=10, y=20, w=800, h=450) and again.get("monitor")["name"] == "DELL"
    assert [f.name for f in tmp_path.iterdir()] == ["settings.json"]                 # atomic: no temp file left behind


def test_settings_writes_go_through_the_scheduler_and_are_atomic(tmp_path):
    jobs = []
    p = tmp_path / "s" / "settings.json"
    s = ss.Settings(p, schedule=jobs.append)
    s.update(fallback_clip="x")
    assert not p.exists() and len(jobs) == 1                       # nothing written on the caller's thread
    jobs[0]()
    assert json.loads(p.read_text("utf-8"))["fallback_clip"] == "x"
    s.update(fallback_clip=None)
    jobs[-1]()
    assert json.loads(p.read_text("utf-8"))["fallback_clip"] is None


def test_settings_survive_a_corrupt_or_odd_file(tmp_path):
    p = tmp_path / "settings.json"
    p.write_text("{not json", "utf-8")
    s = ss.Settings(p, log=lambda m: None)
    assert s.get("fallback_clip") is None and s.error
    assert (tmp_path / "settings.json.bad").exists()                                  # kept for the operator
    s.update(fallback_clip="ok")
    s.flush()
    assert ss.Settings(p).get("fallback_clip") == "ok"
    p.write_text("[1, 2]", "utf-8")
    assert ss.Settings(p, log=lambda m: None).get("fallback_clip") is None
    p.write_text(json.dumps(dict(fallback_clip=5, audio_input="x", window=dict(x="a"), monitor=3, future_key=dict(a=1))), "utf-8")
    s = ss.Settings(p, log=lambda m: None)
    assert s.get("fallback_clip") is None and s.get("audio_input") is None and s.get("window") is None and s.get("monitor") is None
    s.update(fallback_clip="k")
    s.flush()
    assert json.loads(p.read_text("utf-8"))["future_key"] == dict(a=1)                # unknown keys survive a rewrite


def test_settings_refuse_bad_values_and_never_raise_on_a_failed_write(tmp_path):
    s = ss.Settings(tmp_path / "settings.json")
    for key, bad in (("fallback_clip", 5), ("fallback_clip", "has space"), ("fallback_clip", "x" * 100),
                     ("audio_input", dict(name="", kind="input")), ("audio_input", dict(name="a", kind="mixer")),
                     ("window", dict(x=1, y=2, w=0, h=5)), ("window", dict(x=1, y=2, w=100)), ("monitor", dict(index=-1)),
                     ("nope", 1)):
        with pytest.raises(ValueError):
            s.update(**{key: bad})
    assert s.get("fallback_clip") is None
    blocked = tmp_path / "dir"
    blocked.mkdir()
    s2 = ss.Settings(blocked, log=lambda m: None)                                     # the path is a folder: cannot be written
    s2.update(fallback_clip="x")
    assert s2.flush() is False and s2.error


def test_settings_get_returns_copies(tmp_path):
    s = ss.Settings(tmp_path / "settings.json")
    s.update(window=dict(x=1, y=2, w=300, h=200))
    s.get("window")["w"] = 5
    assert s.get("window")["w"] == 300


# ------------------------------------------------------------------ the sound input switch
class FakeAnalyzer:
    sample_rate = 48000

    def __init__(self):
        self.fed = 0

    def feed(self, block):
        self.fed += 1


DEVICES = [dict(name="Speakers (Realtek)", kind="loopback", default=True),
           dict(name="HDMI Out", kind="loopback", default=False),
           dict(name="Line In (USB Mixer)", kind="input", default=False),
           dict(name="Microphone (Realtek)", kind="input", default=True)]


class FakeCaptures:
    """Capture functions that feed a block every 5 ms until stopped; records which device each one served."""

    def __init__(self, fail=(), slow_stop=0.0):
        self.started, self.stopped, self.fail, self.slow_stop = [], [], set(fail), slow_stop

    def for_choice(self, kind, name):
        def capture(device, stop, feed, sample_rate):
            self.started.append(name)
            if name in self.fail:
                raise RuntimeError(f"no input matching {name!r}")
            while not stop.wait(0.005):
                feed([[0.1, 0.1]] * 16)
            if self.slow_stop:
                time.sleep(self.slow_stop)
            self.stopped.append(name)
        return capture


def wait_for(fn, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if fn():
            return True
        time.sleep(0.01)
    return fn()


def make_input(caps=None, choice=None, **kw):
    caps = caps or FakeCaptures()
    an = FakeAnalyzer()
    saved = []
    inp = ai.AudioInput(an, choice=choice, devices=lambda: [dict(d) for d in DEVICES], capture_for=caps.for_choice,
                        on_change=saved.append, log=lambda m: None, backoff=(0.05, 0.05), **kw)
    inp.saved, inp.caps, inp.an = saved, caps, an
    return inp


def test_input_starts_on_the_remembered_choice_and_reports_it():
    inp = make_input(choice=dict(name="Line In (USB Mixer)", kind="input"))
    inp.start()
    try:
        assert wait_for(lambda: inp.state()["ok"] and inp.an.fed > 3)
        assert inp.state() == dict(name="Line In (USB Mixer)", kind="input", ok=True, error=None, discontinuities=0)
        assert inp.caps.started == ["Line In (USB Mixer)"]
    finally:
        inp.stop()


def test_input_none_captures_nothing_and_is_not_an_error():
    inp = make_input(choice=dict(name="none", kind="none"))
    inp.start()
    time.sleep(0.05)
    assert inp.state() == dict(name="none", kind="none", ok=True, error=None, discontinuities=0) and inp.an.fed == 0
    inp.stop()


def test_switching_restarts_the_capture_without_blocking_and_keeps_the_taps():
    caps = FakeCaptures(slow_stop=0.4)
    inp = make_input(caps, choice=dict(name="Line In (USB Mixer)", kind="input"))
    got = []
    inp.taps.append(lambda block, t: got.append(t))                                      # the recorder's tap
    tap_list = inp.taps
    inp.start()
    try:
        assert wait_for(lambda: len(got) > 3)
        t0 = time.perf_counter()
        choice = inp.select("Microphone (Realtek)")
        assert time.perf_counter() - t0 < 0.1                                            # the old capture takes 0.4 s to stop
        assert choice == dict(name="Microphone (Realtek)", kind="input")
        assert inp.state()["name"] == "Microphone (Realtek)"
        assert wait_for(lambda: "Microphone (Realtek)" in caps.started)
        before = len(got)
        assert wait_for(lambda: len(got) > before + 5)                                   # blocks from the NEW capture reach the same tap
        assert inp.taps is tap_list and "Line In (USB Mixer)" in caps.stopped
        assert inp.saved[-1] == dict(name="Microphone (Realtek)", kind="input")
    finally:
        inp.stop()


def test_the_last_of_several_quick_switches_wins_and_only_one_capture_runs():
    inp = make_input(choice=dict(name="none", kind="none"))
    inp.start()
    try:
        for name in ("Line In (USB Mixer)", "Microphone (Realtek)", "Line In (USB Mixer)", "Microphone (Realtek)"):
            inp.select(name)
        assert wait_for(lambda: inp.state()["ok"] and inp.state()["name"] == "Microphone (Realtek)")
        time.sleep(0.2)
        live = {n: inp.caps.started.count(n) - inp.caps.stopped.count(n) for n in set(inp.caps.started)}
        assert live.get("Microphone (Realtek)") == 1 and live.get("Line In (USB Mixer)", 0) == 0
    finally:
        inp.stop()


def test_select_resolves_loopback_none_and_names_and_refuses_unknown_ones():
    inp = make_input(choice=dict(name="none", kind="none"))
    inp.start()
    try:
        assert inp.select("loopback") == dict(name="loopback", kind="loopback")
        assert inp.select("none") == dict(name="none", kind="none")
        assert inp.select("HDMI Out") == dict(name="HDMI Out", kind="loopback")
        assert inp.select("hdmi out") == dict(name="HDMI Out", kind="loopback")          # case does not matter
        assert inp.select("Speakers (Realtek)", kind="loopback")["kind"] == "loopback"
        with pytest.raises(ValueError) as e:
            inp.select("Nope")
        assert "Nope" in str(e.value)
        with pytest.raises(ValueError):
            inp.select(5)
        with pytest.raises(ValueError):
            inp.select("Line In (USB Mixer)", kind="loopback")                           # not a loopback output
        assert inp.state()["name"] == "Speakers (Realtek)"                               # a refused switch changed nothing
    finally:
        inp.stop()


def test_a_name_in_both_lists_needs_a_kind_and_defaults_to_the_input():
    devices = [dict(name="USB Audio", kind="loopback", default=False), dict(name="USB Audio", kind="input", default=False)]
    inp = ai.AudioInput(FakeAnalyzer(), choice=dict(name="none", kind="none"), devices=lambda: devices,
                        capture_for=FakeCaptures().for_choice, log=lambda m: None)
    inp.start()
    try:
        assert inp.select("USB Audio")["kind"] == "input"
        assert inp.select("USB Audio", kind="loopback")["kind"] == "loopback"
    finally:
        inp.stop()


def test_a_failing_input_is_reported_with_its_reason_and_keeps_retrying():
    caps = FakeCaptures(fail={"Line In (USB Mixer)"})
    inp = make_input(caps, choice=dict(name="Line In (USB Mixer)", kind="input"))
    inp.start()
    try:
        assert wait_for(lambda: inp.state()["ok"] is False and inp.state()["error"])
        assert "no input matching" in inp.state()["error"]
        assert wait_for(lambda: caps.started.count("Line In (USB Mixer)") >= 2)          # the backoff retries it
        caps.fail.clear()
        assert wait_for(lambda: inp.state()["ok"] and inp.state()["error"] is None, 5.0)
    finally:
        inp.stop()


def test_the_device_list_is_cached_and_a_broken_enumeration_gives_an_empty_list():
    calls = []

    def devs():
        calls.append(1)
        return [dict(name="A", kind="input", default=True)]
    now = [100.0]
    inp = ai.AudioInput(FakeAnalyzer(), devices=devs, capture_for=FakeCaptures().for_choice, log=lambda m: None, now=lambda: now[0])
    inp.devices(), inp.devices()
    assert len(calls) == 1
    now[0] += 3.0
    inp.devices()
    assert len(calls) == 2

    def broken():
        raise OSError("no audio service")
    bad = ai.AudioInput(FakeAnalyzer(), devices=broken, capture_for=FakeCaptures().for_choice, log=lambda m: None)
    assert bad.devices() == []


def test_stop_ends_the_capture_and_a_late_switch_cannot_restart_it():
    inp = make_input(choice=dict(name="Line In (USB Mixer)", kind="input"))
    inp.start()
    assert wait_for(lambda: inp.an.fed > 2)
    inp.stop()
    assert "Line In (USB Mixer)" in inp.caps.stopped
    n = inp.an.fed
    with pytest.raises(ValueError):
        inp.select("Microphone (Realtek)")
    time.sleep(0.1)
    assert inp.an.fed - n <= 1


def test_the_soundcard_listing_marks_defaults_and_survives_a_missing_library():
    class Dev:
        def __init__(self, name):
            self.name = name

    class SC:
        @staticmethod
        def all_speakers():
            return [Dev("Speakers"), Dev("HDMI")]

        @staticmethod
        def default_speaker():
            return Dev("HDMI")

        @staticmethod
        def all_microphones(include_loopback=False):
            assert include_loopback is False
            return [Dev("Mic"), Dev("Line")]

        @staticmethod
        def default_microphone():
            return Dev("Line")
    rows = ai.list_audio_devices(SC)
    assert rows == [dict(name="Speakers", kind="loopback", default=False), dict(name="HDMI", kind="loopback", default=True),
                    dict(name="Mic", kind="input", default=False), dict(name="Line", kind="input", default=True)]

    class Dead:
        @staticmethod
        def all_speakers():
            raise OSError("x")

        @staticmethod
        def all_microphones(include_loopback=False):
            return [Dev("Mic")]

        @staticmethod
        def default_microphone():
            raise OSError("no default")
    assert ai.list_audio_devices(Dead) == [dict(name="Mic", kind="input", default=False)]


def test_the_input_capture_reads_the_named_microphone_in_blocks_until_stopped():
    class Rec:
        def __init__(self, n):
            self.n = n

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def record(self, numframes):
            time.sleep(0.002)
            return [[0.0] * 2] * numframes

    class Mic:
        name, channels = "Line In (USB Mixer)", 2

        def recorder(self, samplerate, channels, blocksize):
            self.args = (samplerate, channels, blocksize)
            return Rec(blocksize)

    mic = Mic()

    class SC:
        @staticmethod
        def all_microphones(include_loopback=False):
            return [mic]
    cap = ai.make_input_capture("line in", sc=SC)
    stop, blocks = threading.Event(), []
    th = threading.Thread(target=cap, args=(None, stop, blocks.append, 48000))
    th.start()
    assert wait_for(lambda: len(blocks) > 3)
    stop.set()
    th.join(2.0)
    assert not th.is_alive() and mic.args[0] == 48000
    with pytest.raises(RuntimeError):
        ai.make_input_capture("nothing like it", sc=SC)(None, threading.Event(), blocks.append, 48000)


# ------------------------------------------------------------------ the fallback loop
class St:
    def __init__(self, state, error=None, frames=0, detail=""):
        self.state, self.error, self.frames, self.frames_ready, self.detail = state, error, frames, frames, detail


class FakeCache:
    def __init__(self):
        self.status_of, self.ready, self.wanted = {}, set(), []

    def status(self, cid):
        return self.status_of.get(cid)

    def get(self, cid):
        return object() if cid in self.ready else None

    def want(self, cid, path):
        self.wanted.append((cid, path))


def draw(cid, name="Clip", position=0.5, frames=48, **kw):
    return dict(clip_id=cid, name=name, position=position, frame=int(position * frames), frames=frames, opacity=0.7,
                reveal=dict(kind="wipe", progress=0.3), values=dict(scale=1.0, x=0.0, y=0.0, rotate=0.0), motion=None,
                effects=[], **kw)


def plan_of(*draws, preview=()):
    return dict(beat=1.0, master=1.0, layers=[dict(layer=0, uid=1, draws=list(draws), blend="alpha"),
                                              dict(layer=1, uid=2, draws=[draw("fine")], blend="add")],
                preview=[dict(layer=0, draws=list(preview))])


def make_probe(paths, cache, exists=None, now=None):
    paths = {"fine": "x/fine.mov", **paths}
    return sf.ClipProbe(cache, lambda cid: paths.get(cid), exists=exists or (lambda p: True), now=now or time.monotonic)


def test_with_no_fallback_the_plan_is_untouched_but_the_broken_clip_is_listed():
    cache = FakeCache()
    paths = {"gone": "x/gone.mov", "fine": "x/fine.mov"}
    probe = make_probe(paths, cache, exists=lambda p: "gone" not in p)
    plan = plan_of(draw("gone", name="Lost loop"))
    out, issues = sf.substitute(plan, None, probe)
    assert out is plan
    assert issues == [dict(clip_id="gone", name="Lost loop", reason="file missing")]


def test_a_missing_file_is_replaced_by_the_fallback_picture_on_the_same_layer_with_the_same_opacity():
    cache = FakeCache()
    cache.status_of["fb"] = St("ready", None, 24)
    cache.ready.add("fb")
    paths = {"gone": "x/gone.mov", "fb": "x/fb.mov", "fine": "x/fine.mov"}
    probe = make_probe(paths, cache, exists=lambda p: "gone" not in p)
    plan = plan_of(draw("gone", name="Lost loop", position=0.5, frames=48), preview=[draw("gone")])
    before = json.dumps(plan, sort_keys=True)
    out, issues = sf.substitute(plan, "fb", probe)
    assert json.dumps(plan, sort_keys=True) == before                                     # the engine's plan is never mutated
    d = out["layers"][0]["draws"][0]
    assert d["clip_id"] == "fb" and d["frames"] == 24 and d["frame"] == 12
    assert d["opacity"] == 0.7 and d["reveal"] == plan["layers"][0]["draws"][0]["reveal"] and d["name"] == "Lost loop"
    assert out["layers"][0]["blend"] == "alpha" and out["layers"][1] is plan["layers"][1]  # other layers are shared, not copied
    assert out["preview"] == plan["preview"]                                              # the preview shows what is really cued
    assert issues == [dict(clip_id="gone", name="Lost loop", reason="file missing")]


def test_a_clip_the_cache_reports_failed_is_replaced_listed_and_asked_for_again():
    cache = FakeCache()
    cache.status_of["bad"] = St("failed", "Hap decode error: truncated file and more words " * 4)
    cache.status_of["fb"] = St("ready", None, 10)
    cache.ready.add("fb")
    paths = {"bad": "x/bad.mov", "fb": "x/fb.mov"}
    probe = make_probe(paths, cache)
    out, issues = sf.substitute(plan_of(draw("bad", name="Bad")), "fb", probe)
    assert out["layers"][0]["draws"][0]["clip_id"] == "fb"
    assert issues[0]["clip_id"] == "bad" and issues[0]["reason"].startswith("decode failed: Hap decode error")
    assert len(issues[0]["reason"]) <= 100
    assert ("bad", "x/bad.mov") in cache.wanted                                           # so the cache's retry timer keeps running


def test_a_clip_that_is_merely_loading_is_not_an_issue_and_not_replaced():
    cache = FakeCache()
    cache.status_of["slow"] = St("loading", None, 0)
    cache.status_of["fb"] = St("ready", None, 10)
    cache.ready.add("fb")
    probe = make_probe({"slow": "x/slow.mov", "fb": "x/fb.mov"}, cache)
    plan = plan_of(draw("slow"))
    out, issues = sf.substitute(plan, "fb", probe)
    assert out is plan and issues == []


def test_a_clip_with_no_path_in_the_library_is_an_issue():
    probe = make_probe({}, FakeCache())
    out, issues = sf.substitute(plan_of(draw("ghost", name="Ghost")), None, probe)
    assert issues == [dict(clip_id="ghost", name="Ghost", reason="not in the library")]


def test_a_fallback_that_cannot_be_shown_itself_changes_nothing_and_never_loops():
    cache = FakeCache()
    cache.status_of["fb"] = St("failed", "x")
    probe = make_probe({"gone": "x/gone.mov", "fb": "x/fb.mov"}, cache, exists=lambda p: "gone" not in p)
    plan = plan_of(draw("gone"))
    out, issues = sf.substitute(plan, "fb", probe)
    assert out is plan and [i["clip_id"] for i in issues] == ["gone"]
    out2, issues2 = sf.substitute(plan_of(draw("fb")), "fb", probe)                      # the fallback itself playing and failing
    assert out2["layers"][0]["draws"][0]["clip_id"] == "fb" and [i["clip_id"] for i in issues2] == ["fb"]
    cache2 = FakeCache()                                                                  # fallback not loaded yet: wait, no crash
    probe2 = make_probe({"gone": "x/gone.mov", "fb": "x/fb.mov"}, cache2, exists=lambda p: "gone" not in p)
    out3, _ = sf.substitute(plan_of(draw("gone")), "fb", probe2)
    assert out3["layers"][0]["draws"][0]["clip_id"] == "gone" and ("fb", "x/fb.mov") in cache2.wanted


def test_issues_are_deduplicated_and_capped_at_eight():
    probe = make_probe({}, FakeCache())
    plan = dict(beat=0, master=1, layers=[dict(layer=i, draws=[draw(f"c{i % 12}", name=f"n{i}")]) for i in range(30)], preview=[])
    out, issues = sf.substitute(plan, None, probe)
    assert len(issues) == 8 and len({i["clip_id"] for i in issues}) == 8


def test_the_file_check_is_not_repeated_every_frame():
    calls, now = [], [10.0]
    probe = make_probe({"a": "x/a.mov"}, FakeCache(), exists=lambda p: calls.append(p) or True, now=lambda: now[0])
    for _ in range(100):
        probe.reason("a")
    assert len(calls) == 1
    now[0] += 5.0
    probe.reason("a")
    assert len(calls) == 2


def test_substitute_survives_junk_plans():
    probe = make_probe({}, FakeCache())
    for plan in ({}, dict(layers=None), dict(layers=[None, dict(draws=None), dict(draws=[None, 5, dict()])]), "x"):
        out, issues = sf.substitute(plan, "fb", probe)
        assert issues == [] and out is plan


# ------------------------------------------------------------------ health and the watchdog
def stats_pair(failed=2, engaged=True):
    comp = dict(flash_limit=dict(enabled=True, engaged=engaged, engaged_s=3.25))
    cache = dict(clips=5, loading=1, failed=failed, bytes=300 * 1048576, budget=1200 * 1048576)
    return comp, cache


def test_health_has_the_agreed_shape_and_is_built_at_most_twice_a_second():
    now = [100.0]
    lines, built = [], []
    h = sf.Health(now=lambda: now[0], log=lines.append)
    for _ in range(60):
        h.record(1 / 60)

    def comp():
        built.append(1)
        return stats_pair()[0]
    snap = h.snapshot(comp, lambda: stats_pair()[1])
    assert set(snap) == {"fps", "frame_ms_p95", "late_frames", "cache", "flash_limit", "uptime_s", "live_sources"}
    assert snap["live_sources"] == []
    assert snap["cache"] == dict(clips=5, loading=1, failed=2, vram_mb=300.0, budget_mb=1200.0)
    assert snap["flash_limit"] == dict(engaged=True, engaged_s=3.25)
    assert snap["fps"] == pytest.approx(60.0, abs=0.5) and snap["frame_ms_p95"] == pytest.approx(16.7, abs=0.1)
    assert snap["late_frames"] == 0 and snap["uptime_s"] == 0.0
    for _ in range(200):                                                                  # per-frame calls reuse the snapshot
        h.record(1 / 60)
        assert h.snapshot(comp, lambda: stats_pair()[1]) is snap
    assert len(built) == 1
    now[0] += 0.51
    snap2 = h.snapshot(comp, lambda: stats_pair()[1])
    assert snap2 is not snap and len(built) == 2 and snap2["uptime_s"] == pytest.approx(0.5, abs=0.1)
    json.dumps(snap2)


def test_health_p95_late_frames_and_broken_stats():
    now = [0.0]
    h = sf.Health(now=lambda: now[0], log=lambda m: None, window=100)
    for _ in range(94):
        h.record(0.010)
    for _ in range(6):
        h.record(0.030)
    snap = h.snapshot(lambda: (_ for _ in ()).throw(RuntimeError("no gl")), lambda: None)
    assert snap["frame_ms_p95"] == pytest.approx(30.0) and snap["late_frames"] == 6
    assert snap["cache"] == dict(clips=0, loading=0, failed=0, vram_mb=0.0, budget_mb=0.0)
    assert snap["flash_limit"] == dict(engaged=False, engaged_s=0.0)
    for _ in range(100):
        h.record(float("nan"))
        h.record(-1.0)
    assert h.snapshot(lambda: {}, lambda: {}) is snap                                    # junk samples cannot raise


def test_the_watchdog_logs_once_when_p95_stays_above_20_ms_for_5_seconds_and_again_after_a_recovery():
    now, lines = [0.0], []
    h = sf.Health(now=lambda: now[0], log=lines.append, window=60, watchdog=True)

    def tick(dt, seconds):
        end = now[0] + seconds
        while now[0] < end:
            for _ in range(30):
                h.record(dt)
            now[0] += 0.5
            h.snapshot(lambda: {}, lambda: {})
    tick(0.012, 3)
    assert lines == []
    tick(0.040, 4.0)
    assert lines == []                                                                    # slow, but not for 5 s yet
    tick(0.040, 2.0)
    assert len(lines) == 1 and lines[0].startswith("[stage]") and "20 ms" in lines[0] and "p95" in lines[0]
    tick(0.040, 20.0)
    assert len(lines) == 1                                                                # one line per episode
    tick(0.012, 6.0)
    assert len(lines) == 1
    tick(0.040, 6.5)
    assert len(lines) == 2


def test_a_short_stall_that_clears_never_logs():
    now, lines = [0.0], []
    h = sf.Health(now=lambda: now[0], log=lines.append, window=30, watchdog=True)
    for i in range(40):
        for _ in range(30):
            h.record(0.040 if i % 4 == 0 else 0.012)
        now[0] += 0.5
        h.snapshot(lambda: {}, lambda: {})
    assert lines == []


# ------------------------------------------------------------------ the guard the frame loop calls
class FakeEngine:
    def __init__(self):
        self.clip_paths = {"gone": "x/gone.mov", "fb": "x/fb.mov", "fine": "x/fine.mov"}
        self.fallback_clip, self.clip_issues, self.health = None, [], None


class FakePipe:
    def __init__(self, cache):
        self.cache = cache
        self.comp = type("C", (), {"stats": staticmethod(lambda: stats_pair()[0])})()
        self.cache.stats = lambda: stats_pair()[1]


def make_guard(fallback=None, clock=None):
    cache = FakeCache()
    cache.status_of["fb"] = St("ready", None, 24)
    cache.ready.add("fb")
    eng = FakeEngine()
    eng.fallback_clip = fallback
    now = clock or (lambda: 100.0)
    probe = sf.ClipProbe(cache, eng.clip_paths.get, exists=lambda p: "gone" not in p, now=now)
    health = sf.Health(now=now, log=lambda m: None)
    return sf.Guard(eng, FakePipe(cache), health, probe), eng


def test_guard_substitutes_lists_issues_on_the_engine_and_publishes_health_rarely():
    t = [100.0]
    g, eng = make_guard("fb", clock=lambda: t[0])
    plan = plan_of(draw("gone", name="Lost"))
    shown = g.plan(plan)
    assert shown["layers"][0]["draws"][0]["clip_id"] == "fb" and plan["layers"][0]["draws"][0]["clip_id"] == "gone"
    assert eng.clip_issues == [dict(clip_id="gone", name="Lost", reason="file missing")]
    g.frame(1 / 60, True)
    first = eng.health
    assert first["cache"]["failed"] == 2 and first["flash_limit"]["engaged"] is True
    for _ in range(100):
        g.frame(1 / 60, True)
    assert eng.health is first                                                           # not rebuilt per frame
    t[0] += 0.6
    g.frame(1 / 60, True)
    assert eng.health is not first
    shown2 = g.plan(plan_of(draw("fine")))
    assert eng.clip_issues == [] and shown2["layers"][0]["draws"][0]["clip_id"] == "fine"


def test_guard_without_a_fallback_leaves_the_plan_and_a_minimised_window_records_nothing():
    g, eng = make_guard(None)
    plan = plan_of(draw("gone"))
    assert g.plan(plan) is plan and eng.clip_issues[0]["clip_id"] == "gone"
    g.frame(0.05, False)                                                                # minimised: no sample
    assert g.health._ms == []


def test_guard_never_raises_into_the_loop():
    g, eng = make_guard("fb")
    g.probe = None
    assert g.plan("not a plan") == "not a plan"
    g.pipeline = None
    g.frame(0.016, True)
    assert eng.health is not None


def test_the_help_image_is_one_panel_with_every_line_of_text_in_it():
    pytest.importorskip("PIL")
    from stage import overlay
    w, h, data = overlay.help_image(sk.HELP_LINES)
    assert len(data) == w * h * 4 and 300 < w < 1200 and 200 < h < 900
    alpha = data[3::4]
    assert alpha[(h // 2) * w + w // 2] > 100 and alpha[0] == 0                      # a panel in the middle, rounded corners
    assert overlay.help_image(["one"])[1] < h


def test_a_switch_on_the_render_thread_uses_the_device_list_it_has_and_only_looks_again_on_a_miss():
    calls, rows, now = [], [dict(name="A", kind="input", default=True)], [0.0]

    def devs():
        calls.append(1)
        return [dict(r) for r in rows]
    inp = ai.AudioInput(FakeAnalyzer(), choice=dict(name="none", kind="none"), devices=devs, capture_for=FakeCaptures().for_choice,
                        log=lambda m: None, now=lambda: now[0])
    inp.start()
    try:
        wait_for(lambda: len(calls) >= 1)
        n = len(calls)
        now[0] += 60.0                                                  # the cached list is a minute old: still used
        assert inp.select("A")["name"] == "A" and len(calls) == n
        rows.append(dict(name="B", kind="input", default=False))        # plugged in since: a miss makes it look again
        assert inp.select("B")["name"] == "B" and len(calls) == n + 1
        with pytest.raises(ValueError):
            inp.select("C")
        assert len(calls) == n + 1                                       # a second miss within the TTL does not enumerate again
    finally:
        inp.stop()


def test_a_clip_with_no_path_yet_is_asked_for_so_a_replaced_draw_cannot_hide_it_forever():
    asked = []
    probe = sf.ClipProbe(FakeCache(), {}.get, request=asked.append)
    assert probe.reason("ghost") == "not in the library" and asked == ["ghost"]
    sf.ClipProbe(FakeCache(), {}.get, request=lambda c: 1 / 0).reason("ghost")        # a failing request never raises


# ------------------------------------------------------------------ live sources in the fallback loop and the health packet
LIVE_SENDER = "live:spout:Resolume Output"


def live_probe(cache, asked=None):
    return sf.ClipProbe(cache, {"fine": "x/fine.mov", "fb": "x/fb.mov"}.get, exists=lambda p: True,
                        request=(asked.append if asked is not None else None))


def fb_cache():
    cache = FakeCache()
    cache.status_of["fb"] = St("ready", None, 24)
    cache.ready.add("fb")
    return cache


@pytest.mark.parametrize("status", [None, St("loading", None, 0, "waiting for sender 'Resolume Output'")], ids=["never asked", "loading"])
def test_a_live_source_with_no_frame_yet_is_skipped_like_a_loading_clip_not_replaced_and_not_an_issue(status):
    cache, asked = fb_cache(), []
    if status is not None:
        cache.status_of[LIVE_SENDER] = status
    plan = plan_of(draw(LIVE_SENDER, name="Live: Resolume Output"))
    out, issues = sf.substitute(plan, "fb", live_probe(cache, asked))
    assert out is plan and issues == []
    assert asked == []                                                     # never looked up in the library


def test_a_live_source_that_is_ready_is_left_alone():
    cache = fb_cache()
    cache.status_of[LIVE_SENDER] = St("ready", None, 1, "64 x 32")
    plan = plan_of(draw(LIVE_SENDER))
    out, issues = sf.substitute(plan, "fb", live_probe(cache))
    assert out is plan and issues == []


@pytest.mark.parametrize("detail", ["no such sender", "sender gone"])
def test_a_failed_live_sender_is_an_issue_saying_the_sender_was_not_found_and_the_fallback_replaces_it(detail):
    cache, asked = fb_cache(), []
    cache.status_of[LIVE_SENDER] = St("failed", "Spout sender 'Resolume Output': sender is not running; waiting for it to come back", 0, detail)
    plan = plan_of(draw(LIVE_SENDER, name="Live: Resolume Output", position=0.5, frames=1))
    out, issues = sf.substitute(plan, "fb", live_probe(cache, asked))
    assert issues == [dict(clip_id=LIVE_SENDER, name="Live: Resolume Output", reason="sender not found")]
    d = out["layers"][0]["draws"][0]
    assert d["clip_id"] == "fb" and d["opacity"] == 0.7 and d["frames"] == 24
    assert asked == []
    assert (LIVE_SENDER, None) in cache.wanted or (LIVE_SENDER, LIVE_SENDER) in cache.wanted        # asked again: its retry keeps running


def test_a_failed_live_source_without_a_fallback_is_listed_and_the_plan_is_untouched():
    cache = fb_cache()
    cache.status_of[LIVE_SENDER] = St("failed", "x", 0, "no such sender")
    plan = plan_of(draw(LIVE_SENDER))
    out, issues = sf.substitute(plan, None, live_probe(cache))
    assert out is plan and issues[0]["reason"] == "sender not found"


def test_other_live_failures_give_their_own_short_reason():
    cache = fb_cache()
    cache.status_of["live:camera:0"] = St("failed", "OSError: gone", 0, "camera lost, reconnecting")
    cache.status_of["live:spout:B"] = St("failed", "Spout is not available: ImportError: no SpoutGL\nsecond line" + "x" * 200, 0, "Spout error")
    _, issues = sf.substitute(plan_of(draw("live:camera:0"), draw("live:spout:B")), None, live_probe(cache))
    assert issues[0]["reason"] == "camera lost"
    assert issues[1]["reason"].startswith("live source failed: Spout is not available")
    assert "\n" not in issues[1]["reason"] and len(issues[1]["reason"]) <= 120


def test_health_carries_the_caches_live_sources_list_and_survives_junk():
    h = sf.Health(now=lambda: 1.0, log=lambda m: None)
    info = dict(id=LIVE_SENDER, kind="spout", size=[64, 32], state="ready", detail="64 x 32", frames_received=10)
    snap = h.snapshot(lambda: {}, lambda: dict(clips=0, live_sources=[info] + [dict(info, id=f"live:spout:{i}") for i in range(20)]))
    assert snap["live_sources"][0] == info and len(snap["live_sources"]) == 8          # at most the eight a cache can hold
    json.dumps(snap)
    h2 = sf.Health(now=lambda: 1.0, log=lambda m: None)
    assert h2.snapshot(lambda: {}, lambda: dict(live_sources="nope"))["live_sources"] == []
    h3 = sf.Health(now=lambda: 1.0, log=lambda m: None)
    assert h3.snapshot(lambda: {}, lambda: dict(live_sources=[1, None, info]))["live_sources"] == [info]


def test_a_generator_is_never_a_clip_issue():
    asked = []
    probe = sf.ClipProbe(FakeCache(), {}.get, request=asked.append)
    assert probe.reason("gen:noise") is None and asked == []


def test_the_input_state_counts_capture_glitches_since_the_input_was_chosen():
    """Review A-1: the sound library's "data discontinuity" warnings are a number in the input's state, not console lines."""
    total = [7]                                            # glitches of an earlier input
    inp = make_input(choice=dict(name="Line In (USB Mixer)", kind="input"), discontinuities=lambda: total[0])
    inp.start()
    try:
        assert wait_for(lambda: inp.state()["ok"])
        assert inp.state()["discontinuities"] == 0
        total[0] += 3
        assert inp.state()["discontinuities"] == 3
        inp.select("loopback")
        assert inp.state()["discontinuities"] == 0         # a new input starts at zero
        total[0] += 2
        assert inp.state()["discontinuities"] == 2
        inp.select("none")
        assert inp.state() == dict(name="none", kind="none", ok=True, error=None, discontinuities=0)
    finally:
        inp.stop()
