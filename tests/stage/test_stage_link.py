"""Ableton Link in Stage: the clock that follows a shared session, the bridge to the library, the switch. No network here:
a pretend session stands in for the library (tools/link_check.py measures the real one)."""
import json
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage.ableton_link import MISSING, LinkControl, clean_settings  # noqa: E402
from stage.clock import Clock, LinkBridge, LinkReading, MidiClock  # noqa: E402

DT = 1 / 60


class Session:
    """A Link session as the library shows it: a timeline on a shared time, and what this program asked of it."""

    def __init__(self, now, bpm=120.0, beat=0.0, peers=0):
        self.now, self.bpm, self.b0, self.t0, self.peers = now, bpm, beat, now[0], peers
        self.playing, self.live, self.asked = None, True, []
        self.enabled = False

    def beat(self):
        return self.b0 + (self.now[0] - self.t0) * self.bpm / 60.0

    def jump(self, beat):
        self.b0, self.t0 = beat, self.now[0]

    # what a LinkBridge offers the clock
    def request(self, on, bpm=None):
        self.enabled = on

    def read(self):
        if not self.live:
            return None
        return LinkReading(self.bpm, self.beat(), int(self.now[0] * 1e6), self.peers, self.playing)

    def set_tempo(self, bpm):
        self.asked.append(("tempo", bpm))
        self.jump(self.beat())
        self.bpm = bpm

    def align(self, beat, at):
        self.asked.append(("align", beat))
        want = beat + (self.now[0] - at / 1e6) * self.bpm / 60.0
        self.jump(want if not self.peers else self.beat() + 4 * round((want - self.beat()) / 4))

    def force_beat(self, beat):
        self.asked.append(("force", beat))
        self.jump(beat)


def make(bpm=120.0, **kw):
    now = [100.0]
    ck = Clock(bpm=bpm, now=lambda: now[0])
    s = Session(now, **kw)
    return ck, s, now


def run(ck, now, seconds, dt=DT):
    """Steps the clock and checks what must hold in every frame: it never stops, runs back or leaps."""
    out = [ck.state()]
    for _ in range(max(1, round(seconds / dt))):
        now[0] += dt
        st = ck.update(dt)
        step, plain = st.beat - out[-1].beat, dt * st.bpm / 60
        assert 0.7 * plain <= step <= 1.3 * plain, (st, out[-1])
        out.append(st)
    return out


def off_by(st, s):
    d = (st.beat - s.beat()) % 4
    return min(d, 4 - d)


# ------------------------------------------------------------------ joining, leaving, tempo
@pytest.mark.parametrize("theirs", [0.0, 0.7, 1.9, 2.1, 3.6, 101.3])
def test_joining_others_slides_into_their_bar_and_never_jumps(theirs):
    ck, s, now = make(bpm=126.0)
    run(ck, now, 5.0)
    before = ck.state()
    s.bpm, s.peers = 126.0, 2
    s.jump(theirs)
    ck.attach_link(s)
    st = run(ck, now, 5.0)[-1]
    assert st.source == "link" and st.epoch == before.epoch
    assert off_by(st, s) < 1e-6 and ck.link_info()["in_time"]
    assert abs(st.beat - before.beat - 5.0 * 126 / 60) <= 2.01     # the shorter way round: at most half a bar
    assert s.asked == []                                          # nothing was asked of the others


def test_alone_stage_leads_and_others_who_join_find_its_bar():
    ck, s, now = make(bpm=133.0, beat=2.3)
    run(ck, now, 1.0)
    ck.attach_link(s)
    ck.set_bpm(131.0)
    run(ck, now, 2.5)
    assert s.asked == [] and ck.bpm == 131.0                      # at first it only listens: somebody may be there already
    run(ck, now, 1.0)
    assert ("tempo", 131.0) in s.asked and s.bpm == 131.0 and ck.bpm == 131.0
    assert off_by(ck.state(), s) < 1e-3
    s.peers = 1
    st = run(ck, now, 1.0)[-1]
    assert off_by(st, s) < 1e-6


def test_others_found_a_moment_after_switching_on_keep_their_tempo_and_bar():
    ck, s, now = make(bpm=120.0)
    run(ck, now, 1.0)
    ck.attach_link(s)
    ck.set_bpm(133.0)
    run(ck, now, 1.0)
    s.peers, s.bpm = 1, 98.0
    s.jump(3.3)
    st = run(ck, now, 6.0)[-1]
    assert s.asked == [] and st.bpm == 98.0 and off_by(st, s) < 1e-6


def test_a_tempo_change_by_somebody_else_is_followed_at_once_without_a_jump():
    ck, s, now = make(peers=1)
    ck.attach_link(s)
    run(ck, now, 5.0)
    s.jump(s.beat())
    s.bpm = 174.0
    st = run(ck, now, 0.5)[-1]
    assert st.bpm == 174.0 and off_by(st, s) < 1e-6


def test_the_others_leave_and_the_network_drops_the_beat_goes_on():
    ck, s, now = make(bpm=100.0, beat=1.5, peers=1)
    ck.attach_link(s)
    e = run(ck, now, 5.0)[-1].epoch
    s.peers = 0
    st = run(ck, now, 1.0)[-1]
    assert st.epoch == e and st.bpm == s.bpm and off_by(st, s) < 1e-6
    s.live = False                                                # the library itself is gone
    st = run(ck, now, 1.0)[-1]
    assert st.source == "internal" and st.epoch == e and st.bpm == s.bpm
    s.live = True
    s.peers = 1
    s.jump(77.7)
    st = run(ck, now, 5.0)[-1]
    assert st.epoch == e and off_by(st, s) < 1e-6


def test_a_long_frame_loses_no_time():
    ck, s, now = make(peers=1)
    ck.attach_link(s)
    run(ck, now, 5.0)
    now[0] += 3.0
    assert off_by(ck.update(3.0), s) < 1e-6


def test_midi_clock_leads_and_link_takes_over_from_the_same_beat():
    ck, s, now = make(bpm=120.0, peers=1)
    ck.attach_link(s)
    run(ck, now, 3.0)
    mc = MidiClock()
    ck.attach_midi(mc)
    mc.start()
    for _ in range(96):
        now[0] += 60 / 140 / 24
        mc.tick(now[0])
        ck.update(0)
    assert ck.source == "midi" and abs(ck.bpm - 140) < 1
    ck.set_bpm(90.0)
    ck.update(0)
    assert s.asked == []                                          # the shared tempo is not touched while MIDI leads
    ep = ck.epoch
    mc.stop()
    st = run(ck, now, 5.0)[-1]
    assert st.source == "link" and st.bpm == 120.0 and st.epoch == ep and off_by(st, s) < 1e-6


# ------------------------------------------------------------------ the tempo buttons
def test_a_typed_tempo_and_half_and_double_change_the_shared_tempo_and_never_flicker():
    ck, s, now = make(peers=1)
    ck.attach_link(s)
    run(ck, now, 3.0)
    held = []
    s.set_tempo = held.append                                     # the library answers a little later
    ck.set_bpm(150.0)
    assert ck.update(0).bpm == 150.0
    ck.half()
    assert ck.update(0).bpm == 75.0 and held == [150.0, 75.0]
    now[0] += 0.02
    assert ck.update(0).bpm == 75.0
    s.jump(s.beat())
    s.bpm = 75.0
    now[0] += 0.02
    assert ck.update(0).bpm == 75.0
    s.jump(s.beat())
    s.bpm = 90.0                                                  # and somebody else's next change is not held back
    now[0] += 0.02
    assert ck.update(0).bpm == 90.0


def test_a_tempo_the_session_refuses_is_not_shown_for_ever():
    ck, s, now = make(peers=1)
    ck.attach_link(s)
    run(ck, now, 1.0)
    s.set_tempo = lambda bpm: None
    ck.set_bpm(150.0)
    assert ck.update(0).bpm == 150.0
    now[0] += 1.0
    ck.update(0)
    now[0] += 0.02
    assert ck.update(0).bpm == 120.0


def test_tap_with_others_waits_for_four_taps_and_leaves_the_beat_alone():
    ck, s, now = make(peers=1)
    ck.attach_link(s)
    run(ck, now, 3.0)
    for i in range(3):
        ck.tap()
        run(ck, now, 0.4, 0.02)
    assert s.asked == [] and ck.bpm == 120.0
    ck.tap()
    st = run(ck, now, 0.4, 0.02)[-1]
    assert [k for k, _ in s.asked] == ["tempo"] and s.bpm == pytest.approx(150.0, abs=0.5)
    assert off_by(st, s) < 1e-6


def test_tap_alone_works_from_the_second_tap_and_moves_the_beat_as_ever():
    ck, s, now = make()
    ck.attach_link(s)
    run(ck, now, 4.15)
    ck.tap()
    run(ck, now, 0.4, 0.02)
    ck.tap()
    now[0] += 1e-6
    ck.update(0)
    assert ck.bpm == pytest.approx(150.0, abs=0.5)
    st = run(ck, now, 2.0)[-1]
    assert off_by(st, s) < 1e-3                                   # the lone session was brought along


@pytest.mark.parametrize("at", [0.2, 1.7, 2.4, 3.9])
def test_resync_with_others_starts_the_phrase_at_the_nearest_shared_bar_line(at):
    ck, s, now = make(beat=1000.0, peers=1)
    ck.attach_link(s)
    run(ck, now, 6.0)
    now[0] += ((at - s.beat()) % 4) / 2.0
    before = ck.update(0)
    ck.resync()
    st = ck.update(0)
    assert st.epoch == before.epoch + 1 and s.asked == []         # nobody else's bar moved
    assert st.bar_phase == pytest.approx(before.bar_phase, abs=1e-6)   # nor the picture's beat
    d = st.beat % 16
    assert min(d, 16 - d) <= 2.0 and st.beat >= 0.0
    assert off_by(run(ck, now, 1.0)[-1], s) < 1e-6


def test_bar_one_for_everybody_only_when_asked():
    ck, s, now = make(beat=1.7, peers=1)
    ck.attach_link(s)
    run(ck, now, 5.0)
    send = s.force_beat
    late = []
    s.force_beat = late.append                                    # it lands a few frames later
    ck.resync_all()
    st = ck.update(0)
    assert st.beat == 0.0 and late == [0.0]
    for _ in range(3):
        now[0] += DT
        st = ck.update(DT)
    assert st.beat == pytest.approx(3 * DT * 2, abs=1e-6)
    send(st.beat)
    st = run(ck, now, 1.0)[-1]
    assert off_by(st, s) < 1e-6 and st.beat < 3


def test_resync_alone_makes_now_beat_one_and_the_session_comes_along():
    ck, s, now = make(beat=1.7)
    ck.attach_link(s)
    run(ck, now, 4.13)
    ck.resync()
    assert ck.update(0).beat == 0.0
    st = run(ck, now, 1.0)[-1]
    assert st.beat == pytest.approx(2.0, abs=0.05) and off_by(st, s) < 1e-3


def test_nudge_stays_here_and_resync_takes_it_back():
    ck, s, now = make(peers=1)
    ck.attach_link(s)
    run(ck, now, 5.0)
    ck.nudge(0.1)
    run(ck, now, 1.0)
    ck.nudge(0)
    st = run(ck, now, 3.0)[-1]
    assert off_by(st, s) == pytest.approx(0.2, abs=0.01) and s.asked == []
    assert ck.link_info()["nudged"] == pytest.approx(0.2, abs=0.01) and ck.link_info()["in_time"]
    ck.resync()
    ck.update(0)
    st = run(ck, now, 3.0)[-1]
    assert off_by(st, s) < 1e-6 and ck.link_info()["nudged"] == 0


def test_pause_holds_only_here_and_play_slides_back_into_the_bar():
    ck, s, now = make(peers=1)
    ck.attach_link(s)
    e = run(ck, now, 5.0)[-1].epoch
    ck.pause()
    held = ck.update(0).beat
    for _ in range(50):
        now[0] += 0.0277
        assert ck.update(0).beat == held
    assert ck.paused and s.asked == []
    ck.resume()
    ck.update(0)
    st = run(ck, now, 5.0)[-1]
    assert st.epoch == e and off_by(st, s) < 1e-6 and not st.paused


def test_start_and_stop_are_followed_only_on_a_change():
    ck, s, now = make(peers=1)
    s.playing = False                                             # joined while nobody plays: that is not a stop
    ck.attach_link(s)
    run(ck, now, 1.0)
    s.playing = True
    run(ck, now, 1.0)
    s.playing = False
    now[0] += DT
    ck.update(DT)
    held = ck.beat
    now[0] += 1
    assert ck.update(0).beat == held and ck.paused
    s.playing = True
    now[0] += DT
    ck.update(DT)
    assert not ck.paused
    run(ck, now, 1.0)
    s.playing = False
    now[0] += DT
    ck.update(DT)
    s.peers = 0                                                   # the others stopped it and left: carry on
    now[0] += DT
    assert not ck.update(DT).paused
    run(ck, now, 1.0)


def test_a_pause_by_hand_outlasts_the_others():
    ck, s, now = make(peers=1)
    ck.attach_link(s)
    run(ck, now, 1.0)
    ck.pause()
    ck.update(0)
    s.live = False
    now[0] += 1
    held = ck.update(0)
    now[0] += 1
    assert held.paused and ck.update(0).beat == held.beat


# ------------------------------------------------------------------ the bridge
class Lib:
    """What the bridge's factory makes, over nothing."""

    def __init__(self, bpm):
        self.bpm, self.enabled, self.start_stop, self.calls = bpm, False, False, []

    def read(self):
        return LinkReading(self.bpm, 1.0, 0, 0, None)

    def set_tempo(self, v):
        self.calls.append(("tempo", v))

    def align(self, beat, at):
        self.calls.append(("align", beat, at))

    def force_beat(self, beat):
        raise RuntimeError("no")


def wait_for(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return False


def test_the_bridge_loads_nothing_until_it_is_asked_and_can_be_switched_again():
    made = []
    b = LinkBridge(120.0, factory=lambda bpm: made.append(Lib(bpm)) or made[-1])
    assert made == [] and b.read() is None and not [t for t in threading.enumerate() if t.name == "stage-link"]
    for _ in range(3):
        b.request(True, 131.0)
        assert wait_for(lambda: b.read() is not None)
        b.set_tempo(99.0)
        b.align(2.0, 5)
        b.force_beat(0.0)                                         # raises over there: noted, nothing stops
        b.set_tempo(98.0)
        assert wait_for(lambda: ("tempo", 98.0) in made[0].calls)
        b.request(False)
        assert wait_for(lambda: not made[0].enabled) and b.read() is None
        made[0].calls.clear()
    assert len(made) == 1 and made[0].bpm == 131.0
    b.close()


def test_the_bridge_tries_again_after_a_failure():
    tries = []

    def factory(bpm):
        tries.append(bpm)
        if len(tries) == 1:
            raise OSError("no network")
        return Lib(bpm)
    b = LinkBridge(120.0, factory=factory)
    b.request(True)
    assert wait_for(lambda: "no network" in b.error) and b.read() is None
    b.request(False)
    b.request(True)
    assert wait_for(lambda: b.read() is not None) and b.error == ""
    b.close()


# ------------------------------------------------------------------ the switch
class Store(dict):
    def update(self, **kw):
        super().update(kw)


def control(store=None, factory=Lib, start=True, installed=True):
    now = [0.0]
    ck = Clock(now=lambda: now[0])
    c = LinkControl(store if store is not None else Store(), ck, bridge=lambda bpm: LinkBridge(bpm, factory=factory), installed=lambda: installed)
    if start:
        c.start()
    return c, ck


def test_off_by_default_and_nothing_is_loaded_while_it_is_off():
    made = []
    c, ck = control(factory=lambda bpm: made.append(1) or Lib(bpm))
    for _ in range(5):
        ck.update(0)
        c.frame()
    p = c.packet()
    assert p["enabled"] is False and p["state"] == "off" and made == [] and c.bridge is None
    c.close()


def test_the_switch_is_remembered_and_the_command_line_is_for_one_run():
    st = Store()
    c, ck = control(st)
    c.command(dict(cmd="link", enabled=True))
    assert st["link"] == dict(enabled=True, start_stop=False)
    assert wait_for(lambda: (ck.update(0), c.frame(), c.packet()["state"] == "alone")[2]), c.packet()
    assert "looking for others" in c.packet()["text"]
    c.command(dict(cmd="link", op="toggle"))
    assert st["link"]["enabled"] is False and c.packet()["state"] == "off"
    c.close()
    c2, _ = control(st, start=False)
    c2.override(enabled=True)
    assert c2.packet()["enabled"] is True and st["link"]["enabled"] is False
    c2.close()


def test_a_saved_switch_does_not_join_until_the_program_says_so():
    made = []
    c, ck = control(Store(link=dict(enabled=True)), factory=lambda bpm: made.append(1) or Lib(bpm), start=False)
    ck.update(0)
    c.frame()
    time.sleep(0.05)
    assert made == [] and c.bridge is None
    c.start()
    assert wait_for(lambda: made)
    c.close()


@pytest.mark.parametrize("bad", [dict(), dict(enabled="yes"), dict(start_stop=1), dict(op="explode"), dict(tempo=120)])
def test_bad_commands_change_nothing(bad):
    st = Store()
    c, _ = control(st)
    with pytest.raises(ValueError):
        c.command(dict(bad, cmd="link"))
    assert "link" not in st
    c.close()


def test_a_missing_package_is_said_in_words():
    c, ck = control(installed=False)
    with pytest.raises(ValueError, match="LinkPython-extern"):
        c.command(dict(cmd="link", enabled=True))
    c.close()
    c, ck = control(Store(link=dict(enabled=True)), installed=False)
    ck.update(0)
    c.frame()
    assert c.packet()["state"] == "missing" and c.packet()["text"] == MISSING and ck.source == "internal"
    c.close()


def test_notices_when_others_come_and_go_and_who_leads():
    libs = []
    c, ck = control(factory=lambda bpm: libs.append(Lib(bpm)) or libs[0])
    c.command(dict(cmd="link", enabled=True))
    assert wait_for(lambda: (ck.update(0), ck.source == "link")[1])
    peers = [2]
    libs[0].read = lambda: LinkReading(124.0, 1.0, 0, peers[0], None)
    ck.update(0), c.frame()
    p = c.packet()
    assert p["state"] == "together" and p["peers"] == 2 and p["tempo"] == 124.0 and p["leads"] == "link" and c.shared()
    assert "2 others" in p["text"] and "124.0" in p["text"] and "2 others" in p["notice"]["text"]
    n = p["notice"]["n"]
    ck.nudge(0.5)
    ck._link_nudged = 0.062
    assert "nudged 30 ms ahead" in c.packet()["text"] and c.packet()["nudge_ms"] == 30
    ck.nudge(0)
    peers[0] = 0
    ck.update(0), c.frame()
    p = c.packet()
    assert p["notice"]["n"] == n + 1 and "carries on" in p["notice"]["text"] and p["state"] == "alone" and not c.shared()
    peers[0] = 1

    class Mc:
        running, jump, last_t = True, False, 0.0
        active = staticmethod(lambda now: True)
        tempo = staticmethod(lambda: 90.0)
        position = staticmethod(lambda now: 0.0)
    ck.attach_midi(Mc())
    ck.update(0), c.frame()
    p = c.packet()
    assert p["leads"] == "midi" and "MIDI clock leads" in p["text"] and p["peers"] == 1 and not c.shared()
    json.dumps(p)
    c.close()


def test_settings_from_a_file_are_cleaned():
    assert clean_settings(None) == clean_settings(dict(enabled=3)) == dict(enabled=False, start_stop=False)


# ------------------------------------------------------------------ the engine: who may do what
@pytest.fixture
def engine(tmp_path):
    from stage.engine import Engine
    e = Engine(tmp_path / "lib", tmp_path / "state")
    libs = []
    e.link.make_bridge = lambda bpm: LinkBridge(bpm, factory=lambda b: libs.append(Lib(b)) or libs[-1])
    e.link.installed = lambda: True
    e.libs = libs
    e.link.start()
    yield e
    e.close()


def errors(e):
    return [x["error"] for x in e.live()["errors"]]


def test_engine_switches_it_for_a_person_and_never_for_an_ai(engine):
    e = engine
    for who in ("assistant", "agent", "mcp", "showpilot", "demopilot"):
        e.submit(dict(cmd="link", enabled=True), source=who)
    e.frame(DT)
    assert e.link.config()["enabled"] is False and len(errors(e)) == 5 and "person" in errors(e)[0]
    e.submit(dict(cmd="link", enabled=True), source="panel")
    e.frame(DT)
    assert wait_for(lambda: (e.frame(DT), e.live()["link"]["state"] == "alone")[1])
    assert e.tempo_state()["known"] is False                      # alone, the tempo is Stage's own guess as before


def test_engine_the_full_show_may_not_change_a_shared_tempo(engine):
    e = engine
    e.submit(dict(cmd="link", enabled=True), source="panel")
    assert wait_for(lambda: (e.frame(DT), e.live()["link"]["state"] == "alone")[1])
    lib = e.libs[0]
    lib.read = lambda: LinkReading(124.0, 1.0, 0, 1, None)
    e.frame(DT)
    assert e.tempo_state() == dict(mode=e.tempo_match, known=True, source="link")
    lib.calls.clear()
    e.submit(dict(cmd="bpm", value=90), source="showpilot")
    e.frame(DT)
    assert "shared" in errors(e)[-1]
    time.sleep(0.05)
    assert not [c for c in lib.calls if c[0] == "tempo"]
    e.submit(dict(cmd="bpm", value=90), source="panel")
    e.frame(DT)
    assert wait_for(lambda: ("tempo", 90.0) in lib.calls)


def test_midi_action_and_option():
    from stage.app import parse_args
    from stage.midi import target_kind, target_label
    assert target_kind("link") == "action" and target_label("link") == "Ableton Link on / off"
    assert parse_args([]).link is None and parse_args(["--link", "on"]).link == "on"


def test_the_assistant_reads_it_and_cannot_send_it():
    from stage import assistant as A
    assert A.COMMANDS["link"]["allow"] is False
    assert A.next_refusal(dict(cmd="bpm", value=100))             # the tempo needs live control, in Do mode and over MCP
