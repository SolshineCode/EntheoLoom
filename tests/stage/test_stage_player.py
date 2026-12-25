"""stage.player: what a person plays, as signals any control can follow. MIDI half and the shared shapes; made-up notes only."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage import player as pl  # noqa: E402
from stage.drivers import AUDIO_SOURCES, TRIGGER_SOURCES, DriverRuntime, validate  # noqa: E402
from stage.midi import Inbox, MidiControl, MemoryBackend, Msg, identify  # noqa: E402


class Rig:
    """A player fed with made-up MIDI messages, a frame every 1/60 s."""

    def __init__(self, source="midi"):
        self.t, self.p = 100.0, pl.Player()
        self.p.use(source, self.t)
        self.sig = self.p.step(self.t)

    def msg(self, kind, ch=0, num=0, val=0, port="Some synth 0"):
        self.p.midi(Msg(port, kind, ch, num, val, self.t, (val,)))

    def run(self, s=1 / 60, fps=60):
        out = []
        for _ in range(max(1, round(s * fps))):
            self.t += 1 / fps
            self.sig = self.p.step(self.t)
            out.append(self.sig)
        return out

    def hit(self, note=60, vel=100, ch=0):
        self.msg("note_on", ch, note, vel)
        return self.run()[-1]


def test_every_signal_is_a_driver_source_and_idle_values_are_calm():
    assert set(pl.SIGNALS) <= set(AUDIO_SOURCES) and "play.hit" in TRIGGER_SOURCES and "play.pad8" in TRIGGER_SOURCES
    assert set(pl.IDLE) >= set(pl.SIGNALS)
    for k in pl.SIGNALS:
        assert 0.0 <= pl.IDLE[k] <= 1.0
    assert pl.IDLE["play.since"] == 1.0 and pl.IDLE["play.age1"] == 1.0 and pl.IDLE["play.bend"] == 0.5 and pl.IDLE["play.hit"] == 0.0


def test_with_no_source_nothing_is_worked_out():
    p = pl.Player()
    assert p.step(1.0) is pl.IDLE and p.step(2.0) is pl.IDLE
    p.midi(Msg("x", "note_on", 0, 60, 100, 2.0, (100,)))
    assert p.step(2.1) is pl.IDLE


def test_a_hit_says_how_hard_what_pitch_that_it_is_held_and_for_how_long_since():
    r = Rig()
    s = r.hit(60, 127)
    assert s["play.hit"] > 0.85 and s["play.hard"] == 1.0 and s["play.held"] == 1.0 and s["play.hit_n"] == 1
    assert s["play.pitch"] == pytest.approx((60 - pl.LOW_NOTE) / (pl.HIGH_NOTE - pl.LOW_NOTE)) and s["play.since"] < 0.02
    r.run(1.0)
    assert r.sig["play.hit"] < 0.02 and r.sig["play.held"] == 1.0 and r.sig["play.since"] == pytest.approx(1 / pl.SINCE_S, abs=0.02)
    r.msg("note_off", 0, 60)
    r.run()
    assert r.sig["play.held"] == 0.0 and r.sig["play.hard"] == 1.0
    assert r.hit(60, 20)["play.hard"] < 0.3


def test_the_time_a_message_arrived_counts_not_the_frame():
    r = Rig()
    r.p.midi(Msg("a", "note_on", 0, 60, 127, r.t - 0.1, (127,)))
    late = r.run()[-1]["play.hit"]
    assert late < Rig().hit(60, 127)["play.hit"] - 0.2


def test_mpe_is_one_instrument_each_note_on_its_own_channel():
    r = Rig()
    r.hit(60, 90, ch=1)
    r.hit(64, 90, ch=2)
    r.msg("note_off", 1, 60)
    r.run()
    assert r.sig["play.held"] == 1.0
    r.msg("pitchbend", 2, 0, 16383)
    r.msg("pitchbend", 5, 0, 0)                              # a channel that plays nothing does not steal the bend
    r.run()
    assert r.sig["play.bend"] > 0.9
    r.msg("note_off", 2, 64)
    r.run()
    assert r.sig["play.held"] == 0.0


def test_the_pitch_goes_back_to_the_note_that_is_still_held():
    r = Rig()
    a = r.hit(48)["play.pitch"]
    b = r.hit(72)["play.pitch"]
    assert b > a
    r.msg("note_off", 0, 72)
    r.run()
    assert r.sig["play.pitch"] == a


def test_stuck_notes_let_go():
    r = Rig()
    r.hit(60)
    r.run(pl.STUCK_S - 1)
    assert r.sig["play.held"] == 1.0
    r.run(2)
    assert r.sig["play.held"] == 0.0                         # the note-off never came
    r.hit(60)
    r.msg("polypress", 0, 60, 80)
    for _ in range(4):                                       # a long note that is still pressed about is not stuck
        r.run(pl.STUCK_S * 0.6)
        r.msg("polypress", 0, 60, 70 + _)
    r.run()
    assert r.sig["play.held"] == 1.0
    r.msg("cc", 0, 123, 0)                                   # all notes off, the MIDI standard's own
    r.run()
    assert r.sig["play.held"] == 0.0


def test_unplugging_lets_go_of_every_note():
    r = Rig()
    r.hit(60)
    r.p.release_all(r.t)
    r.run()
    assert r.sig["play.held"] == 0.0


def test_pads_are_learnt_in_the_order_they_are_first_hit():
    r = Rig()
    s = r.hit(50)
    assert s["play.pad1"] > 0.5 and s["play.pad2"] == 0.0 and s["play.pad"] == 0.0
    r.run(1)
    s = r.hit(47)
    assert s["play.pad2"] > 0.5 and s["play.pad1"] < 0.05 and s["play.pad"] == pytest.approx(1 / 7)
    r.run(1)
    assert r.hit(50)["play.pad1"] > 0.5
    for n in range(60, 66):
        r.hit(n)
    r.run(1)
    s = r.hit(99)                                            # a ninth note takes the place of the one not used for longest
    assert sum(s[f"play.pad{i}"] > 0.5 for i in range(1, 9)) == 1 and s["play.pad2"] > 0.5
    assert s["play.pad2_n"] == 2


def test_movement_is_learnt_from_what_moves_and_setup_messages_are_not_movement():
    r = Rig()
    for num in (0, 32, 101, 100, 6, 38, 7):                  # what instruments send when they are switched on
        r.msg("cc", 0, num, 5)
    r.run()
    assert r.p.packet(r.t)["moves"] == []
    r.msg("cc", 0, 7, 5)                                      # the same value again is not movement either
    for v in (10, 40, 90):
        r.msg("cc", 3, 33, v)
        r.run()
    for v in (90, 60):
        r.msg("cc", 3, 1, v)
        r.run()
    assert r.p.packet(r.t)["moves"] == ["CC 33", "CC 1"]
    assert r.sig["play.move1"] == pytest.approx(90 / 127, abs=0.05) and r.sig["play.move2"] == pytest.approx(60 / 127, abs=0.05)
    assert r.sig["play.move"] > 0.0
    r.run(3)
    assert r.sig["play.move"] < 0.05


def test_both_kinds_of_aftertouch_press():
    r = Rig()
    r.hit(60, 50, ch=2)
    r.msg("polypress", 2, 60, 127)
    r.run()
    assert r.sig["play.press"] == 1.0
    r.msg("polypress", 2, 60, 0)
    r.msg("chanpress", 2, 0, 64)
    r.run()
    assert r.sig["play.press"] == pytest.approx(0.5, abs=0.02)
    r.msg("note_off", 2, 60)
    r.run()
    assert r.sig["play.press"] == 0.0


def test_busyness_rises_with_fast_playing_and_falls_again():
    r = Rig()
    for _ in range(24):
        r.hit(60)
        r.run(0.1)
    busy = r.sig["play.busy"]
    r.run(6)
    assert busy > 0.6 and r.sig["play.busy"] < 0.05


def test_each_hit_starts_a_ring_of_its_own_and_running_rings_are_never_moved():
    r = Rig()
    r.hit(60, 127)
    r.run(0.5)
    first = r.sig["play.age1"]
    s = r.hit(80, 60)
    assert s["play.age2"] < 0.05 and s["play.age1"] > first and s["play.power1"] == 1.0 and s["play.power2"] < 0.9
    assert s["play.place2"] > s["play.place1"]
    ages = [r.run()[-1]["play.age1"] for _ in range(10)]
    assert ages == sorted(ages)


def test_fast_drumming_starts_at_most_five_rings_a_second_and_never_cuts_a_bright_one():
    r, starts, last = Rig(), 0, dict(pl.IDLE)
    for k in range(60 * 4):
        if k % 4 == 0:
            r.msg("note_on", 0, 60, 127)
        s = r.run()[-1]
        for i in range(1, pl.RINGS + 1):
            if s[f"play.age{i}"] < last[f"play.age{i}"]:
                starts += 1
                assert last[f"play.age{i}"] >= 0.6
        last = s
    assert 16 <= starts <= 21


@pytest.mark.parametrize("rate", [2, 3, 5, 8, 12, 15, 20, 30])
def test_the_light_rises_at_most_two_and_a_half_times_a_second_however_fast_somebody_drums(rate):
    r, y, last_t = Rig(), [], -9.0
    for k in range(60 * 10):
        if r.t - last_t >= 1 / rate:
            last_t = r.t
            r.msg("note_on", 0, 60 + k % 5, 40 + (k * 37) % 88)
        y.append(r.run()[-1]["play.light"])
    rises = sum(1 for a, b, c in zip(y, y[1:], y[2:]) if b <= a and c > b)
    assert rises <= 25 + 1
    assert max(y) > 0.4


def test_turn_moves_on_and_wraps_without_a_jump():
    r, prev = Rig(), 0.0
    for k in range(60 * 20):
        if k % 10 == 0:
            r.msg("note_on", 0, 60, 127)
        v = r.run()[-1]["play.turn"]
        assert ((v - prev) % 1.0) < 0.02
        prev = v


def test_a_trigger_driver_fires_on_every_hit_even_two_in_one_frame():
    d = DriverRuntime(validate(dict(kind="trigger", source="play.hit", decay_ms=100)))
    r = Rig()
    d.step(1 / 60, r.sig)
    r.hit()
    assert d.step(1 / 60, r.sig) == 1.0
    r.msg("note_on", 0, 61, 100)
    r.msg("note_on", 0, 62, 100)
    r.run()
    assert r.sig["play.hit_n"] == 3 and d.step(1 / 60, r.sig) == 1.0


def test_nothing_that_arrives_can_break_it():
    r = Rig()
    for m in (None, 5, Msg("x", "note_on", None, "a", None, float("nan"), ()), Msg("x", "cc", 0, None, None, None, None), Msg("x", "what", 0, 0, 0, r.t, (0,))):
        r.p.midi(m)
    s = r.run()[-1]
    assert all(math.isfinite(v) for v in s.values())
    assert r.p.step(float("nan")) and r.p.step(r.t - 50)


# ---------------------------------------------------------------- the MIDI layer under it
def test_aftertouch_comes_through_the_inbox_as_one_value_per_control():
    box = Inbox()
    for v in range(100):
        assert box.push("p", "chanpress", 1, 0, v, 1.0) and box.push("p", "polypress", 1, 60, v, 1.0)
    got = {m.kind: m for m in box.drain()}
    assert got["chanpress"].val == 99 and got["polypress"].num == 60


def test_the_real_back_end_hands_on_aftertouch():
    import types

    from stage.midi import MidoBackend
    N = types.SimpleNamespace
    assert MidoBackend._convert(N(type="aftertouch", channel=3, value=9)) == ("chanpress", 3, 0, 9)
    assert MidoBackend._convert(N(type="polytouch", channel=3, note=61, value=9)) == ("polypress", 3, 61, 9)


def test_an_instrument_never_launches_clips_by_itself():
    assert identify("Orba 2 0").id == "instrument" and identify("Artiphon Orba MIDI 1").id == "instrument"
    assert identify("Orba 2 0").bindings == ()


def test_the_port_that_is_played_loses_its_default_jobs_but_not_the_persons_own(tmp_path):
    be, sent, seen = MemoryBackend(), [], []
    be.add_port("Pad thing 0")
    ctl = MidiControl(tmp_path, backend=be, now=lambda: 1.0, threaded=False, persist=False)
    ctl.host = None
    hits = lambda n: [b["target"] for b in ctl._matches("Pad thing 0", "note", 0, n)]      # noqa: E731
    ctl.frame(sent.append, 1.0)
    assert hits(36) == ["grid_pad:0"]
    ctl.tap, ctl.played = seen.append, lambda name: name.startswith("Pad thing")
    assert hits(36) == []
    ctl.store.add_binding("pad thing", dict(type="note", ch="any", num=36, target="go"))
    assert hits(36) == ["go"]
    be.emit("Pad thing 0", "note_on", 0, 40, 100)
    be.emit("Pad thing 0", "chanpress", 0, 0, 50)
    ctl.frame(sent.append, 1.1)
    assert [m.kind for m in seen] == ["note_on", "chanpress"] and sent == []
