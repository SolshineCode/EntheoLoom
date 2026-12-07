"""Tests for stage.clock: beat clock, tap / resync / nudge, boundaries, MIDI clock and Link following."""
import math
import random
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from stage.clock import Clock, ClockState, LinkBridge, MidiClock  # noqa: E402


class FakeTime:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


class TClock(Clock):
    """Test clock: every gesture is flushed with update(0.0), as a single-threaded caller would see it."""

    def _flush(self):
        self.update(0.0)

    def set_bpm(self, bpm):
        super().set_bpm(bpm)
        self._flush()

    def half(self):
        super().half()
        self._flush()

    def double(self):
        super().double()
        self._flush()

    def tap(self, now=None):
        super().tap(now)
        self._flush()

    def resync(self):
        super().resync()
        self._flush()

    def nudge(self, rate):
        super().nudge(rate)
        self._flush()


def make(bpm=120.0, **kw):
    ft = FakeTime()
    ck = TClock(bpm=bpm, now=ft, **kw)
    ck._ft = ft
    return ck, ft


def adv(ck, dt):
    """Move the fake monotonic clock by dt and run one frame. Beat time follows now(), not dt."""
    ck._ft.t += dt
    return ck.update(dt)


def go(ck, beats):
    """Advance exactly `beats` beats in steps under the 1 s dt limit."""
    secs = beats * 60.0 / ck.bpm
    while secs > 0.5:
        adv(ck, 0.5)
        secs -= 0.5
    return adv(ck, secs)


def run(ck, ft, seconds, step=1 / 60):
    n = int(round(seconds / step))
    st = None
    for _ in range(n):
        ft.t += step
        st = ck.update(step)
    return st


# ------------------------------------------------------------------ state and advance


def test_state_fields_and_as_dict():
    ck, _ = make()
    st = adv(ck, 0.0)
    assert isinstance(st, ClockState)
    d = st.as_dict()
    for k in ("bpm", "beat", "beat_phase", "bar_phase", "phrase_phase", "source", "epoch",
              "beats_per_bar", "phrase_beats"):
        assert k in d
    assert d["source"] == "internal" and d["bpm"] == 120.0 and d["epoch"] == 0
    with pytest.raises(AttributeError):
        st.bpm = 3.0                                   # frozen


@pytest.mark.parametrize("bpm", [60.0, 90.0, 120.0, 174.0, 20.0, 300.0])
def test_beat_advance_and_phases(bpm):
    ck, ft = make(bpm)
    st = run(ck, ft, 2.0)
    exp = 2.0 * bpm / 60.0
    assert st.beat == pytest.approx(exp, abs=1e-6)
    def circ(a, b):                                    # phases are circular: 0.9999999 and 0.0 are the same place
        return min(abs(a - b), 1 - abs(a - b))
    assert circ(st.beat_phase, exp % 1.0) < 1e-6
    assert circ(st.bar_phase, (exp % 4) / 4) < 1e-6
    assert circ(st.phrase_phase, (exp % 16) / 16) < 1e-6
    assert all(0.0 <= p < 1.0 for p in (st.beat_phase, st.bar_phase, st.phrase_phase))


def test_phases_wrap_across_bar_and_phrase():
    ck, ft = make(120.0)
    st = None
    for _ in range(18):
        st = adv(ck, 0.5)                            # 18 beats total
    assert st.beat == pytest.approx(18.0)
    assert st.bar_phase == pytest.approx(0.5)          # 18 mod 4 = 2
    assert st.phrase_phase == pytest.approx(2 / 16)


def test_custom_bar_and_phrase_lengths():
    ck, _ = make(120.0, beats_per_bar=3, bars_per_phrase=2)
    adv(ck, 1.0)                                      # 2 beats
    st = adv(ck, 1.0)                                 # 4 beats
    assert st.bar_phase == pytest.approx(1 / 3)
    assert st.phrase_phase == pytest.approx(4 / 6)
    assert ck.next_boundary("phrase") == 6.0
    assert ck.next_boundary("4bars") == 12.0
    with pytest.raises(ValueError):
        Clock(beats_per_bar=0)
    with pytest.raises(ValueError):
        Clock(bars_per_phrase=0)


def test_beat_is_monotonic_without_resync():
    ck, _ = make(133.0)
    last = -1.0
    for i in range(2000):
        st = adv(ck, 1 / 60)
        assert st.beat >= last
        last = st.beat


# ------------------------------------------------------------------ bpm setters


def test_set_bpm_clamps_and_half_double():
    ck, _ = make(120.0)
    ck.set_bpm(5)
    assert ck.bpm == 20.0
    ck.set_bpm(1000)
    assert ck.bpm == 500.0
    ck.set_bpm(128.0)
    ck.half()
    assert ck.bpm == 64.0
    ck.double()
    ck.double()
    assert ck.bpm == 256.0
    ck.double()
    assert ck.bpm == 500.0                              # clamped
    ck.set_bpm(30.0)
    ck.half()
    assert ck.bpm == 20.0


def test_bad_bpm_inputs_are_ignored():
    ck, _ = make(128.0)
    for bad in (float("nan"), float("inf"), -float("inf"), "fast", None, [1], True):
        ck.set_bpm(bad)
        assert ck.bpm == 128.0
    assert Clock(bpm=float("nan")).bpm == 120.0        # constructor falls back to the default
    assert Clock(bpm="x").bpm == 120.0
    assert Clock(bpm=1000).bpm == 500.0


# ------------------------------------------------------------------ dt hygiene


def test_bad_dt_does_not_advance():
    ck, _ = make(120.0)
    adv(ck, 0.5)
    b = ck.beat
    for bad in (-0.1, float("nan"), float("inf"), "x", None, 10.0, 1.0001):
        st = ck.update(bad)
        assert st.beat == b, bad
    st = adv(ck, 1.0)                                 # exactly the limit still counts
    assert st.beat == pytest.approx(b + 2.0)


def test_dt_no_longer_advances_the_beat_wall_time_does():
    ck, ft = make(120.0)
    st = ck.update(10.0)                                # dt claims 10 s but now() did not move
    assert st.beat == 0.0
    ft.t += 10.0                                        # now() moved 10 s: that is 20 beats, however dt is reported
    assert ck.update(0.016).beat == pytest.approx(20.0)


# ------------------------------------------------------------------ tap


def tap_series(ck, bpm, n, t0=0.0, jitter=0.0, seed=1):
    rnd = random.Random(seed)
    iv = 60.0 / bpm
    for i in range(n):
        ck.tap(now=t0 + i * iv + rnd.uniform(-jitter, jitter))


def test_tap_converges_on_128_with_jitter():
    ck, _ = make(100.0)
    tap_series(ck, 128.0, 5, t0=10.0, jitter=0.005)
    assert ck.bpm == pytest.approx(128.0, abs=1.0)


def test_tap_exact_intervals():
    ck, _ = make(100.0)
    tap_series(ck, 140.0, 4, t0=5.0)
    assert ck.bpm == pytest.approx(140.0, abs=1e-6)


def test_single_stray_tap_changes_nothing():
    ck, ft = make(120.0)
    adv(ck, 0.3)
    b = ck.beat
    ck.tap(now=50.0)
    assert ck.bpm == 120.0
    assert ck.beat == b                                # a lone tap does not touch the phase either
    ck.tap(now=60.0)                                   # 10 s later: a new run, still a single tap
    assert ck.bpm == 120.0


def test_new_tap_run_after_pause():
    ck, _ = make(100.0)
    tap_series(ck, 120.0, 4, t0=0.0)
    assert ck.bpm == pytest.approx(120.0)
    ck.tap(now=20.0)                                   # gap over 2 s: starts a new run, tempo untouched
    assert ck.bpm == pytest.approx(120.0)
    ck.tap(now=20.0 + 60.0 / 90.0)
    assert ck.bpm == pytest.approx(90.0)               # only the new run counts


def test_tap_uses_at_most_last_8_taps():
    ck, _ = make(100.0)
    # 8 slow taps then 8 fast taps: the slow ones must have dropped out
    t = 0.0
    for _ in range(8):
        ck.tap(now=t)
        t += 60.0 / 80.0
    for _ in range(8):
        ck.tap(now=t)
        t += 60.0 / 150.0
    assert ck.bpm == pytest.approx(150.0, abs=0.5)


def test_tap_rejects_out_of_range_and_bounces():
    ck, _ = make(120.0)
    ck.tap(now=0.0)
    ck.tap(now=0.05)                                   # 1200 BPM: a double trigger, ignored
    assert ck.bpm == 120.0
    ck.tap(now=0.5)                                    # a good 0.5 s after the first tap: 120 BPM
    assert ck.bpm == pytest.approx(120.0)
    ck.tap(now=float("nan"))
    ck.tap(now="x")
    assert ck.bpm == pytest.approx(120.0)
    ck2, _ = make(120.0)
    ck2.tap(now=0.0)
    ck2.tap(now=1.9)                                   # 31.6 BPM: in range, accepted
    assert ck2.bpm == pytest.approx(60.0 / 1.9)


def test_tap_snaps_forward_and_glides_instead_of_going_back():
    ck, ft = make(120.0)
    ck.tap(now=999.95)                                 # first tap of a run: recorded only
    adv(ck, 0.45)                                      # beat 0.9
    ck.tap()                                           # 0.5 s later: still 120 BPM, nearest whole beat is ahead
    assert ck.beat == 1.0 and ck.epoch == 0            # snapped forward, no discontinuity to announce
    ck.nudge(0.4)
    adv(ck, 0.5)                                       # beat 2.4
    ck.nudge(0)
    assert ck.beat == pytest.approx(2.4)
    ck.tap()                                           # nearest whole beat (2.0) is behind
    assert ck.beat >= 2.4 - 1e-9 and ck.epoch == 0     # never backwards
    last = ck.beat
    for _ in range(30):                                # 0.5 s = one beat
        st = adv(ck, 1 / 60)
        assert st.beat >= last
        last = st.beat
    assert st.beat == pytest.approx(3.0, abs=1e-6)     # the 0.4 gap closed over that one beat
    assert adv(ck, 0.5).beat == pytest.approx(4.0, abs=1e-6)
    assert ck.epoch == 0


def test_tap_default_time_source_is_injected_now():
    ck, ft = make(100.0)
    ck.tap()
    ft.t += 0.5
    ck.tap()
    assert ck.bpm == pytest.approx(120.0)


# ------------------------------------------------------------------ resync


def test_resync_resets_phase_keeps_tempo_and_bumps_epoch():
    ck, ft = make(127.0)
    run(ck, ft, 3.3)
    assert ck.epoch == 0
    ck.resync()
    st = adv(ck, 0.0)
    assert st.beat == 0.0 and st.beat_phase == 0.0 and st.bar_phase == 0.0 and st.phrase_phase == 0.0
    assert st.bpm == 127.0 and st.epoch == 1 and ck.epoch == 1
    ck.resync()
    assert ck.epoch == 2
    st = adv(ck, 60.0 / 127.0)                        # one beat later
    assert st.beat == pytest.approx(1.0)
    assert st.bar_phase == pytest.approx(0.25)


def test_resync_makes_boundaries_count_from_zero():
    ck, _ = make(120.0)
    adv(ck, 0.9)                                      # 1.8 beats
    ck.resync()
    assert ck.beats_until("phrase") == 16.0
    assert ck.next_boundary("bar") == 4.0


# ------------------------------------------------------------------ nudge


def test_nudge_slides_phase_but_not_reported_bpm():
    ck, ft = make(120.0)
    ref, rft = make(120.0)
    ck.nudge(0.05)
    st = run(ck, ft, 4.0)
    sr = run(ref, rft, 4.0)
    assert st.bpm == 120.0 and ck.bpm == 120.0
    assert st.beat == pytest.approx(sr.beat * 1.05, rel=1e-6)
    ck.nudge(0)
    b = ck.beat
    st = run(ck, ft, 1.0)
    assert st.beat - b == pytest.approx(2.0, abs=1e-6)  # back to nominal speed
    assert st.bpm == 120.0


def test_nudge_negative_and_clamped():
    ck, _ = make(120.0)
    ck.nudge(-0.1)
    st = adv(ck, 1.0)
    assert st.beat == pytest.approx(1.8)
    ck.nudge(50.0)                                      # clamped to +0.5
    b = ck.beat
    adv(ck, 1.0)
    assert ck.beat - b == pytest.approx(3.0)
    ck.nudge(float("nan"))                              # ignored input restores nominal
    b = ck.beat
    adv(ck, 1.0)
    assert ck.beat - b == pytest.approx(2.0)
    ck.nudge("x")
    assert ck.nudge_rate == 0.0


def test_nudge_affects_seconds_until():
    ck, _ = make(120.0)
    a = ck.seconds_until("beat")
    ck.nudge(0.25)
    assert ck.seconds_until("beat") == pytest.approx(a / 1.25)


# ------------------------------------------------------------------ boundaries


UNITS = {"beat": 1.0, "bar": 4.0, "4bars": 16.0, "phrase": 16.0}


@pytest.mark.parametrize("unit", list(UNITS))
def test_boundary_maths_for_every_unit(unit):
    L = UNITS[unit]
    ck, _ = make(120.0)
    # the start is an exact boundary: the full unit length
    assert ck.beats_until(unit) == L
    assert ck.next_boundary(unit) == L
    # just before the first boundary (1 ms of beat early)
    ck2, _ = make(120.0)
    go(ck2, L - 0.001)
    assert ck2.beats_until(unit) == pytest.approx(0.001, abs=1e-6)
    assert ck2.next_boundary(unit) == L
    # exactly on it
    go(ck2, 0.001)
    assert ck2.beats_until(unit) == pytest.approx(L, abs=1e-9)
    assert ck2.next_boundary(unit) == 2 * L
    # just after it
    go(ck2, 0.001)
    assert ck2.beats_until(unit) == pytest.approx(L - 0.001, abs=1e-6)
    assert ck2.next_boundary(unit) == 2 * L


def test_boundary_epsilon_rule():
    # CHANGED RULE: a boundary counts as passed only when beat >= boundary - 1e-9. A launch armed a hair
    # before the bar (3.9999995) still fires on that bar instead of skipping to the next one.
    ck, _ = make(120.0)
    go(ck, 4.0 - 5e-7)
    assert ck.next_boundary("bar") == 4.0
    assert ck.beats_until("bar") == pytest.approx(5e-7, abs=1e-8)
    ckb, _ = make(120.0)
    go(ckb, 4.0 - 5e-10)                     # inside 1e-9: counts as on it
    assert ckb.next_boundary("bar") == 8.0
    ck2, _ = make(120.0)
    go(ck2, 4.0 - 5e-5)                      # 50 microbeats short: still ahead of the bar
    assert ck2.beats_until("bar") == pytest.approx(5e-5, abs=1e-7)
    ck3, _ = make(120.0)
    go(ck3, 4.0 + 5e-7)                      # just after the bar: the next one is 8
    assert ck3.next_boundary("bar") == 8.0


def test_boundary_survives_float_noise_after_many_steps():
    ck, _ = make(120.0)
    for _ in range(480):                                # 8 s at 60 fps = exactly 16 beats, with rounding noise
        adv(ck, 1 / 60)
    assert ck.beats_until("phrase") == pytest.approx(16.0, abs=1e-6)
    assert ck.next_boundary("phrase") == pytest.approx(32.0, abs=1e-6)


def test_seconds_until():
    ck, _ = make(120.0)
    assert ck.seconds_until("bar") == pytest.approx(2.0)
    adv(ck, 0.75)                                     # 1.5 beats
    assert ck.seconds_until("beat") == pytest.approx(0.25)
    assert ck.seconds_until("phrase") == pytest.approx((16 - 1.5) * 0.5)
    ck.set_bpm(60.0)
    assert ck.seconds_until("bar") == pytest.approx(2.5)


def test_unknown_unit_raises():
    ck, _ = make()
    for f in (ck.next_boundary, ck.beats_until, ck.seconds_until):
        for bad in ("bars", "", "Beat", None, 4):
            with pytest.raises(ValueError):
                f(bad)


# ------------------------------------------------------------------ long run precision


def test_five_hours_at_60fps_matches_exact_beat():
    bpm, dt = 127.3, 1 / 60
    ck, _ = make(bpm)
    n = 5 * 3600 * 60
    upd = ck.update
    ft = ck._ft
    for _ in range(n):
        ft.t += dt
        upd(dt)
    exact = n * dt * bpm / 60.0
    assert ck.beat == pytest.approx(exact, rel=1e-6)
    st = adv(ck, 0.0)
    assert 0.0 <= st.phrase_phase < 1.0 and 0.0 <= st.beat_phase < 1.0
    assert ck.beats_until("beat") <= 1.0
    # the phase is as good as the beat: within 1e-6 beats of the exact value
    assert abs(st.beat - exact) < 1e-6 * max(1.0, exact)


# ------------------------------------------------------------------ determinism


def test_same_inputs_same_states():
    def script():
        ck, ft = make(121.0)
        out = []
        rnd = random.Random(7)
        for i in range(600):
            dt = rnd.uniform(0.005, 0.03)
            ft.t += dt
            if i == 100:
                ck.tap(now=1.0)
                ck.tap(now=1.5)
            if i == 200:
                ck.nudge(0.03)
            if i == 300:
                ck.resync()
            if i == 400:
                ck.nudge(0)
                ck.double()
            out.append(ck.update(dt))
        return out
    assert script() == script()


# ------------------------------------------------------------------ MidiClock (ported from control.py tests)


def test_midiclock_tempo_from_even_ticks():
    mc = MidiClock()
    iv = 60.0 / 140.0 / 24
    for k in range(40):
        mc.tick(k * iv)
    assert mc.tempo() == pytest.approx(140.0, abs=0.01)
    assert mc.running


def test_midiclock_tempo_survives_bunched_ticks():
    mc = MidiClock()
    iv = 60.0 / 120.0 / 24
    t = 0.0
    for k in range(24 * 6):                            # the driver delivers ticks 5 at a time
        t += iv
        if k % 5 == 4:
            for _ in range(5):
                mc.tick(t)
    assert mc.tempo() == pytest.approx(120.0, rel=0.015)


def test_midiclock_needs_seven_ticks_and_gap_relearns():
    mc = MidiClock()
    assert mc.tempo() is None
    iv = 60.0 / 100.0 / 24
    for k in range(6):
        mc.tick(k * iv)
    assert mc.tempo() is None
    t = 10.0
    for k in range(30):                                # after a long gap the old window is dropped
        mc.tick(t + k * iv / 2)                        # now 200 BPM
    assert mc.tempo() == pytest.approx(200.0, abs=0.5)


def test_midiclock_start_stop_songpos():
    mc = MidiClock()
    mc.start()
    assert mc.running and mc.ticks == 0 and mc.jump
    mc.tick(0.0)                                       # the first tick after Start is the downbeat itself
    assert mc.ticks == 0
    for k in range(1, 25):
        mc.tick(k * 0.02)
    assert mc.ticks == 24
    mc.stop()
    assert not mc.running
    mc.tick(1.0)
    assert mc.ticks == 24                              # stopped: ticks do not count
    mc.cont()
    assert mc.running
    mc.songpos(32)                                     # 32 sixteenths = beat 8
    assert mc.ticks == 32 * 6 and mc.jump
    mc.reset()
    assert mc.tempo() is None and mc.ticks == 0


def test_midiclock_active_needs_recent_ticks():
    mc = MidiClock()
    iv = 0.02
    for k in range(30):
        mc.tick(k * iv)
    last = 29 * iv
    assert mc.active(last + 0.5)
    assert not mc.active(last + 1.5)
    assert not MidiClock().active(0.0)


# ------------------------------------------------------------------ following MIDI clock


def feed_midi(ck, mc, ft, bpm, n, jitter=0.0, rnd=None):
    iv = 60.0 / bpm / 24
    st = None
    for _ in range(n):
        j = rnd.uniform(-jitter, jitter) if rnd else 0.0
        mc.tick(ft.t + j)
        ft.t += iv
        st = ck.update(iv)
    return st


def test_follows_midi_tempo_and_phase_then_hands_back():
    ck, ft = make(124.0)
    mc = MidiClock()
    ck.attach_midi(mc)
    assert adv(ck, 0.0).source == "internal"
    mc.start()
    st = feed_midi(ck, mc, ft, 140.0, 24 * 4 + 1)
    assert st.source == "midi"
    assert st.bpm == pytest.approx(140.0, abs=0.01)
    assert st.beat == pytest.approx(4.0 + 1 / 24, abs=0.05)
    # song position jump to beat 8
    mc.songpos(32)
    mc.tick(ft.t)
    ft.t += 0.001
    st = ck.update(0.001)
    assert st.beat == pytest.approx(8.0, abs=0.1)
    # clock goes silent: internal clock carries on from the same beat at the last tempo
    b0 = st.beat
    st = run(ck, ft, 2.0)
    assert st.source == "internal"
    assert st.bpm == pytest.approx(140.0, abs=0.01)
    assert st.beat > b0 + 2.0
    assert st.beat == pytest.approx(b0 + 2.0 * 140.0 / 60.0, abs=0.7)   # about a second of it was still followed


def test_follows_174_bpm_with_jittered_arrival():
    ck, ft = make(120.0)
    mc = MidiClock()
    ck.attach_midi(mc)
    mc.start()
    rnd = random.Random(3)
    st = feed_midi(ck, mc, ft, 174.0, 24 * 8, jitter=0.0015, rnd=rnd)
    assert st.source == "midi"
    assert st.bpm == pytest.approx(174.0, abs=1.0)
    # phase stays locked to the tick count to within a fraction of a beat
    exp = (24 * 8 - 1) / 24.0
    assert abs(st.beat - exp) < 0.15
    # beat never ran backwards while locked
    last = st.beat
    for _ in range(100):
        st = feed_midi(ck, mc, ft, 174.0, 1, jitter=0.0015, rnd=rnd)
        assert st.beat >= last
        last = st.beat


def test_midi_stop_goes_internal_keeps_beat_and_tempo_and_restart_resnaps():
    ck, ft = make(120.0)
    mc = MidiClock()
    ck.attach_midi(mc)
    mc.start()
    st = feed_midi(ck, mc, ft, 174.0, 24 * 2 + 1)
    assert st.source == "midi"
    b = st.beat
    mc.stop()
    mc.tick(ft.t)
    st = adv(ck, 0.5)
    assert st.source == "internal"
    assert st.bpm == pytest.approx(174.0, abs=0.1)
    assert st.beat == pytest.approx(b + 0.5 * 174.0 / 60.0, abs=1e-6)
    e = st.epoch
    mc.start()                                         # Start again: the beat snaps back to the midi downbeat
    st = feed_midi(ck, mc, ft, 174.0, 9)
    assert st.source == "midi" and st.beat < 1.0
    assert st.epoch > e


def test_midi_detach_by_attach_none_and_resync_under_midi():
    ck, ft = make(120.0)
    mc = MidiClock()
    ck.attach_midi(mc)
    mc.start()
    feed_midi(ck, mc, ft, 130.0, 24 * 3)
    ck.resync()
    st = adv(ck, 0.0)
    assert st.beat == 0.0 and st.source == "midi"
    st = feed_midi(ck, mc, ft, 130.0, 24)              # a beat later the clock is at beat ~1, not pulled back to ~4
    assert st.beat == pytest.approx(1.0, abs=0.15)
    ck.attach_midi(None)
    st = adv(ck, 0.01)
    assert st.source == "internal"


def test_midi_tapping_does_not_change_tempo_under_midi():
    ck, ft = make(120.0)
    mc = MidiClock()
    ck.attach_midi(mc)
    mc.start()
    feed_midi(ck, mc, ft, 150.0, 24 * 2)
    ck.tap(now=0.0)
    ck.tap(now=1.0)
    st = adv(ck, 0.0)
    assert st.bpm == pytest.approx(150.0, abs=0.01)


# ------------------------------------------------------------------ Link


class FakeLink:
    def __init__(self, bpm):
        self.tempo, self.beat, self.enabled, self.quantum = bpm, 3.25, False, 4
        self.forced = []

    def force_beat(self, b):
        self.forced.append(b)
        self.beat = b


def wait_for(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_link_bridge_without_aalink_is_unavailable_not_an_error():
    import importlib.util
    b = LinkBridge(120.0)
    if importlib.util.find_spec("aalink") is None:
        assert b.available is False
        b.request(True)
        assert b.error == "" and b.read() is None
    b.close()


def test_link_bridge_failing_factory_reports_error_and_stays_internal():
    b = LinkBridge(120.0, factory=lambda bpm: 1 / 0)
    ck, ft = make(120.0)
    ck.attach_link(b)
    for _ in range(20):
        st = adv(ck, 1 / 60)
        time.sleep(0.005)
    assert st.source == "internal"
    assert wait_for(lambda: "ZeroDivisionError" in b.error)
    b.close()


def test_link_following_and_bad_readings():
    made = []
    b = LinkBridge(120.0, factory=lambda bpm: (made.append(bpm), FakeLink(bpm))[1])
    ck, ft = make(120.0)
    ck.attach_link(b)
    assert wait_for(lambda: (adv(ck, 1 / 60), ck.source == "link")[1])
    st = adv(ck, 0.0)
    assert st.beat == pytest.approx(3.25) and st.bpm == 120.0
    link = b.link
    for bad in (float("nan"), float("inf"), "x", None):
        link.beat = bad
        st = adv(ck, 1 / 60)
        assert st.source == "internal" and math.isfinite(st.beat)
    link.beat, link.tempo = 8.0, 128.0
    st = adv(ck, 1 / 60)
    assert st.source == "link" and st.bpm == 128.0 and st.beat == pytest.approx(8.0, abs=0.01)
    # a jump over half a beat snaps
    link.beat = 20.0
    st = adv(ck, 1 / 60)
    assert st.beat == pytest.approx(20.0, abs=0.01)
    # tempo writes and resync go through to Link
    ck.set_bpm(140.0)
    assert wait_for(lambda: link.tempo == 140.0)
    ck.resync()
    assert wait_for(lambda: link.forced == [0.0])
    assert len(made) == 1
    b.close()


def test_midi_wins_over_link_when_both_active():
    b = LinkBridge(120.0, factory=FakeLink)
    ck, ft = make(120.0)
    mc = MidiClock()
    ck.attach_link(b)
    assert wait_for(lambda: (adv(ck, 1 / 60), ck.source == "link")[1])
    ck.attach_midi(mc)
    mc.start()
    feed_midi(ck, mc, ft, 100.0, 24 * 2)
    assert ck.source == "midi"
    b.close()


# ------------------------------------------------------------------ review round: A to F


class FlakyBridge:
    """Link bridge stand-in: read() answers from a script, then None (or raises)."""
    def __init__(self, reads, raises=False):
        self.reads, self.raises, self.calls = list(reads), raises, 0
        self.tempo_calls, self.beat_calls = [], []

    def request(self, on, bpm=None):
        pass

    def read(self):
        self.calls += 1
        if self.raises:
            raise RuntimeError("aalink exploded")
        return self.reads.pop(0) if self.reads else None

    def set_tempo(self, bpm):
        self.tempo_calls.append(bpm)
        if self.raises:
            raise RuntimeError("set_tempo")

    def force_beat(self, beat):
        self.beat_calls.append(beat)
        if self.raises:
            raise RuntimeError("force_beat")


def test_A_link_read_once_per_update_and_second_none_cannot_raise():
    b = FlakyBridge([(128.0, 4.0)])
    ck, ft = make(120.0)
    ck.attach_link(b)
    st = adv(ck, 1 / 60)                               # the one read in this frame is good
    assert st.source == "link" and b.calls == 1
    st = adv(ck, 1 / 60)                               # the source now answers None: degrade, do not raise
    assert st.source == "internal" and math.isfinite(st.beat)


def test_A_raising_external_sources_degrade_to_internal():
    b = FlakyBridge([], raises=True)
    ck, ft = make(120.0)
    ck.attach_link(b)
    for _ in range(5):
        st = adv(ck, 0.1)
    assert st.source == "internal" and st.beat == pytest.approx(1.0)
    ck.set_bpm(130.0)
    ck.resync()                                        # gestures reaching a broken bridge must not raise either
    adv(ck, 0.1)

    class BadMidi:
        running, last_t, jump = True, 0.0, False

        def active(self, now):
            return True

        def tempo(self):
            raise ValueError("tempo")

        def position(self, now):
            raise ValueError("position")

    ck2, ft2 = make(120.0)
    ck2.attach_midi(BadMidi())
    st = adv(ck2, 0.5)
    assert st.source == "internal" and st.beat == pytest.approx(1.0)

    class NanMidi(BadMidi):
        def tempo(self):
            return float("nan")

        def position(self, now):
            return float("nan")

    ck3, _ = make(120.0)
    ck3.attach_midi(NanMidi())
    assert adv(ck3, 0.5).source == "internal"


def test_A_attach_link_with_failing_request_does_not_raise():
    class Boom(FlakyBridge):
        def request(self, on, bpm=None):
            raise RuntimeError("request")

    ck, _ = make()
    ck.attach_link(Boom([]))
    ck.attach_link(None)
    assert adv(ck, 0.1).source == "internal"


def test_B_beat_follows_wall_time_across_a_1_2_second_stall():
    ck, ft = make(120.0)
    t0 = ft.t
    run(ck, ft, 1.0)
    ft.t += 1.2
    st = ck.update(1.2)
    assert st.beat == pytest.approx((ft.t - t0) * 2.0, abs=1e-9)
    assert st.beat == pytest.approx(4.4, abs=0.05)


def test_B_beat_follows_wall_time_across_a_30_second_stall():
    ck, ft = make(97.0)
    t0 = ft.t
    run(ck, ft, 2.0)
    ft.t += 30.0
    st = ck.update(30.0)
    assert st.beat == pytest.approx((ft.t - t0) * 97.0 / 60.0, abs=1e-9)
    st = run(ck, ft, 1.0)
    assert st.beat == pytest.approx((ft.t - t0) * 97.0 / 60.0, abs=1e-6)


def test_B_time_going_backwards_advances_nothing_and_does_not_raise():
    ck, ft = make(120.0)
    run(ck, ft, 1.0)
    b = ck.beat
    ft.t -= 5.0
    st = ck.update(0.016)
    assert st.beat == b
    st = ck.update(0.016)
    assert st.beat == b
    ft.t += 0.5                                         # time resumes from the new (earlier) reading
    assert ck.update(0.5).beat == pytest.approx(b + 1.0)


def test_B_tempo_nudge_changes_keep_the_anchor_exact():
    ck, ft = make(120.0)
    t0 = ft.t
    ft.t += 1.0
    ck.set_bpm(60.0)                                    # 2 beats so far, then 1 beat per second
    ft.t += 2.0
    st = ck.update(0.0)
    assert st.beat == pytest.approx(2.0 + 2.0)
    ck.nudge(0.5)
    ft.t += 2.0
    assert ck.update(0.0).beat == pytest.approx(4.0 + 3.0)


def test_B_garbage_now_does_not_raise():
    vals = iter([1000.0, 1000.5, None, "x", float("nan"), 1001.0])
    ck = Clock(120.0, now=lambda: next(vals))
    for _ in range(5):
        st = ck.update(0.1)
    assert math.isfinite(st.beat)


def test_C_tap_never_moves_beat_backwards_over_random_tap_sequences():
    for seed in range(8):
        rnd = random.Random(seed)
        ck, ft = make(rnd.uniform(70, 170))
        last, nxt = -1.0, ft.t + rnd.uniform(0.1, 0.5)
        for _ in range(900):
            ft.t += 1 / 60
            if ft.t >= nxt:
                ck.tap()
                nxt = ft.t + rnd.uniform(0.25, 0.9)
            if rnd.random() < 0.01:
                ck.nudge(rnd.uniform(-0.3, 0.3))
            st = ck.update(1 / 60)
            assert st.beat >= last - 1e-12, (seed, st.beat, last)
            assert st.epoch == 0
            last = st.beat


def test_C_epoch_changes_only_on_real_discontinuities():
    ck, ft = make(120.0)
    ck.tap()
    adv(ck, 0.5)
    ck.tap()
    assert ck.epoch == 0
    ck.resync()
    assert ck.epoch == 1


def test_D_gestures_queue_until_update_and_use_their_own_timestamps():
    ft = FakeTime()
    ck = Clock(120.0, now=ft)
    t0 = ft.t
    ck.set_bpm(240.0)                                   # called at t0, applied by update
    assert ck.bpm == 120.0
    ft.t = t0 + 0.5
    ck.set_bpm(60.0)
    ft.t = t0 + 1.5
    st = ck.update(1.5)
    # 0.5 s at 240 = 2 beats, then 1.0 s at 60 = 1 beat
    assert st.beat == pytest.approx(3.0)
    assert st.bpm == 60.0 and ck.bpm == 60.0


def test_D_a_tap_is_placed_when_it_happened_not_at_the_next_frame():
    ft = FakeTime()
    ck = Clock(120.0, now=ft)
    t0 = ft.t
    ck.tap()
    ft.t = t0 + 0.5
    ck.tap()                                            # beat is exactly 1.0 right now
    ft.t = t0 + 0.75
    st = ck.update(0.75)                                # placed at the frame it would round 1.5 up to 2.0
    assert st.bpm == pytest.approx(120.0)
    assert st.beat == pytest.approx(1.5)


def test_D_properties_are_a_consistent_snapshot_of_the_last_state():
    ft = FakeTime()
    ck = Clock(120.0, now=ft)
    ft.t += 1.0
    st = ck.update(1.0)
    ft.t += 1.0                                         # time moves on, no update yet
    assert ck.beat == st.beat and ck.bpm == st.bpm and ck.epoch == st.epoch and ck.source == st.source


def test_D_concurrent_gestures_while_updating():
    ck = Clock(120.0)                                   # real time.monotonic
    errors, stop = [], threading.Event()

    def hammer(seed):
        rnd = random.Random(seed)
        try:
            while not stop.is_set():
                k = rnd.random()
                if k < 0.4:
                    ck.tap()
                elif k < 0.6:
                    ck.nudge(rnd.uniform(-0.2, 0.2))
                elif k < 0.7:
                    ck.set_bpm(rnd.uniform(60, 180))
                elif k < 0.75:
                    ck.resync()
                elif k < 0.8:
                    ck.half()
                elif k < 0.85:
                    ck.double()
                else:
                    ck.tap(now=float("nan"))
                _ = (ck.bpm, ck.beat, ck.epoch, ck.source, ck.nudge_rate)
                time.sleep(0.0005)
        except Exception as ex:                          # pragma: no cover
            errors.append(ex)

    def render():
        last_beat, last_epoch = -1.0, 0
        end = time.monotonic() + 1.0
        try:
            while time.monotonic() < end:
                st = ck.update(1 / 60)
                if st.epoch == last_epoch:
                    assert st.beat >= last_beat - 1e-9, (st.beat, last_beat)
                last_beat, last_epoch = st.beat, st.epoch
                time.sleep(0.002)
        except Exception as ex:
            errors.append(ex)

    ths = [threading.Thread(target=hammer, args=(i,)) for i in (1, 2)]
    r = threading.Thread(target=render)
    for t in ths + [r]:
        t.start()
    r.join()
    stop.set()
    for t in ths:
        t.join()
    assert not errors, errors


def test_E_launch_armed_just_before_a_boundary_fires_on_it():
    ck, _ = make(120.0)
    go(ck, 4.0 - 5e-7)
    assert ck.next_boundary("bar") == 4.0
    assert ck.next_boundary("beat") == 4.0
    assert ck.beats_until("bar") > 0.0


def test_F_state_carries_bar_and_phrase_lengths_and_signals():
    ck, _ = make(120.0, beats_per_bar=3, bars_per_phrase=2)
    st = adv(ck, 0.5)
    assert st.beats_per_bar == 3 and st.phrase_beats == 6
    d = st.as_dict()
    assert d["beats_per_bar"] == 3 and d["phrase_beats"] == 6
    sig = st.signals()
    assert set(sig) == {"beat", "beat_phase", "bar_phase", "phrase_phase", "bpm", "epoch",
                        "beats_per_bar", "phrase_beats"}
    assert all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in sig.values())
    assert sig["beat"] == st.beat and sig["phrase_beats"] == 6
    ck2, _ = make(120.0)
    assert ck2.update(0.0).phrase_beats == 16 and ck2.update(0.0).beats_per_bar == 4


# ================================================================ review 2026-12-06 (second reviewer)

def test_h7_resync_under_link_does_not_apply_the_offset_twice():
    b = LinkBridge(120.0, factory=FakeLink)
    ck, ft = make(120.0)
    ck.attach_link(b)
    assert wait_for(lambda: (adv(ck, 1 / 60), ck.source == "link")[1])
    link = b.link
    link.beat = 100.0
    st = adv(ck, 1 / 60)
    assert st.beat == pytest.approx(100.0, abs=0.01)
    epoch0 = st.epoch
    ck.resync()                                    # local beat -> 0 and Link's own beat is forced to 0 on its thread
    assert wait_for(lambda: link.forced == [0.0])
    for _ in range(5):
        ft.t += 1 / 60
        st = adv(ck, 1 / 60)
    assert 0.0 <= st.beat < 0.2
    assert st.epoch == epoch0 + 1                           # one for the resync; the follower must not snap again
    b.close()


def test_h7_resync_under_link_before_the_force_lands_still_reads_zero_then_follows():
    class SlowLink(FakeLink):
        def force_beat(self, b):                   # the Link thread has not run it yet: record, apply on demand
            self.pending = b

    b = LinkBridge(120.0, factory=SlowLink)
    ck, ft = make(120.0)
    ck.attach_link(b)
    assert wait_for(lambda: (adv(ck, 1 / 60), ck.source == "link")[1])
    link = b.link
    link.beat = 100.0
    adv(ck, 1 / 60)
    ck.resync()
    assert wait_for(lambda: hasattr(link, "pending"))
    st = adv(ck, 1 / 60)
    assert st.beat == pytest.approx(0.0, abs=0.1)  # the resync reads as beat 0 while Link still says 100
    link.beat = link.pending                       # now the force lands
    ft.t += 1 / 60
    st = adv(ck, 1 / 60)
    assert 0.0 <= st.beat < 0.5
    b.close()
