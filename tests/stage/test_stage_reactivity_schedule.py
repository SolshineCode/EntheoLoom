"""stage.reactivity with a whole-file hit schedule (the offline render's lookahead): zero latency, strength, restraint."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage import reactivity as rx  # noqa: E402

BPM, FPS = 120.0, 60.0


def sched(kick=(), snare=(), hat=(), ks=1.0, ss=1.0, hs=1.0):
    def b(ts, s):
        return dict(t=np.array(ts, float), strength=np.full(len(ts), s) if np.isscalar(s) else np.array(s, float))
    return dict(kick=b(kick, ks), snare=b(snare, ss), hat=b(hat, hs))


def run(r, seconds, bpm=BPM, start=0.0):
    out = []
    for i in range(int(seconds * FPS)):
        t = start + i / FPS
        sig = dict(low=0.3, mid=0.3, high=0.3, level=0.5, beat=t * bpm / 60.0, bpm=bpm, beats_per_bar=4.0,
                   **{f"band{k}": 0.2 for k in range(8)})
        out.append(r.step(sig, 1.0 / FPS))
    return out


def test_scheduled_kick_peaks_on_the_frame_that_holds_it_and_never_before():
    r = rx.Reactor(2.0)
    r.set_schedule(sched(kick=[1.0]))
    o = run(r, 2.0)
    k = np.array([f["rx.kick"] for f in o])
    hit = int(round(1.0 * FPS))
    assert k[:hit - 1].max() < 0.02                      # nothing early
    assert k[hit - 1:hit + 2].max() > 0.5                # zero latency: at most one frame after the hit
    assert int(np.argmax(k)) - hit <= 2                  # peak within two frames (33 ms)
    assert k[hit + 30] < 0.5 * k.max()                   # then a musical release


def test_strength_scales_the_response_and_weak_hats_are_ignored():
    r1, r2 = rx.Reactor(2.0), rx.Reactor(2.0)
    r1.set_schedule(sched(kick=[1.0], ks=1.0))
    r2.set_schedule(sched(kick=[1.0], ks=0.3))
    a = max(f["rx.kick"] for f in run(r1, 2.0))
    b = max(f["rx.kick"] for f in run(r2, 2.0))
    assert 0.0 < b < 0.7 * a
    r3 = rx.Reactor(2.0)
    r3.set_schedule(sched(hat=[1.0], hs=0.1))
    assert max(f["rx.hat"] for f in run(r3, 2.0)) == 0.0
    r4 = rx.Reactor(2.0)
    r4.set_schedule(sched(hat=[1.0], hs=0.8))
    assert max(f["rx.hat"] for f in run(r4, 2.0)) > 0.3


def test_scheduled_hits_replace_the_live_analyser_counters():
    r = rx.Reactor(2.0)
    r.set_schedule(sched())                              # an empty schedule: the analyser's kick_n must not fire anything
    sig = dict(low=0.9, mid=0.3, high=0.3, level=0.5, beat=0.0, bpm=BPM, beats_per_bar=4.0, kick_n=0, onset_n=0)
    r.step(sig, 1 / FPS)
    sig.update(kick_n=1, onset_n=1, beat=0.03)
    assert r.step(sig, 1 / FPS)["rx.kick"] == 0.0


def test_a_clock_jump_reseeks_the_schedule_without_replaying_old_hits():
    r = rx.Reactor(2.0)
    r.set_schedule(sched(kick=[0.5, 1.0, 1.5, 9.0]))
    o = run(r, 0.2, start=8.0)                           # starts at 8 s: the earlier hits are history
    assert max(f["rx.kick"] for f in o) == 0.0
    o = run(r, 1.5, start=8.9)
    assert max(f["rx.kick"] for f in o) > 0.5


def test_phrase_signal_fires_only_on_a_phrase_start_and_is_smooth():
    r = rx.Reactor(2.0)
    o = run(r, 12.0)                                     # 120 BPM: a bar is 2 s, a phrase 8 s
    ph = np.array([f["rx.phrase"] for f in o])
    assert "rx.phrase" in rx.SIGNALS
    bars = []
    assert ph[int(8 * FPS) + 8] > 0.5                         # bar 4 starts a phrase
    assert ph[int(FPS * 2.0) + 3] < 0.05 and ph[int(FPS * 4.0) + 3] < 0.05 and ph[int(FPS * 6.0) + 3] < 0.05
    assert np.abs(np.diff(ph)).max() < 0.5               # an eased edge, not a one-frame square


def test_default_chain_is_restrained_per_kick():
    """The preset's per-kick amounts at the default: the camera punch and the brightness do not stack up."""
    cmds = rx.preset()
    fx = [c["type"] for c in cmds if c["cmd"] == "fx_add"]
    cam = sum(c["spec"].get("amount", 0.0) for c in cmds if c["cmd"] == "driver_add" and fx[int(c["path"].split("/")[2])] == "camera"
              and c["path"].endswith("/amount") and c["spec"].get("amount", 0.0) > 0)
    assert cam <= rx.CAMERA_SUM_MAX


def test_live_hits_have_a_refractory_gap_so_a_roll_is_one_hit():
    r = rx.Reactor(2.0)
    n = 0
    peaks = []
    for i in range(120):                                # kick_n counts up every 3 frames (0.1 beat at 120 BPM): a roll
        if i % 3 == 0:
            n += 1
        sig = dict(low=0.9, mid=0.3, high=0.3, level=0.5, beat=i / FPS * BPM / 60.0, bpm=BPM, beats_per_bar=4.0,
                   kick_n=n, onset_n=n, **{f"band{k}": 0.2 for k in range(8)})
        peaks.append(r.step(sig, 1.0 / FPS)["rx.kick"])
    rises = sum(1 for a, b in zip(peaks, peaks[1:]) if b > a + 0.15)
    assert 1 <= rises <= 10                             # 40 raw hits in two seconds: one re-fire per ~0.4 beat at most


def test_content_restraint_scales_chromatic_reactions_and_the_roll_only():
    base, held = rx.Reactor(2.0), rx.Reactor(2.0)
    held.set_content(chroma=0.3, roll=0.0)
    for r in (base, held):
        r.set_schedule(sched(kick=[1.0], snare=[1.0]))
    a, b = run(base, 2.0), run(held, 2.0)
    assert max(f["rx.snare"] for f in b) < 0.35 * max(f["rx.snare"] for f in a)
    assert max(f["rx.kick"] for f in b) == max(f["rx.kick"] for f in a)          # the punch is not chromatic
    assert all(abs(f["rx.roll"] - 0.5) < 1e-9 for f in b) and max(abs(f["rx.roll"] - 0.5) for f in a) > 0.2


def _peaks_at(r, times):
    o = run(r, max(times) + 1.0)
    k = np.array([f["rx.kick"] for f in o])
    s = np.array([f["rx.snare"] for f in o])
    return [k[int(t * FPS):int(t * FPS) + 4].max() for t in times], [s[int(t * FPS):int(t * FPS) + 4].max() for t in times]


def test_metrical_weights_make_a_hierarchy_not_a_hit_per_beat():
    """120 BPM, 4 beats a bar (0.5 s each). Equal-strength kicks on a whole bar: the bar line is the biggest, beat 3 next,
    beats 2 and 4 small. Snares on the backbeat: the end of every second bar is the big one, the others texture."""
    r = rx.Reactor(2.0)
    r.set_schedule(sched(kick=[0.0 + 0.5 * i + 4.0 for i in range(4)], snare=[4.5, 5.5, 6.5, 7.5]))   # bar 2 (beats 8..11)
    kp, _ = _peaks_at(r, [4.0, 4.5, 5.0, 5.5])
    assert kp[0] > kp[2] > kp[1] and abs(kp[1] - kp[3]) < 0.05
    r2 = rx.Reactor(2.0)
    r2.set_schedule(sched(snare=[0.5 + 2.0 * i + 0.0 for i in range(3)] + [1.5 + 2.0 * i for i in range(3)]))
    _, sp = _peaks_at(r2, [0.5, 1.5, 2.5, 3.5, 4.5, 5.5])      # beat 2 and beat 4 of bars 0, 1, 2
    assert sp[1] < sp[3] and sp[3] > sp[0] and abs(sp[1] - sp[5]) < 1e-9


def test_decay_is_never_shorter_than_a_visible_tail_even_at_high_tempo():
    r = rx.Reactor(2.0)
    r.set_schedule(sched(kick=[1.0]))
    out = []
    for i in range(int(2.0 * FPS)):
        t = i / FPS
        sig = dict(low=0.3, mid=0.3, high=0.3, level=0.5, beat=t * 175.0 / 60.0, bpm=175.0, beats_per_bar=4.0,
                   **{f"band{k}": 0.2 for k in range(8)})
        out.append(r.step(sig, 1.0 / FPS)["rx.kick"])
    k = np.array(out)
    hit = int(FPS * 1.0 * 1.0)
    # 175 BPM puts beat 2.9 at 1.0 s: whatever the weight, the tail takes at least ~100 ms to halve
    pk = int(np.argmax(k))
    assert k[pk + 6] > 0.45 * k[pk]


def test_quiet_passages_get_a_fraction_of_the_reaction_whatever_the_analyser_says():
    loud, quiet = rx.Reactor(2.0), rx.Reactor(2.0)
    loud.set_loudness([0.0, 10.0], [0.0, 0.0])
    quiet.set_loudness([0.0, 10.0], [-12.0, -12.0])
    for r in (loud, quiet):
        r.set_schedule(sched(kick=[1.0 + 4.0]))              # the same kick, on the bar line of bar 2 at 120 BPM
    a = max(f["rx.kick"] for f in run(loud, 7.0))
    b = max(f["rx.kick"] for f in run(quiet, 7.0))
    assert 0.0 < b < 0.4 * a
    off = rx.Reactor(2.0)
    off.set_schedule(sched(kick=[5.0]))
    assert max(f["rx.kick"] for f in run(off, 7.0)) == a     # no loudness map: unchanged


# ---- footage pulse: a zero-mean speed swell of the footage on each scheduled kick
def run_pulse(mode, kick_times, seconds=4.0, bpm=BPM, ks=1.0):
    r = rx.Reactor(2.0)
    r.set_footage_pulse(mode)
    r.set_schedule(sched(kick=kick_times, ks=ks))
    return np.array([f.get("rx.pulse", 0.0) for f in run(r, seconds, bpm=bpm)])


def test_footage_pulse_is_off_by_default_and_a_swell_of_the_chosen_size():
    assert run_pulse("off", [1.0]).max() == 0.0 and run_pulse("off", [1.0]).min() == 0.0
    sub, strong = run_pulse("subtle", [1.0]), run_pulse("strong", [1.0])
    assert 0.04 <= sub.max() <= 0.1 and strong.max() > 2 * sub.max()


def test_footage_pulse_starts_on_the_kick_frame_decays_within_a_beat_and_has_no_net_drift():
    p = run_pulse("subtle", [2.0])                       # 120 BPM: a beat is 0.5 s = 30 frames; 2.0 s is a bar line (full weight)
    hit = int(round(2.0 * FPS))
    assert p[:hit - 1].max() == 0.0                       # nothing early
    assert p[hit - 1:hit + 2].max() > 0.9 * p.max()       # the swell is biggest at the kick
    assert p[hit + 15] == pytest.approx(0.0, abs=0.01)    # half a beat later it has crossed zero
    assert p[hit + 29] < 0                                # and gives the speed back
    assert abs(p[hit:hit + 30].sum()) < 0.05 * np.abs(p).sum()   # the beat's net displacement is ~0: phase stays on the grid


def test_footage_pulse_only_follows_real_kicks_and_scales_with_their_strength():
    weak = run_pulse("subtle", [1.0], ks=0.1)
    assert weak.max() == 0.0                              # a kick under the floor does not move the footage
    mid = run_pulse("subtle", [1.0], ks=0.5).max()
    full = run_pulse("subtle", [1.0], ks=1.0).max()
    assert 0.0 < mid < full


def test_bad_footage_pulse_mode_is_refused():
    with pytest.raises(ValueError):
        rx.Reactor(1.0).set_footage_pulse("loud")
