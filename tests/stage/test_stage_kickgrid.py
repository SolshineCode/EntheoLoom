"""stage.kickgrid: kicks of four-on-the-floor music under a rolling bass, fitted to the beat grid."""
import numpy as np
import pytest

from stage import kickgrid as kg
from stage import lookahead as la

SR = 48000
BPM = 175.0
PER = 60.0 / BPM


def kick(n, amp=1.0, click=1.0):
    t = np.arange(n) / SR
    f = 50 + 90 * np.exp(-t / 0.03)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.12)
    clk = np.random.default_rng(1).normal(0, 1, n) * np.exp(-t / 0.004)
    return amp * (0.7 * body + 0.3 * click * clk)


def bass(n, hz=55.0, amp=0.5):
    t = np.arange(n) / SR
    return amp * np.sin(2 * np.pi * hz * t) * np.exp(-t / 0.06)


def track(seconds, kicks, offset=0.0, rolling=True, kick_amp=None):
    """`kicks`: bool per beat (is there a kick on it). Rolling bass on the three 16ths between kicks."""
    x = np.zeros(int(seconds * SR))
    for b, has in enumerate(kicks):
        t0 = offset + b * PER
        if t0 + 0.3 >= seconds:
            break
        i = int(round(t0 * SR))
        n = int(0.25 * SR)
        if has:
            amp = 1.0 if kick_amp is None else kick_amp[b]
            x[i:i + n] += kick(n, amp)[:len(x) - i]
        if rolling:
            for q in (0.25, 0.5, 0.75):
                j = int(round((t0 + q * PER) * SR))
                m = int(0.1 * SR)
                x[j:j + m] += bass(m)[:max(0, len(x) - j)]
    return x


def run(x, downbeat=0.0, seconds=None):
    t, env = la._envs(x, SR)
    base = la.schedule(x, SR, BPM, downbeat)["kick"]
    return kg.refine(t, env, base, SR, BPM, downbeat, seconds or len(x) / SR)


def test_the_fit_finds_the_grids_offset_from_the_nominal_downbeat():
    ref = run(track(12.0, [True] * 40, offset=0.0), downbeat=0.0)["fit_shift_s"]        # the detector's own latency
    late = run(track(12.0, [True] * 40, offset=0.016), downbeat=0.0)["fit_shift_s"]
    assert abs((late - ref) - 0.016) <= 0.005


def test_a_four_on_the_floor_track_gets_a_kick_on_every_beat_even_under_the_rolling_bass():
    x = track(12.0, [True] * 40, offset=0.0)
    r = run(x)
    n_beats = int((12.0 - 0.3) / PER)
    assert r["grid"].sum() >= n_beats - 2
    ph = np.abs(((r["t"] - r["fit_shift_s"]) / PER + 0.5) % 1 - 0.5) * PER
    assert (ph[r["grid"]] < 0.001).all()                       # snapped on the fitted grid, no detector jitter


def test_a_masked_fourth_kick_in_a_bar_is_filled():
    amp = [1.0] * 40
    amp[9] = 0.35                                              # a kick under the bass, a third of the others
    x = track(12.0, [True] * 40, kick_amp=amp)
    r = run(x)
    assert np.any(np.abs(r["t"] - 9 * PER) < 0.03)


def test_half_time_keeps_only_the_strong_beats():
    x = track(14.0, [b % 2 == 0 for b in range(48)], offset=0.0)
    r = run(x)
    on = np.abs((r["t"][r["grid"]] / PER) - np.round(r["t"][r["grid"]] / PER)) < 0.1
    beats = np.round(r["t"][r["grid"]] / PER).astype(int)
    assert len(beats) >= 10 and (beats % 2 == 0).all()
    assert r["half_time"]


def test_bass_alone_is_not_a_kick():
    x = track(12.0, [False] * 40)
    r = run(x)
    assert r["grid"].sum() <= 2


def test_schedule_takes_the_grid_kicks_unless_switched_off():
    x = track(12.0, [True] * 40)
    on = la.schedule(x, SR, BPM, 0.0, kick_grid="on")["kick"]
    off = la.schedule(x, SR, BPM, 0.0, kick_grid=False)["kick"]
    n_beats = int((12.0 - 0.3) / PER)
    assert on["grid"].sum() >= n_beats - 2
    assert set(off) == {"t", "strength", "grid"} and set(on) == set(off) | {"steady"}
    assert len(off["t"]) > 0                                   # the detector alone still works as before


def test_an_off_beat_low_hit_stays_as_the_detector_had_it():
    x = track(12.0, [b % 4 == 0 for b in range(40)], rolling=False)         # a kick a bar, and a syncopated one
    j = int((0.3 * PER + 6 * PER) * SR)
    x[j:j + 6000] += kick(6000, 0.9)[:6000]
    base = la.schedule(x, SR, BPM, 0.0, kick_grid=False)["kick"]
    r = run(x)
    assert (~r["grid"]).sum() == (~base["grid"]).sum() > 0


def test_a_kick_the_detector_heard_on_the_grid_is_never_lost():
    x = track(12.0, [b % 4 != 3 for b in range(40)], rolling=False)
    base = la.schedule(x, SR, BPM, 0.0, kick_grid=False)["kick"]
    r = run(x)
    for tb in base["t"][base["grid"]]:
        assert np.min(np.abs(r["t"][r["grid"]] - tb)) < 0.03


def test_auto_leaves_kicks_the_detector_already_finds_on_the_beat_exactly_as_they_were():
    x = track(12.0, [b % 2 == 0 for b in range(40)], rolling=False)       # clean, on the beat
    auto = la.schedule(x, SR, BPM, 0.0)["kick"]
    off = la.schedule(x, SR, BPM, 0.0, kick_grid="off")["kick"]
    assert np.mean(off["grid"]) >= la.KICK_GRID_CLEAR
    assert np.array_equal(auto["t"], off["t"]) and np.array_equal(auto["strength"], off["strength"])


def test_auto_refines_when_most_of_the_detectors_kicks_are_off_the_grid():
    x = track(12.0, [True] * 40, rolling=True)
    big = np.zeros_like(x)                                                # a loud bass line whose notes rise off the grid
    for k in range(60):
        j = int((0.13 + k * 0.19) * SR)
        if j + 4800 < len(big):
            big[j:j + 4800] += bass(4800, 60.0, 1.5)
    y = x * 0.5 + big
    off = la.schedule(y, SR, BPM, 0.0, kick_grid="off")["kick"]
    auto = la.schedule(y, SR, BPM, 0.0)["kick"]
    assert np.mean(off["grid"]) < la.KICK_GRID_CLEAR
    assert auto["grid"].sum() > off["grid"].sum()


def test_a_drumless_intro_gets_no_added_kicks_and_the_drum_section_does():
    intro = 5.0
    x = track(14.0, [False] * 40)                                         # rolling bass all through
    k = track(14.0, [True] * 40)
    j = int(intro * SR)
    x[j:] = k[j:]                                                         # the kick drum comes in at 5 s
    r = run(x)
    t = r["t"][r["grid"]]
    assert (t < intro - 1.0).sum() == 0                                   # nothing added in the bass-only intro
    assert (t > intro + 1.0).sum() >= 0.8 * int((14.0 - intro - 1.5) / PER)
