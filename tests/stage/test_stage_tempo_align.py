"""stage.tempo_align: how well the motion in a video lands on a beat grid (circular phase concentration and the median
offset in ms), the before / after measure for tempo match."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from stage import tempo_align as ta  # noqa: E402

FPS, BPM = 60.0, 120.0            # a beat every 30 frames


def pulses(n, shift_frames, period=30, cuts=(), seed=0, jitter=0):
    """Gray frames (n, 9, 16): a flash on every beat (+ shift), plus optional hard cuts."""
    rng = np.random.default_rng(seed)
    g = np.zeros((n, 9, 16), np.float32) + 30
    level = 0.0
    for i in range(n):
        ph = (i - shift_frames) % period
        if ph == 0 and i >= shift_frames:
            level = 120.0 + rng.integers(0, 40)
        g[i] += level
        level *= 0.7
    for c in cuts:
        g[c:] += 1000
    return g


def test_motion_peak_times_are_the_middle_of_the_frame_pair():
    g = pulses(240, 0)
    t = ta.motion_peaks(g, FPS)
    assert len(t) >= 6
    # the flash arrives in frame k*30: the change is between frame k*30-1 and k*30
    phase = np.median((np.asarray(t) * FPS + 0.5) % 30)
    assert abs(((phase + 15) % 30) - 15) <= 1.5


def test_aligned_pulses_have_high_concentration_and_small_offset():
    r = ta.measure_frames(pulses(600, 0), FPS, BPM, downbeat=0.0)
    assert r["concentration"] > 0.9 and r["median_abs_offset_ms"] < 25 and r["peaks"] >= 15
    assert r["p_value"] < 0.001


def test_a_half_beat_shift_is_seen():
    r = ta.measure_frames(pulses(600, 15), FPS, BPM, downbeat=0.0)
    assert r["concentration"] > 0.9                                 # still perfectly regular ...
    assert r["median_abs_offset_ms"] == pytest.approx(250, abs=40)  # ... but half a beat (250 ms) off the grid
    assert abs(r["mean_offset_ms"]) == pytest.approx(250, abs=40)


def test_a_shifted_grid_downbeat_moves_the_offset_with_it():
    r0 = ta.measure_frames(pulses(600, 6), FPS, BPM, downbeat=0.0)
    r1 = ta.measure_frames(pulses(600, 6), FPS, BPM, downbeat=0.1)       # grid moved 100 ms later = 6 frames
    assert r1["median_abs_offset_ms"] < r0["median_abs_offset_ms"] - 50
    assert r1["median_abs_offset_ms"] < 30


def test_irregular_motion_has_low_concentration():
    rng = np.random.default_rng(3)
    g = np.zeros((600, 9, 16), np.float32) + 30
    level = 0.0
    for i in range(600):
        if rng.random() < 0.06:
            level = 150.0
        g[i] += level
        level *= 0.7
    r = ta.measure_frames(g, FPS, BPM, downbeat=0.0)
    assert r["concentration"] < 0.5


def test_hard_cuts_are_left_out():
    """A cut lands on a bar line by construction; counting it would make every video look aligned."""
    g = pulses(600, 15, cuts=(120, 360))
    base = ta.measure_frames(pulses(600, 15), FPS, BPM, downbeat=0.0)
    cut = ta.measure_frames(g, FPS, BPM, downbeat=0.0)
    assert cut["cuts"] >= 2
    assert cut["median_abs_offset_ms"] == pytest.approx(base["median_abs_offset_ms"], abs=30)


def test_nothing_moving_reports_no_peaks_not_an_error():
    r = ta.measure_frames(np.full((120, 9, 16), 40, np.float32), FPS, BPM, downbeat=0.0)
    assert r["peaks"] == 0 and r["concentration"] is None and r["median_abs_offset_ms"] is None


def test_a_half_beat_grid_counts_two_lines_a_beat():
    # pulses every half beat (15 frames), on the grid: with 2 lines a beat they sit exactly on it
    r = ta.measure_frames(pulses(600, 0, period=15), FPS, BPM, 0.0, subdivide=2)
    assert r["concentration"] > 0.9 and r["median_abs_offset_ms"] < 25 and r["grid_ms"] == pytest.approx(250)
    r1 = ta.measure_frames(pulses(600, 0, period=15), FPS, BPM, 0.0, subdivide=1)
    assert r1["grid_ms"] == pytest.approx(500)


def test_compare_reports_the_change():
    before = ta.measure_frames(pulses(600, 15), FPS, BPM, 0.0)
    after = ta.measure_frames(pulses(600, 0), FPS, BPM, 0.0)
    c = ta.compare(before, after)
    assert c["median_abs_offset_ms"]["after"] < c["median_abs_offset_ms"]["before"]
    assert c["improved"] is True


def test_repeated_frame_rate_uses_the_documented_rule():
    g = np.zeros((10, 9, 16), np.float32)
    g[3:] += 5
    g[6:] += 5                                  # steps at 3 and 6: 2 changed pairs of 9
    assert ta.repeated_rate(g) == pytest.approx(7 / 9)
    assert ta.REPEAT_MAD == 0.05


def test_known_cut_times_are_left_out_even_when_small():
    g = pulses(600, 15)
    g[300:] += 6                                   # a small step at 5.0 s that size alone would not call a cut
    with_cut = ta.measure_frames(g, FPS, BPM, 0.0, known_cuts=[5.0])
    assert with_cut["cuts"] >= 1
