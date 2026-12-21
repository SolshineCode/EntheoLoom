"""stage.avsync: how much a video reacts to its soundtrack and how well its cuts and pulses sit on the beat."""
import numpy as np
import pytest

from stage import avsync as av

SR, FPS = 48000, 24


def clicks(seconds, times, amp=0.8):
    x = np.zeros(int(seconds * SR), np.float32)
    for t in times:
        i = int(round(t * SR))
        n = min(2400, len(x) - i)
        env = np.exp(-np.arange(n) / 300.0)
        x[i:i + n] += (amp * env * np.sin(2 * np.pi * 70 * np.arange(n) / SR)).astype(np.float32)
    return x


def video(n, pulse_frames, rng, amount=60.0, motion=4.0):
    """Gray frames: slow random motion everywhere, plus a pulse on `pulse_frames` that jumps up and decays."""
    base = rng.uniform(40, 120, (18, 32))
    out, level = [], 0.0
    for f in range(n):
        base = np.clip(base + rng.normal(0, motion, base.shape), 0, 255)
        level *= 0.5
        if f in pulse_frames:
            level = amount
        out.append(np.clip(base + level, 0, 255))
    return np.array(out, np.float32)


def test_onset_envelope_peaks_on_the_frame_after_each_click():
    seconds = 6.0
    times = [0.5 + 0.5 * k for k in range(11)]
    env = av.onset_envelope(clicks(seconds, times), SR, FPS, int(seconds * FPS))
    peaks = av.peaks(env)
    want = [int(np.ceil(t * FPS)) for t in times]
    assert len(peaks) == len(want)
    assert all(abs(p - w) <= 1 for p, w in zip(peaks, want))


def test_visual_change_is_zero_for_a_still_and_large_for_a_cut():
    a = np.zeros((5, 4, 4), np.float32)
    a[3:] = 100
    c = av.visual_change(a)
    assert c[0] == 0 and c[1] == 0 and c[3] == 100 and c[4] == 0


def test_reactivity_tells_a_reactive_video_from_one_that_ignores_the_music():
    rng = np.random.default_rng(3)
    seconds = 20.0
    n = int(seconds * FPS)
    times = sorted(rng.uniform(0.3, seconds - 0.3, 30))
    env = av.onset_envelope(clicks(seconds, times), SR, FPS, n)
    hits = {int(np.ceil(t * FPS)) for t in times}
    reactive = av.reactivity(env, av.visual_change(video(n, hits, rng)), seed=1)
    deaf = av.reactivity(env, av.visual_change(video(n, set(rng.choice(n, 30, replace=False).tolist()), rng)), seed=1)
    assert reactive["r"] > 0.5 and reactive["r"] > reactive["shuffled_p99"]
    assert deaf["r"] < deaf["shuffled_p99"] + 0.05
    assert reactive["passed"] and not deaf["passed"]


def test_sync_is_the_median_frame_offset_between_grid_onsets_and_visual_events():
    rng = np.random.default_rng(5)
    seconds, bpm, down = 12.0, 120.0, 0.25
    n = int(seconds * FPS)
    beats = [down + k * 0.5 for k in range(23)]
    x = clicks(seconds, beats)
    for late in (0, 1, 2):
        hits = {int(np.ceil(t * FPS)) + late for t in beats}
        s = av.sync(av.onset_envelope(x, SR, FPS, n), av.visual_change(video(n, hits, rng)), FPS, bpm, down)
        assert s["median_frames"] == late
        assert s["matched"] >= 0.9 * s["onsets"]


def test_off_grid_onsets_are_left_out_of_the_sync_number():
    seconds, bpm, down = 8.0, 120.0, 0.25
    n = int(seconds * FPS)
    off_grid = [down + k * 0.5 + 0.25 for k in range(14)]          # every onset sits half way between beats
    s = av.sync(av.onset_envelope(clicks(seconds, off_grid), SR, FPS, n), np.zeros(n), FPS, bpm, down)
    assert s["onsets"] == 0 and s["median_frames"] is None


def test_verdict_has_thresholds():
    good = dict(reactivity=dict(r=0.4, shuffled_p99=0.1, passed=True), sync=dict(median_frames=0, passed=True))
    assert av.verdict(good) == ""
    bad = dict(reactivity=dict(r=0.05, shuffled_p99=0.1, passed=False), sync=dict(median_frames=3, passed=False))
    assert "reactivity" in av.verdict(bad) and "sync" in av.verdict(bad)


@pytest.mark.parametrize("bad", [np.zeros(0), np.zeros(3)])
def test_short_inputs_do_not_crash(bad):
    r = av.reactivity(bad, bad, seed=0)
    assert r["r"] == 0.0 and not r["passed"]
