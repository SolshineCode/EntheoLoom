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


# ---- lag-tolerant, onset-aligned response (restrained but well-timed effects pass; desynced or absent ones fail)
FPS60 = 60


def kick_times(seconds, rng, n=40):
    t = np.sort(rng.uniform(0.5, seconds - 0.5, n * 3))
    out = [t[0]]
    for v in t[1:]:
        if v - out[-1] > 0.35:                      # irregular, never on a grid: no aliasing between a shift and a beat
            out.append(v)
    return out[:n]


def restrained_take(seconds, times, shift_frames, amount, seed):
    rng = np.random.default_rng(seed)
    n = int(seconds * FPS60)
    hits = {int(round(t * FPS60)) + shift_frames for t in times}
    return n, av.visual_change(video(n, hits, rng, amount=amount, motion=6.0))


def test_response_passes_for_restrained_effects_even_a_frame_or_two_late():
    rng = np.random.default_rng(11)
    seconds = 30.0
    times = kick_times(seconds, rng)
    x = clicks(seconds, times)
    for late in (0, 1, 3):                           # up to 50 ms behind the kick
        n, change = restrained_take(seconds, times, late, amount=10.0, seed=2)
        r = av.response(x, SR, change, FPS60)
        assert r["passed"], r
        assert abs(r["peak_lag_ms"]) <= 100


def test_response_fails_when_the_render_is_shifted_250_ms_or_more():
    rng = np.random.default_rng(11)
    seconds = 30.0
    times = kick_times(seconds, rng)
    x = clicks(seconds, times)
    for shift in (15, -15, 24):                      # 250 ms early, 250 ms late, 400 ms late
        n, change = restrained_take(seconds, times, shift, amount=10.0, seed=2)
        assert not av.response(x, SR, change, FPS60)["passed"]


def test_response_fails_for_an_off_render_and_for_effects_that_ignore_the_music():
    rng = np.random.default_rng(11)
    seconds = 30.0
    times = kick_times(seconds, rng)
    x = clicks(seconds, times)
    n = int(seconds * FPS60)
    off = av.visual_change(video(n, set(), rng, amount=10.0, motion=6.0))
    deaf = av.visual_change(video(n, set(rng.choice(n, len(times), replace=False).tolist()), rng, amount=10.0, motion=6.0))
    assert not av.response(x, SR, off, FPS60)["passed"]
    assert not av.response(x, SR, deaf, FPS60)["passed"]


def test_response_without_any_kick_does_not_pass_or_crash():
    r = av.response(np.zeros(SR * 5, np.float32), SR, np.zeros(300), FPS60)
    assert not r["passed"] and r["onsets"] == 0


def test_verdict_uses_the_response_not_the_raw_lag0_correlation():
    m = dict(reactivity=dict(r=0.03, shuffled_p99=0.1, passed=False), response=dict(passed=True, z=6.0, peak_lag_ms=0),
             sync=dict(median_frames=0, passed=True))
    assert av.verdict(m) == ""
    m["sync"] = dict(median_frames=0, matched=4, onsets=41, passed=False)       # strict peak matching misses small effects
    assert av.verdict(m) == ""
    m["response"] = dict(passed=False, z=0.5, peak_lag_ms=-250, onsets=40)
    assert "response" in av.verdict(m)


def test_a_take_with_too_few_kicks_to_judge_is_inconclusive_not_failed():
    rng = np.random.default_rng(11)
    seconds = 8.0
    times = kick_times(seconds, rng, n=10)                       # 10 kicks: not enough to tell a small effect from noise
    x = clicks(seconds, times)
    n = int(seconds * FPS60)
    off = av.visual_change(video(n, set(), rng, amount=10.0, motion=6.0))
    r = av.response(x, SR, off, FPS60)
    assert r["passed"] and r["inconclusive"] and r["onsets"] < av.RESP_MIN_KICKS
    assert av.verdict(dict(response=r)) == ""
    full = kick_times(30.0, rng)
    assert not av.response(clicks(30.0, full), SR, av.visual_change(video(int(30 * FPS60), set(), rng)), FPS60)["passed"]
