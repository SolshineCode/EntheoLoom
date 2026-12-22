import numpy as np

from stage import reactmetrics as rm

SR = 48000


def _song(kicks=(), hats=(), dur=6.0):
    n = int(dur * SR)
    x = np.zeros(n, np.float32)
    rng = np.random.default_rng(1)
    for t in kicks:
        i = int(t * SR)
        m = int(0.12 * SR)
        k = np.arange(m) / SR
        x[i:i + m] += (np.sin(2 * np.pi * 60 * k) * np.exp(-k * 30) * np.minimum(1.0, k * 150) * np.minimum(1.0, (0.12 - k) * 400)).astype(np.float32)[: n - i]
    for t in hats:
        i = int(t * SR)
        m = int(0.03 * SR)
        h = rng.standard_normal(m).astype(np.float32) * np.exp(-np.arange(m) / (0.005 * SR)).astype(np.float32)
        x[i:i + m] += 0.5 * np.diff(h, prepend=0)[: n - i]
    return x


def test_kick_onsets_found_within_15ms():
    kicks = [0.5, 1.0, 1.5, 2.2, 3.0, 3.5, 4.4]
    on = rm.detect_onsets(_song(kicks=kicks), SR)
    t = on["kick"]["t"]
    assert len(t) == len(kicks)
    assert np.all(np.abs(t - np.array(kicks)) < 0.015)


def test_hat_onsets_found():
    hats = [0.7, 1.2, 2.0, 3.3]
    on = rm.detect_onsets(_song(hats=hats), SR)
    assert len(on["hat"]["t"]) == len(hats)
    assert np.all(np.abs(on["hat"]["t"] - np.array(hats)) < 0.02)


def test_rise_events_and_latency():
    fps = 60.0
    s = np.zeros(600)
    for t in (1.0, 2.0, 3.0):
        i = int(t * fps) + 3                      # response peaks 50 ms after an onset at t
        s[i] = 1.0
        s[i + 1] = 0.5
    ev = rm.rise_events(s, fps)
    assert len(ev) == 3
    lat = rm.match(ev, [1.0, 2.0, 3.0, 4.0])
    assert [round(x, 3) for x in lat[:3]] == [0.05, 0.05, 0.05] and lat[3] is None
    rep = rm.band_report(ev, [1.0, 2.0, 3.0, 4.0])
    assert rep["hit_rate"] == 0.75 and rep["latency_ms_median"] == 50.0 and rep["on_time_share"] == 0.0


def test_false_rate_counts_events_far_from_every_onset():
    assert rm.false_rate([1.0, 2.0, 5.0], [[1.01], [2.02]]) == round(1 / 3, 3)


def test_jitter_and_smooth_separate_flicker_from_swells():
    t = np.arange(300) / 60.0
    swell = 1.0 + np.sin(2 * np.pi * 1.0 * t)
    flick = 1.0 + 0.9 * (np.arange(300) % 2)
    assert rm.jitter(swell) < 0.1 < 0.9 < rm.jitter(flick)
    assert rm.smooth(swell) < rm.smooth(flick)


def test_cut_mask_masks_cut_frames():
    e = np.full(120, 2.0, np.float32)
    e[60] = 80.0
    m = rm.cut_mask(e, 60.0)
    assert m[60] and m[63] and not m[40] and not m[90]


def test_beat_lock_is_high_for_motion_on_the_beat_and_near_chance_otherwise():
    fps, bpm = 60.0, 120.0
    n = 60 * 20
    on = np.full(n, 1.0)
    on[::30] = 9.0                                            # a pulse on every beat (0.5 s = 30 frames)
    rng = np.random.default_rng(3)
    off = 1.0 + rng.random(n) * 8.0
    a = rm.beat_lock(on, fps, bpm)
    b = rm.beat_lock(off, fps, bpm)
    assert a[1]["lock"] > 0.3 > b[1]["lock"] and a[1]["lock"] > 3 * a[1]["chance"]
    assert abs(a[1]["phase_s"]) < 0.02 or abs(a[1]["phase_s"] - 0.5) < 0.02


def test_kick_locked_tells_footage_that_swells_on_kicks_from_footage_that_ignores_them():
    rng = np.random.default_rng(4)
    fps, n = 60.0, 60 * 40
    kicks = np.sort(rng.uniform(0.5, 39.0, 70))
    kicks = kicks[np.r_[True, np.diff(kicks) > 0.3]]
    base = 5.0 + rng.normal(0, 0.6, n)
    swell = base.copy()
    for t in kicks:
        i = int(round(t * fps))
        swell[i:i + 4] += np.array([1.6, 1.2, 0.8, 0.4])[: max(0, min(4, n - i))]
    on = rm.kick_locked(swell, fps, kicks)
    off = rm.kick_locked(base, fps, kicks)
    late = rm.kick_locked(np.roll(swell, 18), fps, kicks)                  # 300 ms behind the kicks
    assert on["locked"] and on["z"] >= 4 and abs(on["peak_lag_ms"]) <= 100
    assert not off["locked"] and not late["locked"]
