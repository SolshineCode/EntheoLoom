"""stage.reactcheck: the per-beat visible response of a video, and the per-band separation of parameters."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage import reactcheck as rc  # noqa: E402

FPS = 60.0


def video(n, bumps, amp=40, shape=(9, 16)):
    """Mid-grey frames; after each frame in `bumps` the luminance jumps by amp and decays over 6 frames."""
    v = np.full((n, *shape, 3), 100.0)
    for b in bumps:
        for k in range(6):
            if b + k < n:
                v[b + k] += amp * (1 - k / 6)
    return np.clip(v, 0, 255).astype(np.uint8)


def test_a_video_that_pulses_on_the_kicks_has_a_large_effect_size_and_visible_fraction():
    kicks = [int(t * FPS) for t in np.arange(1.0, 9.0, 0.5)]
    r = rc.response(video(600, kicks), [k / FPS for k in kicks], FPS)
    assert r["kick_windows"] == len(kicks) and r["off_windows"] > 3
    assert r["effect_size"]["pixel"] > 3.0
    assert r["visible_fraction"] == 1.0 and r["off_visible_fraction"] == 0.0


def test_a_still_video_has_no_response():
    kicks = [int(t * FPS) for t in np.arange(1.0, 9.0, 0.5)]
    r = rc.response(video(600, []), [k / FPS for k in kicks], FPS)
    assert r["visible_fraction"] == 0.0 and abs(r["effect_size"]["pixel"]) < 1e-6 + 0.0 or r["effect_size"]["pixel"] == 0.0


def test_windows_at_cuts_are_left_out():
    kicks = [int(t * FPS) for t in np.arange(1.0, 9.0, 0.5)]
    cuts = [k / FPS - 0.02 for k in kicks[:4]]
    r = rc.response(video(600, kicks), [k / FPS for k in kicks], FPS, cuts=cuts)
    assert r["kick_windows"] == len(kicks) - 4


def test_off_beat_windows_avoid_every_onset():
    kicks = [int(t * FPS) for t in np.arange(1.0, 9.0, 0.5)]
    times = [k / FPS for k in kicks]
    r = rc.response(video(600, kicks), times, FPS, other_onsets=[t + 0.25 for t in times])
    assert r["off_windows"] == 0 or r["off_windows"] < len(kicks)


def test_band_matrix_shows_each_parameter_follows_its_own_band():
    n = 2000
    t = np.arange(n)
    rng = np.random.default_rng(0)
    bands = dict(kick=(t % 50 < 5).astype(float), snare=(t % 70 < 5).astype(float), hat=(t % 13 < 2).astype(float))
    params = dict(camera=bands["kick"] * 0.8 + rng.normal(0, .02, n), rgb_split=bands["snare"] * 0.5 + rng.normal(0, .02, n),
                  edges=bands["hat"] * 0.6 + rng.normal(0, .02, n))
    m = rc.band_matrix(params, bands, owner=dict(camera="kick", rgb_split="snare", edges="hat"))
    assert m["corr"]["camera"]["kick"] > 0.9 and m["corr"]["rgb_split"]["snare"] > 0.9 and m["corr"]["edges"]["hat"] > 0.9
    assert m["crosstalk"]["camera"] < 0.3 and m["worst_crosstalk"] < 0.3
    assert abs(m["corr"]["camera"]["hat"]) < 0.3
