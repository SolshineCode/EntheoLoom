"""loopkit.beatmap: the tempo read from key points, the beat map and the beat-warp remap."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import beatmap as bm  # noqa: E402

FPS, FRAMES = 24.0, 192            # 8 s


def ev(t, strength=0.9, kind="impact", label="x"):
    return dict(t=round(t, 4), frame=int(round(t * FPS)), label=label, kind=kind, strength=strength)


def grid_events(beats, offset=0.0, picks=(1, 3, 4, 7, 9, 12)):
    T = FRAMES / FPS / beats
    return [ev((k + offset) * T) for k in picks if (k + offset) * T < FRAMES / FPS]


def test_key_events_skips_calm_seam_weak_and_duplicates():
    e = [ev(1, kind="calm"), ev(2, kind="loop-seam"), ev(3, 0.2), ev(4), dict(ev(4), strength=0.95), ev(5)]
    k = bm.key_events(e)
    assert [x["frame"] for x in k] == [96, 120] and k[0]["strength"] == 0.95


def test_derive_tempo_finds_the_grid_the_events_sit_on():
    d = bm.derive_tempo(grid_events(16), FRAMES, FPS, entered_beats=10)
    assert d["usable"] and d["beats"] == 16 and abs(d["bpm"] - 120.0) < 1e-6 and d["confidence"] >= bm.CONFIDENCE_MIN
    assert d["entered"]["beats"] == 10 and d["entered"]["score"] < 0.5
    assert d["median_abs_residual_ms"] < 60


def test_derive_tempo_finds_the_phase_offset():
    d = bm.derive_tempo(grid_events(16, offset=0.3), FRAMES, FPS, entered_beats=16)
    assert d["usable"] and d["beats"] == 16 and abs(d["offset_beats"] - 0.3) < 0.08


def test_too_few_points_or_scattered_points_keep_the_entered_tempo():
    d = bm.derive_tempo([ev(1), ev(2.3)], FRAMES, FPS, entered_beats=16)
    assert not d["usable"] and "at least 4" in d["reason"] and d["beats"] is None
    scatter = [ev(t) for t in (0.31, 1.07, 1.93, 3.11, 3.62, 5.29, 6.74, 7.31)]
    d = bm.derive_tempo(scatter, FRAMES, FPS, entered_beats=16)
    assert not d["usable"] and "confidence" in d["reason"]


def test_octave_tie_prefers_the_tempo_nearest_the_entered_one():
    # events on every 2nd beat of a 16-beat grid also fit an 8-beat grid; the entered tempo decides the tie
    ev2 = grid_events(16, picks=(2, 4, 6, 8, 10, 12, 14))
    assert bm.derive_tempo(ev2, FRAMES, FPS, entered_beats=16)["beats"] == 16
    assert bm.derive_tempo(ev2, FRAMES, FPS, entered_beats=8)["beats"] == 8


def test_build_snaps_points_and_reports_residuals():
    evs = [ev(1.0), ev(2.04), ev(3.5)]
    m = bm.build(evs, 120.0, 16, FRAMES, FPS)                      # a beat is 0.5 s
    p = {x["frame"]: x for x in m["points"]}
    assert p[24]["snap_beat"] == 2.0 and abs(p[24]["residual_ms"]) < 1
    assert p[49]["snap_beat"] == 4.0 and abs(p[49]["residual_ms"] - (49 / 24 - 2.0) * 1000) < 2
    assert p[84]["snap_beat"] == 7.0 and p[84]["snap_half"] == 7.0 and "snap_bar" in p[84] and "residual_bar_ms" in p[84]
    assert m["bpm"] == 120.0 and m["beats"] == 16 and m["confirmed"] is False


def test_offset_moves_the_grid_lines():
    m = bm.build([ev(0.65)], 120.0, 16, FRAMES, FPS, offset=0.3)   # lines at 0.15, 0.65, 1.15 s ...
    p = m["points"][0]
    assert abs(p["snap_beat"] - 1.3) < 1e-6 and abs(p["residual_ms"]) < 20


def test_compose_honours_a_moved_snap_and_dedupes_lines():
    m = bm.compose([dict(frame=24, snap_beat=5, strength=0.5), dict(frame=25, snap_beat=5, strength=0.9), dict(frame=500)],
                   120.0, 16, FRAMES, FPS)
    assert len(m["points"]) == 1 and m["points"][0]["frame"] == 25 and m["points"][0]["snap_beat"] == 5.0


def test_resnap_to_another_bpm_is_live_and_picks_a_phase():
    m = bm.build(grid_events(16), 120.0, 16, FRAMES, FPS)
    r = bm.resnap(m, 90.0, FRAMES, FPS)
    assert r["bpm"] == 90.0 and r["beats"] == 12 and len(r["points"]) == len(m["points"])


def test_warp_passes_through_knots_stays_monotone_and_bounded():
    pts = [dict(frame=40, snap_beat=3.0, strength=0.9), dict(frame=100, snap_beat=8.0, strength=0.8),
           dict(frame=150, snap_beat=12.0, strength=0.7)]
    m = bm.compose(pts, 120.0, 16, FRAMES, FPS)
    w = bm.make_warp(m, FRAMES)
    assert w is not None
    for p in m["points"]:
        assert abs(w(p["snap_beat"] / 16.0) * FRAMES - p["frame"]) < 0.01
    xs = [i / 400 for i in range(401)]
    ys = [w(x) for x in xs]
    assert all(b >= a for a, b in zip(ys, ys[1:])) and ys[0] == 0.0 and abs(ys[-1] - 1.0) < 1e-9
    assert w.max_stretch() <= bm.MAX_STRETCH + 0.03
    assert max(abs(r) for r in bm.after_residuals(m, FRAMES)) < 1.0


def test_unreachable_point_is_left_out_rather_than_stretching_past_the_limit():
    pts = [dict(frame=40, snap_beat=3.0, strength=0.9), dict(frame=48, snap_beat=14.0, strength=0.3)]
    m = bm.compose(pts, 120.0, 16, FRAMES, FPS)
    ks = bm.knots(m["points"], 16, FRAMES)
    assert (14 / 16.0, 48 / 192.0) not in ks
    after = bm.after_residuals(m, FRAMES)
    assert after[0] == 0 or abs(after[0]) < 1.0 and abs(after[1]) > 100


def test_no_points_means_no_warp():
    assert bm.make_warp(bm.compose([], 120.0, 16, FRAMES, FPS), FRAMES) is None
    assert bm.make_warp(None, FRAMES) is None
