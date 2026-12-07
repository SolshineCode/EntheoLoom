"""loopkit.ingest_loops: loop planning and closure on synthetic numpy frames (no ffmpeg)."""
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import ingest_loops as il  # noqa: E402
from loopkit import seam  # noqa: E402

H, W = 32, 48


def _grid(h=H, w=W):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    return x, y


def periodic(n, period, h=H, w=W):
    """Frames that loop exactly every `period` frames (phase-driven sin/cos pattern, uint8 RGB)."""
    x, y = _grid(h, w)
    out = np.empty((n, h, w, 3), np.uint8)
    for i in range(n):
        ph = 2 * np.pi * i / period
        r = 128 + 100 * np.sin(x * 0.3 + ph)
        g = 128 + 100 * np.cos(y * 0.4 - ph)
        b = 128 + 100 * np.sin((x + y) * 0.2 + 2 * ph)
        out[i] = np.clip(np.stack([r, g, b], -1), 0, 255).astype(np.uint8)
    return out


def pan(n, speed=2, h=H, w=W):
    """A steady pan over a non-periodic texture: it never loops."""
    total = w + speed * n + 4
    y, x = np.mgrid[0:h, 0:total].astype(np.float32)
    tex = (128 + 40 * np.sin(x * 0.21 + y * 0.13) + 40 * np.sin(x * 0.083 - y * 0.31 + 1.0)
           + 30 * np.sin(x * 0.0371 + 2.0))
    tex3 = np.stack([tex, np.roll(tex, 7, 1), np.roll(tex, 19, 0)], -1)
    return np.stack([np.clip(tex3[:, speed * i:speed * i + w], 0, 255).astype(np.uint8) for i in range(n)])


# ---------------------------------------------------------------- planning

def test_exact_loop_is_recommended_exact():
    frames = periodic(120, 48)  # 4 beats at 24 fps / 120 BPM
    c = il.plan_loops(frames, 24, bpm=120, beat_lengths=(4,), max_results=1)[0]
    assert c.frames == 48 and c.beats == 4
    assert c.closure == "exact" and c.score <= il.EXACT_SCORE_MAX and not c.stall
    assert 0 <= c.start <= 120 - 48 - 12


def test_non_looping_pan_is_recommended_crossfade():
    c = il.plan_loops(pan(150), 24, bpm=120, beat_lengths=(4,), max_results=1)[0]
    assert c.closure == "crossfade" and c.score > il.EXACT_SCORE_MAX


def test_lengths_not_whole_at_this_rate_are_skipped():
    # 30 fps at 128 BPM is 14.0625 frames per beat: 4 beats is 56.25 frames (skipped), 16 beats is 225 (whole)
    got = il.plan_loops(pan(300), 30, bpm=128, beat_lengths=(4, 16), max_results=5)
    assert [c.beats for c in got] == [16] and got[0].frames == 225


def test_lengths_that_do_not_fit_with_crossfade_tail_are_skipped():
    # 24 fps/120 BPM: 4 beats = 48 frames, overlap 1 beat = 12 frames: needs 60 frames in the clip
    assert il.plan_loops(pan(59), 24, beat_lengths=(4,)) == []
    assert len(il.plan_loops(pan(60), 24, beat_lengths=(4,))) == 1
    assert il.plan_loops(pan(100), 24, beat_lengths=(8,)) == []  # 96 + 12 > 100


def test_results_sorted_best_first_and_limited():
    frames = periodic(200, 48)
    got = il.plan_loops(frames, 24, beat_lengths=(4, 8, 16), max_results=2)
    assert len(got) == 2
    assert round(il._cost(got[0].score), 5) <= round(il._cost(got[1].score), 5)
    assert all(isinstance(c.beats, int) and c.frames == c.beats * 12 for c in got)


def test_candidate_carries_seam_metrics_before_closure():
    c = il.plan_loops(pan(150), 24, beat_lengths=(4,))[0]
    assert set(c._fields) >= {"start", "frames", "beats", "score", "accel", "stall", "closure"}
    win = pan(150)[c.start:c.start + c.frames]
    assert c.score == pytest.approx(seam.seam_metrics(win)["score"], rel=1e-6)


def test_overlap_beats_changes_fit():
    assert il.plan_loops(pan(60), 24, beat_lengths=(4,), overlap_beats=2) == []
    assert len(il.plan_loops(pan(48), 24, beat_lengths=(4,), overlap_beats=0)) == 1


def test_plan_accepts_fraction_fps():
    assert il.plan_loops(pan(150), Fraction(24), beat_lengths=(4,))


# ---------------------------------------------------------------- blending

def test_cosine_ramp_shape():
    r = il.cosine_ramp(12)
    assert len(r) == 12 and r[0] == 0.0 and np.all(np.diff(r) > 0) and r[-1] < 1.0
    assert r[6] == pytest.approx(0.5)
    assert il.cosine_ramp(12)[1] < 0.02  # starts slowly


def test_blend_linear_light_midpoint():
    a = np.zeros((1, 2, 2, 3), np.uint8)
    b = np.full((1, 2, 2, 3), 255, np.uint8)
    mid = il.blend(a, b, np.array([0.5]))
    assert 183 <= int(mid[0, 0, 0, 0]) <= 192  # linear-light midpoint of black and white is about 188
    assert np.array_equal(il.blend(a, b, np.array([0.0])), a)
    assert np.array_equal(il.blend(a, b, np.array([1.0])), b)


def test_blend_identity_for_equal_inputs():
    a = periodic(3, 24)
    assert np.array_equal(il.blend(a, a.copy(), np.array([0.2, 0.5, 0.9])), a)


# ---------------------------------------------------------------- crossfade

def test_crossfade_length_and_untouched_middle():
    src = pan(120)
    out = il.close_crossfade(src, start=10, length=48, overlap=12)
    assert out.shape == (48, H, W, 3) and out.dtype == np.uint8
    assert np.array_equal(out[12:], src[22:58])


def test_crossfade_head_blends_following_frames_into_start():
    src = pan(120)
    out = il.close_crossfade(src, start=10, length=48, overlap=12)
    assert np.array_equal(out[0], src[10 + 48])  # weight 0: the frame that follows the window
    # by the end of the ramp the output has arrived at the window's own frames
    assert np.abs(out[11].astype(int) - src[21].astype(int)).mean() < np.abs(out[11].astype(int) - src[58 + 11].astype(int)).mean()


def test_crossfade_wrap_is_continuous_and_beats_raw_window():
    src = pan(150)
    start, length, overlap = 20, 48, 12
    before = seam.seam_metrics(src[start:start + length])["score"]
    out = il.close_crossfade(src, start, length, overlap)
    after = seam.seam_metrics(out)["score"]
    assert before > il.EXACT_SCORE_MAX
    assert after <= il.EXACT_SCORE_MAX, (before, after)
    # the wrap step is a natural source step
    nat = np.abs(src[start + length].astype(int) - src[start + length - 1].astype(int)).mean()
    wrap = np.abs(out[0].astype(int) - out[-1].astype(int)).mean()
    assert wrap == pytest.approx(nat, rel=1e-6)


def test_crossfade_tail_mode_when_clip_is_too_short():
    src = pan(60)
    start, length, overlap = 14, 46, 12  # 14 + 46 + 12 > 60: no frames after the window, use the ones before
    assert il.crossfade_mode(len(src), start, length, overlap) == "tail"
    out = il.close_crossfade(src, start, length, overlap)
    assert out.shape[0] == length
    assert np.array_equal(out[:length - overlap], src[start:start + length - overlap])
    # last output frame is the frame just before the window start, so the wrap is a natural step
    assert np.array_equal(out[-1], src[start - 1])
    after = seam.seam_metrics(out)["score"]
    assert after <= il.EXACT_SCORE_MAX, after


def test_crossfade_mode_choice_and_errors():
    assert il.crossfade_mode(100, 10, 48, 12) == "head"
    assert il.crossfade_mode(99, 40, 48, 12) == "tail"
    with pytest.raises(ValueError):
        il.crossfade_mode(100, 5, 90, 12)  # neither side has room
    with pytest.raises(ValueError):
        il.close_crossfade(pan(100), 0, 48, 48)  # overlap must be shorter than the loop
    with pytest.raises(ValueError):
        il.close_crossfade(pan(100), 90, 48, 12)  # window past the end


def test_crossfade_does_not_modify_input():
    src = pan(100)
    keep = src.copy()
    il.close_crossfade(src, 5, 48, 12)
    assert np.array_equal(src, keep)


def test_crossfade_zero_overlap_is_plain_window():
    src = pan(100)
    assert np.array_equal(il.close_crossfade(src, 5, 48, 0), src[5:53])


# ---------------------------------------------------------------- ping-pong

def test_pingpong_exact_length_and_order():
    src = pan(100)
    out = il.close_pingpong(src, start=7, length=48)
    k = 25
    assert out.shape[0] == 48
    assert np.array_equal(out[:k], src[7:7 + k])
    assert np.array_equal(out[k], src[7 + k - 2])
    assert np.array_equal(out[-1], src[7 + 1])  # the end frames are not repeated: wrap goes f1 -> f0


def test_pingpong_wrap_is_natural_step():
    out = il.close_pingpong(pan(100), 0, 48)
    assert seam.seam_metrics(out)["score"] <= il.EXACT_SCORE_MAX


def test_pingpong_rejects_odd_or_unfit():
    with pytest.raises(ValueError):
        il.close_pingpong(pan(100), 0, 47)
    with pytest.raises(ValueError):
        il.close_pingpong(pan(20), 0, 48)  # needs 25 source frames
    with pytest.raises(ValueError):
        il.close_pingpong(pan(100), 0, 2)


def test_exact_window_is_a_view_of_requested_frames():
    src = periodic(120, 48)
    assert np.array_equal(il.close_exact(src, 10, 48), src[10:58])
    with pytest.raises(ValueError):
        il.close_exact(src, 100, 48)
