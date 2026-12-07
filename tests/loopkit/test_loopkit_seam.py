"""loopkit.seam: mad_lowres_v1 loop-closure metrics and best loop window search on synthetic arrays."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import seam  # noqa: E402

H, W, P = 16, 64, 8


def periodic(n, period=P, seed=0, noise=0.0):
    """A pattern that moves one 8-pixel block per frame, so the low-res frames are an exact roll."""
    rng = np.random.default_rng(seed)
    base = rng.random((H, W, 3), dtype=np.float32)
    shift = W // period
    f = np.stack([np.roll(base, shift * i, axis=1) for i in range(n)])
    if noise:
        f = f + rng.normal(0, noise, f.shape).astype(np.float32)
    return f


def test_clean_periodic_is_about_one_no_stall():
    m = seam.seam_metrics(periodic(P))
    assert m["metric"] == "mad_lowres_v1"
    assert m["score"] == pytest.approx(1.0, abs=1e-3)
    assert m["accel"] == pytest.approx(1.0, abs=1e-3)
    assert m["stall"] is False
    assert isinstance(seam.seam_score(periodic(P)), float)


def test_noisy_periodic_is_still_near_one():
    m = seam.seam_metrics(periodic(P, noise=0.05))
    assert 0.7 < m["score"] < 1.4 and m["stall"] is False


def test_noisy_ramp_with_jump_is_high():
    rng = np.random.default_rng(3)
    ramp = np.stack([np.full((H, W, 3), i / 30, np.float32) + rng.normal(0, 0.005, (H, W, 3)).astype(np.float32)
                     for i in range(30)])
    m = seam.seam_metrics(ramp)
    assert m["score"] > 10 and m["stall"] is False


def test_duplicated_closing_frame_is_a_stall():
    f = periodic(P)
    f = np.concatenate([f, f[:1]])
    m = seam.seam_metrics(f)
    assert m["stall"] is True and m["score"] == pytest.approx(0.0, abs=1e-6)


def test_still_clip():
    m = seam.seam_metrics(np.zeros((4, H, W, 3), np.float32))
    assert m == {"metric": "mad_lowres_v1", "score": None, "accel": None, "stall": False}
    assert seam.seam_score(np.zeros((4, H, W, 3), np.float32)) is None


def test_zero_median_with_wrap_is_capped_not_inf():
    f = np.zeros((6, H, W, 3), np.float32)
    f[-1] = 1.0
    m = seam.seam_metrics(f)
    assert m["score"] == 1e6 and np.isfinite(m["score"])


def test_score_is_capped():
    f = np.zeros((6, H, W, 3), np.float32)
    f[:, :, :, :] = np.arange(6, dtype=np.float32).reshape(6, 1, 1, 1) * 1e-9
    f[-1] = 1e9
    assert seam.seam_metrics(f)["score"] <= 1e6


def test_accepts_iterable_uint8_gray_rgba_and_odd_sizes():
    f = (periodic(P) * 255).astype(np.uint8)
    assert seam.seam_score(iter(list(f))) == pytest.approx(seam.seam_score(f), rel=1e-6)
    gray = np.random.default_rng(0).random((5, 21, 37)).astype(np.float32)  # not divisible by 8, 2-D frames
    assert seam.seam_metrics(gray)["score"] is not None
    rgba = np.random.default_rng(0).random((5, 10, 11, 4)).astype(np.float32)
    assert seam.seam_metrics(rgba)["score"] is not None


def test_tiny_frames_below_block_size():
    f = np.random.default_rng(0).random((5, 3, 3, 3)).astype(np.float32)
    assert seam.seam_metrics(f)["score"] is not None


def test_uint8_does_not_wrap_around():
    a = np.zeros((H, W, 3), np.uint8)
    b = np.full((H, W, 3), 10, np.uint8)
    assert seam.seam_score([a, b, a, b]) == pytest.approx(1.0)


def test_fewer_than_three_frames_raises():
    with pytest.raises(ValueError):
        seam.seam_metrics(periodic(2))
    with pytest.raises(ValueError):
        seam.seam_score([])


def test_local_steps_only_use_first_and_last_four():
    # slow ends that close cleanly around a fast middle: a global median step (~0.5) would give a score near 0.02
    slow = [np.full((H, W, 3), 0.01 * i, np.float32) for i in range(6)]
    fast = [np.full((H, W, 3), 0.5 + (i % 2) * 0.5, np.float32) for i in range(30)]
    tail = [np.full((H, W, 3), 0.01 * k, np.float32) for k in (5, 4, 3, 2, 1)]
    m = seam.seam_metrics(slow + fast + tail)
    assert 0.5 < m["score"] < 2.0


def test_best_loop_windows_finds_periodic_part():
    drift = np.stack([np.full((H, W, 3), 0.01 * i, np.float32) for i in range(5)])
    seq = np.concatenate([drift, periodic(24, seed=2)])
    out = seam.best_loop_windows(seq, [P, 16])
    assert set(out) == {P, 16}
    start, score = out[P]
    assert start >= 5 and score == pytest.approx(1.0, abs=1e-3)
    assert out[16][0] >= 5


def test_best_loop_windows_ties_take_earliest():
    assert seam.best_loop_windows(periodic(24), [P])[P][0] == 0


def test_window_cost_penalises_stalls_and_jumps():
    c = seam._cost
    assert c(None) == 0.0 and c(1.0) == 0.0
    assert c(0.0) > c(0.5) > c(1.0) and c(100.0) > c(2.0) > c(1.0)


def test_best_loop_windows_bad_lengths():
    seq = periodic(10)
    with pytest.raises(ValueError):
        seam.best_loop_windows(seq, [11])
    with pytest.raises(ValueError):
        seam.best_loop_windows(seq, [2])
