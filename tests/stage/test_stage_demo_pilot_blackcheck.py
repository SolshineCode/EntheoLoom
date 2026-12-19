"""The demo pilot's frame check must fail a recording that is black: leading black over the allowance (1 s), black
over 10% of the take, or too few frames measured against the take's length. Synthetic frame arrays, and real
synthetic MP4s made with ffmpeg (skipped when ffmpeg is not installed)."""
import shutil
import subprocess

import numpy as np
import pytest

from stage import demo_pilot as dp
from stage import quality as q

FPS = 30
H, W = 9, 16


def lit(n, seed=0):
    """`n` lit frames that all differ (no repeats)."""
    rng = np.random.default_rng(seed)
    return rng.integers(60, 255, (n, H, W), dtype=np.uint8)


def black(n):
    return np.zeros((n, H, W), np.uint8)


def verdict(frames, expected=None):
    return dp.frame_verdict(dp.repeat_stats(frames), expected=expected, fps=FPS)


def test_the_limits_are_named_constants():
    assert dp.MAX_LEAD_BLACK_S == 1.0
    assert dp.MAX_BLACK_PCT == 10.0
    assert dp.MIN_MEASURED == 0.8


def test_stats_count_leading_and_total_black_and_all_frames():
    a = np.concatenate([black(10), lit(50), black(5), lit(35)])
    s = dp.repeat_stats(a)
    assert s["leading_black"] == 10 and s["black"] == 15 and s["total"] == 100 and s["frames"] == 90
    assert s["black_pct"] == pytest.approx(15.0)


def test_a_clean_take_passes():
    assert verdict(lit(600), expected=600) == ""


def test_up_to_one_second_of_leading_black_passes():
    assert verdict(np.concatenate([black(FPS), lit(570)]), expected=600) == ""


def test_more_than_one_second_of_leading_black_fails():
    why = verdict(np.concatenate([black(FPS + 1), lit(569)]), expected=600)
    assert "leading black" in why


def test_the_allowance_is_configurable(monkeypatch):
    a = np.concatenate([black(2 * FPS), lit(540)])
    assert "leading black" in verdict(a, expected=600)
    monkeypatch.setattr(q, "MAX_LEAD_BLACK_S", 3.0)          # the limit lives in stage.quality (the report card's)
    assert verdict(a, expected=600) == ""


def test_a_wholly_black_take_fails():
    why = verdict(black(601), expected=600)
    assert why and "leading black" in why and "black" in why and "measured" in why


def test_the_reported_failure_fails_17_of_20_seconds_black():
    why = verdict(np.concatenate([black(510), lit(91)]), expected=600)
    assert "leading black" in why and "measured" in why


def test_black_in_the_middle_over_ten_percent_fails():
    a = np.concatenate([lit(250), black(70), lit(280)])       # 11.7% black, none of it leading
    s = dp.repeat_stats(a)
    assert s["leading_black"] == 0
    why = dp.frame_verdict(s, expected=600, fps=FPS)
    assert "black" in why and "leading" not in why


def test_too_few_frames_measured_against_the_take_fails():
    why = verdict(lit(400), expected=600)                      # 66% of the take: a truncated file
    assert "measured" in why


def test_without_an_expected_count_the_decoded_count_is_used():
    assert verdict(lit(300)) == ""
    assert "measured" in verdict(np.concatenate([black(100), lit(200)]))


def test_no_frames_at_all_fails():
    assert dp.frame_verdict(dp.repeat_stats(black(0)), expected=600, fps=FPS)


def test_the_old_limits_still_apply():
    a = lit(600)
    a[100:140] = a[100]                                         # a 39-frame freeze
    assert "freeze" in verdict(a, expected=600)


# ---------------------------------------------------------------- real synthetic MP4s
FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not installed")


def make_mp4(path, parts):
    """`parts`: [(kind, seconds)], kind "black" or "lit" (a moving test pattern). 30 fps, 160x90."""
    args, labels = [], []
    for i, (kind, sec) in enumerate(parts):
        src = (f"color=c=black:s=160x90:r={FPS}:d={sec}" if kind == "black"
               else f"testsrc2=s=160x90:r={FPS}:d={sec}")
        args += ["-f", "lavfi", "-i", src]
        labels.append(f"[{i}:v]")
    fc = "".join(labels) + f"concat=n={len(parts)}:v=1:a=0[v]"
    subprocess.run([FFMPEG, "-v", "error", "-y", *args, "-filter_complex", fc, "-map", "[v]", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def check(path, seconds):
    s = dp.check_recording(path, FFMPEG)
    return s, dp.frame_verdict(s, expected=round(seconds * FPS), fps=FPS)


@needs_ffmpeg
def test_mp4_clean_passes(tmp_path):
    s, why = check(make_mp4(tmp_path / "clean.mp4", [("lit", 6)]), 6)
    assert why == "" and s["leading_black"] == 0


@needs_ffmpeg
def test_mp4_half_a_second_of_leading_black_passes(tmp_path):
    s, why = check(make_mp4(tmp_path / "lead05.mp4", [("black", 0.5), ("lit", 5.5)]), 6)
    assert why == "" and 10 <= s["leading_black"] <= 20


@needs_ffmpeg
def test_mp4_mostly_black_fails(tmp_path):
    s, why = check(make_mp4(tmp_path / "mostly.mp4", [("black", 5), ("lit", 1)]), 6)
    assert "leading black" in why and "measured" in why


@needs_ffmpeg
def test_mp4_wholly_black_fails(tmp_path):
    s, why = check(make_mp4(tmp_path / "black.mp4", [("black", 6)]), 6)
    assert s["frames"] == 0 and "leading black" in why and "measured" in why


@needs_ffmpeg
def test_mp4_black_gap_in_the_middle_fails(tmp_path):
    s, why = check(make_mp4(tmp_path / "gap.mp4", [("lit", 2), ("black", 1), ("lit", 3)]), 6)
    assert s["leading_black"] == 0 and "black" in why


@needs_ffmpeg
def test_mp4_shorter_than_the_take_fails(tmp_path):
    s, why = check(make_mp4(tmp_path / "short.mp4", [("lit", 4)]), 6)
    assert "measured" in why
