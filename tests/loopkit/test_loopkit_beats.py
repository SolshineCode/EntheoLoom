"""loopkit.beats: beat and frame arithmetic. Pure maths, no I/O."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import beats as b  # noqa: E402


def test_frames_per_beat():
    assert b.frames_per_beat(120, 30) == 15
    assert b.frames_per_beat(120, 24) == 12
    assert b.frames_per_beat(128, 30) == pytest.approx(14.0625)


def test_beats_to_frames_whole():
    assert b.beats_to_frames(8, 120, 30) == 120
    assert isinstance(b.beats_to_frames(8, 120, 30), int)
    assert b.beats_to_frames(16, 120, 24) == 192


def test_beats_to_frames_rejects_fraction():
    with pytest.raises(ValueError):
        b.beats_to_frames(8, 128, 30)  # 112.5 frames


@pytest.mark.parametrize("bad", [(0, 120, 30), (8, 0, 30), (8, 120, 0), (-1, 120, 30)])
def test_rejects_nonpositive(bad):
    with pytest.raises(ValueError):
        b.beats_to_frames(*bad)


def test_nearest_beats():
    assert b.nearest_beats(120, 120, 30) == 8
    assert b.nearest_beats(130, 120, 30) == 8
    assert b.nearest_beats(200, 120, 30) == 16  # 13.3 beats: 16 is closer than 8
    assert b.nearest_beats(1, 120, 30) == 1
    assert b.nearest_beats(5000, 120, 30) == 64
    assert b.nearest_beats(100, 120, 30, allowed=(4, 8)) == 8


def test_nearest_beats_tie_prefers_smaller():
    # 6 beats is equidistant from 4 and 8
    assert b.nearest_beats(90, 120, 30, allowed=(4, 8)) == 4


# ----------------------------------------------------------------------------- schema round: rational fps, tolerance, derived bpm
import numpy as np  # noqa: E402
from fractions import Fraction  # noqa: E402


@pytest.mark.parametrize("raw,want", [
    (30, Fraction(30)), (30.0, Fraction(30)), (29.97, Fraction(30000, 1001)), (23.976, Fraction(24000, 1001)),
    (59.94, Fraction(60000, 1001)), (29.97002997003, Fraction(30000, 1001)), ("30000/1001", Fraction(30000, 1001)),
    ("24", Fraction(24)), ({"num": 30000, "den": 1001}, Fraction(30000, 1001)), (Fraction(25), Fraction(25)),
    (np.float64(30.0), Fraction(30)), (12.5, Fraction(25, 2)), (24.00000000001, Fraction(24)),
])
def test_fps_fraction_accepts(raw, want):
    assert b.fps_fraction(raw) == want


@pytest.mark.parametrize("raw", [0, -1, float("nan"), float("inf"), True, "abc", "1/0", "30/-1", 5000, 29.123456,
                                 {"num": 0, "den": 1}, {"num": 1.5, "den": 1}, {"num": 30}, None, [30]])
def test_fps_fraction_rejects(raw):
    with pytest.raises(ValueError):
        b.fps_fraction(raw)


def test_beats_to_frames_tolerates_float_noise_and_numpy():
    assert b.beats_to_frames(8, 120.00000000000001, 30) == 120
    assert b.beats_to_frames(np.float64(8), np.float64(120), np.float64(30)) == 120


def test_beats_to_frames_ntsc():
    # 30000/1001 fps at 120 BPM: 15.0150... frames per beat, 8 beats is not whole
    with pytest.raises(ValueError):
        b.beats_to_frames(8, 120, 29.97)
    # but 1001 beats of 4/... is whole only for exact multiples: 60000/1001 fps, 120 BPM, 1001 beats = 30000 frames
    assert b.beats_to_frames(1001, 120, "60000/1001") == 30000


def test_derived_bpm():
    assert b.derived_bpm(120, 8, 30) == pytest.approx(120.0)
    assert b.derived_bpm(83, 4, 30) == pytest.approx(4 * 60 * 30 / 83)
    assert b.derived_bpm(120, 8, 29.97) == pytest.approx(8 * 60 * (30000 / 1001) / 120)


@pytest.mark.parametrize("bad", [(0, 8, 30), (120, 0, 30), (120, 8, 0), (120, float("nan"), 30), (1.5, 8, 30)])
def test_derived_bpm_rejects(bad):
    with pytest.raises(ValueError):
        b.derived_bpm(*bad)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "x", None])
def test_nonfinite_or_junk_rejected_with_message(bad):
    with pytest.raises(ValueError, match="finite|number"):
        b.frames_per_beat(bad, 30)
    with pytest.raises(ValueError):
        b.beats_to_frames(8, 120, bad)
