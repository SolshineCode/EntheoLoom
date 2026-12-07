"""Any-tempo frame rounding, start_s / search_s windows, streaming crossfade memory, provenance.extra."""
import gc
import sys
import weakref
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from loopkit import beats as bt  # noqa: E402
from loopkit import ingest_loops as il  # noqa: E402
from loopkit import sidecar as sc  # noqa: E402
from test_loopkit_ingest_plan import pan  # noqa: E402


# ---------------------------------------------------------------- frame rounding

def test_window_frames_rounds_half_up():
    # 8 beats at 128 BPM and 30 fps is exactly 112.5 frames. The rule is half up (floor(x + 1/2)), so 113.
    assert il.window_frames(8, 128, 30, "nearest") == 113
    assert il.window_frames(8, 174, 30, "nearest") == 83  # 82.76
    assert il.window_frames(8, 120, 30, "nearest") == 120
    assert il.window_frames(8, 120, 24, "exact") == 96
    with pytest.raises(ValueError):
        il.window_frames(8, 128, 30, "exact")
    with pytest.raises(ValueError):
        il.window_frames(8, 128, 30, "sideways")


def test_derived_bpm_matches_rounded_frames():
    n = il.window_frames(8, 128, 30, "nearest")
    assert bt.derived_bpm(n, 8, 30) == pytest.approx(8 * 60 * 30 / 113)
    assert sc.new_sidecar(video="a.mp4", width=160, height=96, fps=30, frames=n, beats=8,
                          codec="h264_intra")["bpm"] == pytest.approx(127.433628, abs=1e-5)


def test_plan_nearest_uses_rounded_length_and_exact_skips():
    f = pan(220)
    assert il.plan_loops(f, 30, bpm=128, beat_lengths=(8,)) == []  # exact: 112.5 is not whole
    c = il.plan_loops(f, 30, bpm=128, beat_lengths=(8,), frame_rounding="nearest")
    assert len(c) == 1 and c[0].frames == 113 and c[0].beats == 8
    c = il.plan_loops(f, 30, bpm=174, beat_lengths=(8,), frame_rounding="nearest")
    assert c[0].frames == 83


def test_nearest_respects_minimum_and_fit():
    f = pan(100)
    assert il.plan_loops(f, 30, bpm=128, beat_lengths=(0.1,), frame_rounding="nearest") == []
    # 113 + overlap 14 = 127 > 100
    assert il.plan_loops(f, 30, bpm=128, beat_lengths=(8,), frame_rounding="nearest") == []


# ---------------------------------------------------------------- start_s / search_s

def _crafted():
    """A pan whose window 30..77 (48 frames) closes cleanly: frame 77 is made to precede frame 30 naturally."""
    f = pan(150).copy()
    f[77] = f[29]
    return f


def test_start_s_exact_start_no_search():
    f = _crafted()
    c = il.plan_loops(f, 24, beat_lengths=(4,), start_s=1.0)  # 24 fps: frame 24
    assert len(c) == 1 and c[0].start == 24 and c[0].closure == "crossfade"


def test_start_s_with_search_finds_best_seam_in_range():
    f = _crafted()
    c = il.plan_loops(f, 24, beat_lengths=(4,), start_s=1.0, search_s=0.5)  # frames 12..36
    assert c[0].start == 30 and c[0].closure == "exact"
    far = il.plan_loops(f, 24, beat_lengths=(4,), start_s=3.0, search_s=0.25)  # frames 66..78: does not include 30
    assert 66 <= far[0].start <= 78


def test_start_s_window_that_does_not_fit_is_skipped_and_clamped():
    f = pan(100)
    assert il.plan_loops(f, 24, beat_lengths=(4,), start_s=3.0) == []  # 72 + 48 + 12 > 100
    c = il.plan_loops(f, 24, beat_lengths=(4,), start_s=1.5, search_s=3.0)  # range clamps to 0..40
    assert 0 <= c[0].start <= 100 - 48 - 12


# ---------------------------------------------------------------- streaming crossfade

def _src(frames):
    return lambda s, c: iter(frames[s:s + c])


@pytest.mark.parametrize("n,start,length,overlap", [(120, 10, 48, 12), (60, 14, 46, 12), (100, 5, 48, 0)])
def test_stream_crossfade_matches_array_version(n, start, length, overlap):
    f = pan(n)
    got = np.stack(list(il.stream_crossfade(_src(f), n, start, length, overlap)))
    assert np.array_equal(got, il.close_crossfade(f, start, length, overlap))


@pytest.mark.parametrize("n,start", [(120, 10), (60, 14)])
def test_stream_crossfade_holds_only_overlap_plus_a_few_frames(n, start):
    base = pan(n)
    refs = []

    def source(s, c):
        for i in range(s, s + c):
            a = base[i].copy()
            refs.append(weakref.ref(a))
            yield a

    overlap, length, peak, count = 12, 46, 0, 0
    for out in il.stream_crossfade(source, n, start, length, overlap):
        count += 1
        gc.collect()
        peak = max(peak, sum(r() is not None for r in refs))
        del out
    assert count == length
    assert peak <= overlap + 4, peak


def test_stream_crossfade_short_source_is_an_error():
    f = pan(120)
    with pytest.raises(RuntimeError):
        list(il.stream_crossfade(lambda s, c: iter(f[s:s + c - 1]), 120, 10, 48, 12))


# ---------------------------------------------------------------- provenance.extra

def test_sidecar_keeps_provenance_extra_object():
    d = sc.new_sidecar(video="a.mp4", width=160, height=96, fps=24, frames=48, beats=4, codec="h264_intra",
                       provenance={"extra": {"scene": "kene", "params": {"a": 1.5, "b": [1, 2]}}})
    assert d["provenance"]["extra"] == {"scene": "kene", "params": {"a": 1.5, "b": [1, 2]}}
    assert sc.validate(d) == d
    d2 = sc.new_sidecar(video="a.mp4", width=160, height=96, fps=24, frames=48, beats=4, codec="h264_intra",
                        provenance={"extra": "not an object"})
    assert "extra" not in d2["provenance"]
