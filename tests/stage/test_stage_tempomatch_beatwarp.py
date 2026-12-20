"""Tempo match +beatwarp: a clip with a beat map plays through the time remap that puts every key point on its beat."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from test_stage_tempomatch import MOTION, clip_, make, run  # noqa: E402
from loopkit import beatmap as bmod  # noqa: E402
from stage import tempomatch as tm  # noqa: E402

FRAMES, BEATS = 192, 16.0           # 8 s, 16 beats: 120 BPM, native to the 120 BPM music of make()/run()
PTS = [dict(frame=40, snap_beat=3.0, strength=0.9), dict(frame=100, snap_beat=8.0, strength=0.8),
       dict(frame=150, snap_beat=12.0, strength=0.7)]


def beatmap(points=PTS, offset=0.0, beats=BEATS):
    return bmod.compose(points, 120.0, int(beats), FRAMES, 24.0, offset=offset)


def mk(mode, bm, c=None):
    t = make(mode, motion=None, c=c or clip_(beats=BEATS, frames=FRAMES))
    t.beatmap_of = lambda cid: bm
    return t


def frame_at(r, beat, frames=FRAMES):
    return dict((round(b, 3), p) for b, p in r)[beat] * frames


def test_modes_include_beatwarp():
    assert tm.parse_mode("auto+beatwarp") == "auto+beatwarp" and tm.parse_mode("Half_Double+Beatwarp") == "half-double+beatwarp"
    assert tm.uses_beatwarp("auto+beatwarp") and not tm.uses_beatwarp("auto+vision") and not tm.uses_beatwarp("off")
    assert tm.base_mode("auto+beatwarp") == "auto" and not tm.uses_vision("auto+beatwarp")
    with pytest.raises(ValueError):
        tm.parse_mode("off+beatwarp")


def test_every_key_point_is_on_screen_on_its_beat():
    r = run(mk("auto+beatwarp", beatmap()), 14)
    for p in PTS:
        assert frame_at(r, p["snap_beat"]) == pytest.approx(p["frame"], abs=1.2)


def test_without_beatwarp_the_key_points_are_off_their_beats():
    r = run(mk("auto", beatmap()), 14)
    assert abs(frame_at(r, 3.0) - 40) > 3                    # frame 40 is at beat 3.33 when free-running: 4 frames off


def test_no_repeats_no_backward_steps_and_bounded_speed():
    r = run(mk("auto+beatwarp", beatmap()), 15.5)
    ps = [p for _, p in r]
    steps = [(b - a) * FRAMES for a, b in zip(ps, ps[1:])]
    assert min(steps) > 0.0                                  # never stalls or runs backwards
    free = (120.0 / 60.0 / 60.0) * (FRAMES / BEATS)          # frames per tick when free-running (0.4)
    assert max(steps) / free <= 1.0 + bmod.MAX_STRETCH + 0.05 and min(steps) / free >= 1 / (1.0 + bmod.MAX_STRETCH) - 0.05


def test_the_loop_length_is_unchanged():
    r = run(mk("auto+beatwarp", beatmap()), 17)
    d = dict((round(b, 3), p) for b, p in r)
    assert d[16.0] == pytest.approx(d[0.0 + 0.0 + 16.0], abs=1e-6)
    assert d[16.5] * FRAMES == pytest.approx(d[0.5] * FRAMES, abs=1.5)         # one loop = 16 beats


def test_offset_grid_puts_the_points_on_beats_by_starting_the_clip_in():
    pts = [dict(frame=40, snap_beat=3.3333, strength=0.9), dict(frame=100, snap_beat=8.3333, strength=0.8)]
    r = run(mk("auto+beatwarp", beatmap(pts, offset=0.3333)), 14)
    # the grid line k+0.3333 reaches the screen on music beat k
    assert frame_at(r, 3.0) == pytest.approx(40, abs=1.5) and frame_at(r, 8.0) == pytest.approx(100, abs=1.5)


def test_no_beatmap_or_a_mismatched_one_plays_as_plain_auto():
    c = clip_(beats=BEATS, frames=FRAMES)
    plain = run(make("auto", motion=None, c=c), 6)
    assert run(mk("auto+beatwarp", None), 6) == plain
    assert run(mk("auto+beatwarp", beatmap(beats=8, points=[dict(frame=40, snap_beat=3.0, strength=0.9)])), 6) == plain   # another beat count
    assert run(mk("auto+beatwarp", beatmap([])), 6) == plain


def test_plain_modes_never_read_the_beatmap():
    called = []
    t = make("auto+vision", motion=None, c=clip_(beats=BEATS, frames=FRAMES))
    t.beatmap_of = lambda cid: called.append(1) or beatmap()
    run(t, 2)
    assert not called


def test_off_default_is_untouched():
    c = clip_(beats=BEATS, frames=FRAMES)
    assert run(mk("off", beatmap()), 6) == run(make("off", motion=None, c=c), 6)
