"""stage.tempomatch: playing a clip with a known tempo against the music's tempo (rate folding, phase lock) and its
use in the transport. Pure Python."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from stage import model as md  # noqa: E402
from stage import tempomatch as tm  # noqa: E402
from stage import transport as tp  # noqa: E402


# ---------------------------------------------------------------- the pure rules

def test_modes():
    assert tm.parse_mode(None) == "off" and tm.parse_mode("AUTO") == "auto" and tm.parse_mode("half-double") == "half-double"
    assert tm.parse_mode("half_double") == "half-double"
    for bad in ("fast", "on", "2x"):
        with pytest.raises(ValueError):
            tm.parse_mode(bad)


@pytest.mark.parametrize("music,clip,j", [
    (120, 120, 0), (130, 120, 0), (90, 120, 0), (85, 120, 0),
    (80, 120, -1),            # 0.67 is under 0.7: two clip beats a music beat (rate 1.33)
    (60, 120, -1), (30, 120, -2), (170, 120, 1),         # 1.42 is over 1.4: one clip beat takes two music beats
    (180, 120, 1), (240, 120, 1),
])
def test_fold_picks_the_power_of_two_that_keeps_the_rate_in_range(music, clip, j):
    got = tm.fold_exponent(music / clip, "auto")
    assert got == j
    assert 0.7 - 1e-9 <= (music / clip) / 2 ** got <= 1.4 + 1e-9


def test_half_double_never_goes_beyond_one_octave():
    assert tm.fold_exponent(0.25, "half-double") == -1
    assert tm.fold_exponent(4.0, "half-double") == 1
    assert tm.fold_exponent(0.25, "auto") == -2
    assert tm.fold_exponent(1.0, "off") == 0


def test_fold_hysteresis_keeps_the_choice_near_a_boundary():
    # 1.43 is just over 1.4: a clip already at j=0 stays there until it is clearly out (over 10 %)
    assert tm.fold_exponent(1.43, "auto", current=0) == 0
    assert tm.fold_exponent(1.43, "auto", current=None) == 1
    assert tm.fold_exponent(1.7, "auto", current=0) == 1


def test_rate_is_the_fold_of_the_ratio():
    assert tm.matched_rate(120, 120, "auto") == pytest.approx(1.0)
    assert tm.matched_rate(70, 158.15, "auto") == pytest.approx(70 / 158.15 * 2)         # two clip beats a music beat
    assert tm.matched_rate(100, 100, "off") == 1.0


def test_relock_moves_a_little_each_frame_and_arrives():
    d = 0.3                       # beats off the grid
    n = 0
    while abs(d) > 1e-4 and n < 2000:
        step = tm.relock(d, 1.0, 1 / 30)
        assert abs(step) <= 0.08 * (1 / 30) + 1e-12          # at most 8 % of a frame's beats: no visible jump
        d += step
        n += 1
    assert abs(d) <= 1e-4 and n > 20
    assert tm.relock(0.0, 1.0, 0.05) == 0.0


def test_relock_goes_the_short_way_round_the_grid():
    assert tm.relock(0.9, 1.0, 1 / 30) > 0       # 0.9 off is 0.1 early: move forward
    assert tm.relock(0.1, 1.0, 1 / 30) < 0
    assert tm.relock(0.2, 0.25, 1 / 30) != 0     # a quarter-beat grid: 0.2 is 0.05 early


# ---------------------------------------------------------------- the transport

def clip_(beats=8.0, frames=192, fps=24.0, name="c"):
    return dict(id=f"id-{name}", name=name, beats=beats, frames=frames, fps=fps)     # 8 beats in 8 s: 60 BPM


MOTION = {"source": "estimated", "confidence": 0.9, "phase_offset_beats": 0.25, "phase_strength": 0.8, "bpm": 60.0}


def make(mode="off", known=True, motion=MOTION, c=None):
    comp = md.Composition.new(layers=1, columns=2)
    comp.apply(dict(cmd="slot_set", deck=0, layer=0, column=0, clip=c or clip_()))
    comp.apply(dict(cmd="layer_set", layer=0, transition=dict(kind="cut", beats=0)))
    t = tp.Transport(comp, seed=1)
    t.tempo_match, t.tempo_known = mode, known
    t.motion_of = lambda cid: motion
    t.tick(1 / 60, dict(beat=0.0, bpm=120.0, epoch=0), {})
    t.cue_column(0, 0)
    t.go("now")
    return t


def run(t, beats, bpm=120.0, fps=60, start=0.0):
    """Step the transport over `beats` of clock at `bpm`; returns [(beat, position)]."""
    out, beat = [], start
    dbeat = bpm / 60.0 / fps
    for _ in range(int(beats / dbeat)):
        beat += dbeat
        plan = t.tick(1 / fps, dict(beat=beat, bpm=bpm, epoch=0), {})
        out.append((beat, plan["layers"][0]["draws"][0]["position"]))
    return out


def test_off_is_exactly_the_old_behaviour():
    a = run(make("off"), 6)
    b = run(make("off", known=False, motion=None), 6)
    assert a == b
    # an 8-beat clip takes 8 clock beats a loop: position 0.5 after 4 beats
    pos = dict((round(b_, 3), p) for b_, p in a)
    assert pos[4.0] == pytest.approx(0.5, abs=0.01)


def test_unknown_music_tempo_leaves_it_alone_even_in_auto():
    assert run(make("auto", known=False), 5) == run(make("off"), 5)


def test_auto_folds_a_slow_clip_against_fast_music():
    # a 60 BPM clip (8 beats in 8 s) under 120 BPM music: unfolded it would run at 2x. Folded, one clip beat takes two
    # music beats (j = +1), so it plays at its own speed and a loop is 16 clock beats.
    t = make("auto", motion=None)
    pos = dict((round(b_, 3), p) for b_, p in run(t, 9))
    assert pos[4.0] == pytest.approx(0.25, abs=0.01)
    assert pos[8.0] == pytest.approx(0.5, abs=0.01)


def test_phase_lock_puts_a_motion_peak_on_the_launch_beat():
    t = make("auto", motion=dict(MOTION, bpm=120.0, phase_offset_beats=0.25),
             c=clip_(beats=8.0, frames=96))             # an 8-beat clip, 120 BPM: j = 0
    r = run(t, 4)
    # the first peak sits at clip beat 0.25 (frame 3 of 12 a beat). Starting phase is shifted a quarter beat in.
    assert r[0][1] == pytest.approx(0.25 / 8, abs=0.01)
    # one clip beat later (one music beat) the playhead is again a whole beat from a peak
    pos1 = dict((round(b_, 3), p) for b_, p in r)[1.0]
    assert pos1 == pytest.approx(1.25 / 8, abs=0.01)


def test_no_visible_jump_when_the_tempo_changes_the_fold():
    t = make("auto", motion=None)
    worst = 0.0
    prev = None
    beat, bpm = 0.0, 120.0
    for i in range(1200):
        bpm = 120.0 if i < 400 else 220.0                 # a clean tap to nearly double
        beat += bpm / 60.0 / 60
        plan = t.tick(1 / 60, dict(beat=beat, bpm=bpm, epoch=0), {})
        p = plan["layers"][0]["draws"][0]["position"]
        if prev is not None:
            d = abs(p - prev)
            d = min(d, 1 - d)                              # a loop wrap is not a jump
            worst = max(worst, d)
        prev = p
    assert worst < 0.02                                    # the playhead stays continuous across the fold change


def test_half_double_mode_only_folds_by_one_octave():
    t = make("half-double", motion=None, c=clip_(beats=8.0, frames=192))      # 60 BPM clip
    r = dict((round(b_, 2), p) for b_, p in run(t, 4, bpm=480))               # 480 vs 60: three octaves, one allowed
    assert r[4.0] == pytest.approx(4.0 / 16.0, abs=0.01)                      # j = +1: the loop is 16 clock beats


def test_the_stored_tempo_wins_over_a_motion_reading_that_disagrees():
    """The sidecar's beats/frames/fps (user or ingest) decide the clip's tempo; motion.bpm is never used for the fold,
    and a low-confidence block does not even move the phase."""
    weak = dict(MOTION, bpm=200.0, confidence=0.2, phase_offset_beats=0.5)
    a = run(make("auto", motion=weak, c=clip_(beats=19.0, frames=173)), 6, bpm=80)
    b = run(make("auto", motion=None, c=clip_(beats=19.0, frames=173)), 6, bpm=80)
    assert a == b
    # 19 beats in 173 frames at 24 fps is 158.15 BPM; 80 BPM music folds it to one clip beat per half music beat
    assert tm.fold_exponent(80 / (19 * 60 * 24 / 173), "auto") == -1
