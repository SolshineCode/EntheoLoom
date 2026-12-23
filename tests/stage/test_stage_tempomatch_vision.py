"""Tempo match with a vision anchor (loopkit.vision): when a clip's motion has no confident peak, the phase can lock to
the strongest vision event instead. Opt-in through the `+vision` modes of --tempo-match; the default is untouched."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from test_stage_engine import CLIP, env, make_clip, run as erun, send  # noqa: E402,F401
from test_stage_tempomatch import MOTION, clip_, make, run  # noqa: E402
from loopkit import library as lk_lib  # noqa: E402
from loopkit import sidecar as lk_sc  # noqa: E402
from stage import library as sl  # noqa: E402
from stage import tempomatch as tm  # noqa: E402

WEAK = dict(MOTION, confidence=0.1, phase_strength=0.05, phase_offset_beats=0.6)
VISION = dict(status="ok", backend="local", anchor=dict(frame=30, t=1.25, label="opens", kind="reveal", strength=0.9,
                                                       beat_pos=3.4, phase_beats=0.4, confidence=0.85))


def test_modes_include_the_vision_family():
    assert tm.parse_mode("auto+vision") == "auto+vision" and tm.parse_mode("Half_Double+Vision") == "half-double+vision"
    assert tm.base_mode("auto+vision") == "auto" and tm.base_mode("off") == "off"
    assert tm.uses_vision("auto+vision") and not tm.uses_vision("auto") and not tm.uses_vision("off")
    with pytest.raises(ValueError):
        tm.parse_mode("off+vision")
    assert tm.fold_exponent(0.25, "half-double+vision") == -1 and tm.fold_exponent(1.0, "auto+vision") == 0


def test_phase_prefers_confident_motion_then_vision_then_none():
    assert tm.phase_beats(MOTION, VISION) == pytest.approx(0.25)           # confident motion wins
    assert tm.phase_beats(WEAK, VISION) == pytest.approx(0.4)              # weak motion: the vision anchor
    assert tm.phase_beats(None, VISION) == pytest.approx(0.4)
    assert tm.phase_beats(WEAK, None) == 0.0 and tm.phase_beats(None, None) == 0.0
    assert tm.phase_beats(WEAK) == 0.0                                      # the old call is unchanged


@pytest.mark.parametrize("v", [
    dict(VISION, status="failed"), dict(VISION, anchor=None), dict(VISION, anchor=dict(VISION["anchor"], confidence=0.2)),
    dict(VISION, anchor=dict(VISION["anchor"], phase_beats=float("nan"))), dict(VISION, anchor="x"), "x", 5,
])
def test_an_untrusted_anchor_is_ignored(v):
    assert tm.phase_beats(WEAK, v) == 0.0


def pos_after(t, beats):
    return dict((round(b, 3), p) for b, p in run(t, beats))


def test_vision_mode_locks_the_anchor_phase_when_motion_is_weak():
    c = clip_(beats=8.0, frames=96)                                         # 8 beats, 120 BPM: j = 0
    t = make("auto+vision", motion=WEAK, c=c)
    t.vision_of = lambda cid: VISION
    r = run(t, 2)
    assert r[0][1] == pytest.approx(0.4 / 8, abs=0.01)                      # started 0.4 beat in: the anchor is on the launch beat


def test_plain_auto_ignores_vision_even_when_it_is_there():
    c = clip_(beats=8.0, frames=96)
    t = make("auto", motion=WEAK, c=c)
    t.vision_of = lambda cid: VISION
    base = make("auto", motion=WEAK, c=c)
    assert run(t, 2) == run(base, 2)


def test_vision_mode_still_prefers_confident_motion():
    c = clip_(beats=8.0, frames=96)
    t = make("auto+vision", motion=MOTION, c=c)
    t.vision_of = lambda cid: VISION
    assert run(t, 1)[0][1] == pytest.approx(0.25 / 8, abs=0.01)


def test_vision_mode_without_a_vision_block_equals_auto():
    c = clip_(beats=8.0, frames=96)
    t = make("auto+vision", motion=None, c=c)
    t.vision_of = lambda cid: None
    assert run(t, 3) == run(make("auto", motion=None, c=c), 3)


def test_engine_reads_the_vision_block_and_follows_audio_in_plus_vision(env):
    cid = make_clip(env.root, "vi-clip", beats=4)
    p = lk_lib.clip_paths(env.root, "vi-clip").sidecar
    d = lk_sc.load(p)
    d["vision"] = dict(VISION, method="vision-v1", model="m", title="t", description="", tags=[], events=[], beat_events=[],
                       bpm=120.0, latency_s=1.0, note="")
    d["vision"]["anchor"] = dict(frame=3, t=0.125, label="opens", kind="reveal", strength=0.9, beat_pos=0.25, phase_beats=0.25, confidence=0.85)
    lk_sc.save(p, d)
    lib = sl.Library(env.root)
    lib.rescan()
    env.library = lib
    assert env._clip_vision(cid)["anchor"]["phase_beats"] == 0.25
    assert env._clip_vision("nope") is None
    send(env, dict(cmd="settings", tempo_match="auto+vision"))
    assert env.tempo_match == "auto+vision"
    erun(env)
    assert env.transport.vision_of(cid)["status"] == "ok"
    send(env, dict(cmd="settings", tempo_match="vision"))
    assert env.tempo_match == "auto+vision"                                  # a bad value is refused, the setting stays
