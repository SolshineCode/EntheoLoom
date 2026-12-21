"""--tempo-match in the offline render: the soundtrack's tempo is the music's tempo, so a clip with its own tempo is
folded and phase-locked against it. GL is faked (the plan is the picture)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage import offline as off  # noqa: E402
from stage import offline_audio as oa  # noqa: E402
from tests.stage.test_stage_offline import make_clip  # noqa: E402
from tests.stage.test_stage_offline_audio import FakeAsk, ListSink, SR, click_track  # noqa: E402


class PosRenderer:
    """Records the playhead position of the first draw of every frame."""

    def __init__(self, clock):
        self.clock, self.rows = clock, []

    def __call__(self, plan, dt):
        d = [d for layer in plan.get("layers") or () for d in layer.get("draws") or ()]
        self.rows.append((float(plan.get("beat", 0.0)), d[0]["position"] if d else None, d[0].get("clip_id") if d else None))
        return np.zeros((2, 4, 3), np.uint8)

    def close(self):
        pass


def drive(tmp_path, bpm, mode, seconds=14.0, fps=30, frames=48, beats=4):
    lib = tmp_path / "lib"
    make_clip(lib, "hero-4b", beats=beats, frames=frames)         # 4 beats in 2 s: a 120 BPM clip
    for n in ("a-4b", "b-4b"):
        make_clip(lib, n, beats=4, frames=48)
    from stage.library import Library
    library = Library(lib)
    library.rescan()
    x = click_track(seconds, bpm=bpm, first=0.5)
    clock = off.FixedStepClock(fps)
    mv = oa.MusicVideo(lib, tmp_path / "state", clock, x, SR, oa.BeatGrid(bpm, 0.5), library=library, tempo_match=mode)
    rend = PosRenderer(clock)
    try:
        mv.run(rend, ListSink(), FakeAsk(), hero="hero-4b", clips=["a-4b", "b-4b"], extras=[], seconds=seconds,
               cut_bars=4, hero_every=8, preset="off", log=lambda line: None)
    finally:
        mv.close()
        library.close()
    return rend.rows, mv


def advance_per_beat(rows, b0=2.0, b1=3.0):
    """Mean playhead advance per clock beat (fraction of the loop) between beats b0 and b1, hero on screen."""
    pts = [(b, p) for b, p, _ in rows if p is not None and b0 <= b <= b1]
    (ba, pa), (bb, pb) = pts[0], pts[-1]
    d = pb - pa
    d -= np.floor(d)                      # the loop wraps
    return d / (bb - ba)


def test_off_keeps_the_clip_on_its_beats_count(tmp_path):
    rows, mv = drive(tmp_path, bpm=60.0, mode="off")
    assert mv.engine.tempo_match == "off"
    assert advance_per_beat(rows) == pytest.approx(1 / 4, abs=0.02)        # 4 beats a loop, whatever the tempo


def test_auto_plays_a_120_bpm_clip_at_two_clip_beats_a_music_beat_under_60_bpm_music(tmp_path):
    rows, mv = drive(tmp_path, bpm=60.0, mode="auto")
    assert mv.engine.tempo_match == "auto" and mv.engine.tempo_state()["known"] and mv.engine.tempo_state()["source"] == "soundtrack"
    # 60 / 120 = 0.5 (slow motion) -> folded: two clip beats per music beat, rate 1.0: a loop is 2 clock beats
    assert advance_per_beat(rows) == pytest.approx(1 / 2, abs=0.03)


def test_auto_leaves_music_at_the_clips_own_tempo_alone(tmp_path):
    a, _ = drive(tmp_path / "a", bpm=120.0, mode="off")
    b, _ = drive(tmp_path / "b", bpm=120.0, mode="auto")
    assert advance_per_beat(a) == pytest.approx(advance_per_beat(b), abs=1e-3)


def test_options_parse_and_need_a_soundtrack(tmp_path, capsys, monkeypatch):
    o = off.parse_args(["--clips", "a", "--out", "x.mp4", "--audio", "s.wav", "--tempo-match", "half-double"])
    assert o.tempo_match == "half-double"
    assert off.parse_args(["--clips", "a", "--out", "x.mp4"]).tempo_match is None            # off unless asked
    with pytest.raises(SystemExit):
        off.parse_args(["--clips", "a", "--out", "x.mp4", "--tempo-match", "warp"])
    monkeypatch.setattr(off, "live_stage", lambda state: None)
    assert off.main(["--clips", "a", "--out", str(tmp_path / "x.mp4"), "--tempo-match", "auto"]) == 2
    assert "--audio" in capsys.readouterr().err
