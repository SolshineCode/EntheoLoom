"""loopkit.tempo: a clip's motion tempo, beat count, confidence and beat phase from the video itself (no audio)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import tempo as tp  # noqa: E402


def pulse_clip(n, fps, bpm, phase_frames=0.0, size=(24, 32), seed=0, noise=0.0):
    """Gray frames (n, h, w): a bright flash that jumps on every beat and decays, plus an optional sensor noise."""
    period = 60.0 * fps / bpm
    rng = np.random.default_rng(seed)
    out = np.zeros((n,) + size, np.float32)
    yy, xx = np.mgrid[0:size[0], 0:size[1]]
    for i in range(n):
        t = ((i - phase_frames) / period) % 1.0
        cx = (int(((i - phase_frames) // period) * 7) % size[1])
        out[i] = 40 + 180 * np.exp(-t * 6.0) * np.exp(-(((xx - cx) ** 2 + (yy - 12) ** 2) / 40.0))
        if noise:
            out[i] += rng.normal(0, noise, size)
    return np.clip(out, 0, 255)


def test_motion_energy_is_mean_abs_difference_and_loops_around():
    g = np.zeros((4, 2, 2), np.float32)
    g[1], g[2], g[3] = 10, 10, 30
    e = tp.motion_energy(g, circular=True)
    assert e.shape == (4,)
    assert np.allclose(e, [10, 0, 20, 30])      # frame i -> i+1, the last one wraps to frame 0
    assert np.allclose(tp.motion_energy(g, circular=False), [10, 0, 20, 20])  # last repeats the previous value


def test_fold_into_range_octaves():
    assert tp.fold_bpm(60, 75, 155) == (120, 1)       # (folded bpm, octave factor applied)
    assert tp.fold_bpm(240, 75, 155) == (120, -1)
    assert tp.fold_bpm(120, 75, 155) == (120, 0)
    assert tp.fold_bpm(158.15, 75, 165)[0] == pytest.approx(158.15)
    with pytest.raises(ValueError):
        tp.fold_bpm(0, 75, 155)
    with pytest.raises(ValueError):
        tp.fold_bpm(100, 150, 200)                    # a range under one octave wide can leave a gap: refuse


@pytest.mark.parametrize("bpm", [96, 120, 140])
def test_estimates_pulse_tempo_within_two_percent(bpm):
    fps = 30
    g = pulse_clip(240, fps, bpm)
    est = tp.analyze(g, fps)
    assert est["bpm"] == pytest.approx(bpm, rel=0.02)
    assert est["confidence"] >= 0.5


def test_octave_folding_half_and_double_time():
    fps = 30
    slow = tp.analyze(pulse_clip(300, fps, 60), fps)    # 60 BPM motion reads as 120 (a beat every other beat)
    assert slow["bpm"] == pytest.approx(120, rel=0.03)
    assert slow["raw_bpm"] == pytest.approx(60, rel=0.03)
    fast = tp.analyze(pulse_clip(300, fps, 240), fps)
    assert fast["bpm"] == pytest.approx(120, rel=0.03)


def test_noise_has_low_confidence_and_pulses_high():
    rng = np.random.default_rng(1)
    noise = rng.uniform(0, 255, (200, 24, 32)).astype(np.float32)
    flat = np.full((200, 24, 32), 50, np.float32)
    assert tp.analyze(noise, 30)["confidence"] < 0.3
    assert tp.analyze(flat, 30)["confidence"] == 0.0
    assert tp.analyze(pulse_clip(200, 30, 120), 30)["confidence"] > tp.analyze(noise, 30)["confidence"] + 0.3


def test_loop_beat_count_is_a_whole_number_and_bpm_follows_it():
    fps, beats = 24, 16
    n = 192                                            # 16 beats at 120 BPM
    est = tp.analyze(pulse_clip(n, fps, 120), fps, circular=True)
    assert est["loop_beats"] == beats
    assert est["bpm"] == pytest.approx(120.0, abs=1e-6)
    # the same loop cut at 173 frames holds 19 beats at 158.15 BPM (the beat count must be whole)
    g = pulse_clip(173, 24, 158.15)
    est = tp.analyze(g, 24, circular=True)
    assert est["loop_beats"] in (19, 38) or abs(est["loop_beats"] - 19) <= 1


def test_phase_frames_are_where_motion_peaks():
    fps, bpm = 30, 120                                  # a beat every 15 frames
    g = pulse_clip(240, fps, bpm, phase_frames=4)
    est = tp.analyze(g, fps, circular=True)
    ph = est["phase_frames"]
    assert ph and all(0 <= p < 240 for p in ph)
    # the energy peaks one frame after the flash starts (a difference between frame i and i+1)
    off = [(p - 4) % 15 for p in ph]
    assert all(o in (0, 1, 14) for o in off)
    assert 0.0 <= est["phase_offset_beats"] < 1.0


def test_too_short_or_single_frame_is_zero_confidence_not_an_error():
    est = tp.analyze(np.zeros((1, 8, 8), np.float32), 24)
    assert est["confidence"] == 0.0 and est["bpm"] is None
    est = tp.analyze(pulse_clip(6, 24, 120), 24)
    assert est["confidence"] == 0.0


def test_motion_block_is_json_safe_and_bounded():
    est = tp.analyze(pulse_clip(240, 30, 120), 30, circular=True)
    block = tp.motion_block(est, source="estimated")
    assert block["source"] == "estimated" and block["method"] == tp.METHOD
    import json
    json.dumps(block, allow_nan=False)
    assert len(block["peak_frames"]) <= tp.MAX_PEAKS
    assert tp.motion_block(est, source="supplied")["source"] == "supplied"


def test_a_frame_cadence_artifact_is_not_read_as_a_tempo():
    """A source made at a lower frame rate and resampled holds or jumps every 4th frame: that is no musical tempo."""
    fps = 24
    n = 192
    base = pulse_clip(n, fps, 120, size=(24, 32))
    rng = np.random.default_rng(5)
    ramp = np.cumsum(rng.uniform(0.5, 1.0, n))          # a slow steady change underneath
    g = base * 0.15 + ramp[:, None, None] * 0.3
    # 4-frame cadence: the picture only really changes on every 4th frame (a hold, hold, hold, jump pattern)
    jump = np.zeros(n, np.float32)
    jump[::4] = 18.0
    g = g + np.cumsum(jump)[:, None, None]
    est = tp.analyze(g, fps)
    # the cadence is 360 BPM and its half time 180 or quarter 90 must not come back as a confident tempo
    assert est["bpm"] is None or est["confidence"] < tp.TRUST or abs(est["bpm"] - 90) > 3
    assert tp.cadence_frames(tp.motion_energy(g), fps) == 4


def test_cadence_is_absent_from_a_real_pulse():
    assert tp.cadence_frames(tp.motion_energy(pulse_clip(240, 30, 120)), 30) is None


def test_octave_error_classes():
    assert tp.octave_error(120.5, 120) == "exact"
    assert tp.octave_error(60, 120) == "octave" and tp.octave_error(240, 120) == "octave"
    assert tp.octave_error(80, 120) == "octave"          # 2/3: a dotted reading
    assert tp.octave_error(100, 120) == "wrong"


def test_cli_reads_a_library_and_writes_motion_only_when_asked(tmp_path, capsys):
    """A clip already in a library is read from its video; --write adds `motion` (source measured) and changes nothing else."""
    import json
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_loopkit_ingest import FFMPEG, write_source
    from loopkit import ingest as ing
    if FFMPEG is None:
        pytest.skip("no ffmpeg")
    g = pulse_clip(288, 24, 90, size=(96, 160))
    rgb = np.repeat(g[..., None], 3, axis=3).astype(np.uint8)
    src = write_source(tmp_path / "p.mp4", rgb, fps=24)
    lib = tmp_path / "lib"
    ing.ingest(src, lib, name="p", bpm=120, beat_lengths=(4,), codec="h264_intra", max_clips=1)
    side = next((lib / "clips" / "p-4b").glob("*.loop.json"))
    before = json.loads(side.read_text(encoding="utf-8"))
    assert tp.main([str(lib)]) == 0
    assert "p-4b" in capsys.readouterr().out
    assert "motion" not in json.loads(side.read_text(encoding="utf-8"))
    assert tp.main([str(lib), "--write"]) == 0
    after = json.loads(side.read_text(encoding="utf-8"))
    assert after["motion"]["source"] == "measured"
    for k in ("beats", "bpm", "frames", "id", "video_sha256"):
        assert after[k] == before[k]
    assert tp.main([str(tmp_path / "nothing")]) == 1
