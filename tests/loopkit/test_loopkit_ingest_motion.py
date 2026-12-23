"""Upload-time tempo: ingest reads a clip's motion tempo from the picture, stores it in the additive `motion` field,
and the user's own --bpm / --beats always win."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from loopkit import ingest as ing  # noqa: E402
from loopkit import sidecar as sc  # noqa: E402
from loopkit import tempo as tp  # noqa: E402
from test_loopkit_ingest import FFMPEG, needs_ffmpeg, write_source  # noqa: E402
from test_loopkit_ingest_plan import pan  # noqa: E402
from test_loopkit_tempo import pulse_clip  # noqa: E402


def pulse_source(tmp_path, bpm, seconds=14, fps=24, name="pulse.mp4"):
    g = pulse_clip(int(seconds * fps), fps, bpm, size=(96, 160))
    rgb = np.repeat(g[..., None], 3, axis=3).astype(np.uint8)
    d = tmp_path / "src"
    d.mkdir(exist_ok=True)
    return write_source(d / name, rgb, fps=fps)


# ---------------------------------------------------------------- the sidecar field

def base(**kw):
    return sc.new_sidecar(video="a.mov", width=160, height=96, fps=24, frames=48, beats=4, codec="hap", **kw)


def test_sidecar_without_motion_still_loads_and_has_none():
    d = sc.validate({k: v for k, v in base().items() if k != "motion"})
    assert d.get("motion") is None


def test_sidecar_motion_is_validated_and_round_trips(tmp_path):
    m = {"source": "estimated", "method": "autocorr-v1", "bpm": 90.0, "raw_bpm": 180.0, "beats": 4.0,
         "confidence": 0.8, "phase_offset_beats": 0.25, "phase_strength": 0.9, "peak_frames": [3, 15, 27, 39]}
    d = sc.validate({**base(), "motion": m})
    assert d["motion"] == m
    p = tmp_path / "x.loop.json"
    sc.save(p, d)
    assert sc.load(p)["motion"] == m


@pytest.mark.parametrize("bad", [
    {"source": "guess", "bpm": 90.0, "confidence": 0.5},
    {"source": "estimated", "bpm": -3, "confidence": 0.5},
    {"source": "estimated", "bpm": 90.0, "confidence": 1.5},
    {"source": "estimated", "bpm": 90.0, "confidence": 0.5, "peak_frames": [-1]},
    {"source": "estimated", "bpm": 90.0, "confidence": 0.5, "peak_frames": list(range(500))},
    "fast",
])
def test_sidecar_motion_bad_values_are_refused(bad):
    with pytest.raises(ValueError):
        sc.validate({**base(), "motion": bad})


def test_motion_null_is_allowed():
    assert sc.validate({**base(), "motion": None}).get("motion") is None


# ---------------------------------------------------------------- ingest

@needs_ffmpeg
def test_no_bpm_given_the_tempo_is_estimated_from_the_picture(tmp_path):
    src = pulse_source(tmp_path, 90)                       # 16 frames a beat at 24 fps
    out = ing.ingest(src, tmp_path / "lib", name="p", bpm=None, beat_lengths=(4, 8), codec="h264_intra", max_clips=1)
    d = out[0].sidecar
    assert d["bpm"] == pytest.approx(90, rel=0.03)
    m = d["motion"]
    assert m["source"] == "estimated" and m["confidence"] >= tp.TRUST
    assert m["bpm"] == pytest.approx(90, rel=0.03)
    assert m["peak_frames"] and all(0 <= p < d["frames"] for p in m["peak_frames"])


@needs_ffmpeg
def test_the_users_bpm_wins_and_the_reading_is_still_recorded(tmp_path):
    src = pulse_source(tmp_path, 90)
    out = ing.ingest(src, tmp_path / "lib", name="p", bpm=120, beat_lengths=(4,), codec="h264_intra", max_clips=1,
                     read_motion=True)
    d = out[0].sidecar
    assert d["bpm"] == pytest.approx(120.0) and d["beats"] == 4 and d["frames"] == 48
    assert d["motion"]["source"] == "supplied"
    assert d["motion"]["bpm"] == pytest.approx(90, rel=0.05)           # measured, not applied


@needs_ffmpeg
def test_a_picture_without_beats_keeps_the_default_tempo(tmp_path):
    d = tmp_path / "src"
    d.mkdir()
    src = write_source(d / "pan.mp4", pan(150, speed=2, h=96, w=160))
    out = ing.ingest(src, tmp_path / "lib", name="pan", bpm=None, beat_lengths=(4,), codec="h264_intra", max_clips=1)
    clip = out[0].sidecar
    assert clip["bpm"] == pytest.approx(120.0)
    assert clip["motion"]["source"] == "default"


@needs_ffmpeg
def test_plain_programmatic_call_is_unchanged(tmp_path):
    """The Python default stays 120 and records no estimate (callers that never asked for one)."""
    src = pulse_source(tmp_path, 90)
    out = ing.ingest(src, tmp_path / "lib", name="p", beat_lengths=(4,), codec="h264_intra", max_clips=1)
    assert out[0].sidecar["bpm"] == pytest.approx(120.0)
    assert out[0].sidecar.get("motion") is None


@needs_ffmpeg
def test_cli_without_bpm_estimates_and_with_bpm_obeys(tmp_path, capsys):
    src = pulse_source(tmp_path, 90)
    lib = tmp_path / "lib"
    assert ing.main([str(src), "--library", str(lib), "--name", "auto", "--beats", "4", "--codec", "h264_intra",
                     "--max-clips", "1"]) == 0
    a = json.loads(next((lib / "clips" / "auto-4b").glob("*.loop.json")).read_text(encoding="utf-8"))
    assert a["motion"]["source"] == "estimated"
    assert ing.main([str(src), "--library", str(lib), "--name", "fixed", "--bpm", "120", "--beats", "4", "--codec",
                     "h264_intra", "--max-clips", "1"]) == 0
    b = json.loads(next((lib / "clips" / "fixed-4b").glob("*.loop.json")).read_text(encoding="utf-8"))
    assert b["motion"]["source"] == "supplied" and b["bpm"] == pytest.approx(120.0)


def test_cli_bpm_default_is_auto():
    ap_help = " ".join(ing.build_parser().format_help().split())
    assert "--bpm" in ap_help and "estimated from the picture" in ap_help
