"""loopkit.ingest: palette, codec and size choice, the ingest pipeline end to end (real ffmpeg), the CLI."""
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from loopkit import encode as enc  # noqa: E402
from loopkit import ingest as ing  # noqa: E402
from loopkit import ingest_loops as il  # noqa: E402
from loopkit import library as lib  # noqa: E402
from loopkit import sidecar as sc  # noqa: E402
from test_loopkit_ingest_plan import pan, periodic  # noqa: E402

INFO = enc.find_ffmpeg()
FFMPEG = INFO.path
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="no ffmpeg")
needs_hap = pytest.mark.skipif(not INFO.hap, reason="no HAP encoder")


# ---------------------------------------------------------------- pure helpers

def test_palette_two_colours_and_deterministic():
    f = np.zeros((4, 16, 16, 3), np.uint8)
    f[:, :, :8] = (255, 0, 0)
    f[:, :, 8:] = (0, 0, 255)
    p = ing.dominant_palette(f)
    assert sorted(p) == ["#0000ff", "#ff0000"]
    assert ing.dominant_palette(f) == p


def test_palette_limits_and_orders_by_share():
    rng = np.random.default_rng(3)
    f = rng.integers(0, 256, (3, 40, 40, 3), dtype=np.uint8)
    p = ing.dominant_palette(f, k=5)
    assert 1 <= len(p) <= 5 and all(len(c) == 7 and c[0] == "#" for c in p)
    big = np.zeros((2, 20, 20, 3), np.uint8)
    big[:, :3] = (0, 255, 0)  # 15 percent green, the rest black
    assert ing.dominant_palette(big, k=2)[0] == "#000000"


def test_palette_solid_frame_is_one_colour():
    assert ing.dominant_palette(np.full((2, 8, 8, 3), 77, np.uint8)) == ["#4d4d4d"]


def test_choose_codec_and_fit_size():
    assert ing.choose_codec("auto", True, 1280, 720) == "hap"
    assert ing.choose_codec("auto", True, 1282, 720) == "h264_intra"
    assert ing.choose_codec("auto", False, 1280, 720) == "h264_intra"
    assert ing.choose_codec("hap_q", False, 1280, 720) == "hap_q"
    with pytest.raises(ValueError):
        ing.choose_codec("nope", True, 1280, 720)
    assert ing.fit_size("hap", 1282, 722) == (1280, 720)
    assert ing.fit_size("h264_intra", 1281, 723) == (1280, 722)
    assert ing.fit_size("hap", 1280, 720) == (1280, 720)


def test_sidecar_keeps_source_name_in_provenance():
    d = sc.new_sidecar(video="a.mp4", width=160, height=96, fps=24, frames=48, beats=4, codec="h264_intra",
                       provenance={"program": "loopkit.ingest", "source_name": "veo.mp4"})
    assert d["provenance"]["source_name"] == "veo.mp4"
    assert sc.validate(d)["provenance"]["source_name"] == "veo.mp4"
    assert sc.validate({**d, "provenance": {"source_name": "x" * 600}})["provenance"]["source_name"] is None


def test_parse_beats():
    assert ing.parse_beats("4, 8,16") == (4, 8, 16)
    with pytest.raises(ValueError):
        ing.parse_beats("4,x")
    with pytest.raises(ValueError):
        ing.parse_beats("0,4")


# ---------------------------------------------------------------- real sources

def write_source(path, frames, fps=24, codec="h264_intra"):
    h, w = frames.shape[1:3]
    with enc.LoopWriter(FFMPEG, path, (w, h), fps, codec, len(frames)) as wr:
        for f in frames:
            wr.write(f)
    return path


@pytest.fixture
def loop_source(tmp_path):
    """5 s clip that loops every 48 frames (4 beats at 24 fps / 120 BPM)."""
    d = tmp_path / "src"
    d.mkdir()
    return write_source(d / "Looping Source.mp4", periodic(120, 48, h=96, w=160))


@pytest.fixture
def pan_source(tmp_path):
    d = tmp_path / "src"
    d.mkdir()
    return write_source(d / "pan.mp4", pan(150, speed=2, h=96, w=160))


def leftovers(root):
    clips = Path(root) / "clips"
    return sorted(p.name for p in clips.iterdir()) if clips.exists() else []


@needs_ffmpeg
def test_exact_source_detected_as_exact(loop_source, tmp_path):
    root = tmp_path / "lib"
    out = ing.ingest(loop_source, root, name="My Loop", beat_lengths=(4,), codec="h264_intra", max_clips=1)
    assert len(out) == 1
    c = out[0]
    d = c.sidecar
    assert d["loop_closure"] == "exact" and d["frames"] == 48 and d["beats"] == 4
    assert d["bpm"] == pytest.approx(120.0) and d["fps"] == {"num": 24, "den": 1}
    assert d["seam"]["score"] <= il.EXACT_SCORE_MAX and c.before["score"] <= il.EXACT_SCORE_MAX
    assert c.slug == "my-loop-4b"
    # the file really has that many frames
    from loopkit import ingest_media as im
    info = im.probe(c.dir / d["video"], FFMPEG)
    assert info.frames == 48 and (info.width, info.height) == (160, 96)


@needs_ffmpeg
def test_pan_source_is_closed_by_crossfade_under_threshold(pan_source, tmp_path):
    root = tmp_path / "lib"
    out = ing.ingest(pan_source, root, beat_lengths=(4,), codec="h264_intra", max_clips=1)
    c = out[0]
    assert c.before["score"] > il.EXACT_SCORE_MAX
    assert c.sidecar["loop_closure"] == "crossfade" and c.sidecar["frames"] == 48
    assert c.after["score"] <= il.EXACT_SCORE_MAX, (c.before, c.after)
    assert c.sidecar["seam"]["score"] == pytest.approx(c.after["score"])
    assert "crossfade" in c.sidecar["provenance"]["closure_detail"]
    assert "overlap=12" in c.sidecar["provenance"]["closure_detail"]


@needs_ffmpeg
def test_written_library_scans_clean_with_full_sidecar(pan_source, tmp_path):
    root = tmp_path / "lib"
    out = ing.ingest(pan_source, root, name="pan", beat_lengths=(4, 8), codec="h264_intra", tags=("Veo", "test"))
    res = lib.scan(root)
    assert res.errors == [] and res.warnings == []
    assert len(res.clips) == len(out) == 2
    d = res.clips[0].data
    assert d["tags"][0] == "ingest" and "veo" in d["tags"] and "test" in d["tags"]
    assert d["thumbnail"] and (root / "clips" / res.clips[0].slug / d["thumbnail"]).is_file()
    assert 1 <= len(d["palette"]) <= 5
    p = d["provenance"]
    assert p["program"] == "loopkit.ingest" and p["source_name"] == "pan.mp4" and p["created"]
    assert p["source_hash"] == sc.fingerprint(pan_source)[0]
    vp = root / "clips" / res.clips[0].slug / d["video"]
    assert (d["video_sha256"], d["video_bytes"]) == sc.fingerprint(vp)
    assert str(tmp_path) not in json.dumps(d)  # no absolute paths in the sidecar


@needs_ffmpeg
def test_auto_codec_prefers_hap_when_available(pan_source, tmp_path):
    out = ing.ingest(pan_source, tmp_path / "lib", beat_lengths=(4,), max_clips=1)
    assert out[0].sidecar["codec"] == ("hap" if INFO.hap else "h264_intra")


@needs_ffmpeg
@needs_hap
def test_hap_crops_to_multiple_of_four_and_records_it(tmp_path):
    d = tmp_path / "src"
    d.mkdir()
    src = write_source(d / "odd.mp4", pan(100, speed=2, h=98, w=162))
    out = ing.ingest(src, tmp_path / "lib", beat_lengths=(4,), codec="hap", max_clips=1)
    s = out[0].sidecar
    assert (s["width"], s["height"]) == (160, 96) and s["codec"] == "hap"
    assert "162x98->160x96" in s["provenance"]["closure_detail"]
    assert lib.scan(tmp_path / "lib").errors == []


@needs_ffmpeg
def test_pingpong_closure(pan_source, tmp_path):
    out = ing.ingest(pan_source, tmp_path / "lib", beat_lengths=(4,), closure="pingpong", codec="h264_intra",
                     max_clips=1)
    s = out[0].sidecar
    assert s["loop_closure"] == "pingpong" and s["frames"] == 48 and out[0].after["score"] <= il.EXACT_SCORE_MAX


@needs_ffmpeg
def test_forced_exact_on_a_bad_seam_is_recorded_as_none(pan_source, tmp_path):
    out = ing.ingest(pan_source, tmp_path / "lib", beat_lengths=(4,), closure="exact", codec="h264_intra",
                     max_clips=1)
    assert out[0].sidecar["loop_closure"] == "none" and out[0].after["score"] > il.EXACT_SCORE_MAX


@needs_ffmpeg
def test_second_ingest_gets_a_new_slug(pan_source, tmp_path):
    root = tmp_path / "lib"
    a = ing.ingest(pan_source, root, name="x", beat_lengths=(4,), codec="h264_intra", max_clips=1)
    b = ing.ingest(pan_source, root, name="x", beat_lengths=(4,), codec="h264_intra", max_clips=1)
    assert (a[0].slug, b[0].slug) == ("x-4b", "x-4b-2") and lib.scan(root).errors == []


# ---------------------------------------------------------------- failure leaves nothing behind

@needs_ffmpeg
def test_missing_source_leaves_nothing(tmp_path):
    root = tmp_path / "lib"
    with pytest.raises(ValueError):
        ing.ingest(tmp_path / "nope.mp4", root, codec="h264_intra")
    assert leftovers(root) == []


@needs_ffmpeg
def test_not_a_video_leaves_nothing(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"this is not a video" * 10)
    with pytest.raises(ValueError):
        ing.ingest(bad, tmp_path / "lib", codec="h264_intra")
    assert leftovers(tmp_path / "lib") == []


@needs_ffmpeg
def test_clip_too_short_for_any_beat_length_leaves_nothing(tmp_path):
    d = tmp_path / "src"
    d.mkdir()
    short = write_source(d / "short.mp4", pan(20, h=96, w=160))
    with pytest.raises(ValueError, match="beat"):
        ing.ingest(short, tmp_path / "lib", codec="h264_intra")
    assert leftovers(tmp_path / "lib") == []


@needs_ffmpeg
def test_failure_on_second_clip_removes_the_first_too(pan_source, tmp_path, monkeypatch):
    real = ing.LoopWriter
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("encoder exploded")
        return real(*a, **k)

    monkeypatch.setattr(ing, "LoopWriter", flaky)
    root = tmp_path / "lib"
    with pytest.raises(RuntimeError, match="exploded"):
        ing.ingest(pan_source, root, beat_lengths=(4, 8), codec="h264_intra")
    assert calls["n"] == 2 and leftovers(root) == []


@needs_ffmpeg
def test_odd_length_pingpong_fails_cleanly(pan_source, tmp_path):
    # 30 fps at 120 BPM: 1 beat is 15 frames (odd)
    d = tmp_path / "src30"
    d.mkdir()
    src = write_source(d / "p30.mp4", pan(120, h=96, w=160), fps=30)
    with pytest.raises(ValueError):
        ing.ingest(src, tmp_path / "lib", beat_lengths=(1,), closure="pingpong", codec="h264_intra", overlap_beats=0)
    assert leftovers(tmp_path / "lib") == []


# ---------------------------------------------------------------- CLI

@needs_ffmpeg
def test_cli_prints_one_line_per_clip(pan_source, tmp_path, capsys):
    root = tmp_path / "lib"
    rc = ing.main([str(pan_source), "--library", str(root), "--name", "cli test", "--beats", "4,8", "--tag", "veo",
                   "--codec", "h264_intra", "--max-clips", "2"])
    assert rc == 0
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert len(lines) == 2
    assert lines[0].startswith("cli-test-") and "beats=" in lines[0] and "frames=" in lines[0]
    assert "fps=24" in lines[0] and "closure=" in lines[0] and "seam_before=" in lines[0] and "seam_after=" in lines[0]
    assert "veo" in lib.scan(root).clips[0].data["tags"]


@needs_ffmpeg
def test_cli_imports_29_97_fps_video_with_the_default_rounding(tmp_path, capsys):
    from fractions import Fraction
    d = tmp_path / "src"
    d.mkdir()
    src = write_source(d / "phone.mp4", pan(150, speed=2, h=96, w=160), fps=Fraction(30000, 1001))
    root = tmp_path / "lib"
    rc = ing.main([str(src), "--library", str(root), "--codec", "h264_intra"])        # 120 BPM: 59.94 and 119.88 frames
    cap = capsys.readouterr()
    assert rc == 0, cap.err
    got = {c.data["beats"]: c.data for c in lib.scan(root).clips}
    assert {b: d["frames"] for b, d in got.items()} == {4: 60, 8: 120}
    assert got[4]["fps"] == {"num": 30000, "den": 1001} and got[4]["bpm"] == pytest.approx(119.88, abs=0.01)
    assert "frame_rounding=nearest" in got[4]["provenance"]["closure_detail"]


@needs_ffmpeg
def test_cli_reports_errors_without_traceback(tmp_path, capsys):
    rc = ing.main([str(tmp_path / "missing.mp4"), "--library", str(tmp_path / "lib")])
    assert rc != 0
    cap = capsys.readouterr()
    assert "error" in cap.err.lower() and "Traceback" not in cap.err


def test_cli_rejects_bad_beats(tmp_path, capsys):
    with pytest.raises(SystemExit):
        ing.main([str(tmp_path / "x.mp4"), "--beats", "a,b"])
