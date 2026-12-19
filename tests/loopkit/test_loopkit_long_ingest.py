"""Long clips: the natural-loop check (loopkit.natural), `ingest --full`, and whole-length loops in a loop import."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from loopkit import encode as enc  # noqa: E402
from loopkit import ingest as ing  # noqa: E402
from loopkit import ingest_media as im  # noqa: E402
from loopkit import natural as nl  # noqa: E402
from loopkit import sidecar as sc  # noqa: E402
from test_loopkit_ingest_plan import pan, periodic  # noqa: E402

INFO = enc.find_ffmpeg()
FFMPEG = INFO.path
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="no ffmpeg")


# ---------------------------------------------------------------- the check on frames

def test_frames_whose_ends_meet_are_a_match():
    r = nl.check(periodic(96, 96, h=96, w=160), fps=24)
    assert r["verdict"] == "match" and r["score"] <= nl.EXACT_SCORE_MAX and not r["drop_last"]
    assert r["crossfade_frames"] == 0 and r["frames"] == 96


def test_same_first_and_last_frame_is_a_match_without_the_repeat():
    f = periodic(97, 96, h=96, w=160)                       # frame 96 is frame 0 again
    assert np.array_equal(f[0], f[96])
    r = nl.check(f, fps=24)
    assert r["verdict"] == "match" and r["drop_last"] is True


def test_nearly_meeting_ends_are_close_with_a_short_end_crossfade():
    r = nl.check(periodic(96, 100, h=96, w=160), fps=24)
    assert r["verdict"] == "close"
    assert 1 <= r["crossfade_frames"] <= min(nl.MAX_CROSSFADE_FRAMES, round(nl.CROSSFADE_SECONDS * 24))


def test_different_ends_are_different():
    assert nl.check(periodic(96, 110, h=96, w=160))["verdict"] == "different"
    assert nl.check(pan(120, h=96, w=160))["verdict"] == "different"


def test_still_footage_is_a_match_and_too_few_frames_is_refused():
    assert nl.check(np.full((10, 32, 32, 3), 50, np.uint8))["verdict"] == "match"
    with pytest.raises(ValueError):
        nl.check(np.zeros((2, 8, 8, 3), np.uint8))


def test_check_streams_and_keeps_little():
    chk = nl.NaturalLoop()
    for f in periodic(200, 200, h=64, w=64):
        chk.add(f)
        assert len(chk._tail) <= 3 and len(chk._d2) <= 256
    assert chk.result()["verdict"] == "match"


# ---------------------------------------------------------------- real videos

def write_source(path, frames, fps=24, audio=False):
    h, w = frames.shape[1:3]
    tmp = path.with_name("noaudio-" + path.name)
    with enc.LoopWriter(FFMPEG, tmp if audio else path, (w, h), fps, "h264_intra", len(frames)) as wr:
        for f in frames:
            wr.write(f)
    if audio:                                               # add a sine tone so we can check it is stripped
        subprocess.run([FFMPEG, "-v", "error", "-y", "-i", str(tmp), "-f", "lavfi", "-i", "sine=f=440:d=10",
                        "-shortest", "-c:v", "copy", "-c:a", "aac", str(path)], check=True)
    return path


def audio_streams(path):
    probe = im.ffprobe_path(FFMPEG)
    out = subprocess.run([probe, "-v", "error", "-show_streams", "-of", "json", str(path)], capture_output=True,
                         text=True, check=True).stdout
    return [s for s in json.loads(out)["streams"] if s.get("codec_type") == "audio"]


@needs_ffmpeg
def test_full_import_keeps_the_whole_video_silent_and_plays_once(tmp_path):
    src = write_source(tmp_path / "talk.mp4", pan(130, h=96, w=160), audio=True)
    assert audio_streams(src)
    c = ing.ingest_full(src, tmp_path / "lib", codec="h264_intra")
    d = c.sidecar
    assert d["kind"] == "long" and "long" in d["tags"] and "natural-loop" not in d["tags"]
    assert d["frames"] == 130                                 # duration kept within a frame
    assert abs(d["duration_s"] - 130 / 24) < 1 / 24
    assert d["playback"] == {"mode": "once_hold", "protect": True, "natural_loop": d["playback"]["natural_loop"]}
    assert d["playback"]["natural_loop"]["verdict"] == "different" and d["loop_closure"] == "none"
    video = c.dir / d["video"]
    assert im.probe(video, FFMPEG).frames == 130
    assert audio_streams(video) == []
    assert (c.dir / d["thumbnail"]).exists()
    assert sc.load(c.dir / f"{c.slug}.loop.json") == d


@needs_ffmpeg
def test_full_import_of_a_natural_loop_loops_whole_without_crossfade(tmp_path):
    src = write_source(tmp_path / "orbit.mp4", periodic(96, 96, h=96, w=160))
    d = ing.ingest_full(src, tmp_path / "lib", codec="h264_intra").sidecar
    assert d["playback"]["mode"] == "loop" and d["playback"]["natural_loop"]["verdict"] == "match"
    assert d["frames"] == 96 and d["loop_closure"] == "exact" and "natural-loop" in d["tags"]


@needs_ffmpeg
def test_full_import_of_a_close_loop_crossfades_only_the_end(tmp_path):
    src = write_source(tmp_path / "near.mp4", periodic(96, 100, h=96, w=160))
    c = ing.ingest_full(src, tmp_path / "lib", codec="h264_intra")
    d = c.sidecar
    cf = d["playback"]["natural_loop"]["crossfade_frames"]
    assert d["playback"]["mode"] == "loop" and d["loop_closure"] == "crossfade" and cf >= 1
    assert d["frames"] == 96 - cf
    assert d["seam"]["score"] < d["playback"]["natural_loop"]["score"]       # the seam got better
    # nothing but the very end changed: the middle of the clip is the source, frame for frame
    out = im.read_frames(c.dir / d["video"], FFMPEG)
    ref = im.read_frames(src, FFMPEG)
    mid = d["frames"] // 2
    assert np.abs(out[mid].astype(int) - ref[mid + cf].astype(int)).mean() < 3
    none = ing.ingest_full(src, tmp_path / "lib2", codec="h264_intra", seam_fix="none").sidecar
    assert none["frames"] == 96 and none["playback"]["mode"] == "once_hold"


@needs_ffmpeg
def test_full_import_limits(tmp_path):
    src = write_source(tmp_path / "long.mp4", pan(72, h=32, w=48))
    with pytest.raises(ValueError, match="longer than"):
        ing.ingest_full(src, tmp_path / "lib", codec="h264_intra", max_seconds=2)
    assert not (tmp_path / "lib" / "clips").exists() or not any((tmp_path / "lib" / "clips").iterdir())
    d = ing.ingest_full(src, tmp_path / "lib", codec="h264_intra", then="next").sidecar
    assert d["playback"]["mode"] == "once_next"
    with pytest.raises(ValueError):
        ing.ingest_full(src, tmp_path / "lib", then="sideways")


@needs_ffmpeg
def test_cli_full(tmp_path, capsys):
    src = write_source(tmp_path / "a.mp4", periodic(48, 48, h=32, w=48))
    assert ing.main([str(src), "--library", str(tmp_path / "lib"), "--full", "--codec", "h264_intra"]) == 0
    out = capsys.readouterr().out
    assert "long" in out and "natural_loop=match" in out


@needs_ffmpeg
def test_loop_import_keeps_a_naturally_looping_source_whole(tmp_path):
    src = write_source(tmp_path / "ring.mp4", periodic(96, 96, h=96, w=160))    # 4 s, 8 beats at 120 BPM
    out = ing.ingest(src, tmp_path / "lib", codec="h264_intra")
    assert len(out) == 1
    d = out[0].sidecar
    assert d["frames"] == 96 and d["beats"] == 8 and d["loop_closure"] == "exact"
    assert "natural-loop" in d["tags"] and d["playback"]["protect"] is True
    assert out[0].slug.endswith("-whole")
    cut = ing.ingest(src, tmp_path / "lib2", codec="h264_intra", whole="never", beat_lengths=(4,), max_clips=1)
    assert cut[0].sidecar["frames"] == 48 and "playback" not in cut[0].sidecar
