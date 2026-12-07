"""loopkit.ingest_media: probe parsing (captured text), probe on a real generated clip, frame decode, thumbnail."""
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import encode as enc  # noqa: E402
from loopkit import ingest_media as im  # noqa: E402

FFMPEG = enc.find_ffmpeg().path

FFPROBE_JSON = """{
 "streams": [
  {"index": 0, "codec_type": "video", "width": 1280, "height": 720, "r_frame_rate": "24/1",
   "avg_frame_rate": "24/1", "nb_frames": "240", "duration": "10.000000"},
  {"index": 1, "codec_type": "audio", "sample_rate": "48000"}
 ],
 "format": {"duration": "10.023000"}
}"""

FFPROBE_JSON_NO_FRAMES = """{
 "streams": [{"codec_type": "video", "width": 640, "height": 360, "r_frame_rate": "30000/1001",
              "avg_frame_rate": "30000/1001"}],
 "format": {"duration": "2.002000"}
}"""

FFMPEG_STDERR = """ffmpeg version 8.1 Copyright (c) 2000-2026 the FFmpeg developers
Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'clip.mp4':
  Duration: 00:00:10.02, start: 0.000000, bitrate: 3500 kb/s
  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(tv, bt709, progressive), 1280x720 [SAR 1:1 DAR 16:9], 3400 kb/s, 24 fps, 24 tbr, 12288 tbn (default)
  Stream #0:1[0x2](und): Audio: aac (LC) (mp4a / 0x6134706D), 48000 Hz, stereo, fltp, 128 kb/s (default)
At least one output file must be specified
"""

FFMPEG_STDERR_NTSC_SILENT = """Input #0, mov,mp4, from 'x.mp4':
  Duration: 00:00:02.00, start: 0.000000, bitrate: 900 kb/s
  Stream #0:0: Video: h264, yuv420p, 640x360, 900 kb/s, 29.97 fps, 29.97 tbr, 30k tbn
"""


def test_parse_ffprobe_json():
    i = im.parse_ffprobe_json(FFPROBE_JSON)
    assert (i.width, i.height, i.fps, i.frames) == (1280, 720, Fraction(24), 240)
    assert i.duration == pytest.approx(10.0) and i.has_audio is True


def test_parse_ffprobe_json_without_frame_count_returns_none_frames():
    i = im.parse_ffprobe_json(FFPROBE_JSON_NO_FRAMES)
    assert i.fps == Fraction(30000, 1001) and i.frames is None and i.has_audio is False
    assert i.duration == pytest.approx(2.002)


def test_parse_ffprobe_json_rejects_no_video():
    with pytest.raises(ValueError):
        im.parse_ffprobe_json('{"streams": [{"codec_type": "audio"}], "format": {}}')
    with pytest.raises(ValueError):
        im.parse_ffprobe_json("not json")


def test_parse_ffmpeg_stderr():
    i = im.parse_ffmpeg_stderr(FFMPEG_STDERR)
    assert (i.width, i.height, i.fps) == (1280, 720, Fraction(24))
    assert i.has_audio is True and i.duration == pytest.approx(10.02)
    assert i.frames == 240  # estimated: round(duration * fps)


def test_parse_ffmpeg_stderr_ntsc_and_silent():
    i = im.parse_ffmpeg_stderr(FFMPEG_STDERR_NTSC_SILENT)
    assert i.fps == Fraction(30000, 1001) and i.has_audio is False and (i.width, i.height) == (640, 360)


def test_parse_ffmpeg_stderr_rejects_garbage():
    with pytest.raises(ValueError):
        im.parse_ffmpeg_stderr("nothing useful here")


needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="no ffmpeg")


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    """A 2 s, 160x96, 24 fps clip with an audio track (testsrc2 + sine)."""
    out = tmp_path_factory.mktemp("media") / "sample.mp4"
    cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=160x96:rate=24:duration=2",
           "-f", "lavfi", "-i", "sine=duration=2", "-c:v", "libx264", "-g", "1", "-pix_fmt", "yuv420p", "-c:a", "aac",
           "-shortest", str(out)]
    subprocess.run(cmd, check=True, timeout=60)
    return out


@needs_ffmpeg
def test_probe_real_clip(sample):
    i = im.probe(sample, FFMPEG)
    assert (i.width, i.height, i.fps, i.frames) == (160, 96, Fraction(24), 48)
    assert i.has_audio is True and i.duration == pytest.approx(2.0, abs=0.1)


@needs_ffmpeg
def test_probe_stderr_fallback_matches(sample):
    i = im.probe(sample, FFMPEG, use_ffprobe=False)
    assert (i.width, i.height, i.fps) == (160, 96, Fraction(24))
    assert i.has_audio is True and abs(i.frames - 48) <= 1


@needs_ffmpeg
def test_probe_missing_file_raises(tmp_path):
    with pytest.raises(ValueError):
        im.probe(tmp_path / "nope.mp4", FFMPEG)


@needs_ffmpeg
def test_read_frames_shape_and_dtype(sample):
    a = im.read_frames(sample, FFMPEG)
    assert a.shape == (48, 96, 160, 3) and a.dtype == np.uint8


@needs_ffmpeg
def test_read_frames_start_count_is_frame_exact(sample):
    full = im.read_frames(sample, FFMPEG)
    part = im.read_frames(sample, FFMPEG, start=10, count=5)
    assert part.shape == (5, 96, 160, 3)
    assert np.array_equal(part, full[10:15])


@needs_ffmpeg
def test_read_frames_count_past_end_is_clipped(sample):
    part = im.read_frames(sample, FFMPEG, start=45, count=100)
    assert part.shape[0] == 3


@needs_ffmpeg
def test_read_frames_resized(sample):
    a = im.read_frames(sample, FFMPEG, size=(80, 48), count=3)
    assert a.shape == (3, 48, 80, 3)


@needs_ffmpeg
def test_read_frames_iter_matches_stack(sample):
    got = list(im.iter_frames(sample, FFMPEG, start=2, count=4))
    assert len(got) == 4 and np.array_equal(np.stack(got), im.read_frames(sample, FFMPEG, start=2, count=4))


@needs_ffmpeg
def test_read_analysis_is_small_and_even(sample):
    a = im.read_analysis(sample, FFMPEG, width=64)
    assert a.shape[0] == 48 and a.shape[2] == 64 and a.shape[1] == 38 and a.shape[1] % 2 == 0


def test_analysis_size_keeps_aspect_and_even_height():
    assert im.analysis_size(1280, 720, 96) == (96, 54)
    assert im.analysis_size(1000, 333, 96) == (96, 32)


@needs_ffmpeg
def test_write_thumbnail_from_array(tmp_path):
    frame = np.zeros((90, 160, 3), np.uint8)
    frame[:, :80, 0] = 255
    out = tmp_path / "t.jpg"
    im.write_thumbnail(frame, FFMPEG, out, width=64)
    assert out.is_file() and out.read_bytes()[:3] == b"\xff\xd8\xff"
    back = im.read_frames(out, FFMPEG)
    assert back.shape[2] == 64 and back[0, 10, 5, 0] > 150 and back[0, 10, 60, 0] < 100
