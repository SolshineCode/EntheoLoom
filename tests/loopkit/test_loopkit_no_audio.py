"""Library clips never carry sound: every loopkit encode writes video only, every decode of a source drops its audio,
and a real import of a source that has a sound track gives clips with no audio stream (normal and whole-length)."""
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
from test_loopkit_ingest_plan import periodic  # noqa: E402

INFO = enc.find_ffmpeg()
FFMPEG = INFO.path
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="no ffmpeg")
needs_hap = pytest.mark.skipif(not INFO.hap, reason="no HAP encoder")


# ---------------------------------------------------------------- command lines

@pytest.mark.parametrize("codec,out", [("h264_intra", "o.mp4"), ("hap", "o.mov"), ("hap_q", "o.mov"),
                                       ("hap_alpha", "o.mov")])
def test_the_clip_encoder_writes_no_audio_and_reads_only_frames(codec, out):
    cmd = enc.encode_cmd("ffmpeg", (64, 32), 24, out, codec)
    assert "-an" in cmd
    assert cmd.count("-i") == 1 and cmd[cmd.index("-i") + 1] == "-"      # one input: raw frames on stdin
    assert not any(a.startswith(("-c:a", "-acodec", "-b:a")) for a in cmd)
    assert not any(a == "-map" for a in cmd)
    assert cmd.index("-an") < len(cmd) - 1 and cmd[-1] == out          # -an is an output option, before the file


def test_every_loop_writer_uses_the_silent_command(tmp_path):
    seen = []

    class FakeProc:
        def __init__(self, cmd, **kw):
            seen.append(cmd)
            raise OSError("not started in this test")

    with pytest.raises(OSError):
        enc.LoopWriter("ffmpeg", tmp_path / "a.mp4", (16, 16), 24, "h264_intra", 2, popen=FakeProc)
    assert seen and "-an" in seen[0]


class _Recorder:
    """A Popen / run stand-in that keeps every command and gives no output."""

    def __init__(self):
        self.cmds = []

    def popen(self, cmd, **kw):
        self.cmds.append(cmd)

        class P:
            stdout = type("S", (), {"read": lambda self, n: b"", "close": lambda self: None})()

            def wait(self, timeout=None):
                return 0

            def poll(self):
                return 0

            def kill(self):
                pass
        return P()


def test_source_decoding_drops_audio(monkeypatch):
    r = _Recorder()
    monkeypatch.setattr(im.subprocess, "Popen", r.popen)
    list(im.iter_frames("src.mp4", "ffmpeg", size=(32, 16), start=3, count=5))
    list(im.iter_frames("src.mp4", "ffmpeg", size=(32, 16)))
    assert len(r.cmds) == 2 and all("-an" in c for c in r.cmds)


def test_thumbnail_command_has_no_audio(monkeypatch):
    seen = []

    def run(cmd, **kw):
        seen.append(cmd)
        raise RuntimeError("stop")

    monkeypatch.setattr(im.subprocess, "run", run)
    with pytest.raises(RuntimeError):
        im.write_thumbnail(np.zeros((8, 8, 3), np.uint8), "ffmpeg", "t.jpg")
    assert seen and "-an" in seen[0] and seen[0].count("-i") == 1


# ---------------------------------------------------------------- real imports of a source with sound

def _probe_audio(path) -> bool:
    return im.probe(path, FFMPEG).has_audio


@pytest.fixture
def sound_source(tmp_path):
    """A 5 s looping video WITH a sine-tone sound track."""
    d = tmp_path / "src"
    d.mkdir()
    silent = d / "silent.mp4"
    frames = periodic(120, 48, h=96, w=160)
    with enc.LoopWriter(FFMPEG, silent, (160, 96), 24, "h264_intra", len(frames)) as wr:
        for f in frames:
            wr.write(f)
    src = d / "with sound.mp4"
    r = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(silent), "-f", "lavfi",
                        "-i", "sine=frequency=440:sample_rate=48000:duration=5", "-map", "0:v:0", "-map", "1:a:0",
                        "-c:v", "copy", "-c:a", "aac", "-shortest", str(src)], capture_output=True)
    assert r.returncode == 0, r.stderr
    assert _probe_audio(src), "the test source must really have a sound track"
    return src


def _written_videos(root):
    vids = [p for p in (Path(root) / "clips").rglob("*") if p.suffix.lower() in (".mov", ".mp4")]
    assert vids, "the import wrote no video"
    return vids


@needs_ffmpeg
def test_a_loop_import_of_a_source_with_sound_writes_silent_clips(sound_source, tmp_path):
    root = tmp_path / "lib"
    out = ing.ingest(sound_source, root, beat_lengths=(4, 8), codec="h264_intra", max_clips=2)
    assert out
    assert [p.name for p in _written_videos(root) if _probe_audio(p)] == []


@needs_ffmpeg
@needs_hap
def test_a_hap_loop_import_of_a_source_with_sound_writes_silent_clips(sound_source, tmp_path):
    root = tmp_path / "lib"
    ing.ingest(sound_source, root, beat_lengths=(4,), codec="hap", max_clips=1)
    assert [p.name for p in _written_videos(root) if _probe_audio(p)] == []


@needs_ffmpeg
def test_a_whole_length_import_of_a_source_with_sound_writes_a_silent_clip(sound_source, tmp_path):
    full = getattr(ing, "ingest_full", None)
    if full is None:
        pytest.skip("this build has no whole-video import (ingest --full)")
    root = tmp_path / "lib"
    full(sound_source, root, codec="h264_intra")
    assert [p.name for p in _written_videos(root) if _probe_audio(p)] == []
