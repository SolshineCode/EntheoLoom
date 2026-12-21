"""The offline render never takes sound from a clip: the encoder's only input is the frame pipe (-an), the finished
file is made silent, and no clip file or folder is ever handed to ffmpeg."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loopkit import encode as lk_enc  # noqa: E402
from loopkit import ingest_media as im  # noqa: E402
from stage import demo_pilot as dp  # noqa: E402
from stage import offline as off  # noqa: E402
from test_stage_offline import ListSink, PlanRenderer, make_clip  # noqa: E402

FFMPEG = lk_enc.find_ffmpeg().path
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="no ffmpeg")


def test_the_offline_encoder_has_one_input_the_frames_and_no_audio():
    cmd = off.encode_cmd("ffmpeg", "out.mp4", (64, 48), 30)
    assert cmd.count("-i") == 1 and cmd[cmd.index("-i") + 1] == "-"
    assert "-an" in cmd
    assert not any(a.startswith(("-c:a", "-acodec", "-b:a", "-ar", "-ac")) for a in cmd)
    assert "-map" not in cmd and "-f" in cmd and cmd[cmd.index("-f") + 1] == "rawvideo"


def test_a_whole_offline_run_never_gives_ffmpeg_a_clip(tmp_path, monkeypatch):
    root = tmp_path / "lib"
    root.mkdir()
    for s in ("alpha-4b", "beta-4b"):
        make_clip(root, s)
    monkeypatch.setattr(off, "live_stage", lambda state: None)
    out = tmp_path / "o.mp4"
    calls = []

    def sink(ffmpeg, path, size, fps):
        calls.append(("sink", Path(path)))
        return ListSink()

    def finish(path, ffmpeg):
        calls.append(("finish", Path(path)))

    def check(path, ffmpeg):
        calls.append(("check", Path(path)))
        return dict(frames=40, repeated=0, pct=0.0, longest=0, leading_black=0)

    deps = dict(asker=lambda prompt, strict=False: "1", ffmpeg="ffmpeg",
                renderer=lambda library, size, clock, **kw: PlanRenderer(clock), sink=sink, check=check, finish=finish)
    code = off.main(["--clips", "alpha-4b,beta-4b", "--out", str(out), "--library", str(root), "--seconds", "4",
                     "--fps", "10", "--seed", "1"], deps=deps)
    assert code == 0
    kinds = [k for k, _ in calls]
    assert kinds.count("sink") == 1 and ("finish", out.resolve()) in [(k, p.resolve()) for k, p in calls]
    lib = root.resolve()
    for kind, p in calls:
        assert lib not in p.resolve().parents, f"{kind} was given a library file: {p}"


@needs_ffmpeg
def test_the_offline_sink_writes_a_file_with_no_audio_stream(tmp_path):
    out = tmp_path / "take.mp4"
    s = off.FfmpegSink(FFMPEG, out, (64, 48), 10)
    for i in range(5):
        s.write(np.full((48, 64, 3), i * 40, np.uint8))
    s.close()
    info = im.probe(out, FFMPEG)
    assert info.frames == 5 and not info.has_audio


@needs_ffmpeg
def test_the_finish_step_strips_a_sound_track_that_got_in(tmp_path):
    out = tmp_path / "take.mp4"
    r = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                        "color=c=red:s=64x48:r=10:d=1", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out)],
                       capture_output=True)
    assert r.returncode == 0, r.stderr
    assert im.probe(out, FFMPEG).has_audio
    assert dp.make_silent(out, FFMPEG) is True
    assert not im.probe(out, FFMPEG).has_audio
