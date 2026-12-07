"""Second review of loopkit (B2, H11, M6, M7, L3, L4): each test reproduces the claimed failure, then guards the fix."""
import json
import math
import os
import subprocess
import sys
import tracemalloc
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from loopkit import encode as enc  # noqa: E402
from loopkit import from_recording as fr  # noqa: E402
from loopkit import ingest as ing  # noqa: E402
from loopkit import ingest_loops as il  # noqa: E402
from loopkit import ingest_media as im  # noqa: E402
from loopkit import library as lib  # noqa: E402
from loopkit import sidecar as sc  # noqa: E402
from test_loopkit_ingest_plan import pan  # noqa: E402

INFO = enc.find_ffmpeg()
FFMPEG = INFO.path
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="no ffmpeg")


def make_video(path, seconds, fps=30, size="320x180"):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                    f"testsrc2=size={size}:rate={fps}:duration={seconds}", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    str(path)], check=True, timeout=60)
    return path


@pytest.fixture(scope="module")
def video4s(tmp_path_factory):
    return make_video(tmp_path_factory.mktemp("v") / "take.mp4", 4)


@pytest.fixture(scope="module")
def video1s(tmp_path_factory):
    return make_video(tmp_path_factory.mktemp("v1") / "one.mp4", 1)


def leftovers(root):
    c = Path(root) / "clips"
    return sorted(p.name for p in c.iterdir()) if c.exists() else []


# ---------------------------------------------------------------- B2: overlap must be shorter than the loop

def test_clamp_overlap_is_shorter_than_the_loop_and_at_most_half():
    assert il.clamp_overlap(0, 10) == 0
    assert il.clamp_overlap(10, 10) == 5          # a 1-beat loop whose overlap is also 1 beat
    assert il.clamp_overlap(15, 15) == 7
    assert il.clamp_overlap(3, 10) == 3           # already fine
    for length in range(3, 40):
        for ov in range(1, 80):
            c = il.clamp_overlap(ov, length)
            assert 1 <= c < length and c <= max(2, length // 2)
    assert il.clamp_overlap(5, 3) == 2            # tiny loops keep 2 frames


@needs_ffmpeg
@pytest.mark.parametrize("beats,frames", [(1, 10), (2, 21), (4, 41)])
def test_from_recording_short_loops_at_174_bpm_30_fps(video4s, tmp_path, beats, frames):
    root = tmp_path / "lib"
    clip = fr.loop_from_recording(video4s, root, bpm=174, beats=beats, start_s=0.5, codec="h264_intra")
    d = clip.sidecar
    assert d["frames"] == frames and d["beats"] == beats
    assert d["loop_closure"] in ("crossfade", "exact", "none")
    detail = d["provenance"]["closure_detail"]
    if "overlap=" in detail:
        ov = int(detail.split("overlap=")[1].split()[0])
        assert 2 <= ov <= max(2, frames // 2), detail
    res = lib.scan(root)
    assert res.errors == [] and len(res.clips) == 1


@needs_ffmpeg
def test_ingest_one_beat_loops_at_120_bpm(video4s, tmp_path):
    root = tmp_path / "lib"
    out = ing.ingest(video4s, root, bpm=120, beat_lengths=(1, 2), max_clips=2, codec="h264_intra")
    assert sorted(c.sidecar["frames"] for c in out) == [15, 30]
    assert lib.scan(root).errors == []


@needs_ffmpeg
def test_ingest_nearest_one_beat_at_174(video4s, tmp_path):
    out = ing.ingest(video4s, tmp_path / "lib", bpm=174, beat_lengths=(1,), max_clips=1, codec="h264_intra",
                     frame_rounding="nearest")
    assert out[0].sidecar["frames"] == 10


@needs_ffmpeg
def test_failed_one_beat_leaves_nothing_behind(video1s, tmp_path):
    # still must not leave a folder when it fails for another reason (too short for start 0.9 s)
    root = tmp_path / "lib"
    with pytest.raises(ValueError):
        fr.loop_from_recording(video1s, root, bpm=174, beats=2, start_s=0.9, codec="h264_intra")
    assert leftovers(root) == []


# ---------------------------------------------------------------- M6: arguments and the pre-check

@pytest.mark.parametrize("kw", [
    dict(start_s=float("inf")), dict(start_s=float("nan")), dict(start_s=-1.0), dict(search_s=float("inf")),
    dict(search_s=-0.5), dict(bpm=float("inf")), dict(bpm=float("nan")), dict(bpm=0), dict(beats=float("inf")),
    dict(beats=-1), dict(overlap_beats=float("inf")), dict(overlap_beats=float("nan")), dict(overlap_beats=-1),
    dict(start_s="x"), dict(bpm=None),
])
def test_from_recording_rejects_bad_numbers_with_value_error(tmp_path, kw):
    args = dict(bpm=120.0, beats=4.0, start_s=0.0, search_s=0.0, overlap_beats=1.0)
    args.update(kw)
    with pytest.raises(ValueError):
        fr.loop_from_recording(tmp_path / "nope.mp4", tmp_path / "lib", **args)
    assert leftovers(tmp_path / "lib") == []


@pytest.mark.parametrize("flag,val", [("--start", "inf"), ("--start", "nan"), ("--start", "-2"), ("--bpm", "inf"),
                                      ("--search", "inf"), ("--overlap-beats", "inf"), ("--beats", "0")])
def test_from_recording_cli_bad_number_is_one_line_exit_1(tmp_path, capsys, flag, val):
    argv = [str(tmp_path / "nope.mp4"), "--library", str(tmp_path / "lib"), "--bpm", "120", "--beats", "4"]
    argv += [flag, val]
    # a repeated flag: argparse keeps the last value, so the bad one wins
    rc = fr.main(argv)
    err = capsys.readouterr().err.strip()
    assert rc == 1 and err.startswith("error:") and "\n" not in err and "Traceback" not in err


@needs_ffmpeg
def test_search_window_is_part_of_the_length_pre_check(video1s, tmp_path):
    # 30 frames, 1 beat at 120 bpm = 15 frames, overlap 0.5 beat. start 0.5 s is frame 15: 15 + 15 + 7 > 30, but with
    # +/- 0.5 s of search the window can start at frame 0..7 and fits.
    clip = fr.loop_from_recording(video1s, tmp_path / "lib", bpm=120, beats=1, start_s=0.5, search_s=0.5,
                                  overlap_beats=0.5, codec="h264_intra")
    assert clip.sidecar["frames"] == 15
    assert int(clip.sidecar["provenance"]["closure_detail"].split("start frame ")[1].split()[0]) <= 7


# ---------------------------------------------------------------- M7: probe parsing and decode failures

GOOD_STREAM = {"codec_type": "video", "width": 320, "height": 180, "avg_frame_rate": "30/1", "nb_frames": "30"}


@pytest.mark.parametrize("text", [
    "[]", "null", "3", '"x"', "{}", '{"streams": 5}', '{"streams": [5]}', '{"streams": [null]}',
    json.dumps({"streams": [{"codec_type": "video", "avg_frame_rate": "30/1"}]}),                       # no width
    json.dumps({"streams": [dict(GOOD_STREAM, width=0)]}), json.dumps({"streams": [dict(GOOD_STREAM, height=0)]}),
    json.dumps({"streams": [dict(GOOD_STREAM, width=-4)]}), json.dumps({"streams": [dict(GOOD_STREAM, width="abc")]}),
    json.dumps({"streams": [dict(GOOD_STREAM, width=None)]}), json.dumps({"streams": [dict(GOOD_STREAM, width=True)]}),
    json.dumps({"streams": [dict(GOOD_STREAM, width=10 ** 9)]}), json.dumps({"streams": [dict(GOOD_STREAM, width=1.5)]}),
    json.dumps({"streams": [dict(GOOD_STREAM, avg_frame_rate=None, r_frame_rate=None)]}),
    json.dumps({"streams": [dict(GOOD_STREAM, avg_frame_rate=[1])]}),
])
def test_parse_ffprobe_json_only_ever_raises_value_error(text):
    with pytest.raises(ValueError):
        im.parse_ffprobe_json(text)


def test_parse_ffprobe_json_tolerates_odd_but_harmless_fields():
    d = {"streams": [dict(GOOD_STREAM, nb_frames="N/A", duration="inf")], "format": {"duration": "nan"}}
    i = im.parse_ffprobe_json(json.dumps(d))
    assert i.frames is None and i.duration is None
    d = {"streams": [dict(GOOD_STREAM, width="320", height="180")]}
    assert im.parse_ffprobe_json(json.dumps(d)).width == 320


@needs_ffmpeg
def test_non_video_and_truncated_files_are_value_errors_in_every_public_entry(tmp_path, video4s, capsys):
    junk = tmp_path / "junk.mp4"
    junk.write_text("this is not a video\nat all\n")
    cut = tmp_path / "cut.mp4"
    cut.write_bytes(video4s.read_bytes()[:3000])
    for bad in (junk, cut, tmp_path / "missing.mp4"):
        with pytest.raises(ValueError):
            im.probe(bad, FFMPEG)
        with pytest.raises(ValueError):
            ing.ingest(bad, tmp_path / "lib", codec="h264_intra")
        with pytest.raises(ValueError):
            fr.loop_from_recording(bad, tmp_path / "lib", bpm=120, beats=4, codec="h264_intra")
        for main in (ing.main, fr.main):
            argv = [str(bad), "--library", str(tmp_path / "lib")] + (["--bpm", "120", "--beats", "4"]
                                                                       if main is fr.main else [])
            assert main(argv) == 1
            err = capsys.readouterr().err.strip()
            assert err.startswith("error:") and "\n" not in err, err
    assert leftovers(tmp_path / "lib") == []


class FakeProc:
    """A decoder that gives `frames` frames of `shape` and then exits with `rc`."""

    def __init__(self, frames, shape, rc):
        self.data = [np.zeros(shape, np.uint8).tobytes() for _ in range(frames)]
        self.n = 0
        self.returncode = rc
        outer = self

        class Out:
            def read(self, k):
                if outer.n < len(outer.data):
                    outer.n += 1
                    return outer.data[outer.n - 1]
                return b""

            def close(self):
                pass
        self.stdout = Out()

    def wait(self, timeout=None):
        return self.returncode

    def poll(self):
        return self.returncode

    def kill(self):
        pass


def test_iter_frames_fails_on_a_decode_error_after_some_frames(monkeypatch):
    monkeypatch.setattr(im.subprocess, "Popen", lambda *a, **k: FakeProc(3, (4, 4, 3), 1))
    got = []
    with pytest.raises(RuntimeError, match="decode"):
        for f in im.iter_frames("x.mp4", "ffmpeg", size=(4, 4)):
            got.append(f)
    assert len(got) == 3
    monkeypatch.setattr(im.subprocess, "Popen", lambda *a, **k: FakeProc(3, (4, 4, 3), 0))
    assert len(list(im.iter_frames("x.mp4", "ffmpeg", size=(4, 4)))) == 3


def test_decode_error_is_a_value_error_too():
    assert issubclass(im.DecodeError, ValueError) and issubclass(im.DecodeError, RuntimeError)


def test_early_break_by_the_consumer_is_not_an_error(monkeypatch):
    monkeypatch.setattr(im.subprocess, "Popen", lambda *a, **k: FakeProc(5, (4, 4, 3), 1))
    for f in im.iter_frames("x.mp4", "ffmpeg", size=(4, 4)):
        break


@needs_ffmpeg
def test_a_source_that_yields_too_few_frames_fails_and_leaves_nothing(video4s, tmp_path, monkeypatch):
    real = im.iter_frames

    def short(path, ffmpeg, size=None, start=0, count=None, info=None):
        for i, f in enumerate(real(path, ffmpeg, size, start, count, info)):
            if size is None and count is not None and i >= count - 3:
                return                                  # silently stops 3 frames early at full resolution
            yield f
    monkeypatch.setattr(im, "iter_frames", short)
    root = tmp_path / "lib"
    with pytest.raises((ValueError, RuntimeError)):
        ing.ingest(video4s, root, bpm=120, beat_lengths=(2,), closure="exact", codec="h264_intra", max_clips=1)
    assert leftovers(root) == []


# ---------------------------------------------------------------- H11: bounded analysis memory

def fake_info(frames, w=1280, h=720, fps=30):
    return im.VideoInfo(w, h, Fraction(fps), frames, frames / fps, False)


def fake_source(monkeypatch, total):
    served = {"max_size": None}

    def it(path, ffmpeg, size=None, start=0, count=None, info=None):
        w, h = size
        served["max_size"] = size
        row = np.full((h, w, 3), 7, np.uint8)
        for _ in range(total):
            yield row.copy()
    monkeypatch.setattr(im, "iter_frames", it)
    return served


def test_analysis_width_shrinks_to_fit_the_budget():
    assert im.analysis_width(1800, 1280, 720, 256 << 20) == 160                 # a 60 s clip is untouched
    w = im.analysis_width(108000, 1920, 1080, 256 << 20)                        # 1 h at 30 fps
    assert 32 <= w < 160
    h = im.analysis_size(1920, 1080, w)[1]
    assert 108000 * w * h * 3 <= 256 << 20
    with pytest.raises(ValueError, match="too long"):
        im.analysis_width(10 ** 7, 1920, 1080, 256 << 20)


def test_read_analysis_stays_inside_the_budget_and_does_not_double_it(monkeypatch):
    budget = 4 << 20
    total = 1500
    served = fake_source(monkeypatch, total)
    tracemalloc.start()
    arr = im.read_analysis("x.mp4", "ffmpeg", info=fake_info(total), max_bytes=budget)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(arr) == total and arr.nbytes <= budget
    assert served["max_size"][0] < 160                                          # the width was reduced
    assert peak <= 1.2 * budget, f"peak {peak} for a budget of {budget}: the frames were held twice"


def test_read_analysis_with_an_unknown_frame_count_is_still_bounded(monkeypatch):
    budget = 1 << 20
    fake_source(monkeypatch, 100000)
    info = im.VideoInfo(160, 90, Fraction(30), None, None, False)
    with pytest.raises(ValueError, match="too long"):
        im.read_analysis("x.mp4", "ffmpeg", info=info, max_bytes=budget)


def test_read_analysis_of_a_60_s_720p_source_uses_about_its_own_size(monkeypatch):
    total = 1800
    fake_source(monkeypatch, total)
    tracemalloc.start()
    arr = im.read_analysis("x.mp4", "ffmpeg", info=fake_info(total))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    print(f"\n60 s 720p30 analysis: array {arr.nbytes / 2**20:.1f} MiB, traced peak {peak / 2**20:.1f} MiB")
    assert arr.shape == (total, 90, 160, 3) and peak < 1.2 * arr.nbytes


def test_stream_crossfade_never_holds_more_than_the_overlap_plus_a_few_frames():
    n, start, length, overlap = 60, 5, 30, 6
    live = {"now": 0, "max": 0}

    class Frame(np.ndarray):
        pass

    def src(first, count):
        for i in range(first, first + count):
            live["now"] += 1
            live["max"] = max(live["max"], live["now"])
            f = np.full((8, 8, 3), i, np.uint8)
            yield f
            live["now"] -= 1                                   # the consumer is done with it when it asks for the next
    out = list(il.stream_crossfade(src, n, start, length, overlap))
    assert len(out) == length
    assert live["max"] <= 3


# ---------------------------------------------------------------- L3: ping-pong and overlap 0

def test_plan_loops_for_pingpong_skips_odd_lengths_and_ignores_overlap():
    fr30 = pan(80, speed=2)
    odd = il.plan_loops(fr30, 30, bpm=120, beat_lengths=(1, 2), overlap_beats=1, closure="pingpong")
    assert [c.frames for c in odd] == [30]                                       # 15 frames is odd, 30 is fine
    # 40 frames: a 30-frame ping-pong needs 16 and the plain crossfade rule (30 + 30 > 40) would have refused it
    short = il.plan_loops(pan(40, speed=2), 30, bpm=120, beat_lengths=(2,), overlap_beats=2, closure="pingpong")
    assert [c.frames for c in short] == [30]
    assert il.plan_loops(pan(40, speed=2), 30, bpm=120, beat_lengths=(2,), overlap_beats=2) == []


@needs_ffmpeg
def test_ingest_pingpong_with_an_odd_candidate_still_makes_the_even_one(tmp_path):
    from test_loopkit_ingest import write_source
    src = write_source(tmp_path / "p.mp4", pan(150, speed=2, h=96, w=160), fps=30)
    root = tmp_path / "lib"
    out = ing.ingest(src, root, bpm=120, beat_lengths=(1, 2), closure="pingpong", codec="h264_intra", max_clips=2)
    assert [c.sidecar["frames"] for c in out] == [30]
    assert out[0].sidecar["loop_closure"] == "pingpong"


@needs_ffmpeg
def test_crossfade_with_zero_overlap_is_not_labelled_crossfade(tmp_path):
    from test_loopkit_ingest import write_source
    src = write_source(tmp_path / "p.mp4", pan(150, speed=2, h=96, w=160), fps=24)
    out = ing.ingest(src, tmp_path / "lib", bpm=120, beat_lengths=(4,), closure="crossfade", overlap_beats=0,
                     codec="h264_intra", max_clips=1)
    d = out[0].sidecar
    assert d["loop_closure"] in ("none", "exact") and "crossfade" not in d["provenance"]["closure_detail"].split(";")[0]


def test_no_candidates_message_for_nearest_is_about_fit_not_whole_frames():
    msg = ing.no_loop_message((4,), 30, 120, 3, "nearest")
    assert "whole number" not in msg and "fits" in msg
    assert "whole number" in ing.no_loop_message((4,), 30, 120, 300, "exact")


# ---------------------------------------------------------------- L4: sidecar sizes and the console window

@pytest.mark.parametrize("codec,w,h", [("hap", 1281, 720), ("hap_q", 1280, 722), ("hap_alpha", 6, 8),
                                       ("h264_intra", 1281, 720), ("h264_intra", 1280, 721)])
def test_sidecar_refuses_sizes_the_codec_cannot_write(codec, w, h):
    ext = ".mp4" if codec == "h264_intra" else ".mov"
    with pytest.raises(ValueError, match="divisible|multiple|even"):
        sc.new_sidecar(video=f"a{ext}", width=w, height=h, fps=24, frames=48, beats=4, codec=codec)


def test_sidecar_accepts_sizes_that_fit():
    sc.new_sidecar(video="a.mov", width=1280, height=720, fps=24, frames=48, beats=4, codec="hap")
    sc.new_sidecar(video="a.mp4", width=1282, height=720, fps=24, frames=48, beats=4, codec="h264_intra")


def test_find_ffmpeg_hides_the_console_window_on_windows():
    seen = []

    def run(cmd, **kw):
        seen.append(kw)
        return type("R", (), dict(returncode=0, stdout="V..... hap  Vidvox Hap\n", stderr=""))()
    enc.find_ffmpeg(["ffmpeg"], run=run)
    if os.name == "nt":
        assert seen[0].get("creationflags") == subprocess.CREATE_NO_WINDOW
    else:
        assert "creationflags" not in seen[0] or seen[0]["creationflags"] == 0


@needs_ffmpeg
def test_a_pinned_start_analyses_only_the_frames_around_it(video4s, tmp_path, monkeypatch):
    calls = []
    real = im.read_analysis

    def spy(path, ffmpeg, **kw):
        calls.append(kw)
        return real(path, ffmpeg, **kw)
    monkeypatch.setattr(im, "read_analysis", spy)
    clip = fr.loop_from_recording(video4s, tmp_path / "lib", bpm=120, beats=2, start_s=1.0, codec="h264_intra")
    assert calls[0]["start"] == 30 and calls[0]["count"] == 45          # 30 frames of loop + 15 of overlap, of 120
    assert clip.sidecar["frames"] == 30 and "start frame 30" in clip.sidecar["provenance"]["closure_detail"]
    calls.clear()
    fr.loop_from_recording(video4s, tmp_path / "lib2", bpm=120, beats=2, start_s=1.0, search_s=0.5, codec="h264_intra")
    assert calls[0]["start"] == 15 and calls[0]["count"] == 15 + 15 + 30 + 15   # +/- 0.5 s of search around frame 30
