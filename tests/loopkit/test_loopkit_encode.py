"""loopkit.encode: ffmpeg discovery, command lists, LoopWriter. Fake process, plus one real HAP test that skips without a HAP ffmpeg."""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import encode as enc  # noqa: E402

W, H = 64, 36
ENC_HAP = " V....D hap                  Vidvox Hap video\n V....D libx264              H.264\n"
ENC_NOHAP = " V....D libx264              H.264\n V....D hapbogus-not-it    x\n"


def runner(table):
    """table: exe -> stdout text, or an Exception/int returncode."""
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        v = table[cmd[0]]
        if isinstance(v, Exception):
            raise v
        if isinstance(v, int):
            return subprocess.CompletedProcess(cmd, v, "", "")
        return subprocess.CompletedProcess(cmd, 0, v, "")
    run.calls = calls
    return run


# ----------------------------------------------------------------------------- find_ffmpeg
def test_find_prefers_hap_build():
    run = runner({"a": ENC_NOHAP, "b": ENC_HAP})
    got = enc.find_ffmpeg(["a", "b"], run=run)
    assert (got.path, got.hap) == ("b", True)


def test_find_falls_back_to_first_that_runs():
    run = runner({"a": FileNotFoundError(), "b": ENC_NOHAP, "c": ENC_NOHAP})
    got = enc.find_ffmpeg(["a", "b", "c"], run=run)
    assert (got.path, got.hap) == ("b", False)


def test_find_none_runs():
    run = runner({"a": FileNotFoundError(), "b": 1})
    got = enc.find_ffmpeg(["a", "b"], run=run)
    assert (got.path, got.hap) == (None, False)


def test_find_does_not_match_substring_encoder_names():
    assert enc.find_ffmpeg(["a"], run=runner({"a": ENC_NOHAP})).hap is False


def test_find_stops_at_first_hap():
    run = runner({"a": ENC_HAP, "b": ENC_HAP})
    enc.find_ffmpeg(["a", "b"], run=run)
    assert len(run.calls) == 1


def test_find_skips_none_candidates():
    run = runner({"b": ENC_HAP})
    assert enc.find_ffmpeg([None, "b"], run=run).path == "b"


def test_find_retries_a_probe_that_timed_out_and_still_finds_hap():
    """A loaded machine: the first probe of the system ffmpeg times out, the retry answers. It must not fall through to
    a build without HAP."""
    state = {"n": 0}

    def run(cmd, **kw):
        state["n"] += 1
        if cmd[0] == "sys" and state["n"] == 1:
            raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))
        return subprocess.CompletedProcess(cmd, 0, ENC_HAP if cmd[0] == "sys" else ENC_NOHAP, "")
    got = enc.find_ffmpeg(["sys", "other"], run=run)
    assert (got.path, got.hap) == ("sys", True)


def test_find_probe_uses_a_generous_timeout_and_gives_up_after_one_retry():
    seen = []

    def run(cmd, **kw):
        seen.append(kw.get("timeout"))
        raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))
    assert enc.find_ffmpeg(["a"], run=run).path is None
    assert len(seen) == 2 and min(seen) >= 45          # one try and one retry, each with a long limit


def test_find_with_an_injected_slow_runner_answers_the_same_after_a_slow_first_call():
    """A slow runner (sleeps, then answers) is fine as long as it finishes inside the limit the probe passes."""
    def run(cmd, **kw):
        time.sleep(0.05)
        return subprocess.CompletedProcess(cmd, 0, ENC_HAP, "")
    assert enc.find_ffmpeg(["a"], run=run).hap is True


def test_default_find_is_cached_for_the_process(monkeypatch):
    monkeypatch.setattr(enc, "_found_cache", {})
    monkeypatch.setattr(enc, "default_candidates", lambda: ["a", "b"])
    run = runner({"a": ENC_NOHAP, "b": ENC_HAP})
    first = enc.find_ffmpeg(run=run)
    n = len(run.calls)
    assert (first.path, first.hap) == ("b", True) and n == 2
    assert enc.find_ffmpeg(run=run) == first and len(run.calls) == n          # the second call probes nothing


def test_a_failed_default_probe_is_not_cached(monkeypatch):
    monkeypatch.setattr(enc, "_found_cache", {})
    monkeypatch.setattr(enc, "default_candidates", lambda: ["a"])
    bad = runner({"a": 1})
    assert enc.find_ffmpeg(run=bad).path is None
    good = runner({"a": ENC_HAP})
    assert enc.find_ffmpeg(run=good).hap is True


def test_explicit_candidates_are_never_cached():
    run = runner({"a": ENC_HAP})
    enc.find_ffmpeg(["a"], run=run)
    enc.find_ffmpeg(["a"], run=run)
    assert len(run.calls) == 2


# ----------------------------------------------------------------------------- encode_cmd
def pairs(cmd):
    return {cmd[i]: cmd[i + 1] for i in range(len(cmd) - 1)}


def test_cmd_hap():
    cmd = enc.encode_cmd("ff", (W, H), 30, "out.mov", "hap")
    assert all(isinstance(a, str) for a in cmd)
    assert cmd[0] == "ff" and cmd[-1] == "out.mov"
    p = pairs(cmd)
    assert p["-f"] == "rawvideo" and p["-pix_fmt"] == "rgb24" and p["-s"] == "64x36" and p["-framerate"] == "30"
    assert cmd[cmd.index("-i") + 1] == "-"
    assert p["-c:v"] == "hap" and p["-format"] == "hap" and p["-chunks"] == "8" and p["-compressor"] == "snappy"


def test_cmd_hap_q_and_alpha():
    assert pairs(enc.encode_cmd("ff", (W, H), 30, "o.mov", "hap_q"))["-format"] == "hap_q"
    cmd = enc.encode_cmd("ff", (W, H), 24, "o.mov", "hap_alpha")
    p = pairs(cmd)
    assert p["-format"] == "hap_alpha" and p["-pix_fmt"] == "rgba" and p["-framerate"] == "24"


def test_cmd_h264_intra():
    p = pairs(enc.encode_cmd("ff", (W, H), 30, "o.mp4", "h264_intra"))
    assert p["-c:v"] == "libx264" and p["-g"] == "1" and p["-crf"] == "16"
    # the last -pix_fmt is the output one
    cmd = enc.encode_cmd("ff", (W, H), 30, "o.mp4", "h264_intra")
    assert cmd[len(cmd) - 1 - cmd[::-1].index("-pix_fmt") + 1] == "yuv420p"


def test_cmd_h264_colour_tags():
    cmd = enc.encode_cmd("ff", (W, H), 30, "o.mp4", "h264_intra")
    p = pairs(cmd)
    assert p["-vf"] == "scale=out_color_matrix=bt709:out_range=tv"
    assert p["-colorspace"] == "bt709" and p["-color_primaries"] == "bt709" and p["-color_trc"] == "bt709"
    assert cmd.index("-vf") < cmd.index("-c:v")


def test_cmd_hap_needs_multiple_of_four():
    for size in [(62, 36), (64, 34), (65, 36)]:
        with pytest.raises(ValueError, match="4"):
            enc.encode_cmd("ff", size, 30, "o.mov", "hap")
    assert enc.encode_cmd("ff", (64, 36), 30, "o.mov", "hap_q")


@pytest.mark.parametrize("fps", [float("nan"), float("inf"), -1, 0, True, "30", None])
def test_cmd_rejects_bad_fps(fps):
    with pytest.raises(ValueError):
        enc.encode_cmd("ff", (W, H), fps, "o.mov", "hap")


@pytest.mark.parametrize("size", [(True, 36), (64, True), (64.0, 36), ("64", 36), (64,), None, (0, 0)])
def test_cmd_rejects_bad_size_types(size):
    with pytest.raises(ValueError):
        enc.encode_cmd("ff", size, 30, "o.mov", "hap")


def test_cmd_accepts_fraction_fps():
    from fractions import Fraction
    assert pairs(enc.encode_cmd("ff", (W, H), Fraction(30000, 1001), "o.mov", "hap"))["-framerate"] == "30000/1001"


def test_codec_ext():
    assert enc.codec_ext("hap_q") == ".mov" and enc.codec_ext("h264_intra") == ".mp4"
    with pytest.raises(ValueError):
        enc.codec_ext("nope")


def test_cmd_fractional_fps():
    assert pairs(enc.encode_cmd("ff", (W, H), 29.97, "o.mov", "hap"))["-framerate"] == "29.97"


def test_cmd_rejects_bad_inputs():
    with pytest.raises(ValueError):
        enc.encode_cmd("ff", (W, H), 30, "o.mov", "prores")
    with pytest.raises(ValueError):
        enc.encode_cmd("ff", (W, H), 30, "o.mp4", "hap")  # wrong container
    with pytest.raises(ValueError):
        enc.encode_cmd("ff", (63, 36), 30, "o.mp4", "h264_intra")  # odd width
    with pytest.raises(ValueError):
        enc.encode_cmd("ff", (0, 36), 30, "o.mov", "hap")
    with pytest.raises(ValueError):
        enc.encode_cmd("ff", (W, H), 0, "o.mov", "hap")


def test_frame_bytes():
    assert enc.frame_bytes((W, H), "hap") == W * H * 3
    assert enc.frame_bytes((W, H), "hap_alpha") == W * H * 4


# ----------------------------------------------------------------------------- LoopWriter
class FakeStdin:
    def __init__(self, proc):
        self.proc, self.closed = proc, False

    def write(self, b):
        if self.proc.dead:
            raise BrokenPipeError("gone")
        self.proc.bytes += len(b)
        return len(b)

    def flush(self):
        pass

    def close(self):
        self.closed = True


class FakePopen:
    """Models ffmpeg -y: the output file is truncated at start and filled on a clean exit. Records events."""
    made = []
    rc = 0
    die = False
    hang = False
    stderr_text = b""
    events = []

    def __init__(self, cmd, **kw):
        self.cmd, self.kw, self.bytes = list(cmd), kw, 0
        self.dead, self.killed, self.returncode = FakePopen.die, False, None
        self.stdin = FakeStdin(self)
        Path(self.cmd[-1]).write_bytes(b"")  # -y truncates whatever was there
        FakePopen.made.append(self)

    def wait(self, timeout=None):
        FakePopen.events.append(("wait", timeout))
        if FakePopen.hang and not self.killed:
            raise subprocess.TimeoutExpired(self.cmd, timeout)
        if self.killed:
            return self.returncode
        self.returncode = 1 if self.dead else FakePopen.rc
        if self.returncode == 0:
            Path(self.cmd[-1]).write_bytes(b"x" * 10)
        elif FakePopen.stderr_text and self.kw.get("stderr") is not None:
            self.kw["stderr"].write(FakePopen.stderr_text)
            self.kw["stderr"].flush()
        return self.returncode

    def kill(self):
        FakePopen.events.append(("kill", None))
        self.killed, self.returncode = True, -9


@pytest.fixture(autouse=True)
def _reset():
    FakePopen.made, FakePopen.rc, FakePopen.die, FakePopen.hang = [], 0, False, False
    FakePopen.stderr_text, FakePopen.events = b"", []
    yield


def writer(tmp_path, frames=3, codec="hap", **kw):
    return enc.LoopWriter("ff", tmp_path / "o.mov", (W, H), 30, codec, frames, popen=FakePopen, **kw)


def rgb(v=0):
    return np.full((H, W, 3), v, np.uint8)


def partial_of(tmp_path):
    return tmp_path / f"o.{os.getpid()}.partial.mov"


def test_writer_writes_exact_frames_via_partial_then_renames(tmp_path):
    w = writer(tmp_path)
    p = FakePopen.made[0]
    assert Path(p.cmd[-1]) == partial_of(tmp_path)
    assert p.cmd == enc.encode_cmd("ff", (W, H), 30, str(partial_of(tmp_path)), "hap")
    for i in range(3):
        w.write(rgb(i))
    assert not (tmp_path / "o.mov").exists()
    w.close()
    assert p.bytes == 3 * W * H * 3 and p.stdin.closed
    assert (tmp_path / "o.mov").read_bytes() == b"x" * 10 and not partial_of(tmp_path).exists()
    assert w.written == 3


def test_writer_accepts_bytes_and_alpha_size(tmp_path):
    w = writer(tmp_path, frames=1, codec="hap_alpha")
    w.write(bytes(W * H * 4))
    w.close()
    assert FakePopen.made[0].bytes == W * H * 4


def test_writer_rejects_wrong_frame_size(tmp_path):
    w = writer(tmp_path)
    with pytest.raises(ValueError, match="size"):
        w.write(np.zeros((H, W, 4), np.uint8))
    with pytest.raises(ValueError):
        w.write(b"abc")
    assert FakePopen.made[0].bytes == 0
    w.abort()


def test_writer_rejects_wrong_dtype(tmp_path):
    w = writer(tmp_path)
    with pytest.raises(ValueError, match="uint8"):
        w.write(rgb().astype(np.float32))
    w.abort()


def test_writer_rejects_too_many_frames(tmp_path):
    w = writer(tmp_path, frames=2)
    w.write(rgb()); w.write(rgb())
    with pytest.raises(ValueError, match="more than"):
        w.write(rgb())
    w.abort()
    assert FakePopen.made[0].bytes == 2 * W * H * 3


def test_writer_close_with_too_few_frames_aborts_keeps_old_clip(tmp_path):
    (tmp_path / "o.mov").write_bytes(b"GOOD")
    w = writer(tmp_path, frames=3)
    w.write(rgb())
    with pytest.raises(ValueError, match="1 of 3"):
        w.close()
    assert FakePopen.made[0].killed
    assert (tmp_path / "o.mov").read_bytes() == b"GOOD" and not partial_of(tmp_path).exists()


def test_failed_encode_keeps_existing_clip(tmp_path):
    (tmp_path / "o.mov").write_bytes(b"GOOD")
    FakePopen.rc = 1
    w = writer(tmp_path, frames=1)
    w.write(rgb())
    with pytest.raises(RuntimeError):
        w.close()
    assert (tmp_path / "o.mov").read_bytes() == b"GOOD" and not partial_of(tmp_path).exists()


def test_aborted_encode_keeps_existing_clip(tmp_path):
    (tmp_path / "o.mov").write_bytes(b"GOOD")
    w = writer(tmp_path)
    w.write(rgb())
    w.abort()
    assert (tmp_path / "o.mov").read_bytes() == b"GOOD" and not partial_of(tmp_path).exists()


def test_successful_rerender_replaces_old_clip(tmp_path):
    (tmp_path / "o.mov").write_bytes(b"OLD")
    with writer(tmp_path, frames=1) as w:
        w.write(rgb())
    assert (tmp_path / "o.mov").read_bytes() == b"x" * 10


def test_abort_kills_then_waits_then_removes(tmp_path):
    w = writer(tmp_path)
    w.abort()
    assert FakePopen.events == [("kill", None), ("wait", 10)]
    assert not partial_of(tmp_path).exists()


def test_failure_message_includes_stderr_tail(tmp_path):
    FakePopen.rc = 1
    FakePopen.stderr_text = b"A" * 5000 + b"Unknown encoder 'hap'"
    w = writer(tmp_path, frames=1)
    w.write(rgb())
    with pytest.raises(RuntimeError) as e:
        w.close()
    msg = str(e.value)
    assert "Unknown encoder 'hap'" in msg and len(msg) < 2600 and "code 1" in msg


def test_stderr_is_a_file_not_a_pipe(tmp_path):
    writer(tmp_path).abort()
    err = FakePopen.made[0].kw["stderr"]
    assert hasattr(err, "seek") and err is not subprocess.PIPE


def test_close_wait_times_out_kills_and_raises(tmp_path):
    FakePopen.hang = True
    w = writer(tmp_path, frames=1, finish_timeout=0.01)
    w.write(rgb())
    with pytest.raises(RuntimeError, match="timed out"):
        w.close()
    assert FakePopen.made[0].killed and not partial_of(tmp_path).exists()
    assert ("wait", 0.01) in FakePopen.events


def test_writer_broken_pipe_becomes_runtime_error(tmp_path):
    FakePopen.die = True
    w = writer(tmp_path)
    with pytest.raises(RuntimeError):
        w.write(rgb())
    w.abort()


def test_writer_context_manager_aborts_on_exception(tmp_path):
    with pytest.raises(KeyError):
        with writer(tmp_path) as w:
            w.write(rgb())
            raise KeyError("x")
    assert FakePopen.made[0].killed


def test_writer_context_manager_closes(tmp_path):
    with writer(tmp_path, frames=1) as w:
        w.write(rgb())
    assert w.closed and (tmp_path / "o.mov").exists()


def test_writer_double_close_is_harmless(tmp_path):
    w = writer(tmp_path, frames=1)
    w.write(rgb())
    w.close()
    w.close()
    w.abort()


@pytest.mark.parametrize("size", [(0, 36), (64, 0), (True, 36), (62, 36)])
def test_writer_validates_size_first(tmp_path, size):
    with pytest.raises(ValueError):
        enc.LoopWriter("ff", tmp_path / "o.mov", size, 30, "hap", 1, popen=FakePopen)
    assert FakePopen.made == []


def test_writer_bad_frames_arg(tmp_path):
    with pytest.raises(ValueError):
        writer(tmp_path, frames=0)
    assert FakePopen.made == []


def test_writer_wrong_extension_for_codec(tmp_path):
    with pytest.raises(ValueError):
        enc.LoopWriter("ff", tmp_path / "o.mp4", (W, H), 30, "hap", 1, popen=FakePopen)


# ----------------------------------------------------------------------------- real HAP
_found = enc.find_ffmpeg()


@pytest.mark.skipif(not _found.hap, reason="no HAP-capable ffmpeg found")
def test_real_hap_roundtrip(tmp_path):
    out = tmp_path / "t.mov"
    with enc.LoopWriter(_found.path, out, (W, H), 30, "hap", 24) as w:
        for i in range(24):
            w.write(np.full((H, W, 3), i * 10, np.uint8))
    assert out.exists() and out.stat().st_size > 0
    r = subprocess.run([_found.path, "-hide_banner", "-i", str(out), "-map", "0:v:0", "-c", "copy", "-f", "null", "-"],
                       capture_output=True, text=True, timeout=60)
    counts = re.findall(r"frame=\s*(\d+)", r.stderr)
    assert counts and int(counts[-1]) == 24, r.stderr[-400:]
    assert "hap" in r.stderr.lower()


def _has_x264():
    if not _found.path:
        return False
    r = subprocess.run([_found.path, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20)
    return "libx264" in r.stdout


@pytest.mark.skipif(not _has_x264(), reason="no libx264 ffmpeg found")
def test_real_h264_intra_is_tagged_and_all_intra(tmp_path):
    out = tmp_path / "t.mp4"
    with enc.LoopWriter(_found.path, out, (W, H), 30, "h264_intra", 12) as w:
        for i in range(12):
            w.write(np.full((H, W, 3), i * 10, np.uint8))
    r = subprocess.run([_found.path, "-hide_banner", "-i", str(out), "-map", "0:v:0", "-c", "copy", "-f", "null", "-"],
                       capture_output=True, text=True, timeout=60)
    assert int(re.findall(r"frame=\s*(\d+)", r.stderr)[-1]) == 12
    assert "bt709" in r.stderr and "tv" in r.stderr, r.stderr[-600:]
