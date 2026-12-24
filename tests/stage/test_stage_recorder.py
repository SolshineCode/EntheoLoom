"""stage.recorder: fake ffmpeg, fake frames, fake clock; no GL, no sound card, no real encoder.

Ported on 2026-12-06 from tests/test_recorder.py and tests/test_recorder_paths.py (the root program's recorder
tests). Left out: the MIDI, remote-control, panel and live_visuals key tests (they test the root program, not the
recorder). Added: FencedCapture with a fake readback, the analyser tap (TapSource, LoopbackSource.taps) and A/V sync
through it, the state() shape, list_recordings and the detached finisher's command line.
"""
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage import recorder as rec  # noqa: E402
from stage.audio import LoopbackSource  # noqa: E402

W, H = 64, 40
FB = W * H * 4


# ----------------------------------------------------------------------------- fakes
class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


class FakeStdin:
    def __init__(self, proc):
        self.proc, self.closed = proc, False

    def write(self, b):
        p = self.proc
        if p.dead or self.closed:
            raise BrokenPipeError("ffmpeg gone")
        if p.fail_first:
            p.dead, p.returncode = True, 1
            raise BrokenPipeError("encoder failed to open")
        if p.bytes == 0:                          # the first frame initialises the encoder: the muxer writes its header
            Path(str(p.out).replace("%03d", "000")).write_bytes(b"header")
            p.header_after = len(b)
        if p.slow:
            time.sleep(p.slow)
        p.bytes += len(b)
        p.frames = p.bytes // p.frame_bytes if p.frame_bytes else 0
        if p.die_after is not None and p.frames >= p.die_after:
            p.dead, p.returncode = True, 1
        return len(b)

    def flush(self):
        pass

    def close(self):
        self.closed = True
        p = self.proc
        if not p.dead:
            Path(p.out).write_bytes(b"\0" * 64)
            p.returncode = 0


class FakePopen:
    """Encoder (reads '-i -' rawvideo) or mux (writes the output file at once)."""
    procs = []
    die_after = None
    slow = 0.0
    mux_fail = False
    broken = ()

    def __init__(self, cmd, stdin=None, stdout=None, stderr=None, **kw):
        self.cmd, self.out = list(cmd), cmd[-1]
        self.bytes = self.frames = 0
        self.dead, self.returncode = False, None
        self.die_after, self.slow = FakePopen.die_after, FakePopen.slow
        self.encoder = "-" in cmd and cmd[cmd.index("-") - 1] == "-i"
        self.fail_first = self.encoder and cmd[cmd.index("-c:v") + 1] in FakePopen.broken
        if self.encoder:
            s = cmd[cmd.index("-s") + 1]
            w, h = map(int, s.split("x"))
            self.frame_bytes = w * h * 4
            self.stdin = FakeStdin(self)
        else:
            self.frame_bytes = 0
            self.stdin = None
            if FakePopen.mux_fail:
                self.returncode = 1
            else:
                Path(self.out).write_bytes(b"\0" * 128)
                self.returncode = 0
        FakePopen.procs.append(self)

    def poll(self):
        return self.returncode if (self.dead or self.returncode is not None) else None

    def wait(self, timeout=None):
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def kill(self):
        self.dead, self.returncode = True, -9


@pytest.fixture(autouse=True)
def _reset():
    FakePopen.procs, FakePopen.die_after, FakePopen.slow, FakePopen.mux_fail = [], None, 0.0, False
    FakePopen.broken = ()
    yield


class FakeCapture:
    """Stands in for FencedCapture: grab() remembers the frame, collect() hands it back one 'frame' later.
    A reader is ((frame bytes, output size), recording size)."""

    def __init__(self):
        self.pending, self.grabs = [], 0
        self.full = False

    def grab(self, reader, t, tag=None):
        (data, _src), size = reader
        if self.full:
            return False
        self.pending.append((t, data, size, tag))
        self.grabs += 1
        return True

    def collect(self, force=False):
        out, self.pending = self.pending, []
        return out

    def release(self):
        pass


class FakeAudio:
    """An audio source the recorder subscribes to; the test pushes blocks by hand."""

    def __init__(self, mode):
        self.mode, self.listeners, self.closed = mode, [], False

    def add(self, fn):
        self.listeners.append(fn)

    def remove(self, fn):
        if fn in self.listeners:
            self.listeners.remove(fn)

    def push(self, block, t):
        for fn in list(self.listeners):
            fn(block, t)

    def close(self):
        self.closed = True


def make(tmp_path, clock=None, **kw):
    clock = clock or Clock()
    audios = []

    def audio_factory(mode, engine_audio=None):
        a = FakeAudio(mode)
        audios.append(a)
        return a

    kw.setdefault("audio_factory", audio_factory)
    r = rec.Recorder(tmp_path / "recordings", ffmpeg="ffmpeg", popen=FakePopen, clock=clock, capture=FakeCapture(),
                     encoders=["h264_nvenc"], persist=False, start_async=False,
                     spawn=lambda parts: rec.finalize_parts(parts, "ffmpeg", FakePopen),
                     program_size=(W, H), **kw)
    return r, clock, audios


def frame_bytes(v=0):
    return bytes([v % 256]) * FB


def out(i):
    return {"output": (frame_bytes(i), (W, H))}


def run_frames(r, clock, seconds, render_fps=60.0, jitter=0.0, rng=None):
    n = int(seconds * render_fps)
    for i in range(n):
        clock.t += 1.0 / render_fps + (rng.uniform(-jitter, jitter) if rng is not None else 0.0)
        r.frame(out(i))


def wait_idle(r, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if not r.busy():
            return
        time.sleep(0.01)
    raise AssertionError("recorder never went idle")


# ----------------------------------------------------------------------------- CFR scheduling
def test_cfr_drops_extra_render_frames_at_30fps():
    c = rec.CFR(30)
    c.start(10.0)
    got = [s for i in range(1, 121) if (s := c.take(10.0 + i / 60.0 + 0.001)) is not None]   # 2 s of 60 fps render
    assert got == list(range(1, 61))                                                      # one slot per 1/30 s


def test_cfr_slots_follow_wall_clock_through_stalls():
    c = rec.CFR(30)
    c.start(0.0)
    assert c.take(0.0) == 0
    assert c.take(1.0) == 30                      # a 1 s stall: the writer fills 1..29 with duplicates
    assert c.take(1.01) is None                   # same slot again: dropped
    assert c.take(1.034) == 31


def test_cfr_60fps_stable_under_vsync_jitter():
    rng = np.random.default_rng(1)
    c = rec.CFR(60)
    c.start(0.0)
    slots = [c.take(i / 60.0 + rng.uniform(-0.003, 0.003)) for i in range(1, 600)]
    assert None not in slots and slots == sorted(slots) and len(set(slots)) == len(slots)


# ----------------------------------------------------------------------------- video writer
class SinkProc:
    def __init__(self, slow=0.0, die_after=None):
        self.frames, self.slow, self.die_after, self.closed = [], slow, die_after, False
        self.stdin = self

    def write(self, b):
        if self.die_after is not None and len(self.frames) >= self.die_after:
            raise BrokenPipeError("dead")
        if self.slow:
            time.sleep(self.slow)
        self.frames.append(b[0])
        return len(b)

    def flush(self):
        pass

    def close(self):
        self.closed = True

    def poll(self):
        return None

    def wait(self, timeout=None):
        return 0


def test_writer_drops_instead_of_blocking_when_encoder_is_slow():
    p = SinkProc(slow=0.05)
    w = rec.VideoWriter(p, FB, maxq=3)
    w.start()
    t = time.perf_counter()
    accepted = sum(w.offer(i, frame_bytes(i)) for i in range(40))
    assert time.perf_counter() - t < 0.2          # offer() never waits on the encoder
    assert accepted < 40 and w.dropped == 40 - accepted
    w.finish(40)
    w.join(10)
    assert len(p.frames) == 40                    # CFR held: the gaps were filled with duplicates
    assert w.dups >= w.dropped - 1


def test_writer_fills_gaps_with_previous_frame_and_pads_to_end():
    p = SinkProc()
    w = rec.VideoWriter(p, FB, maxq=8)
    w.start()
    w.offer(0, frame_bytes(1)); w.offer(3, frame_bytes(2)); w.offer(2, frame_bytes(9))   # 2 arrives late: skipped
    w.finish(6)
    w.join(5)
    assert p.frames == [1, 1, 1, 2, 2, 2] and p.closed


def test_writer_reports_encoder_death():
    p = SinkProc(die_after=5)
    w = rec.VideoWriter(p, FB, maxq=8)
    w.start()
    for i in range(10):
        w.offer(i, frame_bytes(i))
        time.sleep(0.005)
    w.join(5)
    assert w.error and "dead" in w.error


# ----------------------------------------------------------------------------- audio sync
def test_audio_sync_holds_av_sync_over_10_minutes_with_drift_jitter_and_a_gap():
    sr, fps = 48000, 30
    sink = rec.CountSink()
    t0 = 0.0
    a = rec.AudioSync(t0, sink, sr=sr)
    rng = np.random.default_rng(7)
    dev_rate = sr * (1 + 150e-6)                  # the sound card clock runs 150 ppm fast vs perf_counter
    blk = 512
    produced, worst, t = 0, 0.0, 0.0
    while t < 600.0:
        produced += blk
        t = produced / dev_rate + 0.004 + rng.uniform(-0.003, 0.003)    # capture latency + scheduling jitter
        if 300.0 < t < 302.5:                     # the output device disappears for 2.5 s: no blocks at all
            a.tick(t)
            continue
        a.push(np.full((blk, 2), 0.1, dtype="f4"), t)
        a.tick(t)
        if t > 5 and int(t * 10) % 50 == 0:
            worst = max(worst, abs(a.pos / sr - t))
    assert worst < 1.0 / fps                      # never more than one video frame out
    n_total = int(round(600.0 * fps)) * sr // fps
    a.finish(n_total)
    assert sink.n == n_total
    assert sink.silence >= int(2.0 * sr)          # the gap became silence, not a time shift


class _NullAnalyzer:
    sample_rate = 48000

    def __init__(self):
        self.fed = 0

    def feed(self, block):
        self.fed += len(block)


@pytest.mark.parametrize("drift_ppm", [150.0, -150.0])
def test_av_sync_through_the_analyser_tap_over_10_minutes_with_drift_and_a_gap(drift_ppm):
    """The real capture path: LoopbackSource (injected capture, fake perf_counter) -> its tap list -> TapSource ->
    AudioSync. Every block reaches the analyser AND the recording; the recording stays within one 60 fps frame of
    the clock for ten minutes with the sound card clock drifting and a 2.5 s device gap."""
    sr, fps, blk = 48000, 60, 480
    an = _NullAnalyzer()
    now = {"t": 0.0}
    sink = rec.CountSink()
    sync = rec.AudioSync(0.0, sink, sr=sr)
    errs, done = [], threading.Event()
    rng = np.random.default_rng(3)
    block = np.full((blk, 2), 0.1, dtype="f4")

    fed = []

    def capture(device, stop, feed, sample_rate):
        produced, dev_rate = 0, sr * (1 + drift_ppm * 1e-6)
        while now["t"] < 600.0:
            produced += blk
            now["t"] = produced / dev_rate + 0.003 + rng.uniform(-0.002, 0.002)
            if 300.0 < now["t"] < 302.5:          # the default output device changed: nothing captured
                sync.tick(now["t"])
                continue
            feed(block)
            fed.append(blk)
            sync.tick(now["t"])
            if now["t"] > 5 and produced % (blk * 500) == 0:
                errs.append(abs(sync.pos / sr - now["t"]))
        done.set()
        stop.wait(5)

    src = LoopbackSource(an, log=lambda *a: None, capture=capture, tap_clock=lambda: now["t"])
    src._apart.lag = float("inf")                          # (ten minutes in a moment: the analysis may be far behind)
    tap = rec.default_audio_factory("input", engine_audio=src)
    assert isinstance(tap, rec.TapSource)
    tap.add(sync.push)
    src.start()
    assert done.wait(120)
    src.stop()
    tap.close()
    assert src.taps == []
    assert max(errs) < 1.0 / fps
    assert an.fed == sum(fed) > 590 * sr                  # the analyser got every block
    assert sink.silence >= 2 * sr                          # the gap is silence in the file, not a time shift
    assert abs((sink.n - sink.silence) - an.fed) < 0.6 * sr   # and the rest is the captured sound


@pytest.mark.parametrize("late", [0.0, 0.03, 0.09, 0.18])
@pytest.mark.parametrize("after_a_gap", [False, True], ids=["at the start", "after a gap"])
def test_a_first_block_handed_over_late_does_not_play_the_music_sharp(late, after_a_gap):
    """A busy computer hands the first block over late and the next ones in a burst. Lined up on that first block, all that
    follows seems early: it was squeezed by 3 percent, half a semitone, for a second and more."""
    sr, blk = 48000, 480
    got = []

    class Sink(rec.CountSink):
        def write(self, a):
            super().write(a)
            got.append(np.asarray(a)[:, 0])

        def write_silence(self, n):
            super().write_silence(n)
            got.append(np.zeros(n))
    a = rec.AudioSync(0.0, Sink(), sr=sr)
    tone = np.sin(2 * np.pi * 440 * np.arange(4 * sr) / sr).astype("f4")
    begins = [0] + ([2 * sr] if after_a_gap else [])
    for i in range(0, 4 * sr, blk):
        if after_a_gap and sr <= i < 2 * sr:
            continue                                                  # the device was away for a second
        held_up = max(b / sr + late for b in begins if b <= i)        # nothing is handed over before this moment
        t = max((i + blk) / sr, held_up + blk / sr)
        a.push(np.stack([tone[i:i + blk]] * 2, 1), t)
        a.tick(t)
    a.finish(4 * sr)
    x = np.concatenate(got)[:4 * sr]
    assert len(x) == 4 * sr
    for s in range(0, 4 * sr, sr // 2):
        if not (after_a_gap and sr // 2 < s < 2 * sr):
            assert np.abs(x[s:s + sr // 2] - tone[s:s + sr // 2]).max() < 1e-3, f"in its place, at its pitch, {s / sr} s in"


def track(seconds, late, drift=0.0, lost=(), hz=440.0):
    """A tone captured in blocks of 10 ms, each handed over late(its time) seconds late and never before the one ahead of it, as
    the recording holds it. `drift`: the sound card's clock is this share fast; `lost`: (from, to) s it never handed over."""
    sr, blk, got = 48000, 480, []

    class Sink(rec.CountSink):
        def write(self, a):
            got.append(np.array(a)[:, 0])

        def write_silence(self, n):
            got.append(np.zeros(n))
    a, t, i, off = rec.AudioSync(0.0, Sink(), sr=sr), 0.0, 0, []
    while i < seconds * sr:
        x = np.sin(2 * np.pi * hz * np.arange(i, i + blk) / sr).astype("f4")
        i += blk
        at = i / (sr * (1.0 + drift))                                 # when its last sample was heard
        if any(lo <= at < hi for lo, hi in lost):
            continue
        t = max(t + 1e-5, at + late(at))
        a.push(np.stack([x, x], 1), t)
        a.tick(t)
        off.append((at, a.pos / sr - at))
    a.finish(int(seconds * sr))
    return np.concatenate(got)[:int(seconds * sr)], off


def pitch(x, sr=48000):
    """The tone's frequency in each half second that is all sound."""
    out = []
    for s in range(0, len(x) - sr // 2 + 1, sr // 2):
        y = x[s:s + sr // 2]
        if (np.abs(y.reshape(-1, 240)).max(1) > 0.5).all():
            up = np.nonzero((y[:-1] < 0) & (y[1:] >= 0))[0]
            z = up - y[up] / (y[up + 1] - y[up])                      # where it crosses zero, between the samples
            out.append(sr / float(np.median(np.diff(z))))
    return np.array(out)


LATE = {
    "a bunch late at the start": lambda t: 0.12 if t < 0.5 else 0.0,
    "late for the first two seconds": lambda t: 0.09 if t < 2.0 else 0.002,
    "a bunch late in the middle": lambda t: 0.15 if 5.0 < t < 5.15 else 0.0,
    "late for two seconds in the middle": lambda t: 0.08 if 5.0 < t < 7.0 else 0.0,
    "late at the start and catching up slowly": lambda t: max(0.0, 0.1 - 0.15 * t),
    "a little late at the start": lambda t: 0.02 if t < 1.0 else 0.0,
}


@pytest.mark.parametrize("name", LATE)
def test_blocks_handed_over_late_never_bend_the_music(name):
    x, off = track(12, LATE[name])
    f = pitch(x)
    assert len(f) >= 18 and np.abs(f - 440.0).max() < 440.0 * 0.0025, (name, f)     # 0.25 percent: 4 cents, nobody hears it
    assert max(abs(o) for at, o in off if at > 9.0) < 0.025, (name, off[-1])         # and sound and picture are together again
    assert np.abs(np.diff(x)).max() < 0.12, "no click"                               # (the tone itself: 0.058 a sample)


def test_a_late_stretch_in_the_middle_changes_nothing_at_all():
    """Nothing is lost and the clock is right: all of it is still where it belongs, to a few milliseconds."""
    for name in ("a bunch late in the middle", "late for two seconds in the middle"):
        x, off = track(12, LATE[name])
        assert max(abs(o) for _, o in off[30:]) < 0.006, name


@pytest.mark.parametrize("ppm", [150, -150])
def test_a_drifting_sound_card_is_followed_without_a_jump(ppm):
    x, off = track(60, lambda t: 0.003, drift=ppm * 1e-6)
    assert max(abs(o) for at, o in off if at > 2) < 0.012 and np.abs(pitch(x) - 440.0).max() < 1.1
    assert np.abs(np.diff(x)).max() < 0.0585


def test_sound_that_comes_slower_and_slower_has_no_holes():
    """A busy laptop, 2026-12-23: every block came, but only 70 in the time of 100. At a quarter second behind, a device that
    had gone was assumed, and a quarter second of silence written into the music, again and again."""
    late = lambda t: max(0.0, 0.3 * (t - 1.0)) if t < 4.0 else max(0.0, 0.9 - 2.0 * (t - 4.0))      # noqa: E731
    x, off = track(12, late)
    loud = np.abs(x[:11 * 48000]).reshape(-1, 480).max(1)
    assert loud.min() > 0.9, f"silence at {np.nonzero(loud < 0.9)[0] / 100} s"
    assert np.abs(pitch(x) - 440.0).max() < 1.1 and max(abs(o) for at, o in off if at > 1) < 0.012


def test_a_device_that_goes_while_a_cut_waits_loses_no_sound():
    sink = rec.CountSink()
    a, one = rec.AudioSync(0.0, sink, sr=48000), np.full((480, 2), 0.1, dtype="f4")
    for i in range(1, 60):                                            # all 100 ms late, then on time for two blocks, then nothing
        a.push(one, i * 0.01 + (0.1 if i < 58 else 0.0901))
    assert a.cut == 0
    a.push(one, 0.6)
    assert a.cut > 4000
    a.tick(1.5)
    assert a.cut == 0 and sink.n - sink.silence == 60 * 480 and abs(a.pos / 48000 - 1.4) < 0.001
    a.finish(96000)
    assert sink.n == 96000


def test_sound_that_was_lost_leaves_a_hole_not_a_shift():
    """120 ms the card never handed over, less than what counts as a gap: a few seconds later the rest is back in its place."""
    x, off = track(16, lambda t: 0.0, lost=[(5.0, 5.12)])
    assert max(abs(o) for at, o in off if at > 12) < 0.01 and np.abs(pitch(x) - 440.0).max() < 1.1


def test_audio_sync_trims_audio_from_before_the_start():
    sink = rec.CountSink()
    a = rec.AudioSync(10.0, sink, sr=48000)
    a.push(np.ones((4800, 2), dtype="f4"), 10.05)        # covers 9.95 .. 10.05: only the last 50 ms counts
    a.tick(10.26)                                         # (the first moments are held until it is clear where they belong)
    assert abs(sink.n - 2400) <= 1 and sink.silence == 0


def test_audio_sync_fills_silence_when_no_device_at_all():
    sink = rec.CountSink()
    a = rec.AudioSync(0.0, sink, sr=48000)
    for i in range(1, 101):
        a.tick(i * 0.1)                           # 10 s, nothing ever arrives
    assert abs(a.pos / 48000 - 10.0) < 0.35      # the filler trails real time by 0.05..0.3 s; finish() pads
    a.finish(480000)
    assert sink.n == 480000 and sink.silence == 480000


def test_ring_sink_returns_window_and_zero_fills_the_missing():
    r = rec.RingSink(seconds=1.0, sr=100, ch=2)
    r.write(np.ones((250, 2), dtype="f4"))
    o = r.read(100, 260)
    assert o.shape == (160, 2)
    assert (o[:50] == 0).all() and (o[50:150] == 1).all() and (o[150:] == 0).all()   # ring holds 150..250
    assert (r.read(0, 50) == 0).all()             # older than the ring: zeros


def test_audio_factory_taps_the_analyser_capture_or_records_silence():
    class Src:
        def __init__(self, rate=48000):
            self.taps, self.analyzer = [], type("A", (), {"sample_rate": rate})()
    s = Src()
    t = rec.default_audio_factory("input", engine_audio=s)
    fn = lambda b, ts: None                       # noqa: E731
    t.add(fn)
    assert s.taps == [fn]
    t.close()
    assert s.taps == []
    assert isinstance(rec.default_audio_factory("input", engine_audio=None), rec.NullSource)        # --no-audio
    assert isinstance(rec.default_audio_factory("input", engine_audio=Src(44100)), rec.NullSource)  # wrong rate


# ----------------------------------------------------------------------------- recorder end to end (fake ffmpeg)
def test_record_start_stop_finalizes_mp4(tmp_path):
    r, clock, audios = make(tmp_path)
    r.command({"cmd": "rec", "op": "set", "audio": "off", "fps": 30})
    r.command({"cmd": "rec", "op": "start"})
    assert r.active
    run_frames(r, clock, 2.0)
    r.command({"cmd": "rec", "op": "stop"})
    assert not r.active
    wait_idle(r)
    mp4s = list((tmp_path / "recordings").glob("stage_*.mp4"))
    assert len(mp4s) == 1
    enc = [p for p in FakePopen.procs if p.encoder][0]
    assert enc.frames == pytest.approx(60, abs=2)
    assert "rawvideo" in enc.cmd and "-" in enc.cmd
    rows = r.recent()
    assert rows and rows[0]["name"] == mp4s[0].name
    assert rows[0]["secs"] == pytest.approx(2.0, abs=0.1)
    assert not (tmp_path / "recordings" / ".parts").exists() or not any((tmp_path / "recordings" / ".parts").iterdir())


def test_audio_input_taps_the_source_and_muxes_audio(tmp_path):
    r, clock, audios = make(tmp_path)
    r.command({"cmd": "rec", "op": "set", "audio": "input"})
    r.command({"cmd": "rec", "op": "toggle"})
    assert audios and audios[-1].mode == "input" and audios[-1].listeners
    for i in range(100):                          # ~1.7 s of 60 fps render with captured blocks
        clock.t += 1 / 60
        audios[-1].push(np.full((800, 2), 0.2, dtype="f4"), clock.t)
        r.frame(out(i))
    r.command({"cmd": "rec", "op": "toggle"})
    wait_idle(r)
    assert audios[-1].closed and not audios[-1].listeners
    mux = [p for p in FakePopen.procs if not p.encoder]
    assert mux and "s16le" in mux[-1].cmd and "aac" in mux[-1].cmd
    # off -> no audio input in the mux
    r.command({"cmd": "rec", "op": "set", "audio": "off"})
    r.command({"cmd": "rec", "op": "start"})
    run_frames(r, clock, 0.5)
    r.command({"cmd": "rec", "op": "stop"})
    wait_idle(r)
    assert "s16le" not in [p for p in FakePopen.procs if not p.encoder][-1].cmd
    r.close()


def test_recorded_audio_is_exactly_as_long_as_the_video(tmp_path):
    """Through the real TapSource and a real PCM file: the audio file holds frames * 48000 / fps samples."""
    class Src:
        def __init__(self):
            self.taps, self.analyzer = [], _NullAnalyzer()

        def push(self, b, t):
            for fn in list(self.taps):
                fn(b, t)
    src = Src()
    seen = {}
    clock = Clock()
    orig = rec.Session.seal

    def seal(self, *a, **k):
        orig(self, *a, **k)
        if self.kind == "file":
            seen["frames"], seen["pcm"] = self.frames, self.pcm.stat().st_size if self.pcm.exists() else 0
    r = rec.Recorder(tmp_path / "recordings", ffmpeg="ffmpeg", popen=FakePopen, clock=clock, capture=FakeCapture(),
                     encoders=["h264_nvenc"], engine_audio=src, persist=False, start_async=False,
                     program_size=(W, H), spawn=lambda parts: None)
    rec.Session.seal = seal
    try:
        r.command({"cmd": "rec", "op": "set", "audio": "input", "fps": 30})
        r.command({"cmd": "rec", "op": "start"})
        assert len(src.taps) == 1
        for i in range(90):
            clock.t += 1 / 60
            src.push(np.full((800, 2), 0.3, dtype="f4"), clock.t)
            r.frame(out(i))
            time.sleep(0.002)
        r.command({"cmd": "rec", "op": "stop"})
        wait_idle(r)
    finally:
        rec.Session.seal = orig
    assert src.taps == []
    assert seen["frames"] == pytest.approx(45, abs=2)
    assert seen["pcm"] == seen["frames"] * (48000 // 30) * 4
    r.close()


def test_ffmpeg_death_stops_recording_without_raising(tmp_path):
    FakePopen.die_after = 10
    r, clock, _ = make(tmp_path)
    r.command({"cmd": "rec", "op": "set", "audio": "off"})
    r.command({"cmd": "rec", "op": "start"})
    for _ in range(5):                            # the render loop keeps going no matter what
        run_frames(r, clock, 0.5)
        time.sleep(0.02)
    wait_idle(r)
    assert not r.active
    st = r.state()
    assert st["notice"] and st["notice"]["level"] == "error"
    r.close()


def test_close_finalizes_running_recording(tmp_path):
    r, clock, _ = make(tmp_path)
    r.command({"cmd": "rec", "op": "set", "audio": "off"})
    r.command({"cmd": "rec", "op": "start"})
    run_frames(r, clock, 1.0)
    r.close()                            # program exit
    assert list((tmp_path / "recordings").glob("stage_*.mp4"))


def test_mux_failure_keeps_video_and_audio_and_recover_finishes_it(tmp_path):
    """A failed mux must not move the video out and leave audio.pcm for recover() to delete."""
    FakePopen.mux_fail = True
    r, clock, audios = make(tmp_path)
    r.command({"cmd": "rec", "op": "set", "audio": "input"})
    r.command({"cmd": "rec", "op": "start"})
    for i in range(30):
        clock.t += 1 / 60
        audios[-1].push(np.full((800, 2), 0.2, dtype="f4"), clock.t)
        r.frame(out(i))
    r.command({"cmd": "rec", "op": "stop"})
    wait_idle(r)
    rd = tmp_path / "recordings"
    assert not list(rd.glob("stage_*.mp4"))
    parts = list((rd / ".parts").iterdir())
    assert len(parts) == 1 and (parts[0] / "video.mp4").exists() and (parts[0] / "audio.pcm").stat().st_size > 0
    assert r.state()["notice"]["level"] in ("warn", "error") and "kept" in r.state()["notice"]["msg"]
    meta = json.loads((parts[0] / "meta.json").read_text())
    assert meta["sealed"] and meta["frames"] > 0 and meta["mux_failed"] == 1
    FakePopen.mux_fail = False                    # next start: the mux works again
    r.recover(wait=True)
    assert len(list(rd.glob("stage_*.mp4"))) == 1 and not parts[0].exists()
    mux = [p for p in FakePopen.procs if not p.encoder][-1]
    assert "s16le" in mux.cmd                     # with the audio
    r.close()


def test_finalize_needs_room_for_the_mux_copy(tmp_path):
    parts = tmp_path / "recordings" / ".parts" / "stage_x"
    parts.mkdir(parents=True)
    (parts / "video.mp4").write_bytes(b"\0" * 1000)
    (parts / "audio.pcm").write_bytes(b"\0" * 4000)
    (parts / "meta.json").write_text(json.dumps(dict(name="stage_x.mp4", audio=True, fps=30, frames=30, sealed=True)))
    st, msg, _ = rec.finalize_parts(parts, "ffmpeg", FakePopen, disk_free=lambda p: 100 * 2 ** 20)
    assert st == "nospace" and parts.exists() and not FakePopen.procs
    st, msg, secs = rec.finalize_parts(parts, "ffmpeg", FakePopen, disk_free=lambda p: 10 * 2 ** 30)
    assert st == "ok" and secs == pytest.approx(1.0) and not parts.exists()
    assert (tmp_path / "recordings" / "stage_x.mp4").exists()


def test_recover_never_deletes_audio_without_video(tmp_path):
    parts = tmp_path / "recordings" / ".parts" / "stage_y"
    parts.mkdir(parents=True)
    (parts / "audio.pcm").write_bytes(b"\1" * 4000)
    r, clock, _ = make(tmp_path)
    r.recover(wait=True)
    assert (parts / "audio.pcm").exists()
    r.close()


def test_finalize_skips_a_dir_another_process_is_finishing(tmp_path):
    parts = tmp_path / "recordings" / ".parts" / "stage_z"
    parts.mkdir(parents=True)
    (parts / "video.mp4").write_bytes(b"\0" * 100)
    (parts / rec.LOCK_NAME).write_text("1234")
    st, _, _ = rec.finalize_parts(parts, "ffmpeg", FakePopen)
    assert st == "busy" and parts.exists()


def test_disk_stop_counts_the_mux_copy(tmp_path):
    free = {"v": 10 * 2 ** 30}
    r, clock, _ = make(tmp_path, disk_free=lambda p: free["v"])
    r.command({"cmd": "rec", "op": "set", "audio": "off"})
    r.command({"cmd": "rec", "op": "start"})
    run_frames(r, clock, 0.5)
    r.rec.part_bytes = lambda: 3 * 2 ** 30          # a 3 GB recording so far
    free["v"] = int(3.2 * 2 ** 30)                 # above 500 MB, but the stop-time mux would not fit
    run_frames(r, clock, 1.5)
    assert not r.active and r.state()["notice"]["level"] == "error"
    r.close()


# ----------------------------------------------------------------------------- exit / crash path is bounded
class HangMux(FakePopen):
    """Mux that runs until killed (an hour-long AAC encode)."""

    def __init__(self, cmd, **kw):
        super().__init__(cmd, **kw)
        self.killed = threading.Event()
        if not self.encoder:
            self.returncode = None

    def wait(self, timeout=None):
        if self.encoder:
            return super().wait(timeout)
        self.killed.wait(timeout if timeout is not None else 60)
        self.returncode = -9 if self.killed.is_set() else 0
        return self.returncode

    def kill(self):
        self.killed.set()
        super().kill()


def test_crash_exit_is_fast_and_leaves_parts_for_recovery(tmp_path):
    FakePopen.slow = 0.4                           # an encoder that has fallen behind
    spawned = []
    r, clock, _ = make(tmp_path)
    r.spawn = spawned.append
    r.command({"cmd": "rec", "op": "set", "audio": "off"})
    r.command({"cmd": "rec", "op": "start"})
    run_frames(r, clock, 1.0)
    t = time.perf_counter()
    r.close(crash=True, budget=2.0)
    assert time.perf_counter() - t < 4.0
    assert not spawned                             # crash: the next start's recover() finishes it
    parts = list((tmp_path / "recordings" / ".parts").iterdir())
    assert len(parts) == 1 and ((parts[0] / "video.mp4").exists() or (parts[0] / "meta.json").exists())


def test_clean_exit_hands_off_to_a_detached_finisher_fast(tmp_path):
    spawned = []
    r, clock, _ = make(tmp_path)
    r.spawn = spawned.append
    r.command({"cmd": "rec", "op": "set", "audio": "off"})
    r.command({"cmd": "rec", "op": "start"})
    run_frames(r, clock, 1.0)
    t = time.perf_counter()
    r.close()
    assert time.perf_counter() - t < 3.0
    assert len(spawned) == 1 and (spawned[0] / "meta.json").exists()
    meta = json.loads((spawned[0] / "meta.json").read_text())
    assert meta["sealed"] and meta["frames"] == pytest.approx(30, abs=2)
    st, _, _ = rec.finalize_parts(spawned[0], "ffmpeg", FakePopen)     # what the detached process does
    assert st == "ok" and list((tmp_path / "recordings").glob("stage_*.mp4"))


def test_the_detached_finisher_runs_stage_recorder_as_a_module(tmp_path, monkeypatch):
    seen = {}

    class P:
        def __init__(self, cmd, **kw):
            seen["cmd"], seen["kw"] = cmd, kw
    monkeypatch.setattr(rec.subprocess, "Popen", P)
    rec.spawn_finalizer(tmp_path / "parts")
    assert seen["cmd"][1:4] == ["-m", "stage.recorder", "--finalize"]
    assert Path(seen["kw"]["cwd"]) == ROOT and Path(seen["cmd"][4]).is_absolute()


def test_exit_during_a_long_mux_kills_it_and_hands_off(tmp_path):
    spawned = []
    clock = Clock()
    r = rec.Recorder(tmp_path / "recordings", ffmpeg="ffmpeg", popen=HangMux, clock=clock, capture=FakeCapture(),
                     encoders=["h264_nvenc"], audio_factory=lambda m, engine_audio=None: FakeAudio(m), persist=False,
                     start_async=False, program_size=(W, H), spawn=spawned.append)
    r.command({"cmd": "rec", "op": "set", "audio": "off"})
    r.command({"cmd": "rec", "op": "start"})
    run_frames(r, clock, 1.0)
    r.command({"cmd": "rec", "op": "stop"})
    end = time.time() + 5
    while time.time() < end and not r.finishing[0].mux_procs:
        time.sleep(0.01)
    assert r.finishing[0].mux_procs                # the stop-time mux is running (and would run for an hour)
    t = time.perf_counter()
    r.close()
    assert time.perf_counter() - t < 3.0
    assert len(spawned) == 1 and (spawned[0] / "video.mp4").exists()


def test_shutdown_never_waits_on_a_hung_starting_probe(tmp_path):
    r, clock, _ = make(tmp_path)
    r.bg.append(threading.Thread(target=time.sleep, args=(3,), daemon=True))
    r.bg[-1].start()
    t = time.perf_counter()
    r.close(budget=1.0)
    assert time.perf_counter() - t < 2.0


# ----------------------------------------------------------------------------- replay restart race
def test_replay_restart_uses_its_own_folder(tmp_path):
    r, clock, _ = make(tmp_path)
    r.command({"cmd": "rec", "op": "set", "audio": "off", "replay": True, "replay_s": 10})
    old = r.replay
    run_frames(r, clock, 0.3)
    r.command({"cmd": "rec", "op": "set", "quality": "high"})      # restarts the ring
    new = r.replay
    assert new is not old and new.parts != old.parts
    (new.parts / "seg000.ts").write_bytes(b"x")
    wait_idle(r)                                   # the old ring's finalize has run
    assert not old.parts.exists() and (new.parts / "seg000.ts").exists()
    r.close()


# ----------------------------------------------------------------------------- long pause, 0x0 frames
def test_long_pause_is_filled_in_real_time_not_in_a_burst():
    p = SinkProc()
    now = [0.0]
    w = rec.VideoWriter(p, FB, maxq=8, due=lambda: int(now[0] * 30) - 15)
    w.start()
    w.offer(0, frame_bytes(1))
    time.sleep(0.2)
    now[0] = 300.0                                 # five minutes with the output window minimised
    time.sleep(0.5)
    before = len(p.frames)
    assert before >= 300 * 30 - 15 - 1            # kept up while nothing arrived
    w.offer(9001, frame_bytes(2))                  # resume
    w.finish(9002)
    w.join(10)
    assert len(p.frames) == 9002 and len(p.frames) - before < 40      # no burst on resume


def test_zero_size_reader_is_ignored(tmp_path):
    r, clock, _ = make(tmp_path)
    r.command({"cmd": "rec", "op": "set", "audio": "off"})
    r.command({"cmd": "rec", "op": "start"})
    for _ in range(10):
        clock.t += 1 / 30
        r.frame({"output": (b"", (0, 0))})         # window minimised
        r.frame({})                                # or nothing drawn at all
    assert r.capture.grabs == 0
    r.close()


def test_the_encoder_is_primed_before_the_take_starts_so_its_start_up_drops_nothing(tmp_path):
    """ffmpeg needs about a second to open NVENC; frames offered meanwhile overflowed the queue. The starter now writes
    one black frame and waits for the MP4 header (written once the encoder is up) before the clock starts: the black
    frame is slot 0 and the first real frame is slot 1."""
    r, clock, _ = make(tmp_path)
    r.command({"cmd": "rec", "op": "set", "audio": "off", "fps": 30})
    r.command({"cmd": "rec", "op": "start"})
    s = r.rec
    enc = [p for p in FakePopen.procs if p.encoder][0]
    assert s.ready and enc.header_after == FB and s.writer.next_slot == 1 and s.writer.written == 1
    assert s.t0 == pytest.approx(clock.t - 1 / 30)
    clock.t += 1 / 60
    r.frame(out(1))
    assert r.capture.pending[0][3][0][1] == 1                 # the first real frame lands in slot 1
    r.close()


def test_an_encoder_that_fails_to_open_falls_back_to_the_next(tmp_path):
    FakePopen.broken = ("h264_nvenc",)
    r, clock, _ = make(tmp_path)
    r.encoders = ["h264_nvenc", "libx264"]
    r.command({"cmd": "rec", "op": "set", "audio": "off"})
    r.command({"cmd": "rec", "op": "start"})
    assert r.active and r.rec.encoder == "libx264" and r.state()["cpu_encode"]
    run_frames(r, clock, 0.5)
    r.command({"cmd": "rec", "op": "stop"})
    wait_idle(r)
    assert list((tmp_path / "recordings").glob("stage_*.mp4"))
    FakePopen.broken = ("h264_nvenc", "libx264")
    r.encoders = ["h264_nvenc", "libx264"]
    r.command({"cmd": "rec", "op": "start"})
    assert not r.active and r.state()["notice"]["level"] == "error"
    r.close()


def test_a_full_readback_ring_is_counted_as_dropped_and_never_blocks(tmp_path):
    r, clock, _ = make(tmp_path)
    r.command({"cmd": "rec", "op": "set", "audio": "off"})
    r.command({"cmd": "rec", "op": "start"})
    r.capture.full = True
    t = time.perf_counter()
    run_frames(r, clock, 0.5)
    assert time.perf_counter() - t < 1.0
    assert r.state()["dropped"] >= 14
    r.close()


# ----------------------------------------------------------------------------- FencedCapture (fake GL)
class FakeBuf:
    def __init__(self, n):
        self.n = n


class FakeReadback:
    """stage.render.readback.Readback's contract: start() -> False when the ring is full; poll() -> finished copies."""
    made = []

    def __init__(self, ctx, created, size, components=4, dtype="f1", ring=3):
        self.size, self.ring, self.busy, self.released = tuple(size), ring, [], False
        self.done = True
        created["readback"] += ring
        FakeReadback.made.append(self)

    def start(self, fbo, tag=None, viewport=None):
        if len(self.busy) >= self.ring:
            return False
        self.busy.append((tag, viewport))
        return True

    def poll(self, want=None):
        if not self.done:
            return []
        out = [(tag, b"\x07" * (self.size[0] * self.size[1] * 4)) for tag, _ in self.busy]
        self.busy = []
        return out

    @property
    def _busy(self):
        return self.busy

    def release(self):
        self.released = True


class FakeFbo:
    def __init__(self, size):
        self.size, self.viewport, self.clears, self.draw_vps = size, (0, 0) + tuple(size), 0, []

    def clear(self, *a):
        self.clears += 1

    def release(self):
        pass


class FakeTex:
    def __init__(self, size):
        self.size = size

    def release(self):
        pass


class FakeCtx:
    def __init__(self):
        self.finished = 0

    def texture(self, size, comps, *a, **k):
        return FakeTex(size)

    def framebuffer(self, texs):
        return FakeFbo(texs[0].size)

    def finish(self):
        self.finished += 1


def test_fenced_capture_draws_the_final_pass_at_the_recording_size_letterboxed():
    FakeReadback.made = []
    cap = rec.FencedCapture(FakeCtx(), readback=FakeReadback)
    draws = []

    def draw(fbo, size):
        draws.append((fbo.viewport, size))
    assert cap.grab(((draw, (1280, 720)), (1920, 1080)), 1.0, "a")       # same aspect: full frame
    assert draws[-1] == ((0, 0, 1920, 1080), (1920, 1080))
    assert cap.grab(((draw, (1280, 1024)), (1920, 1080)), 2.0, "b")      # 5:4 output: pillarboxed, centred
    vp, size = draws[-1]
    assert vp[1] == 0 and vp[3] == 1080 and vp[0] == (1920 - vp[2]) // 2 and size == (vp[2], vp[3])
    tg = cap._t[(1920, 1080)]
    assert tg["fbo"].viewport == (0, 0, 1920, 1080)                      # restored for the readback
    assert tg["fbo"].clears == 2                                         # bars cleared when the aspect changed
    got = cap.collect()
    assert [(t, size, tag) for t, _, size, tag in got] == [(1.0, (1920, 1080), "a"), (2.0, (1920, 1080), "b")]
    assert len(got[0][1]) == 1920 * 1080 * 4


def test_fenced_capture_never_waits_skips_when_full_and_keeps_two_sizes():
    FakeReadback.made = []
    ctx = FakeCtx()
    cap = rec.FencedCapture(ctx, ring=2, readback=FakeReadback)
    rb = None
    d = lambda fbo, size: None                    # noqa: E731
    for i in range(2):
        assert cap.grab(((d, (64, 40)), (64, 40)), i, i)
    rb = cap._t[(64, 40)]["rb"]
    rb.done = False                                # the GPU is behind: nothing is ready, nothing waits
    assert cap.grab(((d, (64, 40)), (64, 40)), 3, 3) is False and cap.skipped == 1
    assert cap.collect() == [] and cap.pending
    rb.done = True
    assert len(cap.collect()) == 2 and not cap.pending
    assert cap.grab(((d, (64, 40)), (0, 0)), 4, 4) is False             # 0 x 0: refused
    for size in ((32, 20), (16, 10), (8, 6)):
        cap.grab(((d, (64, 40)), size), 5, 5)
    assert len(cap._t) == 2 and FakeReadback.made[0].released            # the oldest size was released
    cap.collect(force=True)
    assert ctx.finished == 1
    cap.release()
    assert all(r.released for r in FakeReadback.made)


def test_encode_size_and_letterbox():
    assert rec.encode_size((1281, 721), "native") == (1280, 720)          # yuv420 needs even sizes
    assert rec.encode_size((1280, 800), "1080p") == (1920, 1080)
    assert rec.letterbox_rect((1280, 800), (1920, 1080)) == (96, 0, 1728, 1080)
    assert rec.letterbox_rect((1920, 1080), (1920, 1080)) == (0, 0, 1920, 1080)


# ----------------------------------------------------------------------------- commands and state
def test_toggle_debounce(tmp_path):
    r, clock, _ = make(tmp_path)
    r.command({"cmd": "rec", "op": "set", "audio": "off"})
    r.command({"cmd": "rec", "op": "toggle"})
    clock.t += 0.1
    r.command({"cmd": "rec", "op": "toggle"})      # a bounce: ignored
    assert r.active
    clock.t += 1.0
    r.command({"cmd": "rec", "op": "toggle"})
    assert not r.active
    r.close()


def test_rec_value_types():
    with pytest.raises(ValueError):
        rec.validate_cmd({"cmd": "rec", "op": "set", "replay": "false"})     # a string is not a bool
    for bad in ({"fps": 60.5}, {"fps": None}, {"quality": True}, {"source": 1}, {"replay_s": float("nan")},
                {"replay_s": "abc"}, {"audio": None}, {"audio": "laptop"}, {"source": "program"}):
        with pytest.raises(ValueError):
            rec.validate_cmd(dict({"cmd": "rec", "op": "set"}, **bad))
    assert rec.validate_cmd({"cmd": "rec", "op": "set", "replay": False})["replay"] is False
    assert rec.validate_cmd({"type": "rec", "op": "stop"})["op"] == "stop"


def test_a_malformed_command_raises_for_the_engine_to_report(tmp_path):
    r, clock, _ = make(tmp_path)
    with pytest.raises(ValueError):
        r.command({"cmd": "rec", "op": "explode"})
    with pytest.raises(ValueError):
        r.command({"cmd": "rec", "op": "set", "fps": 25})
    assert r.settings["fps"] == 30
    r.close()


def test_state_is_the_live_packet_shape(tmp_path):
    r, clock, _ = make(tmp_path)
    st = r.state()
    assert {"active", "starting", "saving", "elapsed", "mb", "file", "dropped", "encoder", "settings", "notice"} <= set(st)
    assert st["active"] is False and st["file"] is None and st["settings"]["source"] == "output"
    r.command({"cmd": "rec", "op": "set", "audio": "off", "fps": 60})
    r.command({"cmd": "rec", "op": "start"})
    run_frames(r, clock, 0.5)
    st = r.state()
    assert st["active"] and st["file"].startswith("stage_") and st["encoder"] == "h264_nvenc"
    assert st["elapsed"] == pytest.approx(0.5, abs=0.05) and st["settings"]["fps"] == 60
    assert len(json.dumps(st)) < 1200
    r.close()


def test_list_recordings_newest_first_with_size_and_duration(tmp_path):
    d = tmp_path / "rec"
    d.mkdir()
    for i, name in enumerate(["stage_a.mp4", "stage_b.mp4", "stage_c.muxing.mp4", "notes.txt"]):
        (d / name).write_bytes(b"x" * (1000 * (i + 1)))
        t = 1_700_000_000 + i
        import os
        os.utime(d / name, (t, t))
    (d / ".index.json").write_text(json.dumps({"stage_b.mp4": {"secs": 3.25}}))
    rows = rec.list_recordings(d)
    assert [x["name"] for x in rows] == ["stage_b.mp4", "stage_a.mp4"]
    assert rows[0]["secs"] == 3.25 and rows[1]["secs"] is None and rows[0]["bytes"] == 2000
    assert rec.list_recordings(tmp_path / "missing") == []
    (d / ".index.json").write_text("[junk")
    assert rec.list_recordings(d, 1)[0]["secs"] is None


# ----------------------------------------------------------------------------- encoder choice
def test_cpu_encoder_is_announced_loudly(tmp_path):
    r, clock, _ = make(tmp_path)
    r.encoders = ["libx264"]
    r.command({"cmd": "rec", "op": "set", "audio": "off"})
    r.command({"cmd": "rec", "op": "start"})
    st = r.state()
    assert st["notice"]["level"] == "warn" and "CPU" in st["notice"]["msg"] and st["cpu_encode"]
    assert r.cost()["cpu_encode"] is True
    r.close()


def test_probe_does_not_cache_a_result_without_nvenc(monkeypatch):
    calls = []

    class P:
        def __init__(self, cmd, **kw):
            calls.append(cmd[cmd.index("-c:v") + 1])
            self.enc = calls[-1]

        def wait(self, timeout=None):
            return 1 if self.enc == "h264_nvenc" else 0

    monkeypatch.setattr(rec, "_probe_cache", {})
    assert rec.probe_encoders("ffx", P) == ["libx264", "h264_mf"]
    assert rec.probe_encoders("ffx", P) == ["libx264", "h264_mf"]
    assert calls.count("h264_nvenc") == 2          # probed again, not stuck on the CPU for the whole show


class ProbeP:
    """A fake ffmpeg process for the encoder probe: `ok` names the encoders that work."""
    calls, flags, kills = [], [], []
    ok = ("h264_nvenc", "libx264", "h264_mf")
    barrier = None

    def __init__(self, cmd, **kw):
        self.enc = cmd[cmd.index("-c:v") + 1]
        ProbeP.calls.append(self.enc)
        ProbeP.flags.append(kw.get("creationflags"))

    def wait(self, timeout=None):
        if ProbeP.barrier is not None:
            ProbeP.barrier.wait(5)
        return 0 if self.enc in ProbeP.ok else 1

    def kill(self):
        ProbeP.kills.append(self.enc)


@pytest.fixture
def probep(monkeypatch):
    monkeypatch.setattr(rec, "_probe_cache", {})
    ProbeP.calls, ProbeP.flags, ProbeP.kills = [], [], []
    ProbeP.ok, ProbeP.barrier = ("h264_nvenc", "libx264", "h264_mf"), None
    return ProbeP


def test_the_encoder_probes_run_at_the_same_time_not_one_after_another(probep):
    """Each probe is a whole ffmpeg process start (seconds on a busy machine): three in a row took 14 to 26 s. They are
    independent, so they run together. The barrier only opens when all three have started."""
    probep.barrier = threading.Barrier(3)
    got = rec.probe_encoders("ffx", probep)
    assert got == ["h264_nvenc", "libx264", "h264_mf"]            # still in the order of preference


def test_probe_result_keeps_the_order_of_preference_whichever_finishes_first(probep):
    probep.ok = ("libx264", "h264_nvenc")
    assert rec.probe_encoders("ffx", probep) == ["h264_nvenc", "libx264"]


def test_the_probe_does_not_run_at_below_normal_priority(probep):
    """The start of a recording waits for the probe, so it must not be starved by the very load that makes it slow."""
    rec.probe_encoders("ffx", probep)
    assert probep.flags and all(f is not None and not f & 0x00004000 for f in probep.flags)


def test_a_probe_that_times_out_kills_its_process(monkeypatch, probep):
    class Hang(ProbeP):
        def wait(self, timeout=None):
            if self.enc == "libx264":
                raise rec.subprocess.TimeoutExpired("ffx", timeout)
            return 0
    assert rec.probe_encoders("ffx", Hang) == ["h264_nvenc", "h264_mf"]
    assert probep.kills == ["libx264"]


def _fake_ffmpeg(tmp_path):
    exe = tmp_path / "ffmpeg.exe"
    exe.write_bytes(b"MZ" + b"0" * 100)
    return str(exe)


def test_the_probe_answer_is_kept_on_disk_so_the_next_start_skips_it(tmp_path, probep, monkeypatch):
    ff, d = _fake_ffmpeg(tmp_path), tmp_path / "state"
    assert rec.probe_encoders(ff, probep, cache_dir=d) == ["h264_nvenc", "libx264", "h264_mf"]
    assert len(probep.calls) == 3 and (d / ".encoders.json").is_file()
    monkeypatch.setattr(rec, "_probe_cache", {})                  # a new process: nothing in memory
    probep.calls.clear()
    assert rec.probe_encoders(ff, probep, cache_dir=d) == ["h264_nvenc", "libx264", "h264_mf"]
    assert probep.calls == []                                     # no ffmpeg was started at all


def test_an_answer_already_known_in_memory_is_still_written_to_a_new_state_folder(tmp_path, probep):
    ff = _fake_ffmpeg(tmp_path)
    rec.probe_encoders(ff, probep)                                # probed with no folder: memory only
    probep.calls.clear()
    rec.probe_encoders(ff, probep, cache_dir=tmp_path / "state2")
    assert probep.calls == [] and (tmp_path / "state2" / ".encoders.json").is_file()


def test_a_changed_ffmpeg_is_probed_again(tmp_path, probep, monkeypatch):
    ff, d = _fake_ffmpeg(tmp_path), tmp_path / "state"
    rec.probe_encoders(ff, probep, cache_dir=d)
    monkeypatch.setattr(rec, "_probe_cache", {})
    Path(ff).write_bytes(b"MZ" + b"1" * 500)                      # another size (and mtime): another build
    probep.calls.clear()
    rec.probe_encoders(ff, probep, cache_dir=d)
    assert len(probep.calls) == 3


def test_an_answer_without_nvenc_is_not_kept_on_disk(tmp_path, probep, monkeypatch):
    """A transient NVENC failure must not pin the show to the CPU: it is probed again at the next start."""
    ff, d = _fake_ffmpeg(tmp_path), tmp_path / "state"
    probep.ok = ("libx264", "h264_mf")
    assert rec.probe_encoders(ff, probep, cache_dir=d) == ["libx264", "h264_mf"]
    assert not (d / ".encoders.json").exists(), "an answer without NVENC never reaches the disk"
    monkeypatch.setattr(rec, "_probe_cache", {})
    probep.calls.clear()
    rec.probe_encoders(ff, probep, cache_dir=d)
    assert "h264_nvenc" in probep.calls


@pytest.mark.parametrize("junk", ["[not json", "{}", '{"version": 9, "entries": 5}', '{"version": 1, "entries": {"k": 3}}'])
def test_a_damaged_encoder_cache_file_is_ignored(tmp_path, probep, monkeypatch, junk):
    ff, d = _fake_ffmpeg(tmp_path), tmp_path / "state"
    d.mkdir()
    (d / ".encoders.json").write_text(junk)
    assert rec.probe_encoders(ff, probep, cache_dir=d) == ["h264_nvenc", "libx264", "h264_mf"]


def test_a_cached_list_with_an_unknown_encoder_name_is_not_trusted(tmp_path, probep, monkeypatch):
    ff, d = _fake_ffmpeg(tmp_path), tmp_path / "state"
    rec.probe_encoders(ff, probep, cache_dir=d)
    f = d / ".encoders.json"
    data = json.loads(f.read_text())
    for v in data["entries"].values():
        v["encoders"] = ["h264_nvenc", "rm -rf"]
    f.write_text(json.dumps(data))
    monkeypatch.setattr(rec, "_probe_cache", {})
    probep.calls.clear()
    assert rec.probe_encoders(ff, probep, cache_dir=d) == ["h264_nvenc", "libx264", "h264_mf"]
    assert len(probep.calls) == 3


def test_the_recorder_probes_in_the_background_into_its_own_folder(tmp_path, probep):
    ff = _fake_ffmpeg(tmp_path)
    r = rec.Recorder(tmp_path / "state" / "recordings", ffmpeg=ff, popen=probep, clock=Clock(), capture=FakeCapture(),
                     persist=False, start_async=True, program_size=(W, H))
    for t in list(r.bg):
        t.join(10)
    assert (tmp_path / "state" / "recordings" / ".encoders.json").is_file()
    r.close()


def test_nvenc_takes_rgb0_without_cpu_conversion():
    nv = rec.encoder_args("h264_nvenc", "standard", 30)
    assert "-pix_fmt" not in nv
    assert "-pix_fmt" in rec.encoder_args("libx264", "standard", 30)


def test_drift_steering_resamples_without_a_splice():
    x = np.sin(np.linspace(0, 20 * np.pi, 512)).astype("f4")
    a = np.stack([x, x], 1)
    for n in (496, 528):
        b = rec.resample(a, n)
        assert b.shape == (n, 2)
        assert np.abs(np.diff(b[:, 0])).max() < np.abs(np.diff(x)).max() * 1.2      # no jump


def test_resolution_choice_scales_on_the_gpu_not_in_ffmpeg(tmp_path):
    r, clock, _ = make(tmp_path)
    r.command({"cmd": "rec", "op": "set", "audio": "off", "res": "1080p", "fps": 60})
    r.command({"cmd": "rec", "op": "start"})
    r.frame(out(1))
    clock.t += 1 / 60
    r.frame(out(2))
    assert r.capture.pending and r.capture.pending[-1][2] == (1920, 1080)      # the capture is asked for 1080p
    r.close()
    enc = [p for p in FakePopen.procs if p.encoder][0]
    assert enc.cmd[enc.cmd.index("-s") + 1] == "1920x1080"
    assert enc.cmd[enc.cmd.index("-vf") + 1] == "vflip,setsar=1"
    assert enc.cmd[enc.cmd.index("-framerate") + 1] == "60"


def test_a_capture_of_another_size_holds_the_last_frame_instead_of_crashing(tmp_path):
    r, clock, _ = make(tmp_path)
    r.command({"cmd": "rec", "op": "set", "audio": "off"})
    r.command({"cmd": "rec", "op": "start"})
    run_frames(r, clock, 0.5)
    for _ in range(20):
        clock.t += 1 / 60
        r.frame({"output": (b"\0" * (32 * 20 * 4), (32, 20))})
    r.command({"cmd": "rec", "op": "stop"})
    wait_idle(r)
    assert list((tmp_path / "recordings").glob("stage_*.mp4"))


def test_disk_space_warn_and_stop(tmp_path):
    free = {"v": 10 * 2 ** 30}
    r, clock, _ = make(tmp_path, disk_free=lambda p: free["v"])
    r.command({"cmd": "rec", "op": "set", "audio": "off"})
    r.command({"cmd": "rec", "op": "start"})
    free["v"] = int(1.5 * 2 ** 30)
    run_frames(r, clock, 3.0)
    assert r.active and r.state()["notice"]["level"] == "warn"
    free["v"] = 400 * 2 ** 20
    run_frames(r, clock, 3.0)
    assert not r.active and r.state()["notice"]["level"] == "error"
    wait_idle(r)
    r.command({"cmd": "rec", "op": "start"})      # refused while the disk is this full
    assert not r.active
    r.close()


def test_cost_hooks(tmp_path):
    r, clock, _ = make(tmp_path)
    assert r.active is False and r.cost()["active"] is False
    r.command({"cmd": "rec", "op": "set", "audio": "off"})
    r.command({"cmd": "rec", "op": "start"})
    run_frames(r, clock, 0.5)
    c = r.cost()
    assert c["active"] is True and c["encoders"] == 1 and "readback_ms" in c
    r.close()


def test_idle_recorder_never_grabs_frames(tmp_path):
    r, clock, _ = make(tmp_path)
    run_frames(r, clock, 1.0)
    assert r.capture.grabs == 0


def test_validate_cmd():
    assert rec.validate_cmd({"cmd": "rec", "op": "toggle"}) == {"cmd": "rec", "type": "rec", "op": "toggle"}
    c = rec.validate_cmd({"cmd": "rec", "op": "set", "fps": 60, "source": "output", "audio": "input",
                          "res": "1080p", "quality": "high", "replay": True, "replay_s": 9999, "junk": 1})
    assert c["fps"] == 60 and c["replay_s"] == rec.REPLAY_MAX and "junk" not in c
    for bad in ({"cmd": "rec", "op": "explode"}, {"cmd": "rec", "op": "set", "fps": 25},
                {"cmd": "rec", "op": "set", "audio": "everything"}, {"cmd": "rec"}):
        with pytest.raises(ValueError):
            rec.validate_cmd(bad)


def test_settings_persist(tmp_path):
    clock = Clock()
    kw = dict(ffmpeg="ffmpeg", popen=FakePopen, clock=clock, capture=FakeCapture(), encoders=["libx264"],
              audio_factory=lambda m, engine_audio=None: FakeAudio(m), start_async=False, program_size=(W, H))
    r = rec.Recorder(tmp_path / "recordings", persist=True, **kw)
    r.command({"cmd": "rec", "op": "set", "fps": 60, "audio": "off"})
    r.close()
    r2 = rec.Recorder(tmp_path / "recordings", persist=True, **kw)
    assert r2.settings["fps"] == 60 and r2.settings["audio"] == "off"
    r2.close()


def test_recover_orphaned_parts_after_crash(tmp_path):
    parts = tmp_path / "recordings" / ".parts" / "stage_20260101_000000"
    parts.mkdir(parents=True)
    (parts / "video.mp4").write_bytes(b"\0" * 100)
    (parts / "audio.pcm").write_bytes(b"\0" * 4000)
    (parts / "meta.json").write_text(json.dumps(dict(name="stage_20260101_000000.mp4", audio=True, fps=30)))
    r, clock, _ = make(tmp_path)
    r.recover(wait=True)
    assert (tmp_path / "recordings" / "stage_20260101_000000.mp4").exists()
    assert not parts.exists()
    r.close()


# ----------------------------------------------------------------------------- replay buffer
def test_replay_buffer_saves_last_seconds(tmp_path):
    r, clock, audios = make(tmp_path)
    r.command({"cmd": "rec", "op": "set", "audio": "off", "replay": True, "replay_s": 10})
    assert r.replay_active
    enc = [p for p in FakePopen.procs if p.encoder][-1]
    assert "segment" in enc.cmd
    seg_dir = Path(enc.cmd[-1]).parent
    run_frames(r, clock, 1.0)
    lines = []                                     # fake ffmpeg: pretend six 2-second segments were completed
    for i in range(6):
        (seg_dir / f"seg{i:03d}.ts").write_bytes(b"\0" * 10)
        lines.append(f"seg{i:03d}.ts,{i * 2:.6f},{i * 2 + 2:.6f}")
    (seg_dir / "list.csv").write_text("\n".join(lines) + "\n")
    r.command({"cmd": "rec", "op": "save_replay"})
    wait_idle(r)
    outs = list((tmp_path / "recordings").glob("replay_*.mp4"))
    assert len(outs) == 1
    mux = [p for p in FakePopen.procs if not p.encoder][-1]
    assert "concat" in mux.cmd and "copy" in mux.cmd
    r.command({"cmd": "rec", "op": "set", "replay": False})
    assert not r.replay_active
    r.close()


def test_encoder_args_fallbacks():
    nv = rec.encoder_args("h264_nvenc", "standard", 30)
    x = rec.encoder_args("libx264", "standard", 30)
    mf = rec.encoder_args("h264_mf", "high", 60)
    assert "h264_nvenc" in nv and "-cq" in nv
    assert "libx264" in x and "veryfast" in x and "-crf" in x
    assert "h264_mf" in mf and "-b:v" in mf
    assert rec.letterbox((1280, 800), (1920, 1080)) == (1728, 1080)
    assert rec.letterbox((1920, 1080), (1920, 1080)) == (1920, 1080)


def test_stage_recorder_imports_nothing_from_the_root_program():
    src = (ROOT / "stage" / "recorder.py").read_text(encoding="utf-8")
    assert src.startswith("# Copied from recorder.py") and "2026-12-06" in src.splitlines()[0]
    imports = [ln.split()[1].split(".")[0] for ln in src.splitlines() if ln.strip().startswith(("import ", "from "))]
    allowed = {"collections", "json", "re", "math", "os", "queue", "shutil", "subprocess", "sys", "threading", "time",
               "pathlib", "numpy", "imageio_ffmpeg", "warnings", "argparse", ""}
    assert set(imports) <= allowed, set(imports) - allowed


# ----------------------------------------------------------------------------- paths from meta.json are untrusted
BS = chr(92)
EVIL = ["../../pwned.mp4", ".." + BS + ".." + BS + "pwned.mp4", "/abs/pwned.mp4", "C:" + BS + "Windows" + BS + "pwned.mp4",
        "C:pwned.mp4", "sub/dir.mp4", "..mp4", "a..b.mp4", "app.py", "show.mp4.py", "con" + chr(0) + ".mp4", "",
        "x" * 300 + ".mp4", "nul:.mp4", BS + BS + "server" + BS + "share" + BS + "x.mp4", ".hidden.mp4", "semi;colon.mp4",
        "pipe|.mp4", 5, None, ["a.mp4"], {"n": 1}, True]


def make_parts(tmp_path, name, **meta):
    folder = tmp_path / "recordings"
    parts = folder / ".parts" / "stage_20261125_200000"
    parts.mkdir(parents=True)
    (parts / "video.mp4").write_bytes(b"v" * 64)
    (parts / "meta.json").write_text(json.dumps(dict(meta, name=name)), encoding="utf-8")
    return folder, parts


def fake_mux(written):
    def run(ffmpeg, popen, video, pcm, out, logf, **kw):
        written.append(Path(out))
        Path(out).write_bytes(b"muxed")
        return True
    return run


@pytest.mark.parametrize("name", EVIL)
def test_safe_output_name_never_leaves_the_folder(tmp_path, name):
    o = rec.safe_output_name(name, "stage_1.mp4", tmp_path)
    assert o == "stage_1.mp4"
    assert (tmp_path / o).resolve().parent == tmp_path.resolve()


def test_safe_output_name_keeps_ordinary_names_and_survives_a_bad_fallback(tmp_path):
    for good in ("stage_20261125_200000.mp4", "My set (2).mp4", "replay-01.MP4"):
        assert rec.safe_output_name(good, "x.mp4", tmp_path) == good
    assert rec.safe_output_name("../a.mp4", "../../b.mp4", tmp_path) == "recovered.mp4"


@pytest.mark.parametrize("name", EVIL)
def test_finalize_parts_writes_only_inside_recordings(tmp_path, monkeypatch, name):
    folder, parts = make_parts(tmp_path, name, fps="thirty", frames=[1], sealed=True)      # junk numbers too
    victim = tmp_path / "pwned.mp4"
    written = []
    monkeypatch.setattr(rec, "run_mux", fake_mux(written))
    status, msg, secs = rec.finalize_parts(parts, "ffmpeg", disk_free=lambda p: 1 << 40, log=lambda *a: None)
    assert status == "ok", msg
    assert len(written) == 1 and written[0].resolve().parent == folder.resolve()
    assert written[0].name == "stage_20261125_200000.mp4"                              # the parts folder's own name
    assert not victim.exists() and not list(tmp_path.glob("*.mp4")) and not list(tmp_path.parent.glob("pwned*"))


def test_recorder_recover_on_startup_cannot_be_steered_outside(tmp_path, monkeypatch):
    folder, parts = make_parts(tmp_path, "../../startup_pwned.mp4", fps=30, frames=30)
    written = []
    monkeypatch.setattr(rec, "run_mux", fake_mux(written))
    r = rec.Recorder(folder, ffmpeg="ffmpeg", encoders=["libx264"], persist=False, start_async=False,
                     audio_factory=lambda m, engine_audio=None: FakeAudio(m))
    r.disk_free = lambda p: 1 << 40
    try:
        r.recover(wait=True)
    finally:
        r.close()
    assert written and all(w.resolve().parent == folder.resolve() for w in written)
    assert not (tmp_path.parent / "startup_pwned.mp4").exists() and not (tmp_path / "startup_pwned.mp4").exists()


# ----------------------------------------------------------------------------- review 2026-12-10: finish, recovery, exit
import os  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
real_ffmpeg = pytest.mark.skipif(not (FFMPEG and FFPROBE and Path(FFMPEG).parent == Path(FFPROBE).parent),
                                 reason="needs ffmpeg with ffprobe beside it")


def real_parts(tmp_path, seconds=2, **meta):
    """A small real take made with ffmpeg in the test's own folder: fragmented H.264 + raw PCM, as the recorder leaves it."""
    parts = tmp_path / "recordings" / ".parts" / "stage_20261210_000000"
    parts.mkdir(parents=True)
    quiet = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=120)
    subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", f"testsrc=s=64x40:r=30:d={seconds}", "-c:v", "libx264", "-pix_fmt",
                    "yuv420p", "-movflags", "+frag_keyframe+empty_moov+default_base_moof", str(parts / "video.mp4")], **quiet)
    subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", f"sine=f=440:d={seconds}", "-f", "s16le", "-ar", "48000", "-ac", "2",
                    str(parts / "audio.pcm")], **quiet)
    d = dict(name=parts.name + ".mp4", audio=True, fps=30, frames=30 * seconds, sealed=True)
    d.update(meta)
    (parts / "meta.json").write_text(json.dumps(d), encoding="utf-8")
    return parts


def test_the_stop_time_mux_uses_the_fast_aac_coder():
    cmd = rec.mux_cmd("ffmpeg", "v.mp4", "a.pcm", "o.mp4")
    i = cmd.index("-c:a")
    assert cmd[i:i + 2] == ["-c:a", "aac"] and cmd[cmd.index("-aac_coder") + 1] == "fast"
    assert cmd.index("-aac_coder") > i and cmd[cmd.index("-b:a") + 1] == "192k" and cmd[cmd.index("-c:v") + 1] == "copy"
    assert "-aac_coder" not in rec.mux_cmd("ffmpeg", "v.mp4", None, "o.mp4")          # no audio: nothing to encode


@real_ffmpeg
def test_a_real_take_is_muxed_checked_and_only_then_are_the_parts_removed(tmp_path):
    parts = real_parts(tmp_path)
    st, msg, secs = rec.finalize_parts(parts, FFMPEG, log=lambda *a: None)
    out = tmp_path / "recordings" / "stage_20261210_000000.mp4"
    assert st == "ok" and secs == pytest.approx(2.0) and not parts.exists(), msg
    ok, dur = rec.probe_duration(FFMPEG, out)
    assert ok and dur == pytest.approx(2.0, abs=0.1)
    streams = subprocess.run([FFPROBE, "-v", "error", "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(out)],
                             capture_output=True, text=True, timeout=60).stdout.split()
    assert sorted(streams) == ["aac", "h264"]
    assert not list((tmp_path / "recordings").glob("*.muxing.mp4"))


@real_ffmpeg
def test_a_finished_file_of_the_wrong_length_is_not_published_and_the_parts_stay(tmp_path):
    """meta.json says 10 s, the video holds 2 s (the encoder lost its end): the MP4 is not what was recorded."""
    parts = real_parts(tmp_path, frames=300)
    lines = []
    st, msg, _ = rec.finalize_parts(parts, FFMPEG, log=lines.append)
    assert st == "failed" and "kept" in msg
    assert (parts / "video.mp4").exists() and (parts / "audio.pcm").exists()
    assert not list((tmp_path / "recordings").glob("*.mp4"))                         # neither the file nor a temp file
    assert any("2.0 s" in ln and "10.0 s" in ln for ln in lines), lines
    assert not (parts / rec.LOCK_NAME).exists()


def test_probe_duration_without_ffprobe_says_it_cannot_tell(tmp_path):
    (tmp_path / "x.mp4").write_bytes(b"\0" * 10)
    assert rec.probe_duration("ffmpeg", tmp_path / "x.mp4") == (False, None)         # a bare name: no ffprobe beside it
    assert rec.probe_duration(None, tmp_path / "x.mp4") == (False, None)


@real_ffmpeg
def test_probe_duration_of_a_file_that_is_not_a_video(tmp_path):
    (tmp_path / "x.mp4").write_bytes(b"\0" * 4096)
    assert rec.probe_duration(FFMPEG, tmp_path / "x.mp4") == (True, None)            # ffprobe ran and could not read it


@pytest.mark.parametrize("probe, expect, good", [((False, None), 10.0, True),       # cannot tell: size only, as before
                                                 ((True, None), None, False),       # ffprobe cannot read the file
                                                 ((True, 10.3), 10.0, True),
                                                 ((True, 3600.0), 3599.2, True),
                                                 ((True, 8.0), 10.0, False),
                                                 ((True, 3400.0), 3600.0, False),
                                                 ((True, 0.0), None, False),
                                                 ((True, 5.0), None, True)])        # a crash-left take: no length known
def test_run_mux_publishes_only_a_checked_file(tmp_path, monkeypatch, probe, expect, good):
    monkeypatch.setattr(rec, "probe_duration", lambda ffmpeg, path: probe)
    out_file = tmp_path / "take.mp4"
    assert rec.run_mux("ffmpeg", FakePopen, "v.mp4", None, out_file, tmp_path / "log", expect=expect,
                       log=lambda *a: None) is good
    assert out_file.exists() is good and not list(tmp_path.glob("*.muxing.mp4"))


def test_the_mux_temp_file_belongs_to_this_process(tmp_path):
    """Two processes muxing the same take (review R-1) must never write the same temp file."""
    assert rec.run_mux("ffmpeg", FakePopen, "v.mp4", None, tmp_path / "take.mp4", tmp_path / "log")
    name = Path(FakePopen.procs[-1].cmd[-1]).name
    assert name == f"take.{os.getpid()}.muxing.mp4"
    assert rec.list_recordings(tmp_path) and all(".muxing" not in r["name"] for r in rec.list_recordings(tmp_path))


def test_a_take_another_process_is_still_writing_is_left_alone(tmp_path):
    """The lock's heartbeat dies with its Stage, the orphaned ffmpeg lives on: its growing temp file counts as the lock."""
    folder, parts = make_parts(tmp_path, "stage_20261125_200000.mp4", fps=30, frames=30, sealed=True)
    orphan = folder / "stage_20261125_200000.4242.muxing.mp4"
    legacy = folder / "stage_20261125_200000.muxing.mp4"                              # the name used before this fix
    other = folder / "stage_20261125_200001.4242.muxing.mp4"                          # another take's: never touched
    for p in (orphan, legacy, other):
        p.write_bytes(b"half")
    st, msg, _ = rec.finalize_parts(parts, "ffmpeg", FakePopen)
    assert st == "busy" and parts.exists() and not FakePopen.procs and orphan.exists()
    old = time.time() - 2 * rec.LOCK_STALE
    for p in (orphan, legacy, other):
        os.utime(p, (old, old))
    st, msg, _ = rec.finalize_parts(parts, "ffmpeg", FakePopen)                       # nobody writes them any more
    assert st == "ok" and (folder / "stage_20261125_200000.mp4").exists() and not parts.exists()
    assert not orphan.exists() and not legacy.exists() and other.exists()


def test_the_lock_is_taken_by_one_process_only(tmp_path):
    folder, parts = make_parts(tmp_path, "stage_20261125_200000.mp4", fps=30, frames=30, sealed=True)
    assert rec._take_lock(parts / rec.LOCK_NAME) and not rec._take_lock(parts / rec.LOCK_NAME)
    assert (parts / rec.LOCK_NAME).read_text() == str(os.getpid())


def hang_recorder(tmp_path, popen, **kw):
    clock = Clock()
    kw.setdefault("spawn", lambda parts: None)
    r = rec.Recorder(tmp_path / "recordings", ffmpeg="ffmpeg", popen=popen, clock=clock, capture=FakeCapture(),
                     encoders=["h264_nvenc"], audio_factory=lambda m, engine_audio=None: FakeAudio(m), persist=False,
                     start_async=False, program_size=(W, H), **kw)
    return r, clock


def wait_for(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_closing_stage_during_a_recovery_mux_kills_it_and_keeps_the_parts(tmp_path):
    """Review R-1: the recovery's ffmpeg used to live on as an orphan and a second Stage wrote the same temp file."""
    folder, parts = make_parts(tmp_path, "stage_20261125_200000.mp4", fps=30, frames=30, sealed=True)
    lines = []
    r, _ = hang_recorder(tmp_path, HangMux, log=lines.append)
    r.recover()
    assert wait_for(lambda: any(not p.encoder for p in FakePopen.procs))
    mux = [p for p in FakePopen.procs if not p.encoder][-1]
    assert not mux.killed.is_set()
    t = time.perf_counter()
    r.close(budget=1.0)
    assert time.perf_counter() - t < 3.0
    assert mux.killed.is_set()                                                        # no orphan ffmpeg
    assert wait_for(lambda: not (parts / rec.LOCK_NAME).exists())                     # the next start may take it at once
    assert (parts / "video.mp4").exists() and not list(folder.glob("*.mp4"))
    assert not any("could not write" in ln for ln in lines), lines                    # being closed is not a failure
    r2, _ = hang_recorder(tmp_path, FakePopen)                                        # the next start finishes it
    r2.recover(wait=True)
    assert (folder / "stage_20261125_200000.mp4").exists() and not parts.exists()
    r2.close()


def test_recovery_looks_once_more_at_a_take_that_was_busy(tmp_path, monkeypatch):
    """Review R-2: Stage restarted within the lock's 30 s used to skip that take for the whole session."""
    folder, parts = make_parts(tmp_path, "stage_20261125_200000.mp4", fps=30, frames=30, sealed=True)
    (parts / rec.LOCK_NAME).write_text("1234")
    monkeypatch.setattr(rec, "LOCK_STALE", 0.3)
    r, _ = hang_recorder(tmp_path, FakePopen)
    r.recover(wait=True)
    assert (folder / "stage_20261125_200000.mp4").exists() and not parts.exists()
    r.close()


class SlowMux(HangMux):
    """A mux that needs a little longer (it ends by itself after `takes` seconds)."""
    takes = 0.4

    def wait(self, timeout=None):
        if self.encoder:
            return FakePopen.wait(self, timeout)
        self.returncode = -9 if self.killed.wait(self.takes) else 0
        return self.returncode


def stopped_take(tmp_path, popen, **kw):
    r, clock = hang_recorder(tmp_path, popen, **kw)
    r.command({"cmd": "rec", "op": "set", "audio": "off"})
    r.command({"cmd": "rec", "op": "start"})
    run_frames(r, clock, 1.0)
    r.command({"cmd": "rec", "op": "stop"})
    assert wait_for(lambda: r.finishing and r.finishing[0].mux_procs)
    return r, clock


def test_exit_lets_a_mux_that_is_nearly_done_finish(tmp_path):
    spawned, lines = [], []
    r, _ = stopped_take(tmp_path, SlowMux, spawn=spawned.append, log=lines.append)
    mux = [p for p in FakePopen.procs if not p.encoder][-1]
    t = time.perf_counter()
    r.close(budget=1.0)
    assert time.perf_counter() - t < 3.0
    assert not mux.killed.is_set() and not spawned                                    # finished here, nothing redone
    mp4s = list((tmp_path / "recordings").glob("stage_*.mp4"))
    assert len(mp4s) == 1 and not (tmp_path / "recordings" / ".parts" / mp4s[0].stem).exists()
    assert any("saved" in ln and mp4s[0].name in ln for ln in lines), lines


def test_exit_during_a_long_mux_says_plainly_who_finishes_the_file_and_where(tmp_path):
    spawned, lines = [], []
    r, _ = stopped_take(tmp_path, HangMux, spawn=spawned.append, log=lines.append)
    name = r.finishing[0].name
    t = time.perf_counter()
    r.close(budget=1.0)
    assert time.perf_counter() - t < 3.0 and len(spawned) == 1
    said = [ln for ln in lines if name in ln and "separate process" in ln]
    assert said, lines
    assert str(tmp_path / "recordings" / name) in said[-1] and "after Stage has closed" in said[-1]


def test_exit_while_still_recording_keeps_its_whole_budget_for_the_encoder(tmp_path):
    """The wait for a mux must not eat the time the running take's encoder gets to close."""
    r, clock = stopped_take(tmp_path, HangMux)
    r.command({"cmd": "rec", "op": "start"})                                          # a second take, still running
    run_frames(r, clock, 0.5)
    seen = {}
    orig = rec.Session.seal

    def seal(self, timeout=60.0, abort=False):
        seen.setdefault("timeout", timeout)
        return orig(self, timeout=timeout, abort=abort)
    rec.Session.seal = seal
    try:
        r.close(budget=1.0)
    finally:
        rec.Session.seal = orig
    assert seen["timeout"] > 0.8


def test_state_says_saving_for_as_long_as_the_stop_time_mux_runs(tmp_path):
    r, clock = stopped_take(tmp_path, HangMux)
    for i in range(5):                                                                # frames go on; the list is pruned
        clock.t += 1 / 60
        r.frame(out(i))
        assert r.state()["saving"] is True and r.state()["active"] is False
    for p in FakePopen.procs:
        if not p.encoder:
            p.killed.set()                                                            # the mux ends (as a failure here)
    assert wait_for(lambda: r.finishing[0].done)
    assert r.state()["saving"] is False
    r.close()


def test_finished_takes_are_dropped_and_do_not_keep_their_last_frame(tmp_path):
    """Review L-1: nothing called busy(), so every take stayed in Recorder.finishing with its last raw frame."""
    r, clock, _ = make(tmp_path)
    r.command({"cmd": "rec", "op": "set", "audio": "off"})
    takes = []
    for k in range(3):
        r.command({"cmd": "rec", "op": "start"})
        run_frames(r, clock, 0.5)
        takes.append(r.rec)
        r.command({"cmd": "rec", "op": "stop"})
        clock.t += 1.0
        assert wait_for(lambda: takes[-1].done)
        r.frame(out(0))                                                               # the render loop, nothing else
    assert r.finishing == [] and r.bg == []
    assert all(s.writer.last is None for s in takes)
    assert len(list((tmp_path / "recordings").glob("stage_*.mp4"))) == 3
    r.close()


# ----------------------------------------------------------------------------- a take of a fixed length, with credits
def test_a_start_command_may_ask_for_a_fixed_length_and_carry_credit_lines():
    c = rec.validate_cmd({"cmd": "rec", "op": "start", "seconds": 64, "credits": ["Gibbon skull. CC0", "x" * 500, 7, "  two\nlines  "]})
    assert c == {"cmd": "rec", "type": "rec", "op": "start", "seconds": 64.0, "credits": ["Gibbon skull. CC0", "x" * rec.CREDIT_LINE_MAX, "two lines"]}
    assert rec.validate_cmd({"cmd": "rec", "op": "start"}) == {"cmd": "rec", "type": "rec", "op": "start"}
    assert "seconds" not in rec.validate_cmd({"cmd": "rec", "op": "stop", "seconds": 5})
    for bad in (dict(seconds=0), dict(seconds=-3), dict(seconds=True), dict(seconds="60"), dict(seconds=rec.TAKE_MAX_S + 1),
                dict(seconds=float("nan")), dict(credits="one line"), dict(credits=["x"] * (rec.CREDIT_LINES_MAX + 1))):
        with pytest.raises(ValueError):
            rec.validate_cmd(dict({"cmd": "rec", "op": "start"}, **bad))


def test_a_timed_take_stops_by_itself_and_its_credits_lie_beside_the_file(tmp_path):
    r, clock, _ = make(tmp_path)
    r.command({"cmd": "rec", "op": "start", "seconds": 2, "credits": ["Theme: \"Human Evolution\"", "Gibbon skull. CC0", "Made with EntheoLoom."]})
    assert r.active
    name = r.rec.name
    run_frames(r, clock, 1.5)
    assert r.active
    run_frames(r, clock, 1.0)
    assert not r.active
    wait_idle(r)
    text = (tmp_path / "recordings" / (Path(name).stem + ".credits.txt")).read_text(encoding="utf-8")
    assert text == "Theme: \"Human Evolution\"\nGibbon skull. CC0\nMade with EntheoLoom.\n"
    assert [x["name"] for x in rec.list_recordings(tmp_path / "recordings")] == [name]        # the text file is not a recording
    r.command({"cmd": "rec", "op": "start"})                         # a plain take: no length, no credits file
    plain = r.rec.name
    run_frames(r, clock, 3.0)
    assert r.active
    r.command({"cmd": "rec", "op": "stop"})
    wait_idle(r)
    assert not (tmp_path / "recordings" / (Path(plain).stem + ".credits.txt")).exists()
    r.close()


def test_ready_says_why_a_new_take_cannot_start():
    """`ready()` is "" when a take can start, else the reason: one is running, or the drive is nearly full. A themed
    recording asks before it starts its show (stage.engine `theme record`)."""
    import inspect
    src = inspect.getsource(rec.Recorder.ready)
    r = object.__new__(rec.Recorder)
    r.rec, r.dir = None, Path(".")
    r.disk_free = lambda p: 10 * 2 ** 30
    assert r.ready() == ""
    r.disk_free = lambda p: 100 * 2 ** 20
    assert r.ready() == "less than 500 MB free on the recordings drive"
    r.disk_free = lambda p: 10 * 2 ** 30
    r.rec = type("S", (), dict(stopping=False, failed=False))()
    assert r.ready() == "a recording is already running: stop it first" and "self.active" in src
