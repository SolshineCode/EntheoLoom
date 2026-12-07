"""stage.decode.hap and stage.decode.loader: Hap packet parsing, reader, background loader. No GL here."""
import random
import struct
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import snappy

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit.encode import LoopWriter, find_ffmpeg  # noqa: E402
from stage.decode import hap  # noqa: E402
from stage.decode.loader import LoopLoader  # noqa: E402

W, H, NF = 64, 32, 5
FF = find_ffmpeg()
needs_ffmpeg = pytest.mark.skipif(not FF.hap, reason="no ffmpeg with a hap encoder")


def source_frame(i, alpha=False):
    """Synthetic frame i: smooth gradients, top half and bottom half clearly different, distinct per frame."""
    x = np.arange(W)[None, :, None]
    f = np.zeros((H, W, 4 if alpha else 3), np.uint8)
    top = np.concatenate([x * 3 + 15 * i, np.full((1, W, 1), 40 + 20 * i), np.full((1, W, 1), 20)], axis=2)
    bot = np.concatenate([np.full((1, W, 1), 30), np.full((1, W, 1), 150 - 20 * i), x * 3 + 12 * i], axis=2)
    f[:H // 2, :, :3] = top
    f[H // 2:, :, :3] = bot
    if alpha:
        f[..., 3] = 255
    return f


def make_clip(path, codec, frames=NF, fps=24, size=(W, H)):
    with LoopWriter(FF.path, path, size, fps, codec, frames) as w:
        for i in range(frames):
            w.write(source_frame(i % NF, codec == "hap_alpha"))
    return path


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    if not FF.hap:
        pytest.skip("no ffmpeg with a hap encoder")
    d = tmp_path_factory.mktemp("clips")
    return {c: make_clip(d / f"{c}.mov", c) for c in ("hap", "hap_q", "hap_alpha")}


def decode_color_blocks(data, w, h, block_bytes):
    """Reference S3TC colour decoder (DXT1 blocks, or the colour half of DXT5 blocks) to an (h, w, 3) uint8 array."""
    bw, bh = (w + 3) // 4, (h + 3) // 4
    arr = np.frombuffer(data, np.uint8).reshape(bh, bw, block_bytes)
    out = np.zeros((bh * 4, bw * 4, 3), np.uint8)
    for by in range(bh):
        for bx in range(bw):
            blk = arr[by, bx, block_bytes - 8:]
            c0, c1 = int(blk[0]) | int(blk[1]) << 8, int(blk[2]) | int(blk[3]) << 8

            def rgb(c):
                return np.array([(c >> 11) & 31, (c >> 5) & 63, c & 31], float) * [255 / 31, 255 / 63, 255 / 31]
            p0, p1 = rgb(c0), rgb(c1)
            if c0 > c1 or block_bytes == 16:
                pal = [p0, p1, (2 * p0 + p1) / 3, (p0 + 2 * p1) / 3]
            else:
                pal = [p0, p1, (p0 + p1) / 2, np.zeros(3)]
            bits = int.from_bytes(bytes(blk[4:8]), "little")
            for k in range(16):
                out[by * 4 + k // 4, bx * 4 + k % 4] = np.round(pal[(bits >> (2 * k)) & 3])
    return out[:h, :w]


def mae(a, b):
    return float(np.abs(a.astype(int) - b.astype(int)).mean())


# ----------------------------------------------------------------------------- hand-built packets
def sec(typ, payload, big=False):
    if big or len(payload) >= 1 << 24:
        return struct.pack("<I", 0)[:3] + bytes([typ]) + struct.pack("<I", len(payload)) + payload
    return struct.pack("<I", len(payload))[:3] + bytes([typ]) + payload


def raw_dxt(w=8, h=8, fmt="hap", seed=1):
    return bytes(np.random.default_rng(seed).integers(0, 256, hap.dxt_size(w, h, fmt), dtype=np.uint8))


def complex_frame(parts, comps, tex=0xB, offsets=False, big=False):
    """parts: list of chunk byte strings already compressed according to comps (0xA / 0xB)."""
    tabs = sec(0x02, bytes(comps), big) + sec(0x03, b"".join(struct.pack("<I", len(p)) for p in parts), big)
    if offsets:
        o, offs = 0, []
        for p in parts:
            offs.append(struct.pack("<I", o))
            o += len(p)
        tabs += sec(0x04, b"".join(offs), big)
    return sec(0xC0 | tex, sec(0x01, tabs, big) + b"".join(parts), big)


@pytest.mark.parametrize("fmt,tex", [("hap", 0xB), ("hap_alpha", 0xE), ("hap_q", 0xF)])
def test_single_section_formats(fmt, tex):
    raw = raw_dxt(8, 8, fmt)
    for big in (False, True):
        assert hap.parse_frame(sec(0xA0 | tex, raw, big), 8, 8) == (fmt, raw)
        assert hap.parse_frame(sec(0xB0 | tex, snappy.compress(raw), big), 8, 8) == (fmt, raw)


@pytest.mark.parametrize("comps", [(0xB, 0xB), (0xA, 0xB), (0xA, 0xA)])
@pytest.mark.parametrize("offsets", [False, True])
def test_complex_frames(comps, offsets):
    raw = raw_dxt(16, 16, "hap_q")
    halves = [raw[:128], raw[128:]]
    parts = [snappy.compress(p) if c == 0xB else p for p, c in zip(halves, comps)]
    assert hap.parse_frame(complex_frame(parts, comps, 0xF, offsets), 16, 16) == ("hap_q", raw)


def test_odd_size_uses_rounded_up_blocks():
    raw = raw_dxt(10, 6, "hap")
    assert len(raw) == 3 * 2 * 8
    assert hap.parse_frame(sec(0xAB, raw), 10, 6)[1] == raw


def test_dxt_size():
    assert hap.dxt_size(64, 32, "hap") == 16 * 8 * 8
    assert hap.dxt_size(64, 32, "hap_q") == 16 * 8 * 16


def _bad(pkt, w=8, h=8):
    with pytest.raises(ValueError):
        hap.parse_frame(pkt, w, h)


def test_malformed_rejected():
    raw = raw_dxt()
    good = sec(0xAB, raw)
    _bad(b"")
    _bad(good[:3])
    _bad(sec(0xAB, raw)[:-1])                       # section overruns the packet
    _bad(struct.pack("<I", 0)[:3] + bytes([0xAB]) + b"\x01")  # truncated big header
    _bad(sec(0xA7, raw))                            # unknown texture format
    _bad(sec(0xD0 | 0xB, raw))                      # unknown compressor
    _bad(sec(0xAB, raw + b"\0"))                    # wrong decompressed size
    _bad(sec(0xAB, raw[:-8]))
    _bad(sec(0xBB, snappy.compress(raw + raw)))     # snappy says larger than expected
    _bad(sec(0xBB, snappy.compress(raw)[:-3]))      # corrupt snappy
    _bad(sec(0xBB, b"\xff\xff\xff\xff\xff\xff\xff\xff\xff\x01"))  # absurd declared length
    _bad(sec(0xBB, b""))
    # complex frames (hap_q 8x8 = 64 bytes)
    raw = raw_dxt(8, 8, "hap_q")
    ok = complex_frame([snappy.compress(raw[:32]), snappy.compress(raw[32:])], [0xB, 0xB], 0xF)
    assert hap.parse_frame(ok, 8, 8)[1] == raw
    _bad(complex_frame([raw[:32], raw[32:]], [0xA, 0x5], 0xF))          # unknown chunk compressor
    _bad(complex_frame([raw[:32]], [0xA], 0xF))                          # chunks do not add up
    _bad(sec(0xCF, sec(0x07, b"abc")))                              # no decode instructions
    _bad(sec(0xCF, sec(0x01, sec(0x02, b"\x0a") + sec(0x03, struct.pack("<I", 9999)))))  # chunk overruns
    _bad(sec(0xCF, sec(0x01, sec(0x02, b"\x0a\x0a") + sec(0x03, struct.pack("<I", 4)))))  # table length mismatch
    _bad(sec(0xCF, sec(0x01, sec(0x03, struct.pack("<I", 4)))))    # no compressor table


def test_fuzz_never_crashes_or_hangs():
    rng = random.Random(1234)
    raw = raw_dxt(16, 16, "hap_q")
    pkts = [sec(0xAF, raw), sec(0xBF, snappy.compress(raw)),
            complex_frame([snappy.compress(raw[:128]), snappy.compress(raw[128:])], [0xB, 0xB], 0xF, True)]
    t0 = time.time()
    for pkt in pkts:
        for _ in range(400):
            b = bytearray(pkt)
            if rng.random() < 0.4:
                b = b[:rng.randrange(0, len(b) + 1)]
            for _ in range(rng.choice([0, 1, 2, 5])):
                if b:
                    b[rng.randrange(len(b))] = rng.randrange(256)
            try:
                fmt, data = hap.parse_frame(bytes(b), 16, 16)
            except ValueError:
                continue
            assert len(data) == hap.dxt_size(16, 16, fmt)
    assert time.time() - t0 < 20


@needs_ffmpeg
def test_fuzz_real_packets(clips):
    rng = random.Random(7)
    for codec, path in clips.items():
        import av
        with av.open(str(path)) as c:
            pkts = [bytes(p) for p in c.demux(c.streams.video[0]) if p.size]
        for pkt in pkts:
            for _ in range(60):
                b = bytearray(pkt)
                if rng.random() < 0.5:
                    b = b[:rng.randrange(0, len(b) + 1)]
                for _ in range(rng.choice([0, 1, 3])):
                    if b:
                        b[rng.randrange(min(len(b), 80) if rng.random() < .7 else len(b))] = rng.randrange(256)
                try:
                    fmt, data = hap.parse_frame(bytes(b), W, H)
                except ValueError:
                    continue
                assert len(data) == hap.dxt_size(W, H, fmt)


# ------------------------------------------------------------------------------------ real clips
@needs_ffmpeg
@pytest.mark.parametrize("codec", ["hap", "hap_alpha"])
def test_reader_decodes_to_the_encoded_pictures(clips, codec):
    r = hap.open_hap(clips[codec])
    assert (r.width, r.height, r.frames, r.texture_format) == (W, H, NF, codec)
    assert r.fps == Fraction(24, 1)
    bb = 8 if codec == "hap" else 16
    frames = list(r.iter_frames())
    assert len(frames) == NF and all(len(f) == hap.dxt_size(W, H, codec) for f in frames)
    imgs = [decode_color_blocks(f, W, H, bb) for f in frames]
    for i, img in enumerate(imgs):
        src = source_frame(i)
        assert mae(img, src) < 4, (i, mae(img, src))
        assert mae(img, source_frame((i + 2) % NF)) > 3 * mae(img, src)


@needs_ffmpeg
def test_reader_hap_q_and_formats(clips):
    r = hap.open_hap(clips["hap_q"])
    assert r.texture_format == "hap_q" and r.frames == NF
    assert all(len(f) == hap.dxt_size(W, H, "hap_q") for f in r.iter_frames())


@needs_ffmpeg
def test_reader_iterates_repeatedly_and_closes(clips):
    r = hap.open_hap(clips["hap"])
    a = [bytes(f) for f in r.iter_frames()]
    b = [bytes(f) for f in r.iter_frames()]
    assert a == b
    it = r.iter_frames()
    next(it)
    it.close()
    r.close()


@needs_ffmpeg
def test_non_hap_and_garbage_rejected(tmp_path):
    import subprocess
    mp4 = tmp_path / "x.mp4"
    subprocess.run([FF.path, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=10:duration=1",
                    "-c:v", "mpeg4", str(mp4)], check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    with pytest.raises(ValueError, match="(?i)hap"):
        hap.open_hap(mp4)
    junk = tmp_path / "junk.mov"
    junk.write_bytes(b"not a movie at all" * 10)
    with pytest.raises(ValueError):
        hap.open_hap(junk)
    empty = tmp_path / "empty.mov"
    empty.write_bytes(b"")
    with pytest.raises(ValueError):
        hap.open_hap(empty)
    with pytest.raises(FileNotFoundError):
        hap.open_hap(tmp_path / "missing.mov")


# ------------------------------------------------------------------------------------------ loader
def wait_state(loader, cid, states=("ready", "failed"), timeout=20):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = loader.poll(cid)
        if st is not None and st.state in states:
            return st
        time.sleep(0.01)
    raise AssertionError(f"timeout, last status {loader.poll(cid)}")


@needs_ffmpeg
def test_loader_loads_and_hands_over_frames(clips):
    ld = LoopLoader(max_workers=2)
    try:
        t0 = time.time()
        ld.request("a", clips["hap"])
        assert time.time() - t0 < 0.5
        st = wait_state(ld, "a")
        assert st.state == "ready" and st.error is None
        assert (st.width, st.height, st.frames_total, st.frames_decoded, st.format) == (W, H, NF, NF, "hap")
        assert st.fps == Fraction(24, 1)
        got = ld.take("a", 3)
        assert [i for i, _ in got] == [0, 1, 2]
        got2 = ld.take("a", 10)
        assert [i for i, _ in got2] == [3, 4]
        assert ld.take("a", 10) == []
        assert ld.poll("a").frames_decoded == NF           # status keeps counting decoded, not pending
        assert ld.poll("nope") is None
    finally:
        ld.close()


@needs_ffmpeg
def test_loader_request_is_idempotent_and_parallel(clips):
    ld = LoopLoader(max_workers=2)
    try:
        for i in range(4):
            ld.request(f"c{i}", clips["hap_q"])
        ld.request("c0", clips["hap_q"])
        for i in range(4):
            assert wait_state(ld, f"c{i}").state == "ready"
        assert [i for i, _ in ld.take("c0", 99)] == list(range(NF))
    finally:
        ld.close()


def test_loader_failures_never_raise(tmp_path):
    ld = LoopLoader()
    try:
        ld.request("missing", tmp_path / "nope.mov")
        st = wait_state(ld, "missing")
        assert st.state == "failed" and st.error
        junk = tmp_path / "j.mov"
        junk.write_bytes(b"x" * 100)
        ld.request("junk", junk)
        assert wait_state(ld, "junk").state == "failed"
        ld.request("junk", junk)    # retry of a failed clip restarts it
        assert wait_state(ld, "junk").state == "failed"
    finally:
        ld.close()


class FakeReader:
    width, height, fps, texture_format = 8, 8, Fraction(30), "hap"

    def __init__(self, n, fail_at=None, gate=None, started=None, extra=0):
        self.frames, self.fail_at, self.gate, self.started, self.extra = n, fail_at, gate, started, extra

    def iter_frames(self):
        if self.started:
            self.started.set()
        for i in range(self.frames - self.extra):
            if self.gate is not None:
                self.gate.wait(10)
            if i == self.fail_at:
                raise ValueError("corrupt frame 3")
            yield bytes([i % 256]) * 32

    def close(self):
        pass


def test_loader_corrupt_midway_fails_with_message():
    ld = LoopLoader(opener=lambda p: FakeReader(10, fail_at=3))
    try:
        ld.request("x", "whatever")
        st = wait_state(ld, "x")
        assert st.state == "failed" and "corrupt frame 3" in st.error
        assert st.frames_decoded == 3 and st.frames_total == 10
    finally:
        ld.close()


def test_loader_short_file_completes_at_the_true_count_with_a_warning():
    ld = LoopLoader(opener=lambda p: FakeReader(10, extra=2))
    try:
        ld.request("x", "p")
        st = wait_state(ld, "x")
        assert st.state == "ready" and st.error is None
        assert st.frames_total == 8 and st.frames_decoded == 8
        assert "10" in st.warning and "8" in st.warning
        assert [i for i, _ in ld.take("x", 99)] == list(range(8))
    finally:
        ld.close()


def test_loader_file_with_no_frames_at_all_fails():
    ld = LoopLoader(opener=lambda p: FakeReader(3, extra=3))
    try:
        ld.request("x", "p")
        st = wait_state(ld, "x")
        assert st.state == "failed" and "no frames" in st.error
    finally:
        ld.close()


def test_loader_opener_raising_is_a_failed_status():
    def boom(p):
        raise RuntimeError("disk on fire")
    ld = LoopLoader(opener=boom)
    try:
        ld.request("x", "p")
        assert "disk on fire" in wait_state(ld, "x").error
    finally:
        ld.close()


def test_loader_cancel_stops_work_and_forgets():
    gate, started = threading.Event(), threading.Event()
    ld = LoopLoader(max_workers=1, opener=lambda p: FakeReader(50, gate=gate, started=started))
    try:
        ld.request("x", "p")
        assert started.wait(5)
        assert ld.poll("x").state == "loading"
        ld.cancel("x")
        assert ld.poll("x") is None and ld.take("x", 5) == []
        gate.set()
        ld.request("y", "p")                       # the single worker must be free again
        assert wait_state(ld, "y").state == "ready"
        ld.cancel("nothing")                       # harmless
    finally:
        gate.set()
        ld.close()


def test_loader_partial_progress_and_close_is_safe():
    gate = threading.Event()
    ld = LoopLoader(max_workers=1, opener=lambda p: FakeReader(6, gate=gate))
    ld.request("x", "p")
    t0 = time.time()
    while ld.poll("x") is None or ld.poll("x").frames_total == 0:
        assert time.time() - t0 < 5
        time.sleep(0.005)
    assert ld.poll("x").state == "loading" and ld.poll("x").frames_decoded == 0
    gate.set()
    wait_state(ld, "x")
    ld.close()
    ld.close()
    ld.request("late", "p")                        # after close: no raise, nothing happens
    assert ld.poll("late") is None


# ------------------------------------------------------------------- hostile and mismatched headers (fake PyAV)
class _Pkt:
    def __init__(self, data):
        self._d, self.size = data, len(data)

    def __bytes__(self):
        return self._d


class _FakeContainer:
    """Just enough of an av container for open_hap / iter_frames. `demuxed` records whether packets were read."""

    def __init__(self, width, height, declared, packets, name="hap"):
        cc = type("CC", (), {"name": name, "width": width, "height": height})()
        stream = type("S", (), {"codec_context": cc, "frames": declared, "average_rate": Fraction(24),
                                "base_rate": Fraction(24)})()
        self.streams = type("SS", (), {"video": [stream]})()
        self._packets, self.demuxed = packets, False

    def demux(self, stream):
        self.demuxed = True
        for p in self._packets:
            yield _Pkt(p)

    def close(self):
        pass


def fake_av(monkeypatch, width, height, declared, n_packets, fmt="hap", packets=None):
    import av
    if packets is None:
        raw = raw_dxt(width, height, fmt) if width * height <= 4096 else b"\0" * 64
        tex = {"hap": 0xB, "hap_alpha": 0xE, "hap_q": 0xF}[fmt]
        packets = [sec(0xA0 | tex, raw)] * n_packets
    box = _FakeContainer(width, height, declared, packets)
    monkeypatch.setattr(av, "open", lambda p: box)
    return box


@pytest.fixture
def anyfile(tmp_path):
    p = tmp_path / "x.mov"
    p.write_bytes(b"x")
    return p


@pytest.mark.parametrize("w,h", [(16384, 16384), (8196, 8), (8, 9000), (10, 8), (8, 6)])
def test_hostile_dimensions_rejected_before_any_decoding(monkeypatch, anyfile, w, h):
    box = fake_av(monkeypatch, w, h, 4, 4)
    with pytest.raises(ValueError, match=rf"{w}x{h}"):
        hap.open_hap(anyfile)
    assert not box.demuxed


def test_too_many_declared_frames_rejected(monkeypatch, anyfile):
    box = fake_av(monkeypatch, 8, 8, 100_001, 2)
    with pytest.raises(ValueError, match="100001"):
        hap.open_hap(anyfile)
    assert not box.demuxed


def test_total_size_limit_names_the_numbers(monkeypatch, anyfile):
    fake_av(monkeypatch, 64, 32, 5, 5)
    r = hap.open_hap(anyfile, max_total_bytes=5 * 1024)
    assert r.frames == 5
    with pytest.raises(ValueError, match=r"5120.*5 frames|5 frames.*5120|limit of 5119"):
        hap.open_hap(anyfile, max_total_bytes=5 * 1024 - 1)


def test_open_reads_one_packet_when_the_count_is_declared(monkeypatch, anyfile):
    reads = []
    box = fake_av(monkeypatch, 8, 8, 5, 5)
    real = box.demux

    def counting(stream):
        for p in real(stream):
            reads.append(1)
            yield p
    box.demux = counting
    r = hap.open_hap(anyfile)
    assert r.frames == 5 and len(reads) <= 1       # no pass over the whole file before the first frame


def test_more_packets_than_declared_uses_the_declared_count_and_warns(monkeypatch, anyfile):
    fake_av(monkeypatch, 8, 8, 3, 5)
    r = hap.open_hap(anyfile)
    assert r.frames == 3 and r.warning is None
    assert len(list(r.iter_frames())) == 3
    assert "3" in r.warning and "more" in r.warning


def test_fewer_packets_than_declared_reports_the_true_count_and_warns(monkeypatch, anyfile):
    fake_av(monkeypatch, 8, 8, 9, 4)
    r = hap.open_hap(anyfile)
    assert r.frames == 9
    assert len(list(r.iter_frames())) == 4
    assert r.actual_frames == 4 and "9" in r.warning and "4" in r.warning


def test_matching_count_has_no_warning(monkeypatch, anyfile):
    fake_av(monkeypatch, 8, 8, 4, 4)
    r = hap.open_hap(anyfile)
    assert len(list(r.iter_frames())) == 4 and r.warning is None and r.actual_frames == 4


def test_unknown_count_is_found_by_counting_packets(monkeypatch, anyfile):
    fake_av(monkeypatch, 8, 8, 0, 4)
    r = hap.open_hap(anyfile)
    assert r.frames == 4 and r.warning is None


def test_packets_beyond_the_cap_are_cut_with_a_warning(monkeypatch, anyfile):
    monkeypatch.setattr(hap, "MAX_FRAMES", 4)
    fake_av(monkeypatch, 8, 8, 0, 7)
    r = hap.open_hap(anyfile)
    assert r.frames == 4 and r.warning
    assert len(list(r.iter_frames())) == 4


def test_every_frame_is_checked_against_the_declared_size(monkeypatch, anyfile):
    fake_av(monkeypatch, 8, 8, 2, 2)
    r = hap.open_hap(anyfile)
    monkeypatch.setattr(hap, "parse_frame", lambda pkt, w, h: ("hap", b"\0" * 7))
    with pytest.raises(ValueError, match="expected 32"):
        list(r.iter_frames())


def test_loader_reports_the_open_warning(monkeypatch):
    class R(FakeReader):
        warning = "file declares 9 frames but contains 10, using 10"
    ld = LoopLoader(opener=lambda p: R(10))
    try:
        ld.request("x", "p")
        st = wait_state(ld, "x")
        assert st.state == "ready" and st.warning == R.warning
    finally:
        ld.close()


# ------------------------------------------------------------------------------ loader backpressure
class BigReader:
    width, height, fps, texture_format = 8, 8, Fraction(30), "hap"

    def __init__(self, n, size, gate=None):
        self.frames, self.size, self.gate = n, size, gate

    def iter_frames(self):
        for i in range(self.frames):
            yield bytes([i % 256]) * self.size

    def close(self):
        pass


def test_loader_holds_at_most_the_cap_with_a_slow_consumer():
    cap, size, n = 4 * 1024, 1024, 40
    ld = LoopLoader(max_workers=1, max_pending_bytes=cap, opener=lambda p: BigReader(n, size))
    try:
        ld.request("x", "p")
        got, peak, t0 = [], 0, time.time()
        while len(got) < n:
            assert time.time() - t0 < 20
            peak = max(peak, ld.poll("x").pending_bytes, ld.pending_bytes())
            time.sleep(0.004)                           # slow consumer: one frame per tick
            got += ld.take("x", 1)
        assert peak <= cap and peak >= size
        assert [i for i, _ in got] == list(range(n))
        assert wait_state(ld, "x").state == "ready"
    finally:
        ld.close()


def test_loader_always_accepts_one_frame_even_if_larger_than_the_cap():
    ld = LoopLoader(max_workers=1, max_pending_bytes=10, opener=lambda p: BigReader(3, 100))
    try:
        ld.request("x", "p")
        got, t0 = [], time.time()
        while len(got) < 3:
            assert time.time() - t0 < 10
            got += ld.take("x", 1)
            time.sleep(0.002)
    finally:
        ld.close()


def test_cancel_wakes_a_worker_waiting_for_the_consumer():
    ld = LoopLoader(max_workers=1, max_pending_bytes=1024, opener=lambda p: BigReader(50, 1024))
    try:
        ld.request("x", "p")
        t0 = time.time()
        while ld.poll("x").pending_bytes < 1024:
            assert time.time() - t0 < 5
            time.sleep(0.002)
        time.sleep(0.05)                                 # the worker is now parked on the condition
        ld.cancel("x")
        ld.request("y", "p")                             # the only worker must be free again
        t0 = time.time()
        while ld.poll("y").pending_bytes < 1024:
            assert time.time() - t0 < 5, "worker stayed blocked after cancel"
            time.sleep(0.002)
    finally:
        ld.close()


def test_close_wakes_a_worker_waiting_for_the_consumer():
    ld = LoopLoader(max_workers=1, max_pending_bytes=1024, opener=lambda p: BigReader(50, 1024))
    ld.request("x", "p")
    t0 = time.time()
    while ld.poll("x").pending_bytes < 1024:
        assert time.time() - t0 < 5
        time.sleep(0.002)
    time.sleep(0.05)
    t0 = time.time()
    ld.close()
    assert time.time() - t0 < 3


def test_take_can_limit_by_bytes():
    ld = LoopLoader(max_workers=1, opener=lambda p: BigReader(6, 100))
    try:
        ld.request("x", "p")
        wait_state(ld, "x")
        got = ld.take("x", 99, max_bytes=250)           # stops once the total reaches the limit: 3 frames
        assert [i for i, _ in got] == [0, 1, 2]
        assert ld.poll("x").pending_bytes == 300 and ld.pending_bytes() == 300
    finally:
        ld.close()


# ------------------------------------------------------------------ second review: decode findings
def test_negative_or_zero_dimensions_rejected_by_parse_frame():                   # M6
    raw = raw_dxt(8, 8)
    for w, h in ((-4, -4), (0, 8), (8, 0), (-8, 8)):
        with pytest.raises(ValueError):
            hap.parse_frame(sec(0xAB, raw[:8]), w, h)


def test_duplicate_chunk_offsets_are_a_decompression_bomb_and_rejected():          # M6
    part = snappy.compress(b"\0" * 1024)
    n = 8                                       # 8 chunks x 1024 bytes = a 128x128 DXT1 frame (8192 bytes)
    tabs = (sec(0x02, bytes([0xB] * n)) + sec(0x03, struct.pack("<I", len(part)) * n)
            + sec(0x04, struct.pack("<I", 0) * n))
    pkt = sec(0xCB, sec(0x01, tabs) + part)
    with pytest.raises(ValueError, match="(?i)overlap"):
        hap.parse_frame(pkt, 128, 128)


def test_overlapping_but_distinct_offsets_rejected_and_honest_offsets_accepted():  # M6
    raw = raw_dxt(16, 16, "hap_q")
    parts = [snappy.compress(raw[:128]), snappy.compress(raw[128:])]
    assert hap.parse_frame(complex_frame(parts, [0xB, 0xB], 0xF, offsets=True), 16, 16) == ("hap_q", raw)
    o = len(parts[0]) - 1                        # second chunk starts inside the first
    tabs = (sec(0x02, b"\x0b\x0b") + sec(0x03, b"".join(struct.pack("<I", len(p)) for p in parts))
            + sec(0x04, struct.pack("<I", 0) + struct.pack("<I", o)))
    with pytest.raises(ValueError):
        hap.parse_frame(sec(0xCF, sec(0x01, tabs) + b"".join(parts)), 16, 16)


def test_oversized_decode_tables_rejected_before_they_are_expanded():             # M6
    big = sec(0x03, b"\0" * (4 * (hap.MAX_CHUNKS + 1)))
    with pytest.raises(ValueError, match="(?i)chunk"):
        hap.parse_frame(sec(0xCF, sec(0x01, sec(0x02, b"\x0a") + big)), 8, 8)


def test_reader_revalidates_the_file_when_it_is_reopened(monkeypatch, anyfile):    # M7
    import av
    fake_av(monkeypatch, 16, 8, 3, 3)
    r = hap.open_hap(anyfile)
    box = fake_av(monkeypatch, 16, 8, 3, 3)
    box.streams = type("SS", (), {"video": []})()                                   # replaced by audio only
    with pytest.raises(ValueError):
        list(r.iter_frames())
    fake_av(monkeypatch, 8, 16, 3, 3)                                                # transposed, same byte size
    with pytest.raises(ValueError, match="(?i)8x16|changed"):
        list(r.iter_frames())
    fake_av(monkeypatch, 16, 8, 3, 3)
    assert len(list(r.iter_frames())) == 3


def test_loader_clears_decoded_frames_when_a_job_fails_midway():                   # L4
    ld = LoopLoader(opener=lambda p: FakeReader(10, fail_at=4))
    try:
        ld.request("x", "p")
        st = wait_state(ld, "x")
        assert st.state == "failed" and st.pending_bytes == 0 and ld.pending_bytes() == 0
        assert ld.take("x", 99) == []
    finally:
        ld.close()


def _wait(cond, timeout=5):
    t0 = time.time()
    while not cond():
        assert time.time() - t0 < timeout
        time.sleep(0.002)


def test_pinned_clip_loads_while_the_only_worker_is_parked_on_an_unpinned_clip():  # H4
    ld = LoopLoader(max_workers=1, max_pending_bytes=1024,
                    opener=lambda p: BigReader(50, 1024) if p == "big" else BigReader(3, 100))
    try:
        ld.request("big", "big")
        _wait(lambda: ld.poll("big").pending_bytes >= 1024)
        time.sleep(0.05)                                   # the worker is now parked on the big clip
        ld.set_priority(["live"])
        ld.request("live", "small")
        assert wait_state(ld, "live", timeout=3).state == "ready"
        assert ld.poll("big").state == "loading"           # and the parked clip was not cancelled
        got = []
        while len(got) < 50:                               # draining it lets it finish later
            got += ld.take("big", 5)
            time.sleep(0.001)
        assert wait_state(ld, "big").state == "ready"
    finally:
        ld.close()


def test_pinned_clip_is_started_before_queued_unpinned_clips():                    # H4
    gate = threading.Event()

    class Slow(BigReader):
        def iter_frames(self):
            gate.wait(5)
            yield from super().iter_frames()
    order = []
    ld = LoopLoader(max_workers=1, opener=lambda p: (order.append(p), Slow(2, 10))[1])
    try:
        ld.request("first", "first")
        _wait(lambda: order)
        ld.request("u1", "u1")
        ld.request("u2", "u2")
        ld.set_priority(["u2"])
        gate.set()
        wait_state(ld, "u2")
        wait_state(ld, "u1")
        assert order == ["first", "u2", "u1"]
    finally:
        gate.set()
        ld.close()


def test_loader_has_a_global_cap_across_jobs():                                    # H4
    cap = 20_000
    ld = LoopLoader(max_workers=4, max_pending_bytes=10_000, max_total_pending_bytes=cap,
                    opener=lambda p: BigReader(8, 1000))
    try:
        for i in range(10):
            ld.request(f"c{i}", "p")
        time.sleep(0.4)
        assert ld.pending_bytes() <= cap
        got, peak, t0 = 0, 0, time.time()                 # a consumer draining everything still sees all frames
        while got < 80:
            assert time.time() - t0 < 20
            peak = max(peak, ld.pending_bytes())
            for i in range(10):
                got += len(ld.take(f"c{i}", 2))
            time.sleep(0.002)
        assert peak <= cap
    finally:
        ld.close()
