"""Streaming long clips (stage.decode.cache with stream_mb, stage.decode.loader stream jobs): the clip is never held
whole, the right frame is drawn, a jump seeks, the end wraps. GL is faked: no window, no driver."""
import ctypes
import itertools
import sys
import time
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from stage.decode import cache as cc  # noqa: E402
from stage.decode.hap import dxt_size  # noqa: E402
from stage.decode.loader import LoopLoader  # noqa: E402

W = H = 64
FB = dxt_size(W, H, "hap")                    # 2048 bytes a frame


class FakeGL:
    """Just enough of PyOpenGL for the cache: texture ids, no errors, and what was written into each layer."""

    def __init__(self):
        self.ids = itertools.count(1)
        self.layers = {}                       # (tid, layer) -> frame index written there
        self.bound = 0
        self.alloc = {}                        # tid -> layers allocated

    def __getattr__(self, name):
        if name.startswith("GL_"):
            return hash(name) & 0xFFFF
        return lambda *a, **k: 0

    def glGenTextures(self, n):
        return next(self.ids)

    def glBindTexture(self, target, tid):
        self.bound = tid

    def glTexStorage3D(self, target, levels, fmt, w, h, depth):
        self.alloc[self.bound] = depth

    def glGetError(self):
        return 0

    def glGetIntegerv(self, what):
        return 0

    def sub(self, target, level, x, y, layer, w, h, depth, fmt, size, ptr):
        assert 0 <= layer < self.alloc[self.bound], "wrote past the ring"
        self.layers[(self.bound, layer)] = int.from_bytes(ctypes.string_at(ptr.value, 4), "little")


class Reader:
    """A fake Hap reader: frame i is FB bytes starting with i. Counts frames it has handed out."""
    width, height, fps, texture_format = W, H, Fraction(30), "hap"
    produced = 0

    def __init__(self, n):
        self.frames = n

    def iter_frames(self, start=0):
        for i in range(start, self.frames):
            Reader.produced += 1
            yield i.to_bytes(4, "little") + bytes(FB - 4)

    def close(self):
        pass


@pytest.fixture
def fake_gl(monkeypatch):
    g = FakeGL()
    monkeypatch.setattr(cc, "gl", g)
    monkeypatch.setattr(cc, "_raw_subimage3d", g.sub)
    monkeypatch.setattr(cc, "_raw_teximage3d", lambda *a, **k: None)
    Reader.produced = 0
    return g


def make(fake_gl, frames=3000, ring=40, pending_frames=16):
    loader = LoopLoader(max_workers=1, opener=lambda path, **kw: Reader(frames),
                        max_pending_bytes=FB * pending_frames, max_total_pending_bytes=FB * 64)
    cache = cc.ClipCache(None, loader, vram_budget_mb=64, warm_up=False, stream_mb=FB * ring / 2 ** 20,
                         upload_bytes_per_service=FB * 8)
    cache.want("film", "film.mov")
    cache.pin(["film"])
    return loader, cache


def until(cache, cond, tries=400):
    for _ in range(tries):
        cache.service()
        if cond():
            return True
        time.sleep(0.002)
    return False


def shown(fake_gl, h, frame):
    return fake_gl.layers.get((h.glo, h.layer_for(frame)))


def held_frames(loader, cache):
    st = cache.stream_stats("film")
    return loader.pending_bytes() // FB + (st["resident"] if st else 0)


def test_a_big_clip_streams_through_a_ring_and_never_holds_the_whole_clip(fake_gl):
    loader, cache = make(fake_gl, frames=3000, ring=40, pending_frames=16)
    try:
        assert until(cache, lambda: cache.get("film") is not None)
        h = cache.get("film")
        st = cache.stream_stats("film")
        assert h.streaming and st["ring"] == 40 and h.frames == 3000 and h.frames_ready == 3000
        assert fake_gl.alloc[h.glo] == 40                       # the texture array is the ring, not 3000 layers
        most = 0
        for f in range(0, 400):                                 # play 400 frames, one per service
            assert until(cache, lambda: shown(fake_gl, h, f) == f), f"frame {f} never arrived"
            most = max(most, held_frames(loader, cache))
        assert most <= 40 + 16 + 1                              # ring plus the loader's per-job cap
        assert Reader.produced < 400 + 40 + 16 + 8              # it read ahead only a little, never the whole clip
        assert cache.stats()["bytes"] == 40 * FB
    finally:
        loader.close()


def test_a_jump_seeks_and_the_end_wraps_to_the_start(fake_gl):
    loader, cache = make(fake_gl, frames=500, ring=24, pending_frames=8)
    try:
        assert until(cache, lambda: cache.get("film") is not None)
        h = cache.get("film")
        assert until(cache, lambda: shown(fake_gl, h, 5) == 5)
        h.layer_for(420)                                         # a jump far ahead
        assert until(cache, lambda: shown(fake_gl, h, 420) == 420)
        assert cache.stream_stats("film")["seeks"] == 1
        for f in itertools.chain(range(421, 500), range(0, 10)):   # through the end and round
            assert until(cache, lambda: shown(fake_gl, h, f) == f), f"frame {f} never arrived"
        assert cache.stream_stats("film")["seeks"] == 1          # wrapping is not a seek
    finally:
        loader.close()


def test_a_frame_not_yet_there_shows_the_nearest_earlier_one_and_peek_says_none(fake_gl):
    loader, cache = make(fake_gl, frames=500, ring=24, pending_frames=8)
    try:
        assert until(cache, lambda: cache.get("film") is not None and shown(fake_gl, cache.get("film"), 3) == 3)
        h = cache.get("film")
        assert h.layer_for(200, peek=True) is None
        assert fake_gl.layers[(h.glo, h.layer_for(200))] < 200    # something already decoded, never garbage
    finally:
        loader.close()


def test_without_stream_mb_a_big_clip_is_refused_as_before(fake_gl):
    loader = LoopLoader(max_workers=1, opener=lambda path, **kw: Reader(3000))
    cache = cc.ClipCache(None, loader, vram_budget_mb=1, warm_up=False)
    try:
        cache.want("film", "film.mov")
        assert until(cache, lambda: (cache.status("film").state == "failed"))
        assert "more than the whole budget" in cache.status("film").error
    finally:
        loader.close()


def test_a_small_clip_still_loads_whole_with_streaming_on(fake_gl):
    loader = LoopLoader(max_workers=1, opener=lambda path, **kw: Reader(20))
    cache = cc.ClipCache(None, loader, vram_budget_mb=64, warm_up=False, stream_mb=1)
    try:
        cache.want("loop", "loop.mov")
        assert until(cache, lambda: cache.status("loop").state == "ready")
        h = cache.get("loop")
        assert not h.streaming and h.frames_ready == 20 and h.layer_for(7) == 7
    finally:
        loader.close()


def test_the_real_hap_reader_starts_at_a_frame(tmp_path):
    import numpy as np
    from loopkit.encode import LoopWriter, find_ffmpeg
    from stage.decode.hap import open_hap
    info = find_ffmpeg()
    if not info.path or not info.hap:
        pytest.skip("no ffmpeg with a HAP encoder")
    path = tmp_path / "c.mov"
    with LoopWriter(info.path, path, (32, 16), 24, "hap", 60) as wr:
        for i in range(60):
            wr.write(np.full((16, 32, 3), (i * 4) % 256, np.uint8))
    r = open_hap(path)
    every = list(r.iter_frames())
    assert len(every) == 60
    tail = list(r.iter_frames(start=40))
    assert tail == every[40:]
    assert list(r.iter_frames(start=60)) == []
