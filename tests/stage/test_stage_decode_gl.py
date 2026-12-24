"""stage.decode.cache: needs an OpenGL context (standalone moderngl). Skipped cleanly when none can be made."""
import logging
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path

import moderngl
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage.decode import cache as cache_mod  # noqa: E402
from stage.decode.cache import FORMAT_ID, SAMPLE_GLSL, ClipCache  # noqa: E402
from stage.decode.loader import LoopLoader  # noqa: E402
from test_stage_decode import FF, FakeReader, H, NF, W, make_clip, mae, source_frame  # noqa: E402

pytestmark = pytest.mark.skipif(not FF.hap, reason="no ffmpeg with a hap encoder")

MB = 2 ** 20
FRAME_BYTES = (W // 4) * (H // 4) * 8     # hap (DXT1) frame at 64x32
CLIP_BYTES = FRAME_BYTES * NF

VS = """#version 330
in vec2 pos; out vec2 uv;
void main(){ uv = vec2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5); gl_Position = vec4(pos, 0.0, 1.0); }"""
FS = """#version 330
uniform sampler2DArray tex; uniform float frame; uniform int fmt;
in vec2 uv; out vec4 o;
""" + SAMPLE_GLSL + """
void main(){ o = stage_sample(tex, uv, frame, fmt); }"""


@pytest.fixture(scope="module")
def ctx():
    try:
        c = moderngl.create_standalone_context(require=330)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no OpenGL context: {e}")
    print("GL_RENDERER:", c.info["GL_RENDERER"])
    yield c
    c.release()


@pytest.fixture(scope="module")
def draw(ctx):
    prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
    vao = ctx.vertex_array(prog, [(ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes()), "2f", "pos")])
    fbo = ctx.framebuffer([ctx.renderbuffer((W, H), 4)])

    def render(handle, frame):
        fbo.use()
        fbo.clear(0, 0, 0, 1)
        handle.bind(0)
        prog["tex"].value = 0
        prog["frame"].value = float(frame)
        prog["fmt"].value = handle.format_id
        vao.render(moderngl.TRIANGLE_STRIP)
        return np.frombuffer(fbo.read(components=3), np.uint8).reshape(H, W, 3)[::-1]
    return render


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    d = tmp_path_factory.mktemp("glclips")
    out = {c: make_clip(d / f"{c}.mov", c) for c in ("hap", "hap_q", "hap_alpha")}
    out["long"] = make_clip(d / "long.mov", "hap", frames=40)
    return out


@pytest.fixture
def loader():
    ld = LoopLoader(max_workers=2)
    yield ld
    ld.close()


def pump(cache, cond, timeout=20, per=None):
    t0 = time.time()
    while not cond():
        cache.service()
        assert time.time() - t0 < timeout, f"timeout: {cache.stats()}"
        time.sleep(0.002)


def complete(cache, *ids):
    pump(cache, lambda: all((s := cache.status(i)) and s.state in ("ready", "failed") for i in ids))


@pytest.mark.parametrize("codec", ["hap", "hap_alpha", "hap_q"])
def test_frames_render_like_the_source(ctx, loader, draw, media, codec):
    c = ClipCache(ctx, loader)
    c.want("a", media[codec])
    assert c.get("a") is None
    complete(c, "a")
    h = c.get("a")
    assert (h.frames, h.frames_ready, h.width, h.height, h.format) == (NF, NF, W, H, codec)
    for i in (0, 2, NF - 1):
        img = draw(h, i)
        err = mae(img, source_frame(i))
        assert err < 7, (codec, i, err)
        assert mae(img, source_frame((i + 2) % NF)) > 2.5 * max(err, 1)
    # orientation: uv (0,0) is the picture's top-left
    img = draw(h, 1)
    top_left, bottom_left = source_frame(1)[0, 0].astype(int), source_frame(1)[-1, 0].astype(int)
    assert np.abs(img[0, 0].astype(int) - top_left).max() < 14
    assert np.abs(img[-1, 0].astype(int) - bottom_left).max() < 14
    c.release()


def test_want_is_idempotent(ctx, loader, media):
    c = ClipCache(ctx, loader)
    for _ in range(30):
        c.want("a", media["hap"])
    assert c.stats()["loading"] == 1
    complete(c, "a")
    for _ in range(5):
        c.want("a", media["hap"])
    assert c.stats()["clips"] == 1 and c.stats()["bytes"] == CLIP_BYTES
    c.release()


def test_partial_availability(ctx, loader, draw, media):
    c = ClipCache(ctx, loader, uploads_per_frame=1)
    c.want("a", media["long"])
    seen, prev = [], 0
    t0 = time.time()
    while True:
        c.service()
        h = c.get("a")
        if h is not None:
            assert h.frames_ready - prev <= 1
            prev = h.frames_ready
            seen.append(prev)
            frame = min(3, h.frames_ready - 1)             # the caller clamps to what is uploaded
            assert mae(draw(h, frame), source_frame(frame % NF)) < 7
            if h.frames_ready == h.frames:
                break
        assert time.time() - t0 < 20
    assert seen[0] == 1 and h.frames == 40
    assert any(0 < s < 40 for s in seen) and sorted(seen) == seen
    assert c.status("a").state == "ready"
    c.release()


def test_service_does_nothing_cheaply_and_never_blocks(ctx, loader, media):
    c = ClipCache(ctx, loader)
    c.want("a", media["hap"])
    complete(c, "a")
    t0 = time.perf_counter()
    for _ in range(200):
        c.service()
    assert time.perf_counter() - t0 < 0.02
    # with a clip really stuck loading (its reader blocks), service() still returns at once
    gate = threading.Event()

    class Blocked(FakeReader):
        def iter_frames(self):
            gate.wait(10)
            yield from super().iter_frames()
    ld2 = LoopLoader(opener=lambda p: Blocked(5))
    c2 = ClipCache(ctx, ld2)
    c2.want("z", "nowhere")
    t0 = time.perf_counter()
    for _ in range(200):
        c2.service()
    assert time.perf_counter() - t0 < 0.5
    assert c2.status("z").state == "loading"
    gate.set()
    ld2.close()
    c.release()


def test_lru_eviction_order(ctx, loader, media):
    c = ClipCache(ctx, loader, vram_budget_mb=2.5 * CLIP_BYTES / MB)
    for cid in "abc"[:2]:
        c.want(cid, media["hap"])
    complete(c, "a", "b")
    c.get("b")
    c.get("a")                                             # b is now the least recently used
    c.want("c", media["hap"])
    complete(c, "c")
    assert c.get("b") is None and c.status("b") is None
    assert c.get("a") is not None and c.get("c") is not None
    s = c.stats()
    assert s["evictions"] == 1 and s["clips"] == 2 and s["bytes"] == 2 * CLIP_BYTES <= s["budget"]
    c.release()
    assert c.stats()["bytes"] == 0 and c.stats()["clips"] == 0


def test_pinned_clips_survive_and_budget_failure_is_a_state(ctx, loader, media):
    c = ClipCache(ctx, loader, vram_budget_mb=2.5 * CLIP_BYTES / MB)
    c.want("a", media["hap"])
    c.want("b", media["hap"])
    complete(c, "a", "b")
    c.pin(["a", "b"])
    c.want("c", media["hap"])
    complete(c, "c")
    st = c.status("c")
    assert st.state == "failed" and "pinned" in st.error and c.get("c") is None
    assert c.get("a") and c.get("b") and c.stats()["evictions"] == 0
    c.want("c", media["hap"])                              # still failed, no retry storm
    assert c.status("c").state == "failed"
    c.pin(["a"])
    c.drop("c")
    c.want("c", media["hap"])
    complete(c, "c")
    assert c.status("c").state == "ready" and c.get("a") and c.get("b") is None
    assert c.stats()["evictions"] == 1
    c.release()


def test_clip_larger_than_budget_fails_cleanly(ctx, loader, media):
    c = ClipCache(ctx, loader, vram_budget_mb=0.5 * CLIP_BYTES / MB)
    c.want("a", media["hap"])
    complete(c, "a")
    st = c.status("a")
    assert st.state == "failed" and ("budget" in st.error or "limit" in st.error)
    assert c.stats()["bytes"] == 0 and c.get("a") is None
    c.release()


def test_failed_file_is_a_state_not_an_exception(ctx, loader, tmp_path):
    c = ClipCache(ctx, loader)
    (tmp_path / "bad.mov").write_bytes(b"garbage" * 20)
    c.want("bad", tmp_path / "bad.mov")
    c.want("gone", tmp_path / "gone.mov")
    complete(c, "bad", "gone")
    for cid in ("bad", "gone"):
        assert c.status(cid).state == "failed" and c.status(cid).error and c.get(cid) is None
    assert c.stats()["failed"] == 2
    c.release()


def test_uploads_per_frame_is_respected(ctx, loader, media):
    c = ClipCache(ctx, loader, uploads_per_frame=2)
    c.want("a", media["long"])
    c.want("b", media["long"])
    last, t0 = 0, time.time()
    while c.status("a").state != "ready" or c.status("b").state != "ready":
        c.service()
        total = sum(c.status(i).frames_ready for i in "ab")
        assert total - last <= 2
        last = total
        assert time.time() - t0 < 20
    c.release()


def test_gl_state_is_saved_and_restored(ctx, loader, media):
    from OpenGL import GL as gl
    dummy = gl.glGenTextures(1)
    gl.glActiveTexture(gl.GL_TEXTURE0 + 5)
    gl.glBindTexture(gl.GL_TEXTURE_2D_ARRAY, dummy)
    c = ClipCache(ctx, loader)
    c.want("a", media["hap"])
    t0 = time.time()
    while c.status("a").state != "ready":
        c.service()
        assert int(gl.glGetIntegerv(gl.GL_ACTIVE_TEXTURE)) == gl.GL_TEXTURE0 + 5
        assert int(gl.glGetIntegerv(gl.GL_TEXTURE_BINDING_2D_ARRAY)) == int(dummy)
        assert int(gl.glGetIntegerv(gl.GL_PIXEL_UNPACK_BUFFER_BINDING)) == 0
        assert time.time() - t0 < 20
    gl.glActiveTexture(gl.GL_TEXTURE0)
    c.release()
    gl.glDeleteTextures(1, [dummy])


def test_gl_state_restores_a_bound_pixel_unpack_buffer(ctx, loader, media):
    from OpenGL import GL as gl
    buf = int(gl.glGenBuffers(1))
    gl.glBindBuffer(gl.GL_PIXEL_UNPACK_BUFFER, buf)
    gl.glBufferData(gl.GL_PIXEL_UNPACK_BUFFER, 4096, None, gl.GL_STREAM_DRAW)
    c = ClipCache(ctx, loader)
    c.want("a", media["hap"])
    t0 = time.time()
    while c.status("a").state != "ready":
        c.service()
        assert int(gl.glGetIntegerv(gl.GL_PIXEL_UNPACK_BUFFER_BINDING)) == buf
        assert time.time() - t0 < 20
    gl.glBindBuffer(gl.GL_PIXEL_UNPACK_BUFFER, 0)
    c.release()
    gl.glDeleteBuffers(1, [buf])


def test_release_frees_textures(ctx, loader, media):
    from OpenGL import GL as gl
    c = ClipCache(ctx, loader)
    c.want("a", media["hap"])
    complete(c, "a")
    glo = c.get("a").glo
    assert gl.glIsTexture(glo)
    c.release()
    assert not gl.glIsTexture(glo)
    assert c.get("a") is None and c.stats()["clips"] == 0


def test_sample_glsl_interface_text():
    assert "vec4 stage_sample(sampler2DArray tex, vec2 uv, float frame, int format)" in cache_mod.SAMPLE_GLSL
    assert FORMAT_ID == {"hap": 0, "hap_alpha": 1, "hap_q": 2}


# ---------------------------------------------------------------------------------- failures are retried
class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def failing_opener(ok_after=None, message="file ended early"):
    """An opener that raises ValueError until it has been called `ok_after` times, then yields a good tiny clip."""
    calls = []

    def opener(path, max_total_bytes=None):
        calls.append(path)
        if ok_after is None or len(calls) <= ok_after:
            raise ValueError(message)
        return FakeReader(5)
    opener.calls = calls
    return opener


def test_failed_clip_is_retried_after_a_growing_cooldown_capped_at_30s(ctx):
    clk = Clock()
    ld = LoopLoader(opener=failing_opener())
    c = ClipCache(ctx, ld, clock=clk)
    try:
        c.want("a", "p")
        complete(c, "a")
        gaps, t_fail = [], clk.t
        for expected_retries in range(1, 8):
            st = c.status("a")
            assert st.state == "failed" and "file ended early" in st.error
            assert st.retries == expected_retries - 1
            gap = st.next_retry - clk.t
            gaps.append(gap)
            clk.t = st.next_retry - 0.01
            c.want("a", "p")
            assert c.status("a").state == "failed" and c.status("a").retries == expected_retries - 1
            clk.t = st.next_retry
            c.want("a", "p")
            assert c.status("a").state == "loading" and c.status("a").retries == expected_retries
            complete(c, "a")
        assert gaps == [2, 4, 8, 16, 30, 30, 30]
        assert c.stats()["retries"] == 7
    finally:
        c.release()
        ld.close()


def test_a_transient_failure_recovers_on_retry(ctx):
    clk = Clock()
    ld = LoopLoader(opener=failing_opener(ok_after=1))
    c = ClipCache(ctx, ld, clock=clk)
    try:
        c.want("a", "p")
        complete(c, "a")
        assert c.status("a").state == "failed"
        clk.t += 2
        c.want("a", "p")
        complete(c, "a")
        st = c.status("a")
        assert st.state == "ready" and st.error is None and st.retries == 1 and st.next_retry is None
        assert c.get("a") is not None
    finally:
        c.release()
        ld.close()


def test_failures_are_logged_at_most_once_a_minute(ctx, caplog):
    clk = Clock()
    ld = LoopLoader(opener=failing_opener())
    c = ClipCache(ctx, ld, clock=clk)
    try:
        with caplog.at_level(logging.DEBUG, logger="stage.decode.cache"):
            c.want("a", "p")
            for _ in range(130):                       # ten simulated minutes in 5 s steps
                complete(c, "a")
                clk.t += 5
                c.want("a", "p")
        shown = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert 1 <= len(shown) <= 11, len(shown)
    finally:
        c.release()
        ld.close()


def _pinned_budget_failure(ctx, loader, media):
    clk = Clock()
    c = ClipCache(ctx, loader, vram_budget_mb=2.5 * CLIP_BYTES / MB, clock=clk)
    c.want("a", media["hap"])
    c.want("b", media["hap"])
    complete(c, "a", "b")
    c.pin(["a", "b"])
    c.want("c", media["hap"])
    complete(c, "c")
    assert c.status("c").state == "failed" and "pinned" in c.status("c").error
    return c, clk


def test_budget_failure_retries_at_once_when_the_pinned_set_shrinks(ctx, loader, media):
    c, clk = _pinned_budget_failure(ctx, loader, media)
    c.pin(["a", "b"])                                  # same set: nothing changes
    assert c.status("c").state == "failed"
    c.pin(["a"])                                       # no clock advance, no want()
    assert c.status("c").state == "loading"
    complete(c, "c")
    assert c.status("c").state == "ready" and c.get("a") and c.get("b") is None
    c.release()


def test_budget_failure_retries_at_once_when_a_clip_is_dropped(ctx, loader, media):
    c, clk = _pinned_budget_failure(ctx, loader, media)
    c.drop("a")
    assert c.status("c").state == "loading"
    complete(c, "c")
    assert c.status("c").state == "ready"
    c.release()


def test_budget_failure_retries_at_once_when_a_clip_is_evicted(ctx, loader, media):
    c, clk = _pinned_budget_failure(ctx, loader, media)
    seen = []
    real = c._room_freed
    c._room_freed = lambda: (seen.append(1), real())[1]
    c.pin(["a"])                                       # c retries and evicts b to make room
    complete(c, "c")
    assert c.stats()["evictions"] == 1 and seen
    c.release()


def test_other_failures_do_not_retry_on_room_freed(ctx, loader, media, tmp_path):
    clk = Clock()
    c = ClipCache(ctx, loader, clock=clk)
    (tmp_path / "bad.mov").write_bytes(b"garbage" * 20)
    c.want("bad", tmp_path / "bad.mov")
    complete(c, "bad")
    c.pin(["x"])
    c.pin([])
    c.drop("nothing")
    assert c.status("bad").state == "failed" and c.status("bad").retries == 0
    c.release()


def test_forget_failed_makes_the_next_want_retry_at_once(ctx):
    clk = Clock()
    ld = LoopLoader(opener=failing_opener())
    c = ClipCache(ctx, ld, clock=clk)
    try:
        c.want("a", "p")
        c.want("b", "p")
        complete(c, "a", "b")
        c.want("a", "p")
        assert c.status("a").state == "failed"         # cooling down
        c.forget_failed()
        c.want("a", "p")
        assert c.status("a").state == "loading" and c.status("a").retries == 1
        assert c.status("b").state == "failed"         # b is retried only when something wants it
        c.want("b", "p")
        assert c.status("b").state == "loading"
    finally:
        c.release()
        ld.close()


def test_stats_has_the_documented_keys(ctx, loader, media):
    c = ClipCache(ctx, loader)
    c.want("a", media["hap"])
    complete(c, "a")
    s = c.stats()
    assert {"clips", "loading", "failed", "bytes", "budget", "ram_bytes", "evictions", "retries"} <= set(s)
    assert s["clips"] == 1 and s["failed"] == 0 and s["bytes"] == CLIP_BYTES and s["ram_bytes"] == 0
    c.release()


def test_status_carries_the_loader_warning(ctx, monkeypatch):
    class R(FakeReader):
        warning = "file declares 9 frames but contains 5, using 5"
    ld = LoopLoader(opener=lambda p: R(5))
    c = ClipCache(ctx, ld)
    c.want("a", "p")
    complete(c, "a")
    st = c.status("a")
    assert st.state == "ready" and st.warning == R.warning
    c.release()
    ld.close()


# --------------------------------------------------------------------- service is exception safe
def _gl_state():
    from OpenGL import GL as gl
    return (int(gl.glGetIntegerv(gl.GL_ACTIVE_TEXTURE)), int(gl.glGetIntegerv(gl.GL_TEXTURE_BINDING_2D_ARRAY)),
            int(gl.glGetIntegerv(gl.GL_PIXEL_UNPACK_BUFFER_BINDING)))


def test_a_raising_upload_fails_that_clip_and_never_escapes_service(ctx, media, monkeypatch):
    from OpenGL import GL as gl
    dummy = gl.glGenTextures(1)
    gl.glActiveTexture(gl.GL_TEXTURE0 + 5)
    gl.glBindTexture(gl.GL_TEXTURE_2D_ARRAY, dummy)
    before = _gl_state()
    clk = Clock()
    ld = LoopLoader(max_workers=2)
    c = ClipCache(ctx, ld, clock=clk)
    try:
        def boom(*a, **k):
            raise RuntimeError("driver exploded")
        monkeypatch.setattr(cache_mod, "_raw_subimage3d", boom)
        c.want("a", media["hap"])
        t0 = time.time()
        while c.status("a").state == "loading":
            c.service()                                # must not raise
            assert _gl_state() == before
            assert time.time() - t0 < 20
        st = c.status("a")
        assert st.state == "failed" and "driver exploded" in st.error and st.next_retry == clk.t + 2
        monkeypatch.undo()
        clk.t += 2
        c.want("a", media["hap"])
        complete(c, "a")
        assert c.status("a").state == "ready" and c.status("a").retries == 1
        assert _gl_state() == before
    finally:
        gl.glActiveTexture(gl.GL_TEXTURE0)
        c.release()
        ld.close()
        gl.glDeleteTextures(1, [dummy])


class FlakyLoader(LoopLoader):
    """take() and poll() raise for the clip ids in `broken`."""
    broken = ()

    def take(self, clip_id, *a, **k):
        if clip_id in self.broken:
            raise OSError("take exploded")
        return super().take(clip_id, *a, **k)

    def poll(self, clip_id):
        if clip_id == "polled":
            raise OSError("poll exploded")
        return super().poll(clip_id)


def test_a_raising_loader_call_fails_only_that_clip_and_restores_gl_state(ctx, media):
    from OpenGL import GL as gl
    dummy = gl.glGenTextures(1)
    gl.glActiveTexture(gl.GL_TEXTURE0 + 3)
    gl.glBindTexture(gl.GL_TEXTURE_2D_ARRAY, dummy)
    before = _gl_state()
    ld = FlakyLoader(max_workers=2)
    ld.broken = ("bad",)
    c = ClipCache(ctx, ld, clock=Clock())
    try:
        for cid in ("bad", "polled", "good"):
            c.want(cid, media["hap"])
        t0 = time.time()
        while c.status("good").state != "ready":
            c.service()
            assert _gl_state() == before
            assert time.time() - t0 < 20
        assert c.status("bad").state == "failed" and "take exploded" in c.status("bad").error
        assert c.status("polled").state == "failed" and "poll exploded" in c.status("polled").error
    finally:
        gl.glActiveTexture(gl.GL_TEXTURE0)
        c.release()
        ld.close()
        gl.glDeleteTextures(1, [dummy])


# ------------------------------------------------------------------------------ byte upload budget
def test_default_byte_budget_is_2_mb(ctx, loader):
    c = ClipCache(ctx, loader)
    assert c.upload_bytes_per_service == 2 * MB and c.uploads_per_frame is None


def test_service_never_uploads_more_than_the_byte_budget_plus_one_frame(ctx, loader, media):
    budget = 3 * FRAME_BYTES + 100                     # 3.1 frames
    c = ClipCache(ctx, loader, upload_bytes_per_service=budget)
    c.want("a", media["long"])
    c.want("b", media["long"])
    last, t0, uploads = 0, time.time(), []
    while c.status("a").state != "ready" or c.status("b").state != "ready":
        c.service()
        total = sum(c.status(i).frames_ready for i in "ab") * FRAME_BYTES
        uploads.append(total - last)
        assert total - last <= budget + FRAME_BYTES
        last = total
        assert time.time() - t0 < 20
        time.sleep(0.001)
    assert max(uploads) > FRAME_BYTES                  # the budget is bytes, not a one frame trickle
    c.release()


def test_a_tiny_byte_budget_still_makes_progress(ctx, loader, media):
    c = ClipCache(ctx, loader, upload_bytes_per_service=1)
    c.want("a", media["long"])
    last, t0 = 0, time.time()
    while c.status("a").state != "ready":
        c.service()
        got = c.status("a").frames_ready
        assert got - last <= 1
        last = got
        assert time.time() - t0 < 20
    c.release()


def test_uploads_per_frame_still_caps_frames_below_the_byte_budget(ctx, loader, media):
    c = ClipCache(ctx, loader, uploads_per_frame=2, upload_bytes_per_service=10 * MB)
    c.want("a", media["long"])
    last, t0 = 0, time.time()
    while c.status("a").state != "ready":
        c.service()
        got = c.status("a").frames_ready
        assert got - last <= 2
        last = got
        assert time.time() - t0 < 20
    c.release()


# ----------------------------------------------------------------- first frame and worst case latency
def _wait(cond, timeout=10):
    t0 = time.time()
    while not cond():
        assert time.time() - t0 < timeout
        time.sleep(0.002)


def _wait_decoded(loader, cid, n, timeout=20):
    t0 = time.time()
    while loader.poll(cid) is None or loader.poll(cid).frames_decoded < n:
        assert time.time() - t0 < timeout
        time.sleep(0.002)


def test_first_service_of_a_new_clip_uploads_exactly_one_frame(ctx, loader, media):
    c = ClipCache(ctx, loader, upload_bytes_per_service=10 * FRAME_BYTES)
    c.want("a", media["long"])
    _wait_decoded(loader, "a", 20)
    c.service()
    assert c.status("a").frames_ready == 1 and c.get("a") is not None       # drawable at once
    c.service()
    assert c.status("a").frames_ready > 1                                    # then the byte budget applies
    complete(c, "a")
    c.release()


def test_short_file_clip_completes_at_the_true_count(ctx):
    ld = LoopLoader(opener=lambda p: FakeReader(10, extra=3))
    c = ClipCache(ctx, ld)
    try:
        c.want("a", "p")
        complete(c, "a")
        st, h = c.status("a"), c.get("a")
        assert st.state == "ready" and h.frames == 7 and h.frames_ready == 7 and h.complete
        assert st.frames == 7 and "10" in st.warning and "7" in st.warning
    finally:
        c.release()
        ld.close()


class _BigReader:
    """A 1280x720, 192 frame Hap clip of zeros (88 MB in VRAM) without touching a file."""
    width, height, fps, texture_format, frames = 1280, 720, Fraction(30), "hap", 192

    def __init__(self):
        self.blob = bytes((1280 // 4) * (720 // 4) * 8)

    def iter_frames(self):
        for _ in range(self.frames):
            yield self.blob

    def close(self):
        pass


def test_service_stays_cheap_for_a_720p_clip_start(ctx):
    """Generous bound: a 50 ms service() (allocation plus upload in one call) must fail this."""
    ld = LoopLoader(max_workers=2, opener=lambda p: _BigReader())
    c = ClipCache(ctx, ld)
    try:
        for i in range(3):
            c.want(f"c{i}", "p")
        costs, t0 = [], time.time()
        while any(c.status(f"c{i}").state == "loading" for i in range(3)):
            t = time.perf_counter()
            c.service()
            costs.append((time.perf_counter() - t) * 1000)
            assert time.time() - t0 < 30
            time.sleep(0.004)
        ctx.finish()
        assert max(costs) < 40, sorted(costs)[-5:]
        assert sum(costs) / len(costs) < 8, sum(costs) / len(costs)
    finally:
        c.release()
        ld.close()


def test_construction_warms_up_the_driver_and_leaves_gl_state_alone(ctx, loader):
    from OpenGL import GL as gl
    dummy = gl.glGenTextures(1)
    gl.glActiveTexture(gl.GL_TEXTURE0 + 2)
    gl.glBindTexture(gl.GL_TEXTURE_2D_ARRAY, dummy)
    before = _gl_state()
    calls = []
    real = cache_mod.ClipCache._warm_up
    cache_mod.ClipCache._warm_up = lambda self: (calls.append(1), real(self))[1]
    try:
        ClipCache(ctx, loader)
        ClipCache(ctx, loader, warm_up=False)
    finally:
        cache_mod.ClipCache._warm_up = real
        assert _gl_state() == before
        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glDeleteTextures(1, [dummy])
    assert len(calls) == 1


# ------------------------------------------------------------------ second review: cache findings
def _until(c, cond, timeout=20):
    t0 = time.time()
    while not cond():
        c.service()
        assert time.time() - t0 < timeout, c.stats()
        time.sleep(0.002)


def test_upload_works_with_a_pixel_unpack_buffer_left_bound(ctx, loader, media):   # H1
    from OpenGL import GL as gl
    buf = int(gl.glGenBuffers(1))
    c = ClipCache(ctx, loader)
    try:
        c.want("a", media["long"])
        _until(c, lambda: c.status("a").frames_ready >= 1)
        gl.glBindBuffer(gl.GL_PIXEL_UNPACK_BUFFER, buf)      # what a monitor readback leaves behind
        gl.glBufferData(gl.GL_PIXEL_UNPACK_BUFFER, 4096, None, gl.GL_STREAM_DRAW)
        _until(c, lambda: c.status("a").state in ("ready", "failed"))
        assert c.status("a").state == "ready", c.status("a")
        assert int(gl.glGetIntegerv(gl.GL_PIXEL_UNPACK_BUFFER_BINDING)) == buf
    finally:
        gl.glBindBuffer(gl.GL_PIXEL_UNPACK_BUFFER, 0)
        c.release()
        gl.glDeleteBuffers(1, [buf])


def test_a_stale_gl_error_from_someone_else_does_not_fail_a_clip(ctx, loader, media):   # H1
    from OpenGL import GL as gl
    from stage import gpu_wait
    enable = gpu_wait.LOAD(gpu_wait.library_name()).glEnable
    c = ClipCache(ctx, loader)
    try:
        c.want("a", media["long"])
        t0 = time.time()
        while c.status("a").state == "loading":
            enable(0xDEADBEEF)                               # leaves GL_INVALID_ENUM set (past PyOpenGL, whose own check may be on when another test came first)
            c.service()
            assert time.time() - t0 < 20
        assert c.status("a").state == "ready", c.status("a")
    finally:
        while gl.glGetError():
            pass
        c.release()


def test_service_cannot_hang_when_glgeterror_never_clears(ctx, loader, media, monkeypatch):   # H2
    c = ClipCache(ctx, loader, clock=Clock())
    c.want("a", media["hap"])
    _wait_decoded(loader, "a", NF)
    monkeypatch.setattr(cache_mod.gl, "glGetError", lambda: 0x507)      # GL_CONTEXT_LOST forever
    done = threading.Event()

    def run():
        try:
            c.service()
        except Exception:  # noqa: BLE001
            pass
        done.set()
    threading.Thread(target=run, daemon=True).start()
    assert done.wait(5), "service() spun on glGetError"
    monkeypatch.undo()
    c.release()


def test_nothing_is_evicted_when_the_incoming_clip_cannot_fit_anyway(ctx, loader, media, tmp_path):   # H3
    mid = make_clip(tmp_path / "mid.mov", "hap", frames=3 * NF)       # 3 clips worth
    c = ClipCache(ctx, loader, vram_budget_mb=3.5 * CLIP_BYTES / MB)
    for cid in ("a", "b1", "b2"):
        c.want(cid, media["hap"])
    complete(c, "a", "b1", "b2")
    c.pin(["a"])
    c.want("c", mid)                                         # 1 pinned + 3 > 3.5, whatever is evicted
    complete(c, "c")
    assert c.status("c").state == "failed" and "pinned" in c.status("c").error
    assert c.stats()["evictions"] == 0 and c.get("b1") and c.get("b2") and c.get("a")
    c.release()


def test_budget_failure_is_not_retried_by_events_that_cannot_make_it_fit(ctx, loader, media, tmp_path):   # H3
    mid = make_clip(tmp_path / "mid.mov", "hap", frames=3 * NF)
    c = ClipCache(ctx, loader, vram_budget_mb=3.5 * CLIP_BYTES / MB, clock=Clock())
    for cid in ("a", "b"):
        c.want(cid, media["hap"])
    complete(c, "a", "b")
    c.pin(["a", "b"])
    c.want("c", mid)
    complete(c, "c")
    c.pin(["a", "b", "zzz"])
    c.drop("zzz")
    c.pin(["a", "b"])
    assert c.status("c").state == "failed" and c.status("c").retries == 0
    c.pin(["a"])                                             # 1 pinned + 3 still does not fit in 3.5
    assert c.status("c").state == "failed" and c.status("c").retries == 0
    c.pin([])                                                # 3 fits in 3.5: retry at once
    assert c.status("c").state == "loading"
    c.release()


def test_idx_beyond_the_declared_frames_fails_the_clip_clearly(ctx, media):   # L2
    class Extra(LoopLoader):
        def take(self, clip_id, *a, **k):
            got = super().take(clip_id, *a, **k)
            if got and got[-1][0] == NF - 1:
                got.append((NF, got[-1][1]))
            return got
    ld = Extra(max_workers=1)
    c = ClipCache(ctx, ld, clock=Clock())
    try:
        c.want("a", media["hap"])
        t0 = time.time()
        while c.status("a").state == "loading":
            c.service()
            assert time.time() - t0 < 20
        st = c.status("a")
        assert st.state == "failed" and "unexpected frame" in st.error, st
    finally:
        c.release()
        ld.close()


def test_a_texture_created_before_a_failed_allocation_is_deleted(ctx, loader, media, monkeypatch):   # L2
    from OpenGL import GL as gl
    made = []
    real_gen = gl.glGenTextures

    def gen(n):
        r = real_gen(n)
        made.append(int(r))
        return r
    monkeypatch.setattr(cache_mod.gl, "glGenTextures", gen)

    def boom(*a):
        raise RuntimeError("param failed")
    monkeypatch.setattr(cache_mod.gl, "glTexParameteri", boom)
    c = ClipCache(ctx, loader, clock=Clock())
    c.want("a", media["hap"])
    _until(c, lambda: c.status("a").state != "loading")
    monkeypatch.undo()
    assert c.status("a").state == "failed" and made
    assert not any(gl.glIsTexture(t) for t in made)
    c.release()


def test_at_most_one_texture_allocation_per_service(ctx, loader, media):   # L1
    c = ClipCache(ctx, loader)
    for i in range(3):
        c.want(f"c{i}", media["hap"])
    _wait(lambda: all((loader.poll(f"c{i}") or 0) and loader.poll(f"c{i}").frames_total for i in range(3)))
    c.service()
    assert c.stats()["clips"] == 1
    c.service()
    assert c.stats()["clips"] == 2
    complete(c, "c0", "c1", "c2")
    c.release()


def test_missing_s3tc_is_reported_plainly(loader, media):   # L3
    import types
    c = ClipCache(types.SimpleNamespace(extensions=set()), loader)
    c.want("a", media["hap"])
    _wait_decoded(loader, "a", 1)
    c.service()
    st = c.status("a")
    assert st.state == "failed" and "S3TC" in st.error
    c.release()


def test_service_from_another_thread_does_nothing(ctx, loader, media):   # L3
    c = ClipCache(ctx, loader)
    c.want("a", media["hap"])
    _wait_decoded(loader, "a", NF)
    c.service()                                              # the first caller is the GL thread
    complete(c, "a")
    c.want("b", media["hap"])                                # work exists for the next call
    _wait_decoded(loader, "b", NF)
    touched = []
    c._save_state = lambda: touched.append(1) or (0, 0, 0)
    t = threading.Thread(target=c.service)
    t.start()
    t.join(5)
    assert not touched
    c.release()
