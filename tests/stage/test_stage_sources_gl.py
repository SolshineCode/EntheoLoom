"""stage.sources on a real OpenGL context (standalone, hidden, never shown): a real Spout sender made in the test
and received by SpoutSource, camera upload from a fake capture, the sampling GLSL, and the whole thing drawn by the
real Compositor. Skipped cleanly when there is no GL context (Spout tests also when SpoutGL cannot run here)."""
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
moderngl = pytest.importorskip("moderngl")
from OpenGL import GL as gl  # noqa: E402

from stage.sources import registry  # noqa: E402
from stage.sources import spout as spout_mod  # noqa: E402
from stage.sources.cache import FORMAT_ID, SAMPLE_GLSL, SourceCache  # noqa: E402
from stage.sources.camera import CameraSource  # noqa: E402
from stage.sources.spout import SpoutSource  # noqa: E402
from test_stage_sources import FakeCapture, FakeClips, _wait  # noqa: E402

PID = os.getpid()


@pytest.fixture(scope="module")
def ctx():
    try:
        c = moderngl.create_standalone_context(require=330)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no OpenGL context: {e}")
    print("GL_RENDERER:", c.info["GL_RENDERER"])
    yield c
    c.release()


VS = """#version 330
in vec2 pos; out vec2 uv;
void main(){ uv = vec2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5); gl_Position = vec4(pos, 0.0, 1.0); }"""
FS = """#version 330
uniform sampler2DArray tex; uniform float frame; uniform int fmt;
in vec2 uv; out vec4 o;
""" + SAMPLE_GLSL + """
void main(){ o = stage_sample(tex, uv, frame, fmt); }"""


@pytest.fixture(scope="module")
def sample(ctx):
    """sample(handle, w, h) -> (h, w, 4) uint8 picture, row 0 = top, drawn through stage_sample(uv (0,0) = top-left)."""
    prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
    vao = ctx.vertex_array(prog, [(ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes()), "2f", "pos")])

    def run(handle, w=64, h=32):
        fbo = ctx.framebuffer([ctx.renderbuffer((w, h), 4)])
        try:
            fbo.use()
            fbo.clear(0, 0, 0, 0)
            handle.bind(0)
            prog["tex"].value = 0
            prog["frame"].value = 0.0
            prog["fmt"].value = handle.format_id
            vao.render(moderngl.TRIANGLE_STRIP)
            return np.frombuffer(fbo.read(components=4), np.uint8).reshape(h, w, 4)[::-1].copy()
        finally:
            fbo.release()
    return run


def quadrants(w, h, alpha=255):
    """Top-left (200,100,50), top-right (10,220,30), bottom-left (30,40,250), bottom-right (240,240,240)."""
    p = np.zeros((h, w, 4), np.uint8)
    p[:h // 2, :w // 2] = (200, 100, 50, alpha)
    p[:h // 2, w // 2:] = (10, 220, 30, alpha)
    p[h // 2:, :w // 2] = (30, 40, 250, alpha)
    p[h // 2:, w // 2:] = (240, 240, 240, alpha)
    return p


def check_quadrants(img, alpha_expected=255, tol=2):
    h, w = img.shape[:2]
    for (y, x), rgb in (((h // 4, w // 4), (200, 100, 50)), ((h // 4, 3 * w // 4), (10, 220, 30)),
                        ((3 * h // 4, w // 4), (30, 40, 250)), ((3 * h // 4, 3 * w // 4), (240, 240, 240))):
        got = img[y, x]
        assert np.abs(got[:3].astype(int) - rgb).max() <= tol, (y, x, got, rgb)
        assert got[3] == alpha_expected


# ------------------------------------------------------------------------------------------------ real Spout
class Sender:
    """A real SpoutGL sender: GL texture rows run bottom to top, so the picture goes up flipped (as the engine does)."""

    def __init__(self, ctx, name):
        import SpoutGL
        self.ctx, self.name = ctx, name
        self.snd = SpoutGL.SpoutSender()
        self.snd.setSenderName(name)
        self.tex = None

    def send(self, pic):
        h, w = pic.shape[:2]
        if self.tex is None or self.tex.size != (w, h):
            self.tex = self.ctx.texture((w, h), 4)
        self.tex.write(np.ascontiguousarray(pic[::-1]).tobytes())
        ok = self.snd.sendTexture(self.tex.glo, 0x0DE1, w, h, True, 0)
        self.ctx.finish()
        return ok

    def close(self):
        self.snd.releaseSender()


def real_sender(ctx, label):
    try:
        import SpoutGL  # noqa: F401
        s = Sender(ctx, f"StageTest-{label}-{PID}")
        if not s.send(quadrants(64, 32)):
            pytest.skip("SpoutGL could not send from a standalone context here")
        from stage.sources.listing import list_spout
        if not _wait(lambda: any(d["name"] == s.name for d in list_spout()), 2.0):
            pytest.skip("Spout does not list the test sender (no shared memory here)")
        return s
    except ImportError:
        pytest.skip("SpoutGL is not importable")


def make_cache(ctx, **kw):
    return SourceCache(FakeClips(), ctx, **kw)


def pump(cache, sid, n=3, sender=None, pic=None):
    for _ in range(n):
        if sender is not None:
            sender.send(pic)
        cache.service()
        cache.want(sid)
    return cache.get(sid)


@pytest.mark.parametrize("force_copy", [False, True], ids=["view", "copy"])
def test_real_spout_received_with_correct_orientation_and_colour(ctx, sample, force_copy):
    snd = real_sender(ctx, "orient")
    sid = registry.make_id("spout", snd.name)
    cache = SourceCache(FakeClips(), ctx, source_factory=lambda s, c: SpoutSource(s, c, force_copy=force_copy))
    try:
        pic = quadrants(64, 32, alpha=17)                  # a sender whose alpha channel is garbage
        h = pump(cache, sid, 3, snd, pic)
        assert h is not None and h.frames_ready == 1 and h.frames == 1 and (h.width, h.height) == (64, 32)
        assert h.format == "live" and h.format_id == FORMAT_ID["live"]
        assert cache.sources()[sid]._tex.mode == ("copy" if force_copy else "view")
        img = sample(h, 64, 32)
        check_quadrants(img)                               # top row first, colours exact, alpha forced to 1
        assert cache.status(sid).state == "ready"
    finally:
        cache.release()
        snd.close()


@pytest.mark.real_card("software OpenGL cannot share pictures with DirectX, so frames take the slow way and the source says so")
@pytest.mark.parametrize("force_copy", [False, True], ids=["view", "copy"])
def test_real_spout_on_one_card_does_not_go_through_system_memory(ctx, force_copy):
    snd = real_sender(ctx, "direct")
    sid = registry.make_id("spout", snd.name)
    cache = SourceCache(FakeClips(), ctx, source_factory=lambda s, c: SpoutSource(s, c, force_copy=force_copy))
    try:
        assert pump(cache, sid, 3, snd, quadrants(64, 32)) is not None
        st = cache.status(sid)
        assert st.state == "ready" and st.warning is None
    finally:
        cache.release()
        snd.close()


def test_real_spout_resize_follows_the_sender(ctx, sample):
    snd = real_sender(ctx, "resize")
    sid = registry.make_id("spout", snd.name)
    cache = make_cache(ctx)
    try:
        h = pump(cache, sid, 3, snd, quadrants(64, 32))
        assert (h.width, h.height) == (64, 32)
        check_quadrants(sample(h, 64, 32))
        pic2 = quadrants(96, 48)
        for _ in range(4):
            snd.send(pic2)
            cache.service()
        h = cache.get(sid)
        assert h is not None and (h.width, h.height) == (96, 48) and h.frames_ready == 1
        check_quadrants(sample(h, 96, 48))
        for _ in range(4):                                 # and back, with a different aspect
            snd.send(quadrants(40, 80))
            cache.service()
        h = cache.get(sid)
        assert (h.width, h.height) == (40, 80)
        check_quadrants(sample(h, 40, 80))
    finally:
        cache.release()
        snd.close()


def test_real_spout_sender_appearing_late_disappearing_and_returning(ctx, sample, monkeypatch):
    monkeypatch.setattr(spout_mod, "HOLD_LAST_S", 0.1)
    monkeypatch.setattr(spout_mod, "SHOW_MISSING_S", 0.1)
    name = f"StageTest-late-{PID}"
    sid = registry.make_id("spout", name)
    try:
        import SpoutGL  # noqa: F401
    except ImportError:
        pytest.skip("SpoutGL is not importable")
    cache = make_cache(ctx)
    snd = None
    try:
        cache.want(sid)
        cache.service()
        st = cache.status(sid)
        assert st.state == "loading" and "waiting" in st.detail and cache.get(sid) is None
        time.sleep(0.15)
        cache.service()
        st = cache.status(sid)
        assert st.state == "failed" and "not running" in st.error and cache.get(sid) is None   # no crash, no frame
        snd = Sender(ctx, name)                                                                 # it appears
        if not snd.send(quadrants(64, 32)):
            pytest.skip("SpoutGL could not send from a standalone context here")
        h = pump(cache, sid, 3, snd, quadrants(64, 32))
        assert h is not None and cache.status(sid).state == "ready"
        check_quadrants(sample(h, 64, 32))
        snd.close()                                                                             # it disappears
        snd = None
        time.sleep(0.05)
        cache.service()
        held = cache.get(sid)
        assert held is not None and "holding" in cache.status(sid).detail      # last frame held briefly
        time.sleep(0.15)
        cache.service()
        assert cache.get(sid) is None                                          # then the draw is skipped
        st = cache.status(sid)
        assert st.state == "failed" and "gone" in st.detail and st.error
        snd = Sender(ctx, name)                                                # and it comes back, bigger
        h = pump(cache, sid, 4, snd, quadrants(80, 40))
        assert h is not None and (h.width, h.height) == (80, 40) and cache.status(sid).state == "ready"
        check_quadrants(sample(h, 80, 40))
    finally:
        cache.release()
        if snd is not None:
            snd.close()


def test_real_spout_receive_leaves_the_gl_state_as_it_found_it(ctx):
    snd = real_sender(ctx, "state")
    sid = registry.make_id("spout", snd.name)
    cache = make_cache(ctx)
    try:
        pump(cache, sid, 2, snd, quadrants(64, 32))
        other = ctx.texture((8, 8), 4)
        fbo = ctx.framebuffer([ctx.renderbuffer((8, 8), 4)])
        arr = ctx.texture_array((4, 4, 2), 4)

        def snapshot():
            return (int(gl.glGetIntegerv(gl.GL_ACTIVE_TEXTURE)), int(gl.glGetIntegerv(gl.GL_TEXTURE_BINDING_2D)),
                    int(gl.glGetIntegerv(gl.GL_TEXTURE_BINDING_2D_ARRAY)),
                    int(gl.glGetIntegerv(gl.GL_DRAW_FRAMEBUFFER_BINDING)),
                    int(gl.glGetIntegerv(gl.GL_READ_FRAMEBUFFER_BINDING)), tuple(gl.glGetIntegerv(gl.GL_VIEWPORT)))
        for _ in range(3):
            snd.send(quadrants(64, 32))                    # (moderngl's own texture write binds on the active unit)
            fbo.use()
            gl.glActiveTexture(gl.GL_TEXTURE0 + 2)
            gl.glBindTexture(gl.GL_TEXTURE_2D, other.glo)
            gl.glBindTexture(gl.GL_TEXTURE_2D_ARRAY, arr.glo)
            before = snapshot()
            cache.service()
            assert snapshot() == before
            assert gl.glGetError() == 0
        gl.glActiveTexture(gl.GL_TEXTURE0)
    finally:
        cache.release()
        snd.close()


def test_real_spout_list_and_ids_with_odd_names(ctx):
    from stage.sources.listing import list_spout
    snd = real_sender(ctx, "list (1)")
    try:
        item = [d for d in list_spout() if d["name"] == snd.name]
        assert item and item[0]["ok"] and item[0]["size"] == [64, 32] and item[0]["id"] == registry.make_id("spout", snd.name)
    finally:
        snd.close()


# ---------------------------------------------------------------------------------- fake receiver (no real Spout)
class FakeReceiver:
    """The SpoutGL receiver subset, writing a known picture into whatever texture it is given."""

    def __init__(self, ctx, senders):
        self.ctx, self.senders, self.name = ctx, senders, None
        self.updated, self.cpu, self.gldx, self.raise_next = True, False, True, None
        self.fake_size = None
        self.size, self.released, self.calls = None, False, 0

    def setReceiverName(self, n):
        self.name = n

    def getSenderList(self):
        return list(self.senders)

    def receiveTexture(self, tid, target, invert, fbo):
        self.calls += 1
        if self.raise_next:
            e, self.raise_next = self.raise_next, None
            raise e
        pic = self.senders.get(self.name)
        if pic is None:
            self.size = None
            return False
        h, w = pic.shape[:2]
        if self.size != (w, h):
            self.size, self.updated = (w, h), True
            return True
        self.updated = False
        gl.glBindTexture(gl.GL_TEXTURE_2D, tid)
        gl.glTexSubImage2D(gl.GL_TEXTURE_2D, 0, 0, 0, w, h, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, np.ascontiguousarray(pic))
        return True

    def isUpdated(self):
        u, self.updated = self.updated or self.fake_size is not None, False
        return u

    def isConnected(self):
        return self.size is not None

    def getSenderWidth(self):
        return (self.fake_size or self.size)[0]

    def getSenderHeight(self):
        return (self.fake_size or self.size)[1]

    def getCPUshare(self):
        return self.cpu

    def isGLDXReady(self):
        return self.gldx

    def releaseReceiver(self):
        self.released = True


def fake_cache(ctx, senders, rcvs):
    def factory(sid, c):
        return SpoutSource(sid, c, receiver_factory=lambda: rcvs.append(FakeReceiver(ctx, senders)) or rcvs[-1])
    return SourceCache(FakeClips(), ctx, source_factory=factory)


def test_fake_receiver_gpu_mismatch_is_reported_and_does_not_crash(ctx, sample):
    pic = np.ascontiguousarray(quadrants(64, 32)[::-1])           # the fake writes rows as given: row 0 = top here
    senders, rcvs = {"cross": quadrants(64, 32)}, []
    cache = fake_cache(ctx, senders, rcvs)
    try:
        pump(cache, "live:spout:cross", 3)
        assert cache.status("live:spout:cross").warning is None
        rcvs[0].cpu = True
        cache.service()
        st = cache.status("live:spout:cross")
        assert st.state == "ready" and "different GPU" in st.warning and "CPU path" in st.detail
        rcvs[0].cpu, rcvs[0].gldx = False, False
        cache.service()
        assert "GPU" in cache.status("live:spout:cross").warning
        rcvs[0].gldx = True
        cache.service()
        assert cache.status("live:spout:cross").warning is None
        check_quadrants(sample(cache.get("live:spout:cross"), 64, 32))
    finally:
        cache.release()
    del pic


def test_fake_receiver_exception_fails_the_status_then_recovers_with_a_new_receiver(ctx, monkeypatch):
    monkeypatch.setattr(spout_mod, "RETRY_RECEIVER_S", 0.05)
    senders, rcvs = {"boom": quadrants(64, 32)}, []
    cache = fake_cache(ctx, senders, rcvs)
    try:
        pump(cache, "live:spout:boom", 3)
        assert cache.get("live:spout:boom") is not None
        rcvs[0].raise_next = OSError("driver reset")
        cache.service()
        st = cache.status("live:spout:boom")
        assert st.state == "failed" and "driver reset" in st.error and cache.get("live:spout:boom") is None
        assert rcvs[0].released
        time.sleep(0.08)
        pump(cache, "live:spout:boom", 3)
        assert len(rcvs) == 2 and cache.status("live:spout:boom").state == "ready"
    finally:
        cache.release()


def test_missing_spoutgl_is_a_failed_status_not_a_crash(ctx):
    def factory(sid, c):
        return SpoutSource(sid, c, receiver_factory=lambda: (_ for _ in ()).throw(ImportError("no SpoutGL")))
    cache = SourceCache(FakeClips(), ctx, source_factory=factory)
    try:
        cache.want("live:spout:x")
        cache.service()
        st = cache.status("live:spout:x")
        assert st.state == "failed" and "not available" in st.error
    finally:
        cache.release()


def test_sender_that_reports_a_silly_size_is_refused(ctx):
    senders, rcvs = {"big": np.zeros((4, 4, 4), np.uint8)}, []
    cache = fake_cache(ctx, senders, rcvs)
    try:
        cache.want("live:spout:big")
        cache.service()
        rcvs[0].fake_size = (70000, 10)
        cache.service()
        assert (cache.get("live:spout:big").width, cache.get("live:spout:big").height) == (4, 4)   # unchanged
        assert "70000" in cache.status("live:spout:big").detail
    finally:
        cache.release()


# ------------------------------------------------------------------------------------------------ camera, GL
def bgr_frame(w, h):
    """Top half B,G,R = (50,100,200) (an RGB (200,100,50) picture); bottom half (250, 40, 30) i.e. RGB (30,40,250)."""
    f = np.zeros((h, w, 3), np.uint8)
    f[:h // 2] = (50, 100, 200)
    f[h // 2:] = (250, 40, 30)
    return f


@pytest.mark.parametrize("force_copy", [False, True], ids=["view", "copy"])
def test_camera_upload_orientation_and_colour(ctx, sample, force_copy):
    class Cap(FakeCapture):
        def read(self):
            return True, bgr_frame(*self.size)
    cam = CameraSource(registry.parse("live:camera:0"), ctx, opener=lambda *a: Cap(size=(64, 32)), fps=100,
                       force_copy=force_copy)
    try:
        assert _wait(lambda: cam.frames_captured >= 1)
        cam.service()
        assert cam.frames_ready == 1 and cam.status().state == "ready"
        h = cam.handle
        assert (h.width, h.height) == (64, 32) and h.format == "live" and h.frames == 1
        img = sample(h, 64, 32)
        assert np.abs(img[4, 10, :3].astype(int) - (200, 100, 50)).max() <= 1       # top row is the top of the picture
        assert np.abs(img[28, 50, :3].astype(int) - (30, 40, 250)).max() <= 1
        assert img[4, 10, 3] == 255
    finally:
        cam.release()


def test_camera_odd_width_uploads_cleanly(ctx, sample):
    class Cap(FakeCapture):
        def read(self):
            return True, bgr_frame(*self.size)
    cam = CameraSource(registry.parse("live:camera:0"), ctx, opener=lambda *a: Cap(size=(63, 31)), fps=100)
    try:
        assert _wait(lambda: cam.frames_captured >= 1)
        cam.service()
        img = sample(cam.handle, 63, 31)
        assert np.abs(img[3, 5, :3].astype(int) - (200, 100, 50)).max() <= 1
        assert gl.glGetError() == 0
    finally:
        cam.release()


def test_camera_uploads_at_most_once_per_service_and_service_never_waits_for_the_device(ctx):
    gate = threading.Event()

    class Slow(FakeCapture):
        def read(self):
            if self.n >= 3:
                gate.wait()
            return super().read()
    cam = CameraSource(registry.parse("live:camera:0"), ctx, opener=lambda *a: Slow(size=(64, 32)), fps=200)
    try:
        assert _wait(lambda: cam.frames_captured >= 3)
        t0 = time.perf_counter()
        cam.service()
        cam.service()
        cam.service()
        assert time.perf_counter() - t0 < 0.2                  # the device is stuck in read(); service is not
        assert cam.uploads == 1                                # one new frame, uploaded once; later calls had nothing
        gate.set()
        before = cam.uploads
        assert _wait(lambda: cam.frames_captured >= 10)
        cam.service()
        assert cam.uploads == before + 1                       # 7 captured since, one upload (the newest)
    finally:
        gate.set()
        cam.release()


def test_camera_loss_stops_drawing_and_reconnect_resumes(ctx):
    # first capture delivers, then the device vanishes (read fails), then it opens again
    caps = []

    def opener2(*a):
        c = FakeCapture(size=(64, 32), fail_after=3 if not caps else None)
        caps.append(c)
        return c
    cam = CameraSource(registry.parse("live:camera:0"), ctx, opener=opener2, fps=100, backoff=(0.3,), stall_s=0.05)
    try:
        assert _wait(lambda: cam.frames_captured >= 1)
        cam.service()
        assert cam.frames_ready == 1
        assert _wait(lambda: cam._w_state == "failed")
        cam.service()
        assert cam.frames_ready == 0 and cam.status().state == "failed" and "reconnecting" in cam.status().detail
        assert _wait(lambda: len(caps) == 2 and cam._w_state == "ready", 3.0)
        time.sleep(0.05)
        cam.service()
        assert cam.frames_ready == 1 and cam.status().state == "ready"
    finally:
        cam.release()


# -------------------------------------------------------------------------------- the real compositor draws a live source
def test_compositor_draws_a_live_source_with_effects_and_blends_without_any_compositor_change(ctx):
    from stage.render import Compositor
    from test_stage_render import EXACT, H, W, draw, layer, pattern, plan, read, rgba
    snd = real_sender(ctx, "comp")
    sid = registry.make_id("spout", snd.name)
    cache = make_cache(ctx)
    comp = Compositor(ctx, cache, size=(W, H), flash_limit=False, resolve_path=lambda cid: cid, **EXACT)
    fbo = ctx.framebuffer([ctx.texture((W, H), 4)])
    try:
        pat = pattern()                                       # rgba, row 0 = top, 160 x 90
        cache.pin([sid])                                      # what the app does every frame for what is on stage
        for _ in range(3):
            snd.send(pat)
            cache.service()
        comp.render(plan(layer([draw(sid)])), fbo)
        got = read(fbo)
        want = pat[..., :3].astype(np.float64) / 255.0
        assert np.abs(got - want).max() <= 2.5 / 255.0        # the live picture, same orientation as a clip
        comp.render(plan(layer([draw(sid, opacity=0.5)])), fbo)
        assert np.abs(read(fbo) - want * 0.5).max() <= 3.0 / 255.0
        inv = dict(type="invert", values=dict(amount=1.0), selection=dict(kind="all", values={}))
        comp.render(plan(layer([draw(sid, effects=[inv])])), fbo)                    # an effect on the live picture
        assert np.abs(read(fbo) - (1.0 - want)).max() <= 2.5 / 255.0
        half = dict(kind="iris", progress=0.0, soft=0.0, x=0.0, y=0.0)               # a transition reveal
        comp.render(plan(layer([draw(sid, reveal=half)])), fbo)
        assert np.abs(read(fbo)).max() <= 1.5 / 255.0                                # progress 0: nothing shown yet
        comp.render(plan(layer([draw(sid, reveal=dict(half, progress=1.0))])), fbo)
        assert np.abs(read(fbo) - want).max() <= 2.5 / 255.0
        comp.render(plan(layer([draw(sid, scale=0.5)])), fbo)                        # the clip transform params
        small = read(fbo)
        assert np.abs(small[:10, :10]).max() == 0.0 and np.abs(small[40:50, 70:90] - want[40:50, 70:90]).max() > 0.0
        comp.render(plan(layer([draw("live:spout:not-running")])), fbo)              # a sender that is not there
        assert np.abs(read(fbo)).max() == 0.0                                        # the draw is skipped
        comp.render(plan(layer([draw("live:bogus")])), fbo)                          # an invalid live id too
        assert np.abs(read(fbo)).max() == 0.0
    finally:
        comp.release()
        cache.release()
        snd.close()
