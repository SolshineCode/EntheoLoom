"""The Spout output on real GL: the app's pipeline in a hidden window, with a fake Spout that reads back the texture it
is given, so what other programs would get is compared pixel by pixel with the window; then a real Spout sender received
by a SEPARATE process (tests/stage/spout_receive.py). Skips cleanly without a hidden OpenGL window or without Spout."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
moderngl = pytest.importorskip("moderngl")
glfw = pytest.importorskip("glfw")
from stage import spout_out as SO  # noqa: E402
from stage.app import GlfwPipeline  # noqa: E402
from stage.mapping import outputs as O  # noqa: E402
from stage.render import Compositor  # noqa: E402
from stage.sources.glutil import drain_errors, gl  # noqa: E402
import test_stage_render as R  # noqa: E402

W, H = 320, 180
WHITE = R.plain("white")


@pytest.fixture(scope="module")
def win():
    if not glfw.init():
        pytest.skip("no window system")
    glfw.default_window_hints()
    for h, v in ((glfw.CONTEXT_VERSION_MAJOR, 3), (glfw.CONTEXT_VERSION_MINOR, 3), (glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE),
                 (glfw.OPENGL_FORWARD_COMPAT, True), (glfw.VISIBLE, False), (glfw.FOCUSED, False)):
        glfw.window_hint(h, v)
    w = glfw.create_window(W, H, "spout out test", None, None)
    if not w:
        glfw.terminate()
        pytest.skip("no hidden OpenGL window")
    glfw.make_context_current(w)
    yield moderngl.create_context()
    glfw.destroy_window(w)
    glfw.terminate()


def picture(ctx, glo, size):
    """A texture's pixels, top row first (what `invert=True` hands to the other program)."""
    fbo = ctx.framebuffer([ctx.external_texture(glo, size, 4, 0, "f1")])
    try:
        assert drain_errors() == 0, "sending left a GL error behind"
        return np.frombuffer(fbo.read(components=4), np.uint8).reshape(size[1], size[0], 4)[::-1].copy()
    finally:
        fbo.release()


class Rig:
    def __init__(self, ctx, program=(W, H), limit=False, mapping=True, **setting):
        self.ctx, self.sent, self.rel = ctx, [], 0
        cache = R.FakeCache(ctx)
        cache.add("pat", R.pattern(W, H))
        cache.add("white", R.flat((1, 1, 1), W, H))
        cache.release = lambda: None
        self.comp = Compositor(ctx, cache, size=(W, H), flash_limit=limit, **R.EXACT)
        self.p = GlfwPipeline(ctx, cache, None, self.comp, None, None)
        self.store = O.MappingStore(None)
        if mapping:
            self.p.attach_mapping(self.store, program)
        rig = self

        class Sender:
            setAutoShare = setSenderName = lambda self, v: None
            isGLDXReady = lambda self: True                       # noqa: E731

            def sendTexture(self, glo, target, w, h, invert, host):
                rig.sent.append(picture(ctx, glo, (w, h)))
                gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, 0)          # a sender leaves bindings of its own behind
                gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
                return True

            def releaseSender(self):
                rig.rel += 1
        self.c = SO.SpoutControl(type("S", (dict,), dict(update=lambda s, **kw: dict.update(s, kw)))())
        self.c.command(dict(dict(enabled=True), **setting))
        self.p.spout = SO.SpoutOutput(ctx, self.c, load=lambda: (Sender, lambda: []), log=lambda m: None, background=False)

    def draw(self, plan, size=(W, H), frozen=False, held=False):
        """What the frame loop does with one frame; returns (window, sent)."""
        if held:
            assert self.p.present_held(*size)
        else:
            self.p.render(plan, *size, 1 / 60)
            if frozen:
                self.p.hold(*size)
        self.p.send_spout(not held)
        return self.window(size), (self.sent[-1] if self.sent else None)

    def window(self, size=(W, H)):
        if size[0] <= 0:
            return None
        data = self.ctx.screen.read(viewport=(0, 0) + size, components=3, alignment=1)
        drain_errors()                                            # moderngl names an attachment the window does not have
        return np.frombuffer(data, np.uint8).reshape(size[1], size[0], 3)[::-1].copy()

    def close(self):
        self.p.spout.close()
        self.p.release()


@pytest.fixture
def make(win):
    made = []

    def f(**kw):
        made.append(Rig(win, **kw))
        return made[-1]
    yield f
    for r in made:
        r.close()


def same(window, sent):
    return sent.shape[:2] == window.shape[:2] and np.array_equal(window, sent[..., :3]) and (sent[..., 3] == 255).all()


PAT = R.lp(R.plain("pat"))


@pytest.mark.parametrize("mapping", [True, False])
@pytest.mark.parametrize("kind", SO.PICTURES)
def test_the_sent_picture_is_the_windows_pixel_for_pixel_and_opaque(make, kind, mapping):
    r = make(picture=kind, mapping=mapping)
    w, s = r.draw(PAT)
    assert same(w, s) and tuple(s[4, 4, :3]) == (255, 0, 0) and tuple(s[4, -4, :3]) == (0, 255, 0) and tuple(s[-4, 4, :3]) == (0, 0, 255)
    w, s = r.draw(dict(PAT, master=0.0))
    assert same(w, s) and s[..., :3].max() == 0, "blackout"


def test_switched_off_draws_and_sends_nothing(make):
    r = make()
    r.c.command(dict(enabled=False))
    r.draw(PAT)
    assert r.sent == [] and r.p.spout._own is None and not r.p.mapping.want_program and r.p.mapping.program_frames == 0
    r.c.command(dict(enabled=True))
    r.draw(PAT)
    r.c.command(dict(enabled=False))
    r.draw(PAT)
    assert len(r.sent) == 1 and r.rel == 1 and r.p.spout._own is None


@pytest.mark.parametrize("on", [False, True])
def test_the_flash_limiter_is_in_the_sent_picture_only_when_it_is_on(make, on):
    r = make(limit=on)
    seen = []
    for i in range(180):                                          # 10 full screen flashes a second, 3 seconds
        w, s = r.draw(R.lp(WHITE) if (i // 3) % 2 else R.lp())
        assert same(w, s), i
        seen.append(int(s[90, 160, 0]))
        r.ctx.finish()
    swing = max(seen[-30:]) - min(seen[-30:])
    assert (swing < 100) if on else (swing == 255), swing


def test_projection_mapping_is_not_in_the_program_picture_but_in_the_mapped_one(make):
    r = make()
    plain = r.draw(PAT)[1]
    r.store.command(dict(cmd="surf", op="add"))
    r.store.command(dict(cmd="surf", op="grid", on=True))
    for _ in range(40):
        w, s = r.draw(PAT)
    assert not np.array_equal(w, plain[..., :3]), "the window shows the mapping"
    assert np.array_equal(s, plain), "the sent picture does not, nor the calibration grid"
    r.c.command(dict(picture="mapped"))
    w, s = r.draw(PAT)
    assert same(w, s)


@pytest.mark.parametrize("kind", SO.PICTURES)
def test_freeze_holds_the_sent_picture_also_when_switched_on_during_it(make, kind):
    r = make(picture=kind)
    w, first = r.draw(PAT, frozen=True)
    for _ in range(3):
        w, s = r.draw(R.lp(WHITE), held=True)
        assert np.array_equal(s, first) and same(w, s)
    r.c.command(dict(enabled=False))
    r.p.send_spout(False)
    n = len(r.sent)
    r.c.command(dict(enabled=True))
    w, s = r.draw(R.lp(WHITE), held=True)
    assert len(r.sent) == n + 1 and np.array_equal(s, first)
    r.p.release_hold()
    assert r.draw(R.lp(WHITE))[1][..., :3].min() == 255


def test_a_minimised_window_goes_on_sending_and_blackout_and_freeze_reach_it(make):
    for kind in SO.PICTURES:
        r = make(picture=kind)
        first = r.draw(PAT)[1]
        assert np.array_equal(r.draw(PAT, (0, 0))[1], first)
        assert r.draw(R.lp(WHITE), (0, 0), frozen=True)[1][..., :3].min() == 255
        assert r.draw(PAT, (0, 0), held=True)[1][..., :3].min() == 255
        r.p.release_hold()
        assert r.draw(dict(PAT, master=0.0), (0, 0))[1][..., :3].max() == 0
        assert same(*r.draw(PAT)), "and the window is as before when it is back"


def test_the_program_size_is_kept_whatever_the_window_and_shapes_are_not_stretched(make):
    r = make()
    full = r.draw(PAT)[1]
    small = r.draw(PAT, (160, 90))[1]                             # a small window: the program at its full size, not enlarged
    assert small.shape == (H, W, 4) and np.array_equal(small, full)
    square = r.draw(R.lp(WHITE), (180, 180))[1]
    assert square.shape == (H, W, 4) and square[:, 70:250, :3].min() == 255 and square[:, :69, :3].max() == 0 and square[:, 251:, :3].max() == 0
    r.c.command(dict(picture="mapped"))
    assert r.draw(PAT, (160, 90))[1].shape == (90, 160, 4) and same(*r.draw(PAT))


def test_the_recorder_and_the_window_are_untouched_by_sending(make):
    r = make()
    r.p.render(PAT, W, H, 1 / 60)
    before = r.window()
    r.p.send_spout(True)
    assert np.array_equal(before, r.window()) and r.comp.final_output is not None
    assert r.ctx.screen.viewport == (0, 0, W, H) and int(gl.glGetIntegerv(gl.GL_DRAW_FRAMEBUFFER_BINDING)) == 0


# ------------------------------------------------------------------ real Spout, received in another process
def receive(name, expect_none=False):
    out = subprocess.run([sys.executable, str(Path(__file__).with_name("spout_receive.py")), name, "3" if expect_none else "20"],
                         capture_output=True, text=True, timeout=90)
    line = next((x for x in out.stdout.splitlines() if x.startswith("{")), None)
    assert line, out.stdout + out.stderr
    return json.loads(line)


@pytest.mark.real_card("software OpenGL cannot share pictures with DirectX, so Stage does not send there")
def test_another_process_receives_the_picture_the_right_way_up_and_the_sender_goes_when_switched_off(make):
    pytest.importorskip("SpoutGL")
    name = f"StageOut-{os.getpid()}"
    r = make(name=name)
    r.p.spout.close()
    r.p.spout = SO.SpoutOutput(r.ctx, r.c, log=lambda m: None, background=False)
    r.draw(PAT)
    st = r.c.packet()
    if st["state"] != "sending":
        pytest.skip(f"Spout cannot send here: {st['message']}")
    r.ctx.finish()
    got = receive(name)
    assert got["size"] == [W, H] and got["gpu"] is True
    assert got["corners"] == [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [255, 255, 255, 255]]
    from stage.sources.listing import list_spout
    assert name not in [s["name"] for s in list_spout()], "never offered to this Stage as an input"
    r.c.command(dict(enabled=False))
    r.p.send_spout(False)
    assert receive(name, expect_none=True)["size"] is None
