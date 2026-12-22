"""The real projector window and webcam. Nothing here runs by itself: `python -m stage.rig` opens them only for a command a
person typed, after a warning about changing patterns.

The projector is never guessed onto the only screen: with one display connected there is no projector. The window covers its
display without borders, on top, and shows black first and last. The camera is opened for pictures only, never sound."""
import threading
from collections import namedtuple

import numpy as np

from .room import Clock, Frame, Stop

Screen = namedtuple("Screen", "index name x y w h refresh native")
PROJECTOR_WORDS = ("benq", "projector", "epson", "optoma", "viewsonic", "acer", "nec", "panasonic", "christie", "barco")
EXPOSURE_START, EXPOSURE_MIN, EXPOSURE_MAX = -5, -7, -2         # DirectShow: powers of two of a second. Shorter shows bands


def screens(glfw):
    out = []
    for i, m in enumerate(glfw.get_monitors()):
        vm, (x, y), name = glfw.get_video_mode(m), glfw.get_monitor_pos(m), glfw.get_monitor_name(m)
        modes = [(v.size.width, v.size.height) for v in glfw.get_video_modes(m)]
        out.append(Screen(i, name.decode(errors="replace") if isinstance(name, bytes) else str(name), x, y, vm.size.width, vm.size.height,
                          float(vm.refresh_rate or 60), max(modes, key=lambda s: s[0] * s[1]) if modes else (vm.size.width, vm.size.height)))
    return out


def choose_screen(found, wanted=None):
    """The projector among the displays: the one asked for (number or part of its name), else the only one that is not the
    main screen, else one that sounds like a projector. Stop with words otherwise."""
    listing = "; ".join(f"{s.index}: {s.name}, {s.w} x {s.h}" for s in found)
    if wanted is not None:
        hit = [s for s in found if str(s.index) == str(wanted)] or [s for s in found if str(wanted).lower() in s.name.lower()]
        if len(hit) == 1:
            return hit[0]
        raise Stop("display", f"no display fits '{wanted}'. Connected now: {listing}")
    others = [s for s in found if (s.x, s.y) != (0, 0)]
    if not others:
        raise Stop("display", "only one screen is connected, so there is no projector to use. Switch the projector on, plug it in, and press "
                              "Windows+P, Extend. (Connected now: " + listing + ")")
    if len(others) > 1:
        named = [s for s in others if any(w in s.name.lower() for w in PROJECTOR_WORDS)]
        if len(named) != 1:
            raise Stop("display", f"several displays could be the projector. Name one with --display NUMBER: {listing}")
        others = named
    return others[0]


FS = """
#version 330
uniform sampler2D a, b; uniform float k;
in vec2 uv; out vec4 c;
void main(){ c = vec4(mix(texture(a, uv).rgb, texture(b, uv).rgb, k), 1.0); }
"""
VS = """
#version 330
out vec2 uv;
void main(){ vec2 p = vec2(gl_VertexID & 1, gl_VertexID >> 1); uv = vec2(p.x, 1.0 - p.y); gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }
"""


class ProjectorWindow:
    def __init__(self, wanted=None, clock=None, glfw=None, visible=True, screen=None, trouble=None):
        if glfw is None:
            import glfw
        import moderngl
        self.glfw, self.gl, self.clock = glfw, moderngl, clock or Clock()
        from stage.awake import screen_trouble
        self.trouble, self._asked = trouble or (screen_trouble if visible else lambda: ""), -1e9      # a hidden window is only tried out
        if self.trouble():
            raise Stop("display", self.trouble())
        if not glfw.init():
            raise Stop("display", "the window system could not be started")
        self.win = None
        try:
            self.screen = screen or choose_screen(screens(glfw), wanted)
            s = self.screen
            self.size, self.refresh, self.name = (s.w, s.h), s.refresh, s.name
            for hint, v in ((glfw.CONTEXT_VERSION_MAJOR, 3), (glfw.CONTEXT_VERSION_MINOR, 3), (glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE),
                            (glfw.DECORATED, False), (glfw.FLOATING, True), (glfw.FOCUSED, False), (glfw.AUTO_ICONIFY, False),
                            (glfw.VISIBLE, False), (glfw.SCALE_TO_MONITOR, False)):
                glfw.window_hint(hint, v)
            self.win = glfw.create_window(s.w, s.h, "EntheoLoom rig", None, None)
            if not self.win:
                raise Stop("display", "the projector window could not be opened")
            glfw.set_window_pos(self.win, s.x, s.y)
            glfw.make_context_current(self.win)
            self.ctx = moderngl.create_context(require=330)
            glfw.swap_interval(1)
            self.prog = self.ctx.program(vertex_shader=VS, fragment_shader=FS)
            self.vao = self.ctx.vertex_array(self.prog, [])
            self.prog["a"].value, self.prog["b"].value = 0, 1
            self.tex = [self._texture(np.zeros((s.h, s.w), np.uint8)) for _ in range(2)]
            self._draw(1.0)
            if visible:
                glfw.show_window(self.win)
                glfw.set_input_mode(self.win, glfw.CURSOR, glfw.CURSOR_HIDDEN)
            self._draw(1.0)
        except BaseException:
            glfw.terminate()
            raise

    def native(self):
        return self.screen.native

    def alive(self):
        g = self.glfw
        if self.win is None or g.window_should_close(self.win):
            return False
        return any((s.x, s.y, s.w, s.h) == (self.screen.x, self.screen.y, *self.size) for s in screens(g))

    def _texture(self, img):
        img = np.ascontiguousarray(img)
        t = self.ctx.texture(self.size, 1 if img.ndim == 2 else 3, img.tobytes(), alignment=1)
        t.filter = (self.gl.NEAREST, self.gl.NEAREST)
        if img.ndim == 2:
            t.swizzle = "RRR1"
        return t

    def _draw(self, k):
        self.ctx.screen.use()
        self.ctx.viewport = (0, 0, *self.glfw.get_framebuffer_size(self.win))
        self.tex[0].use(0)
        self.tex[1].use(1)
        self.prog["k"].value = float(k)
        self.vao.render(self.gl.TRIANGLE_STRIP, vertices=4)
        self.glfw.swap_buffers(self.win)
        self.glfw.poll_events()

    def _check(self):
        if not self.alive():
            raise Stop("display", "the projector's display is gone, or its window was closed")
        if self.clock.now() - self._asked > 5.0:
            self._asked = self.clock.now()
            why = self.trouble()
            if why:
                raise Stop("display", why)

    def fade(self, picture, seconds):
        if picture.shape[:2] != (self.size[1], self.size[0]) or picture.dtype != np.uint8:
            raise ValueError("a picture must have the display's size")
        self._check()
        self.tex[0].release()
        self.tex = [self.tex[1], self._texture(picture)]
        start = self.clock.now()
        while True:
            k = (self.clock.now() - start) / seconds
            self._draw(min(k, 1.0))
            if k >= 1.0:
                break
        self._draw(1.0)                                        # the frame that is on the wall when this returns
        return start, self.clock.now()

    def hold(self, seconds):
        end = self.clock.now() + seconds
        while self.clock.now() < end:
            self._draw(1.0)

    def measure(self, seconds=3.0):
        """Frames a second of this window while Stage's own mapped picture is drawn into it."""
        from stage.mapping.output_pass import OutputView

        from .fit import store_of
        from stage.mapping import surfaces as S
        s = S.SurfaceSet(self.size, [S.new_surface(1, self.size)])
        s.apply(S.validate_cmd(dict(cmd="surf", op="warp_shape", id=1, shape="dome", amount=-0.3)))
        grey_ = self.ctx.texture((1280, 720), 3, bytes([60]) * (1280 * 720 * 3), alignment=1)
        view = OutputView(self.ctx, store_of(s.get(1), self.size), grey_, (1280, 720))
        at = []
        try:
            end = None
            while end is None or self.clock.now() < end or len(at) < 8:
                if len(at) == 2 and end is None:                # the first pictures also build the shaders: they do not count
                    at.clear()
                    end = self.clock.now() + seconds
                view.draw(self.ctx.screen, *self.glfw.get_framebuffer_size(self.win), 1 / 60)
                self.glfw.swap_buffers(self.win)
                self.glfw.poll_events()
                at.append(self.clock.now())
        finally:
            view.release()
            grey_.release()
            self._draw(1.0)
        gaps = np.diff(at[len(at) // 6:])                       # the first moments do not count
        if len(gaps) < 3:
            return dict(fps=0.0, worst_ms=float(seconds * 1000), late=1.0)
        return dict(fps=float(1.0 / gaps.mean()), worst_ms=float(gaps.max() * 1000), late=float((gaps > 1.5 / self.refresh).mean()))

    def close(self):
        if self.win is None:
            return
        try:
            self.fade(np.zeros((self.size[1], self.size[0]), np.uint8), 0.4)
        except Exception:                                       # noqa: BLE001  the display may be the reason we are closing
            pass
        self.win = None
        self.glfw.terminate()


# ---------------------------------------------------------------------------------------------- the camera

def choose_camera(names, wanted=None):
    """(index, name) among the camera names: the one asked for, else the only one, else the only one not built in."""
    listing = "; ".join(f"{i}: {n}" for i, n in enumerate(names)) or "none"
    if wanted is not None:
        hit = [i for i in range(len(names)) if str(i) == str(wanted)] or [i for i, n in enumerate(names) if str(wanted).lower() in n.lower()]
        if len(hit) != 1:
            raise Stop("camera", f"no camera fits '{wanted}'. Connected now: {listing}")
        return hit[0], names[hit[0]]
    if not names:
        raise Stop("camera", "no camera is connected")
    outside = [i for i, n in enumerate(names) if not any(w in n.lower() for w in ("integrated", "built-in", "virtual", "obs"))]
    if len(names) == 1 or len(outside) == 1:
        i = outside[0] if len(outside) == 1 else 0
        return i, names[i]
    raise Stop("camera", f"several cameras are connected. Name one with --camera NUMBER: {listing}")


def camera_names(run=None):
    """Names of the connected cameras in OpenCV's DirectShow order, without opening any of them."""
    import re
    import subprocess

    from stage.recorder import find_ffmpeg
    exe = find_ffmpeg()
    if exe is None:
        raise Stop("camera", "ffmpeg is needed to list the cameras; or name one by number with --camera 0")
    run = run or subprocess.run
    p = run([exe, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"], capture_output=True, timeout=30)
    text = p.stderr.decode("utf-8", "replace")
    names = re.findall(r'"([^"]+)"\s*\((?:video|none)\)', text)
    if not names and "DirectShow video devices" in text:         # older ffmpeg: a heading, then names
        part = text.split("DirectShow video devices", 1)[1].split("DirectShow audio devices", 1)[0]
        names = [n for n in re.findall(r'"([^"]+)"', part) if not n.startswith("@device")]
    return names


class WebCamera:
    """OpenCV's DirectShow camera, read on a thread of its own so that a picture's time is when it arrived."""

    def __init__(self, index, name="camera", size=(1280, 720), fps=30, clock=None, opener=None):
        if opener is None:
            from stage.sources.camera import cv2_opener as opener
        self.name, self.clock = name, clock or Clock()
        try:
            self.cap = opener(index, size, fps)
        except RuntimeError as ex:
            raise Stop("camera", str(ex)) from None
        self._cond, self._n, self._last, self._gave, self._stop = threading.Condition(), 0, None, 0, False
        self._thread = threading.Thread(target=self._run, daemon=True, name="rig-camera")
        self._thread.start()
        try:
            self.size = self.read().img.shape[1::-1]
        except Stop:
            self.close()
            raise

    def _run(self):
        bad = 0
        while not self._stop and bad < 30:
            ok, img = self.cap.read()
            if not ok or img is None:
                bad += 1
                self.clock.sleep(0.05)
                continue
            bad = 0
            with self._cond:
                self._last, self._n = (self.clock.now(), img), self._n + 1
                self._cond.notify_all()
        with self._cond:
            self._stop = True
            self._cond.notify_all()

    def read(self, timeout=6.0):
        with self._cond:
            if not self._cond.wait_for(lambda: self._n > self._gave or self._stop, timeout) or self._n <= self._gave:
                raise Stop("camera", "the camera stopped sending pictures: is it still plugged in, and not used by another program?")
            self._gave = self._n
            t, img = self._last
        return Frame(t, np.ascontiguousarray(img[..., ::-1]))

    def _set(self, prop, value):
        """True when the driver took the value and gives it back."""
        try:
            return bool(self.cap.set(prop, value)) and abs(self.cap.get(prop) - value) < 0.51
        except Exception:                                       # noqa: BLE001  drivers raise all sorts of things
            return False

    def lock(self):
        import cv2
        out = {}
        auto = any(self._set(cv2.CAP_PROP_AUTO_EXPOSURE, v) for v in (0.25, 0))
        out["exposure"] = "locked" if self._set(cv2.CAP_PROP_EXPOSURE, EXPOSURE_START) else "asked for manual" if auto else "not offered"
        g = self.cap.get(cv2.CAP_PROP_GAIN)
        out["gain"] = "locked" if self._set(cv2.CAP_PROP_GAIN, g) else "not offered"
        self.cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        out["white_balance"] = "locked" if self._set(cv2.CAP_PROP_WB_TEMPERATURE, 4600) else "not offered"
        f = self.cap.get(cv2.CAP_PROP_FOCUS)
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        out["focus"] = "locked" if self._set(cv2.CAP_PROP_FOCUS, f) and f >= 0 else "not offered"
        return out

    def exposure(self, step):
        import cv2
        v = round(self.cap.get(cv2.CAP_PROP_EXPOSURE)) + step
        return EXPOSURE_MIN <= v <= EXPOSURE_MAX and self._set(cv2.CAP_PROP_EXPOSURE, v)

    def close(self):
        self._stop = True
        self._thread.join(2.0)
        self.cap.release()
