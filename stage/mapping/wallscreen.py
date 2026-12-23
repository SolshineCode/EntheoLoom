"""The scan's pictures in Stage's own output window, so that nothing ever has to be stacked over the show.

A worker thread hands pictures over; the render thread draws them last, over everything, one projector pixel for one picture
pixel, fading from one to the next. While the screen is up, other output windows show black: their light would spoil the
photos. BLACKOUT wins over it. When it goes down, the show fades back in.

    wall = WallScreen()                          the mapping store owns it; the render thread calls wall.frame(...)
    d = StageDisplay(wall, stopped)              the worker's side: a display as stage.rig.room describes it
"""
import collections
import threading
import time

import numpy as np

GONE_S = 3.0                   # no frame drawn for this long: the window is gone or minimised
LEAVE_S = 0.6


class WallScreen:
    def __init__(self, now=time.perf_counter):
        self.now, self.lock = now, threading.Lock()
        self.up, self.output, self.size = False, 0, None
        self.seq, self.drawn, self.t = 0, 0, -1e9         # pictures given, the last one fully shown, when a frame was last drawn
        self._a = self._b = None
        self._start, self._dur, self._level, self._level_t = None, 0.5, 0.0, None
        self.stamps = collections.deque(maxlen=2000)

    # ---- the worker's side
    def raise_(self, size, output=0):
        with self.lock:
            black = np.zeros((size[1], size[0]), np.uint8)
            self.up, self.size, self.output = True, tuple(size), output
            self._a, self._b, self._start, self._level_t = black, black, None, None
            self.seq += 1

    def give(self, picture, seconds):
        with self.lock:
            if not self.up:
                return None
            self._a, self._b, self._start, self._dur = self._b, np.ascontiguousarray(picture), None, float(seconds)
            self.seq += 1
            return self.seq

    def lower(self):
        with self.lock:
            self.up, self._level_t = False, None

    # ---- the render thread's side
    def frame(self, output, size, dark=False):
        """What this window draws over its picture now: None, "black" (another projector's window meanwhile), or
        dict(seq, a, b, k 0..1, level 0..1)."""
        with self.lock:
            now = self.now()
            if not self.up and self._level <= 0.0:
                return None
            if output != self.output:
                return "black"
            last, self._level_t = self._level_t, now
            step = 0.0 if last is None else min(now - last, 0.1) / LEAVE_S
            self._level = min(1.0, self._level + step) if self.up else max(0.0, self._level - step)
            if self.size != tuple(size):
                self.t = -1e9                               # another size: the worker's pictures no longer fit
                return "black" if self.up else None
            self.t = now
            self.stamps.append(now)
            if self._start is None:
                self._start = now
            k = min((now - self._start) / max(self._dur, 1e-3), 1.0)
            if k >= 1.0 and self.up and self._level >= 1.0:
                self.drawn = self.seq
            return dict(seq=self.seq, a=self._a, b=self._b, k=0.0 if dark else k, level=self._level, dark=dark)


class StageDisplay:
    """stage.rig's display on a WallScreen. `stopped()` is asked while waiting and may raise Stop."""
    name = "Stage's output window"

    def __init__(self, wall, size, stopped=lambda: None, output=0, refresh=60.0):
        self.wall, self.size, self.refresh, self.stopped, self.output = wall, tuple(size), refresh, stopped, output
        wall.raise_(self.size, output)

    def _stop(self, words):
        from ..rig.room import Stop
        return Stop("display", words)

    def native(self):
        return None                                         # Stage does not know what the projector's panel has

    def alive(self):
        return self.wall.up and self.wall.now() - self.wall.t < GONE_S

    def fade(self, picture, seconds):
        if picture.shape[:2] != (self.size[1], self.size[0]) or picture.dtype != np.uint8:
            raise ValueError("a picture must have the output's size")
        seq = self.wall.give(picture, seconds)
        given = self.wall.now()
        while self.wall.drawn < (seq or 0) or seq is None:
            self.stopped()
            waited = self.wall.now() - given
            if seq is None or (waited > GONE_S and not self.alive()) or waited > 20.0:
                raise self._stop("Stage's output window shows nothing: is it open, on the projector, not minimised and not frozen?")
            time.sleep(0.004)
        end = self.wall.now()
        return end - seconds, end

    def hold(self, seconds):
        end = self.wall.now() + seconds
        while self.wall.now() < end:
            self.stopped()
            time.sleep(min(0.05, max(end - self.wall.now(), 0.0)))

    def measure(self, seconds=3.0):
        self.hold(seconds)
        now = self.wall.now()
        gaps = np.diff([t for t in list(self.wall.stamps) if t > now - seconds])
        if len(gaps) < 3:
            return dict(fps=0.0, worst_ms=seconds * 1000.0, late=1.0)
        return dict(fps=float(1.0 / gaps.mean()), worst_ms=float(gaps.max() * 1000), late=float((gaps > 1.5 / self.refresh).mean()))

    def close(self):
        self.wall.lower()


VS = """
#version 330
void main(){ gl_Position = vec4(vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2.0 - 1.0, 0.0, 1.0); }
"""
FS = """
#version 330
uniform sampler2D a, b; uniform float k, level; uniform int height;
out vec4 f;
void main(){
  ivec2 p = ivec2(gl_FragCoord.x, height - 1 - int(gl_FragCoord.y));
  f = vec4(mix(texelFetch(a, p, 0).rgb, texelFetch(b, p, 0).rgb, k) * level, level);
}
"""


class WallPainter:
    """Draws a WallScreen's frames on one GL context."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
        self.vao = ctx.vertex_array(self.prog, [])
        self.tex = {}                                       # id of a picture -> (the picture, its texture)

    def _texture(self, img):
        have = self.tex.get(id(img))
        if have is None:
            t = self.ctx.texture((img.shape[1], img.shape[0]), 1 if img.ndim == 2 else 3, img.tobytes(), alignment=1)
            if img.ndim == 2:
                t.swizzle = "RRR1"
            have = self.tex[id(img)] = (img, t)
        return have[1]

    def draw(self, target, fw, fh, fr):
        import moderngl
        target.use()
        self.ctx.viewport = (0, 0, fw, fh)
        if fr == "black" or fr["dark"]:
            target.clear(0.0, 0.0, 0.0, 1.0)
            return
        a, b = self._texture(fr["a"]), self._texture(fr["b"])
        for key in [k for k in self.tex if k not in (id(fr["a"]), id(fr["b"]))]:
            self.tex.pop(key)[1].release()
        a.use(0)
        b.use(1)
        p = self.prog
        p["a"].value, p["b"].value, p["k"].value, p["level"].value, p["height"].value = 0, 1, float(fr["k"]), float(fr["level"]), int(fh)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
        try:
            self.vao.render(moderngl.TRIANGLES, vertices=3)
        finally:
            self.ctx.disable(moderngl.BLEND)
            self.ctx.blend_func = moderngl.DEFAULT_BLENDING

    def release(self):
        for _, t in self.tex.values():
            t.release()
        self.tex.clear()
        self.vao.release()
        self.prog.release()
