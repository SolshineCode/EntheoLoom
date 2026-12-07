"""The loop-native renderer: draws a look as a function of loop phase and seed only, on a hidden OpenGL context.

    r = Renderer(ctx, (1280, 720), supersample=2)       # ctx: moderngl.create_standalone_context(require=330)
    r.set_look(look, values=None, palette="gold", seed=3, beats=8, frames=120)
    rgba = r.render(0.25)                               # (h, w, 4) uint8, row 0 = top; any phase, any order
    for rgba in r.frames(120): ...                      # the whole loop, frame i at phase i / 120

There is no clock anywhere: the shader gets u_phase (0..1), u_seed (four offsets from the seed), the palette as a
lookup texture, and one uniform p_<name> per look parameter (rates already turned into whole cycles per loop). So a
plain look is a pure function and render(1.0) equals render(0.0).

Feedback looks read their previous frame (prev(uv) in the shader library), so a picture depends on history. frames()
then runs warm-up passes over the whole loop from a black history, compares frame 0 of each pass with the pass
before (phase.Convergence, on 1/8-scale luma) and records the pass after the picture has settled. The per-step
amounts a feedback shader needs come from u_step_beats (beats per frame), so a look behaves the same at any fps.

Pipeline per frame: look shader into a half-float target (supersample times the output size per axis), then one
output pass: box filter down in linear light, a soft hue-preserving shoulder above 0.85 instead of a hard clip, a
fixed (not animated) 1 LSB dither that fades out toward black so blacks stay exactly 0, and for alpha output straight
alpha taken from brightness (a = max(r, g, b), colour = rgb / a), which composites additively to the same picture.
"""
import re
from pathlib import Path
from typing import Iterator, List, Optional

import moderngl
import numpy as np

from loopkit import seam as _seam

from . import palettes
from . import phase as _ph

GLSL_DIR = Path(__file__).resolve().parent / "glsl"
LUT_SIZE = 256
KNEE = 0.85
CONVERGE_THRESHOLD = 0.35     # mean absolute change of frame 0's 1/8-scale luma (0..255) between passes
MAX_PASSES = 12

VERTEX = """#version 330
void main() {
    vec2 v = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    gl_Position = vec4(v * 2.0 - 1.0, 0.0, 1.0);
}
"""

PRELUDE = """#version 330
uniform vec2 u_res;          // render target size in pixels
uniform float u_phase;       // loop phase, 0 .. 1
uniform vec4 u_seed;         // seed offsets (studio.phase.seed_offsets)
uniform float u_beats;       // beats in the loop
uniform float u_step_beats;  // beats per frame (feedback looks scale their per-frame amounts by this)
uniform sampler2D u_palette; // cyclic palette lookup (repeat wrap)
uniform sampler2D u_prev;    // previous frame (feedback looks)
out vec4 frag;
"""

MAIN = """
void main() {
    vec2 uv = gl_FragCoord.xy / u_res;
    vec2 p = (2.0 * gl_FragCoord.xy - u_res) / u_res.y;
    frag = vec4(max(look(p, uv), vec3(0.0)), 1.0);
}
"""

OUTPUT = """#version 330
uniform sampler2D src;
uniform int ss;
uniform int alpha_mode;
uniform float knee;
out vec4 frag;
float h12(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
void main() {
    ivec2 o = ivec2(gl_FragCoord.xy) * ss;
    vec3 acc = vec3(0.0);
    for (int j = 0; j < 3; j++) for (int i = 0; i < 3; i++) {
        if (i < ss && j < ss) acc += pow(max(texelFetch(src, o + ivec2(i, j), 0).rgb, vec3(0.0)), vec3(2.2));
    }
    vec3 c = pow(acc / float(ss * ss), vec3(1.0 / 2.2));
    float m = max(c.r, max(c.g, c.b));
    if (m > knee) {
        float s = knee + (1.0 - knee) * (1.0 - exp(-(m - knee) / (1.0 - knee)));
        c *= s / m;
        m = s;
    }
    float d = (h12(gl_FragCoord.xy) + h12(gl_FragCoord.xy + 17.17) - 1.0) / 255.0;
    d *= smoothstep(0.0, 6.0 / 255.0, m);           // no dither at black: blacks stay exactly 0
    if (alpha_mode == 1) {
        float a = m;
        vec3 straight = a > 1e-5 ? c / a : vec3(0.0);
        frag = vec4(clamp(straight + d, 0.0, 1.0), clamp(a + d, 0.0, 1.0));
    } else {
        frag = vec4(clamp(c + d, 0.0, 1.0), 1.0);
    }
}
"""

_LINE = re.compile(r"0\((\d+)\)")


def _lib() -> str:
    return (GLSL_DIR / "lib.glsl").read_text(encoding="utf-8")


def build_source(look) -> str:
    """The full fragment shader of a look: prelude, its parameter uniforms, the library, the look, main."""
    decl = "".join(f"uniform float p_{n};\n" for n in look.params)
    return PRELUDE + decl + _lib() + "\n#line 1\n" + look.source + "\n" + MAIN


class Renderer:
    def __init__(self, ctx, size, supersample: int = 1):
        w, h = int(size[0]), int(size[1])
        if w < 1 or h < 1:
            raise ValueError(f"bad size {size!r}")
        if supersample not in (1, 2, 3):
            raise ValueError("supersample must be 1, 2 or 3")
        self.ctx, self.size, self.ss = ctx, (w, h), supersample
        self.rsize = (w * supersample, h * supersample)
        self._targets = []
        for _ in range(2):                                  # ping-pong (feedback needs the previous frame)
            t = ctx.texture(self.rsize, 4, dtype="f2")
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = t.repeat_y = False
            self._targets.append((t, ctx.framebuffer([t])))
        self._cur = 0
        self._out_tex = ctx.texture((w, h), 4)
        self._out_fbo = ctx.framebuffer([self._out_tex])
        self._out_prog = ctx.program(vertex_shader=VERTEX, fragment_shader=OUTPUT)
        self._out_prog["src"].value = 0
        self._out_prog["ss"].value = supersample
        self._out_prog["knee"].value = KNEE
        self._out_vao = ctx.vertex_array(self._out_prog, [])
        self._pal_tex = ctx.texture((LUT_SIZE, 1), 3)
        self._pal_tex.repeat_x, self._pal_tex.repeat_y = True, False
        self._pal_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._progs = {}                                    # look source -> (program, vao)
        self.look, self.prog, self.vao = None, None, None
        self.frames_per_loop, self.beats = 120, 8
        self.warmup: Optional[_ph.Convergence] = None
        self._query = None

    # ------------------------------------------------------------------ setup
    def _program(self, look):
        src = build_source(look)
        hit = self._progs.get(src)
        if hit is None:
            try:
                prog = self.ctx.program(vertex_shader=VERTEX, fragment_shader=src)
            except moderngl.Error as e:
                raise RuntimeError(f"look {look.name!r}: shader failed to compile "
                                   f"(line numbers count from the look's own source):\n{e}") from None
            for n, unit in (("u_palette", 1), ("u_prev", 2)):
                u = prog.get(n, None)
                if u is not None:
                    u.value = unit
            hit = self._progs[src] = (prog, self.ctx.vertex_array(prog, []))
        return hit

    def set_look(self, look, values: Optional[dict] = None, palette: Optional[str] = None, seed: int = 1,
                 beats: int = 8, frames: int = 120) -> None:
        """Choose what to draw. values: authored parameter values (defaults for the rest). frames: frames per loop
        (only feedback looks need it: their per-frame amounts are per beat times u_step_beats)."""
        if frames < 1:
            raise ValueError("frames must be at least 1")
        self.prog, self.vao = self._program(look)
        self.look, self.beats, self.frames_per_loop = look, beats, int(frames)
        self.values = look.values(values or {})
        self.palette = palette or look.palette
        self.seed = int(seed)
        self._pal_tex.write(palettes.lut_bytes(self.palette, LUT_SIZE))
        uni = dict(look.uniforms(self.values, beats))
        uni.update(u_res=(float(self.rsize[0]), float(self.rsize[1])), u_seed=_ph.seed_offsets(self.seed),
                   u_beats=float(beats), u_step_beats=float(beats) / self.frames_per_loop)
        for k, v in uni.items():
            u = self.prog.get(k, None)
            if u is not None:
                u.value = v
        self.reset()

    def reset(self) -> None:
        """Clear the feedback history to black."""
        for _, fbo in self._targets:
            fbo.clear(0.0, 0.0, 0.0, 1.0)
        self.warmup = None

    # ------------------------------------------------------------------ drawing
    def _step(self, p: float) -> None:
        """Draw the look at phase p into the next target (reading the current one as the previous frame)."""
        if self.look is None:
            raise RuntimeError("set_look first")
        u = self.prog.get("u_phase", None)
        if u is not None:
            u.value = float(p)
        src_tex, _ = self._targets[self._cur]
        nxt = 1 - self._cur
        fbo = self._targets[nxt][1]
        fbo.use()
        self.ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self._pal_tex.use(1)
        src_tex.use(2)
        self.vao.render(moderngl.TRIANGLES, vertices=3)
        self._cur = nxt

    def _output(self, alpha: bool) -> np.ndarray:
        self._out_prog["alpha_mode"].value = 1 if alpha else 0
        self._out_fbo.use()
        self._targets[self._cur][0].use(0)
        self._out_vao.render(moderngl.TRIANGLES, vertices=3)
        w, h = self.size
        a = np.frombuffer(self._out_fbo.read(components=4, alignment=1), np.uint8).reshape(h, w, 4)
        return np.ascontiguousarray(a[::-1])

    def render(self, p: float, alpha: bool = False) -> np.ndarray:
        """One frame at phase p as (h, w, 4) uint8 (alpha 255 unless alpha=True). For a feedback look this is one
        step of its history; use frames() for a loop that closes."""
        self._step(p)
        return self._output(alpha)

    def frames(self, n: int, alpha: bool = False, threshold: float = CONVERGE_THRESHOLD,
               max_passes: int = MAX_PASSES) -> Iterator[np.ndarray]:
        """Frames 0 .. n-1 of the loop (frame i at phase i / n). Feedback looks warm up first (see module doc);
        self.warmup then holds the Convergence record (passes, residual, history)."""
        if n < 1:
            raise ValueError("n must be at least 1")
        if self.look is not None and self.look.feedback:
            self.reset()
            conv = _ph.Convergence(threshold, max_passes)
            while True:
                for i in range(n):
                    self._step(_ph.frame_phase(i, n))
                    if i == 0:
                        f0 = _seam.lowres(self._output(False))
                if conv.push(f0):
                    break
            self.warmup = conv
        for i in range(n):
            yield self.render(_ph.frame_phase(i, n), alpha)

    # ------------------------------------------------------------------ timing
    def gpu_ms(self, repeats: int = 20, p: float = 0.37, output: bool = True) -> List[float]:
        """GPU time in milliseconds of `repeats` frames (look pass plus, if output, the output pass, no readback),
        measured with GL timer queries."""
        if self._query is None:
            self._query = self.ctx.query(time=True)
        out = []
        for k in range(repeats):
            with self._query:
                self._step(p + k * 1e-3)
                if output:
                    self._out_prog["alpha_mode"].value = 0
                    self._out_fbo.use()
                    self._targets[self._cur][0].use(0)
                    self._out_vao.render(moderngl.TRIANGLES, vertices=3)
            out.append(self._query.elapsed / 1.0e6)
        return out

    def release(self) -> None:
        for prog, vao in self._progs.values():
            vao.release()
            prog.release()
        self._progs.clear()
        for t, f in self._targets:
            f.release()
            t.release()
        self._targets = []
        for o in (self._out_vao, self._out_prog, self._out_fbo, self._out_tex, self._pal_tex):
            o.release()
        self._query = None                       # moderngl queries have no release; dropped with the context
