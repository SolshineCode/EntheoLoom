"""The picture's colours for the lights (stage.lights): a GRID of averages in linear light, read back without waiting.

What it is: `LightSampler.step(final_output)` runs the compositor's final pass into a small target (once more, at PASS
size), averages every 8 x 8 block of it into one texel of the grid, and copies the grid into a fenced pixel buffer
(stage.render.readback). A copy is collected on a later frame, once the GPU has finished it, so the render thread never
waits. At most the lights' own rate, and nothing at all while no light follows the picture.

The picture is taken before the master (the lights apply it themselves, at once, instead of a few frames late through the
smoothing) and before projection mapping (areas are places in the picture, not on the wall).
"""
import moderngl
import numpy as np

from ..lights.look import GRID
from .readback import Readback

BLOCK = 8
PASS = (GRID[0] * BLOCK, GRID[1] * BLOCK)               # 640 x 360
VERT = """#version 330
void main() { gl_Position = vec4(vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0), 0.0, 1.0); }
"""
FRAG = """#version 330
uniform sampler2D src;
out vec4 frag;
vec3 lin(vec3 c) { return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c)); }
void main() {
    ivec2 at = ivec2(gl_FragCoord.xy) * %d;
    vec3 sum = vec3(0.0);
    for (int y = 0; y < %d; y++) for (int x = 0; x < %d; x++) sum += lin(texelFetch(src, at + ivec2(x, y), 0).rgb);
    frag = vec4(sum / %d.0, 1.0);
}
""" % (BLOCK, BLOCK, BLOCK, BLOCK * BLOCK)


class LightSampler:
    def __init__(self, ctx, lights):
        self.ctx, self.lights = ctx, lights
        self._gl, self._t, self._due = None, 0.0, 0.0
        self.samples = 0

    def _objects(self):
        if self._gl is None:
            ctx = self.ctx
            big, small = ctx.texture(PASS, 4), ctx.texture(GRID, 4, dtype="f2")
            prog = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
            self._gl = dict(big=big, small=small, big_fbo=ctx.framebuffer([big]), small_fbo=ctx.framebuffer([small]), prog=prog,
                            vao=ctx.vertex_array(prog, []), rb=Readback(ctx, dict(readback=0), GRID, dtype="f2"))
        return self._gl

    def step(self, final_output, dt, target):
        """Render thread, after the screen render (final_output: the compositor's (draw, size)). `target` is left bound."""
        self._t += dt
        if self._gl is not None:
            for _, data in self._gl["rb"].poll():
                g = np.frombuffer(data, np.float16).reshape(GRID[1], GRID[0], 4)[::-1, :, :3].astype(np.float32)
                self.lights.push_grid(np.nan_to_num(g, nan=0.0, posinf=1.0, neginf=0.0))
                self.samples += 1
        if final_output is None or not self.lights.wants_picture() or self._t < self._due:
            return
        period = 1.0 / self.lights.rate
        self._due = max(self._due + period, self._t)             # keeps the average rate when frames do not divide it
        o = self._objects()
        try:
            final_output[0](o["big_fbo"], PASS, master=1.0)
            o["small_fbo"].use()
            o["big"].use(0)
            o["prog"]["src"].value = 0
            o["vao"].render(moderngl.TRIANGLES, vertices=3)
            o["rb"].start(o["small_fbo"])
        finally:
            target.use()

    def release(self):
        o, self._gl = self._gl, None
        for k in ("rb", "vao", "prog", "big_fbo", "small_fbo", "big", "small"):
            if o is not None:
                o[k].release()
