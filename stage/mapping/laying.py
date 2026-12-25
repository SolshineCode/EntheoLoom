"""Lays a finished picture (light in rgb, premultiplied, and in a how much of what lies below it hides) over what a window shows already: cover, add, screen or multiply.

`much` is how strongly the layer is there; `master` dims its light alone: what it covers stays covered, or at half master the film would shine through a wall."""
from .blocks import _FULL

FS = """#version 330
uniform sampler2D pic, parts; uniform usampler2D ids; uniform float much, light; uniform int how, cut; uniform vec2 per; uniform vec4 play; out vec4 o;      // how: 0 cover, 1 add, 2 screen, 3 multiply; cut 1: on the walls only
void main(){
  ivec2 at = ivec2(gl_FragCoord.xy); vec4 c = texelFetch(pic, at, 0); float m = much;
  if (cut > 0) {                                                       // the shapes' own numbers, rows from the top
    ivec2 n = textureSize(ids, 0), p = clamp(ivec2(vec2(gl_FragCoord.x, per.y - gl_FragCoord.y) * per.x), ivec2(0), n - 1); int id = int(texelFetch(ids, p, 0).r);
    if (id == 0 || texelFetch(parts, ivec2(1, id - 1), 0).z > 0.01) discard; }
  if (play.x > 0.0) {                                                  // it is lit as the neon is: from the middle outwards, dark at the end of a phrase; and a slow light goes over it. What it hides stays hidden
    vec2 q = vec2(gl_FragCoord.x, per.y - gl_FragCoord.y) / float(textureSize(pic, 0).x), mid = 0.5 * vec2(1.0, float(textureSize(pic, 0).y) / float(textureSize(pic, 0).x));
    float there = smoothstep(0.0, 0.30, play.y + 0.10 - length(q - mid)), go = 0.5 + 0.5 * sin(6.2832 * (0.9 * q.x + 0.6 * q.y - play.z));
    c.rgb *= mix(1.0, 0.10 + 0.90 * there, play.x) * mix(1.0, 0.28 + 0.62 * go * go, play.w); }
  o = how == 3 ? vec4(1.0 - c.a * m + c.rgb * m, 1.0) : vec4(c.rgb * m * light, c.a * m);
}"""


class Laying:
    HOW = dict(alpha=0, add=1, screen=2, multiply=3)

    def __init__(self, ctx):
        import moderngl
        self.ctx, self.mgl = ctx, moderngl
        self.prog = ctx.program(vertex_shader=_FULL, fragment_shader=FS)
        self.vao = ctx.vertex_array(self.prog, [])

    def over(self, tex, target, size, much, master, blend, walls=None, play=(0.0,) * 4):
        """walls: neon's shapes on the card (Neon.field): then only what lies on a wall is covered, and the things before it keep their picture. play: how much it takes part in the
        phrase (0: not at all), how far the phrase has opened (Sweeps.played), where the slow light is (turns), how much of it."""
        gl, ctx, how = self.mgl, self.ctx, self.HOW.get(blend, 0)
        put = dict(pic=0, ids=1, parts=2, much=min(max(float(much), 0.0), 1.0), light=min(max(float(master), 0.0), 1.0), how=how, play=tuple(play), cut=int(walls is not None), per=(walls[3][0] / size[0] if walls else 1.0, float(size[1])))
        for k, v in put.items():
            if k in self.prog:
                self.prog[k].value = v
        tex.use(0)
        if walls is not None:
            walls[1].use(1)
            walls[2].use(2)
        target.use()
        ctx.viewport = (0, 0, *size)
        ctx.enable(gl.BLEND)
        try:
            ctx.blend_func = {0: (gl.ONE, gl.ONE_MINUS_SRC_ALPHA), 1: (gl.ONE, gl.ONE), 2: (gl.ONE, gl.ONE_MINUS_SRC_COLOR), 3: (gl.DST_COLOR, gl.ZERO)}[how]
            self.vao.render(gl.TRIANGLES, vertices=3)
        finally:
            ctx.blend_func = gl.DEFAULT_BLENDING
            ctx.disable(gl.BLEND)

    def release(self):
        self.vao.release()
        self.prog.release()
