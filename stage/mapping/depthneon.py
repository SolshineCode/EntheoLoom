"""Neon that knows depth: lines of light along the true form of whatever stands there (stage.mapping.strokes), over bodies that are nearly dark.

    d = DepthNeon(ctx); d.use(DepthNeon.prepared(form, relief, table, tone))      once a scan; `prepared` in a thread of its own
    tex = d.draw(size, settings(...))                 a texture for the whole output, black where nothing is

The lines are glass tubes with a sheen like brushed metal that wanders as the light turns; feathers unfold slowly from their middle and sink back; sparks run along the
threads, go behind what stands before the wall and come out again at the right time; and a wave of light travels from what is near to what is far, over everything at
once, because each spot knows its distance. Every clock comes from outside, 0..1 and 0 again, so nothing jumps when the show is held."""
import math
from typing import NamedTuple

import numpy as np

from .blocks import _FULL, _bound

GOLD, ICE = (1.0, 0.82, 0.45), (0.55, 0.80, 1.0)                  # the lines that carry, and the finest
WARM, ROSE, DEEP = (1.0, 0.45, 0.22), (0.75, 0.35, 0.90), (0.16, 0.20, 0.95)      # near, between, far

LINES_VS = """#version 330
in vec4 p; in vec2 z; in vec3 s; in vec2 a; in vec3 w;
uniform vec2 out_; uniform float most, px, sweep, breath, sparks, turn, bright; uniform vec2 range; uniform vec3 near_, mid_, far_, rim_, spark_; uniform float unfold, wave; uniform vec2 levels;
flat out vec4 seg; flat out float half_; out vec2 at; flat out vec4 c0, c1; 
const float TAU = 6.2831853;
float bump(float x, float wide) { x = abs(fract(x + 0.5) - 0.5) / wide; return exp(-x * x); }
vec4 light(float z, float s, float long_, float a, vec2 d) {
    float kind = w.y, own = w.z, far = clamp((z - range.x) / max(range.y - range.x, 1e-3), 0.0, 1.0), k, t = s / max(long_, 1.0);
    float passing = bump(far * 0.86 + 0.07 - sweep, 0.115) + 0.30 * (1.0 - smoothstep(0.0, 0.30, fract(sweep - far * 0.86 - 0.07)));      // the wave, and what it leaves behind
    passing *= wave;
    vec3 c = far < 0.5 ? mix(near_, mid_, far * 2.0) : mix(mid_, far_, far * 2.0 - 1.0);
    float nearer = mix(levels.x, levels.y, smoothstep(0.05, 0.75, far)), h = abs(dot(d, vec2(cos(turn), sin(turn)))), sheen = pow(max(1.0 - h * h, 0.0), 7.0);      // brushed metal: brightest where it lies across the light
    float open = 0.5 + 0.5 * sin(TAU * (own + unfold)), mid = abs(2.0 * t - 1.0);
    if (kind < 0.5) { k = 0.50 + 0.12 * breath + 0.75 * passing; c = mix(rim_, c, 0.30 + 0.45 * far); }
    else if (kind < 1.5) { k = (1.0 - smoothstep(open - 0.25, open + 0.35, mid * 0.9)) * (0.40 + 0.75 * sheen) + 0.60 * passing; c = mix(c, spark_, 0.12 + 0.25 * sheen); }
    else if (kind < 2.5) { k = 0.24 + 0.50 * sheen + 0.45 * passing; c = mix(c, spark_, 0.55); }
    else if (kind < 3.5) { k = 0.10 + 0.60 * passing; c = mix(c, spark_, 0.4); }
    else if (kind < 4.5) { float x = s / most - sparks * (own > 0.5 ? 1.0 : -1.0) + own * 7.0, b = bump(x * 2.0, 0.055); k = 0.045 + 1.0 * b + 0.15 * passing; c = mix(c, spark_, clamp(b, 0.0, 1.0)); }
    else if (kind < 5.5) { float x = fract(s / 420.0 - sparks * 9.0 + own), b = smoothstep(0.0, 0.05, x) * exp(-x * 4.5); k = 0.36 + 0.95 * b + 0.65 * passing; c = mix(c, rim_, 0.78); }      // quickly in, slowly out
    else { float x = bump(s / 11.0 + own * 5.0, 0.22); k = x * (0.22 + 0.5 * breath * open + 0.4 * passing); c = spark_; }
    return vec4(c * k * a * bright * nearer, 1.0);
}
void main() {
    vec2 A = p.xy * px, B = p.zw * px; vec2 d = B - A; float n = length(d); d = n > 1e-4 ? d / n : vec2(1, 0);
    float thick = w.y > 4.5 && w.y < 5.5 ? mix(1.45, 0.60, clamp(s.x / max(s.z, 1.0), 0.0, 1.0)) : 1.0;      // from root to tip
    half_ = max(w.x * px * thick, 0.62); float r = half_ + 1.5;
    vec2 q = vec2((gl_VertexID & 1) == 0 ? -r : n + r, (gl_VertexID & 2) == 0 ? -r : r);
    at = A + d * q.x + vec2(-d.y, d.x) * q.y; seg = vec4(A, B);
    c0 = light(z.x, s.x, s.z, a.x, d); c1 = light(z.y, s.y, s.z, a.y, d);
    gl_Position = vec4(at / out_ * 2.0 - 1.0, 0, 1);
}"""

LINES_FS = """#version 330
flat in vec4 seg; flat in float half_; in vec2 at; flat in vec4 c0, c1; out vec4 o;
void main() {
    vec2 d = seg.zw - seg.xy, q = at - seg.xy; float t = clamp(dot(q, d) / max(dot(d, d), 1e-6), 0.0, 1.0), r = length(q - t * d);
    float body = clamp(half_ + 0.5 - r, 0.0, 1.0), round_ = sqrt(clamp(1.0 - pow(min(r, half_) / (half_ + 0.4), 2.0), 0.0, 1.0));
    vec3 c = mix(c0.rgb, c1.rgb, t) * body * (0.35 + 0.65 * round_); if (max(c.r, max(c.g, c.b)) < 0.002) discard;
    o = vec4(c, round_);
}"""

BODY_FS = """#version 330
uniform sampler2D facing, form; uniform vec2 out_, cells; uniform float step_, reach, sweep, bright; uniform vec3 lamp, near_, mid_, far_, rim_; uniform vec2 range, levels; uniform float wave; out vec4 o;
float bump(float x, float wide) { x = abs(fract(x + 0.5) - 0.5) / wide; return exp(-x * x); }
void main() {
    vec2 uv = gl_FragCoord.xy * reach / (step_ * cells); vec4 n = texture(facing, uv), f = texture(form, uv); float here = smoothstep(0.45, 0.75, f.b), l = length(n.xyz);
    if (here < 0.01 || l < 0.2) { o = vec4(0, 0, 0, 1); return; }
    vec3 N = n.xyz / l; float far = clamp((f.r - range.x) / max(range.y - range.x, 1e-3), 0.0, 1.0);
    vec3 H = normalize(lamp + vec3(0, 0, -1)); float lit = max(dot(N, lamp), 0.0), gloss = pow(max(dot(N, H), 0.0), 26.0), side = pow(clamp(1.0 + N.z, 0.0, 1.0), 2.0);
    float tone = f.a > 0.0 ? f.a : far; vec3 c = tone < 0.5 ? mix(near_, mid_, tone * 2.0) : mix(mid_, far_, tone * 2.0 - 1.0); float out1 = smoothstep(0.002, 0.03, n.w);                                      // the bare wall stays dark, things have a body
    o = vec4(here * bright * out1 * mix(levels.x, 0.6 * levels.y, far) * (c * (0.014 + 0.060 * lit * lit + 0.050 * side) + rim_ * 0.045 * gloss + c * 0.10 * wave * bump(far * 0.86 + 0.07 - sweep, 0.115)), 1);
}"""

SOFT_FS = """#version 330
uniform sampler2D from; uniform vec2 way; out vec4 o;
void main() { vec2 uv = gl_FragCoord.xy / vec2(textureSize(from, 0)); vec3 c = texture(from, uv).rgb * 0.19648; 
    c += (texture(from, uv + way * 1.41176).rgb + texture(from, uv - way * 1.41176).rgb) * 0.29691; c += (texture(from, uv + way * 3.29412).rgb + texture(from, uv - way * 3.29412).rgb) * 0.09447;
    c += (texture(from, uv + way * 5.17647).rgb + texture(from, uv - way * 5.17647).rgb) * 0.01038; o = vec4(c, 1); }"""

SMALL_FS = """#version 330
uniform sampler2D from; uniform vec2 out_; out vec4 o;
void main() { vec2 uv = gl_FragCoord.xy / out_, e = 0.25 * vec2(2.0) / (2.0 * out_); o = vec4(0.25 * (texture(from, uv + e).rgb + texture(from, uv - e).rgb + texture(from, uv + vec2(e.x, -e.y)).rgb + texture(from, uv + vec2(-e.x, e.y)).rgb), 1); }"""

ALL_FS = """#version 330
uniform sampler2D lines, body, g1, g2, g3; uniform vec2 out_; out vec4 o;
float grain(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
void main() {
    vec2 at = vec2(gl_FragCoord.x, out_.y - gl_FragCoord.y), uv = at / out_; vec4 q = texelFetch(lines, ivec2(at), 0); vec3 l = q.rgb; float m = max(l.r, max(l.g, l.b)), core = q.a;      // up to here the first row was the top
    vec3 c = mix(l, vec3(m), 0.55 * smoothstep(0.35, 1.2, m) * core * core) + texture(body, uv).rgb + 0.55 * texture(g1, uv).rgb + 0.50 * texture(g2, uv).rgb + 0.60 * texture(g3, uv).rgb;
    float top = max(c.r, max(c.g, c.b)); c *= top > 0.75 ? (0.75 + 0.25 * (1.0 - exp(-(top - 0.75) / 0.25))) / top : 1.0;            // strong light bends off and keeps its colour
    c *= smoothstep(0.0015, 0.010, top);                                                                                          // and the ground stays black
    float d = grain(gl_FragCoord.xy) + grain(gl_FragCoord.xy + 71.7) - 1.0; o = vec4(max(c + d / 255.0 * step(0.004, max(c.r, max(c.g, c.b))), 0.0), 1);
}"""


class Ready(NamedTuple):
    form: object               # stage.mapping.forms.Form
    count: int                 # pieces of line
    range: tuple               # how near and how far away things are
    pictures: tuple            # the bytes of two RGBA16F pictures: facing and height; the form and the tone
    table: bytes


class DepthNeon:
    def __init__(self, ctx):
        import moderngl
        self.ctx, self.mgl, self.targets, self.scan, self.count = ctx, moderngl, {}, None, 0
        self.lines = ctx.program(vertex_shader=LINES_VS, fragment_shader=LINES_FS)
        self.full = {k: ctx.program(vertex_shader=_FULL, fragment_shader=v) for k, v in dict(body=BODY_FS, soft=SOFT_FS, small=SMALL_FS, all=ALL_FS).items()}
        self.vaos = {k: ctx.vertex_array(p, []) for k, p in self.full.items()}
        self.made, self.tex = None, ()

    def release(self):
        for o in (*self.vaos.values(), *self.full.values(), *(self.made or ()), self.lines, *self.tex, *(x for t in self.targets.values() for x in t[1:])):
            o.release()
        self.vaos, self.full, self.made, self.tex, self.targets = {}, {}, None, (), {}

    @staticmethod
    def prepared(form, relief, table, tone=None):
        """What `use` puts on the card, worked out anywhere: this takes too long for a frame. tone: strokes.tone, for bodies coloured from root to tip."""
        rows, cols = form.data.shape[:2]
        m = form.data[..., 2] > 0.5
        range_ = tuple(float(x) for x in np.percentile(form.data[..., 0][m], [1, 99])) if m.any() else (0.0, 1.0)
        tone = np.full((rows, cols), -1.0) if tone is None else tone
        pics = tuple(np.ascontiguousarray(a, "f2").tobytes() for a in (np.dstack([relief.normal, relief.height]), np.dstack([np.nan_to_num(form.data[..., :3]), tone])))
        return Ready(form, len(table), range_, pics, np.ascontiguousarray(table, "f4").tobytes())

    def use(self, ready):
        """Takes the lines and the form of a scan over. Drops the ones before."""
        for o in (*(self.made or ()), *self.tex):
            o.release()
        self.scan, self.count, self.range, self.made, self.tex = ready.form, ready.count, ready.range, None, ()
        rows, cols = ready.form.data.shape[:2]
        tex = [self.ctx.texture((cols, rows), 4, a, dtype="f2") for a in ready.pictures]
        for t in tex:
            t.filter, t.repeat_x, t.repeat_y = (self.mgl.LINEAR,) * 2, False, False
        self.tex = tuple(tex)
        if self.count:
            vbo = self.ctx.buffer(ready.table)
            self.made = (self.ctx.vertex_array(self.lines, [(vbo, "4f 2f 3f 2f 3f /i", "p", "z", "s", "a", "w")]), vbo)

    def _target(self, name, size):
        t = self.targets.get(name)
        if t is None or t[0] != size:
            for o in (t or ())[1:]:
                o.release()
            tex = self.ctx.texture(size, 4, dtype="f1" if name == "all" else "f2")
            tex.repeat_x = tex.repeat_y = False
            tex.filter = (self.mgl.LINEAR,) * 2
            t = self.targets[name] = (size, self.ctx.framebuffer([tex]), tex)
        return t

    @staticmethod
    def _set(p, values):
        for k, v in values.items():
            if k in p:
                p[k].value = v

    def _run(self, name, target, **values):
        self._set(self.full[name], values)
        target[1].use()
        self.ctx.viewport = (0, 0, *target[0])
        self.vaos[name].render(self.mgl.TRIANGLES, vertices=3)

    def draw(self, size, s):
        """size: (width, height). s: what `settings` gives. The first row of the texture is the bottom of the picture, as everywhere on the card."""
        ctx, mgl, back, f = self.ctx, self.mgl, _bound(self.ctx), self.scan
        size = tuple(int(x) for x in size)
        s = dict(s, range=self.range, out_=tuple(map(float, size)))
        ctx.disable(mgl.BLEND)
        ctx.disable(mgl.DEPTH_TEST)
        for i, t in enumerate(self.tex):
            t.use(i)
        rows, cols = f.data.shape[:2]
        body = self._target("body", (max(size[0] // 2, 1), max(size[1] // 2, 1)))
        self._run("body", body, facing=0, form=1, cells=(float(cols), float(rows)), step_=float(f.step), reach=f.size[0] / body[0][0], **s)
        lines = self._target("lines", size)
        lines[1].use()
        ctx.viewport = (0, 0, *size)
        lines[1].clear()
        if self.count:
            self._set(self.lines, dict(s, px=size[0] / f.size[0], most=float(f.size[0])))
            ctx.enable(mgl.BLEND)
            ctx.blend_equation = mgl.MAX                                   # tubes that cross do not add up
            ctx.blend_func = (mgl.ONE, mgl.ONE)
            try:
                self.made[0].render(mgl.TRIANGLE_STRIP, vertices=4, instances=self.count)
            finally:
                ctx.blend_equation, ctx.blend_func = mgl.FUNC_ADD, mgl.DEFAULT_BLENDING
                ctx.disable(mgl.BLEND)
        come = lines
        for i, k in enumerate((2, 4, 4)):                                  # three glows, each wider
            small = (max(come[0][0] // k if i else size[0] // 2, 2), max(come[0][1] // k if i else size[1] // 2, 2))
            come[2].use(0)
            a, b = self._target(f"a{i}", small), self._target(f"g{i + 1}", small)
            self._run("small", a, **{"from": 0, "out_": tuple(map(float, small))})
            for src, dst, way in ((a, b, (1.0 / small[0], 0.0)), (b, a, (0.0, 1.0 / small[1])), (a, b, (1.6 / small[0], 0.0)), (b, a, (0.0, 1.6 / small[1]))):
                src[2].use(0)
                self._run("soft", dst, **{"from": 0, "way": way})
            self.targets[f"a{i}"], self.targets[f"g{i + 1}"] = self.targets[f"g{i + 1}"], self.targets[f"a{i}"]
            come = self.targets[f"g{i + 1}"]
        out = self._target("all", size)
        for i, n in enumerate(("lines", "body", "g1", "g2", "g3")):
            self.targets[n][2].use(i)
        self._run("all", out, lines=0, body=1, g1=2, g2=3, g3=4, out_=tuple(map(float, size)))
        if back is not None and hasattr(back.mglo, "use"):              # (it may have been one of ours, of another size)
            back.use()
        return out[2]


def settings(v, t, passed, loud=0.0):
    """The numbers of one frame. v: the room's controls; t: the look's own seconds, which stand still in a freeze; passed: how many waves have gone; loud: 0..1, slow."""
    from .blocks import _colour
    turn = 2 * math.pi * (t / 47.0 % 1.0)
    lamp = np.array([math.cos(turn), 0.55 * math.sin(turn) - 0.35, -0.9])
    near, mid, far, rim, spark, h, wide = WARM, ROSE, DEEP, GOLD, ICE, v["room_hue"], v["room_range"]
    if h > 0.004:
        near, mid, far = (tuple(0.08 + 0.92 * _colour((h + k * wide) % 1.0)) for k in (0.0, 0.30, 0.55))
        rim, spark = tuple(0.18 + 0.82 * _colour(h)), tuple(0.22 + 0.78 * _colour((h + 0.45 * wide) % 1.0))
    bright = v["room_strength"] * (0.88 + 0.5 * v["room_music"] * loud)
    return dict(sweep=passed % 1.0, breath=0.5 - 0.5 * math.cos(2 * math.pi * (t / 7.0 % 1.0)), unfold=t / 23.0 % 1.0, sparks=t / 31.0 % 1.0, turn=0.5 * turn, bright=bright,
                lamp=tuple(lamp / np.linalg.norm(lamp)), near_=near, mid_=mid, far_=far, rim_=rim, spark_=spark, levels=(v["room_near"], v["room_far"]), wave=v["room_pass"] / 0.6)
