"""Hands made of light: a body like dark glass, fine branching lines inside it (stage.mapping.vessels) through which light runs out to the fingertips with the breath,
thin shells of light round it, and behind it an ornament of rings that grows from the palms. The material is stage.mapping.lightbody.

    h = LightHands(ctx)
    tex = h.draw(size, eye, window, bodies, **settings(...))     RGB: the light, A: how much of what lies behind is covered, 0..1

    size      (width, height)        eye     where it is seen from, in the world      window   4 x 4, the world to the window (the first row of the picture is y = -1)
    bodies    [(bones (17, 4, 4), 4 x 4 to the world), ...] as stage.mapping.hands.Hands.bodies gives them

Every clock comes from outside as a phase, so nothing jumps when the show is held."""
import math

import numpy as np

from .blocks import _FULL, _bound
from .lightbody import BLUE, GLSL, GOLD

SKIN_VS = """#version 330
in vec3 pos, nrm; in vec4 bone, much; in vec2 way;
uniform mat4 bones[17], place, window; uniform float puff; out vec3 n, at, own; out vec2 way_;
void main() {
    mat4 m = mat4(0.0); for (int i = 0; i < 4; i++) m += bones[int(bone[i] + 0.5)] * much[i];
    vec3 q = normalize(mat3(m) * nrm); vec4 p = place * vec4((m * vec4(pos, 1.0)).xyz + q * puff, 1.0);
    n = normalize(mat3(place) * q); at = p.xyz; own = pos; way_ = way; gl_Position = window * vec4(p.xyz, 1.0);
}"""

FORM_FS = """#version 330
in vec3 n, at, own; in vec2 way_; uniform vec3 eye; uniform float cm; layout(location = 0) out vec4 a; layout(location = 1) out vec4 b;
void main() { vec3 v = eye - at; a = vec4(normalize(n), way_.x); b = vec4(own * 0.05, length(v) / cm); if (dot(a.xyz, v) < 0.0) a.xyz = -a.xyz; }"""

DEEP_FS = """#version 330
in vec3 n, at, own; in vec2 way_; uniform vec3 eye; uniform float cm; out vec4 o;
void main() { o = vec4((gl_FrontFacing ? -1.0 : 1.0) * length(eye - at) / cm, 0, 0, 0); }"""

SHELL_FS = """#version 330
in vec3 n, at, own; in vec2 way_; uniform vec3 eye, tint; uniform float much; out vec4 o;
void main() { float e = 1.0 - abs(dot(normalize(n), normalize(eye - at))), w = fwidth(e) + 1e-4, line = smoothstep(0.0, 1.0, (e - 0.90) / (0.02 + 1.5 * w)) ; o = vec4(tint * much * line * smoothstep(-26.0, -4.0, own.y), 1.0); }"""

LINE_VS = """#version 330
in vec3 p0, p1; in vec4 b0, b1, w0, w1; in vec4 s;
uniform mat4 bones[17], place, window; uniform vec2 out_; uniform vec3 eye; uniform float cm, wide, phase; flat out vec4 seg; flat out vec2 half_; flat out vec4 v_; out vec2 at;
vec4 put(vec3 p, vec4 b, vec4 w) { mat4 m = mat4(0.0); for (int i = 0; i < 4; i++) m += bones[int(b[i] + 0.5)] * w[i]; return place * vec4((m * vec4(p, 1.0)).xyz, 1.0); }
void main() {
    vec4 A = put(p0, b0, w0), B = put(p1, b1, w1), a = window * vec4(A.xyz, 1), c = window * vec4(B.xyz, 1);
    if (a.w < 1e-4 || c.w < 1e-4) { gl_Position = vec4(2, 2, 2, 1); return; }
    vec2 q0 = (a.xy / a.w * 0.5 + 0.5) * out_, q1 = (c.xy / c.w * 0.5 + 0.5) * out_, d = q1 - q0; float n = length(d); d = n > 1e-4 ? d / n : vec2(1, 0);
    vec2 one = length((window * vec4(A.xyz + vec3(0, cm, 0), 1)).xy / a.w - a.xy / a.w) * 0.5 * out_.yy;      // px a centimetre, nearly
    half_ = wide * one.x * mix(vec2(0.35), vec2(1.0), s.zw); v_ = vec4(s.xy, length(eye - A.xyz) / cm, length(eye - B.xyz) / cm);
    float r = max(max(half_.x, half_.y), 0.6) + 1.5; vec2 q = vec2((gl_VertexID & 1) == 0 ? -r : n + r, (gl_VertexID & 2) == 0 ? -r : r);
    at = q0 + d * q.x + vec2(-d.y, d.x) * q.y; seg = vec4(q0, q1); gl_Position = vec4(at / out_ * 2.0 - 1.0, 0, 1);
}"""

LINE_FS = """#version 330
flat in vec4 seg; flat in vec2 half_; flat in vec4 v_; in vec2 at; uniform sampler2D front; uniform float phase, breath; uniform vec3 gold, ice; out vec4 o;
float surge(float x) { x = fract(x); return exp(-14.0 * x * x) + exp(-90.0 * (1.0 - x) * (1.0 - x)); }
void main() {
    vec2 d = seg.zw - seg.xy, q = at - seg.xy; float t = clamp(dot(q, d) / max(dot(d, d), 1e-6), 0.0, 1.0), r = length(q - t * d), w = mix(half_.x, half_.y, t), along = mix(v_.x, v_.y, t);
    vec4 f = texelFetch(front, ivec2(at), 0); if (f.w <= 0.0) discard;                                       // never beside the hand
    float in_ = max(mix(v_.z, v_.w, t) - f.w, 0.0), faint = min(w / 0.6, 1.0), h = max(w, 0.6);
    if (in_ > 7.0) discard;                                                                                  // of another hand behind this one
    float body = clamp(h + 0.5 - r, 0.0, 1.0), run = surge(phase - along * 1.15), tip = smoothstep(0.80, 1.0, along);
    vec3 c = mix(gold, ice, clamp(1.15 * along - 0.15 + 0.35 * (1.0 - faint), 0.0, 1.0));
    float k = body * faint * exp(-0.28 * in_) * (0.16 + 1.05 * run + tip * (0.12 + 0.5 * breath)); if (k < 0.002) discard;
    o = vec4(c * k, k);
}"""

BODY_FS = """#version 330
""" + GLSL + """
uniform sampler2D form, own, deep, lines; uniform vec3 eye; uniform float phase, breath, bright; uniform vec2 out_; uniform vec4 palms[2]; uniform mat3 look; out vec4 o;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy); vec4 f = texelFetch(form, p, 0), q = texelFetch(own, p, 0); if (q.w <= 0.0) { o = vec4(0); return; }
    vec2 e = 1.0 / out_; float thick = abs(texture(deep, gl_FragCoord.xy * e).r);
    LightBody b = lb_spot(q.xyz, look * f.xyz, vec3(0, 0, 1)); b.along = f.w; b.thick = clamp(thick / 7.0, 0.0, 1.0); b.px = 0.0015;
    float palm = exp(-pow(length((q.xyz - vec3(0.0, 0.235, -0.02)) * vec3(1.0, 1.0, 0.6)) / 0.085, 2.0)); b.heart = palm * (0.45 + 0.55 * breath); b.inner = clamp(texelFetch(lines, p, 0).a, 0.0, 1.0);
    o = vec4((lb_body(b, phase) + 0.5 * lb_rings(b, 34.0, phase)) * bright, 1.0);
}"""

SOFT_FS = """#version 330
uniform sampler2D from; uniform vec2 way; out vec4 o;
void main() { vec2 uv = gl_FragCoord.xy / vec2(textureSize(from, 0)); vec4 c = texture(from, uv) * 0.19648;
    c += (texture(from, uv + way * 1.41176) + texture(from, uv - way * 1.41176)) * 0.29691; c += (texture(from, uv + way * 3.29412) + texture(from, uv - way * 3.29412)) * 0.09447;
    c += (texture(from, uv + way * 5.17647) + texture(from, uv - way * 5.17647)) * 0.01038; o = c; }"""

ALL_FS = """#version 330
""" + GLSL + """
uniform sampler2D body, lines, shells, g1, g2, g3; uniform vec2 out_; uniform float bright, grow, age, halo; uniform vec4 heart; out vec4 o;
void main() {
    vec2 uv = gl_FragCoord.xy / out_; ivec2 p = ivec2(gl_FragCoord.xy); vec4 b = texelFetch(body, p, 0), l = texelFetch(lines, p, 0); vec3 s = texelFetch(shells, p, 0).rgb;
    float m = max(l.r, max(l.g, l.b)); vec3 glow = 0.55 * texture(g1, uv).rgb + 0.50 * texture(g2, uv).rgb + 0.55 * texture(g3, uv).rgb;
    vec2 h = (gl_FragCoord.xy - heart.xy) / heart.z; float dark = 1.0 - 0.75 * texture(g2, uv).a;                 // the ornament keeps a breath's distance from the hands
    vec3 c = b.rgb + bright * (mix(l.rgb, vec3(m), 0.45 * smoothstep(0.5, 1.2, m)) + (1.0 - 0.8 * b.a) * s + glow + halo * (1.0 - b.a) * dark * lb_halo(h, grow, age));
    float top = max(c.r, max(c.g, c.b)); c *= top > 0.75 ? (0.75 + 0.25 * (1.0 - exp(-(top - 0.75) / 0.25))) / top : 1.0; c *= smoothstep(0.0012, 0.008, top);
    o = vec4(lb_dither(c, gl_FragCoord.xy), b.a);
}"""

SHELLS = ((0.28, 0.42, GOLD), (0.75, 0.24, (0.75, 0.35, 0.90)), (1.45, 0.15, BLUE), (2.4, 0.08, BLUE))      # cm outside the skin, how bright, its colour


class LightHands:
    def __init__(self, ctx):
        import moderngl
        self.ctx, self.mgl, self.targets, self.mesh = ctx, moderngl, {}, None
        skin = lambda fs: ctx.program(vertex_shader=SKIN_VS, fragment_shader=fs)
        self.form, self.deep, self.shell = skin(FORM_FS), skin(DEEP_FS), skin(SHELL_FS)
        self.line = ctx.program(vertex_shader=LINE_VS, fragment_shader=LINE_FS)
        self.full = {k: ctx.program(vertex_shader=_FULL, fragment_shader=v) for k, v in dict(body=BODY_FS, soft=SOFT_FS, all=ALL_FS).items()}
        self.vaos = {k: ctx.vertex_array(p, []) for k, p in self.full.items()}

    def release(self):
        for o in (*self.vaos.values(), *self.full.values(), *(self.mesh or ()), self.form, self.deep, self.shell, self.line, *(x for t in self.targets.values() for x in t[1:])):
            o.release()
        self.vaos, self.full, self.mesh, self.targets = {}, {}, None, {}

    def _made(self):
        if self.mesh is None:
            from .hands import skin
            from .vessels import pieces, skin_along, tree
            rows, tri = skin()
            rows = np.concatenate([rows[:, :6], rows[:, 8:16], skin_along()[:, None], 0 * rows[:, :1]], 1).astype("f4")
            vbo, ibo, lines = self.ctx.buffer(rows.tobytes()), self.ctx.buffer(tri.tobytes()), self.ctx.buffer(pieces(tree()).tobytes())
            one = lambda p: self.ctx.vertex_array(p, [(vbo, *self._spec(p, (("3f", "pos"), ("3f", "nrm"), ("4f", "bone"), ("4f", "much"), ("2f", "way"))))], index_buffer=ibo)
            self.count = len(pieces(tree()))
            self.mesh = (one(self.form), one(self.deep), one(self.shell),
                         self.ctx.vertex_array(self.line, [(lines, "3f 3f 4f 4f 4f 4f 4f /i", "p0", "p1", "b0", "b1", "w0", "w1", "s")]), vbo, ibo, lines)
        return self.mesh

    @staticmethod
    def _spec(prog, parts):
        """What a program does not read (the compiler has taken it out) is stepped over."""
        have = set(prog)
        return (" ".join(f if n in have else f"{4 * int(f[0])}x" for f, n in parts), *(n for _, n in parts if n in have))

    def _target(self, name, size, colours=(4,), depth=False, dtype="f2"):
        t = self.targets.get(name)
        if t is None or t[0] != size:
            for o in (t or ())[1:]:
                o.release()
            tex = [self.ctx.texture(size, n, dtype=dtype) for n in colours]
            for x in tex:
                x.repeat_x = x.repeat_y = False
                x.filter = (self.mgl.LINEAR,) * 2
            d = [self.ctx.depth_renderbuffer(size)] if depth else []
            t = self.targets[name] = (size, self.ctx.framebuffer(tex, *d), *tex, *d)
        return t

    @staticmethod
    def _set(p, values):
        for k, v in values.items():
            if k in p:
                if isinstance(v, np.ndarray):
                    p[k].write(np.asarray(v, "f4").tobytes()[:4 * p[k].dimension * p[k].array_length])
                else:
                    p[k].value = v

    def _run(self, name, target, **values):
        self._set(self.full[name], values)
        target[1].use()
        self.ctx.viewport = (0, 0, *target[0])
        self.vaos[name].render(self.mgl.TRIANGLES, vertices=3)

    def draw(self, size, eye, window, bodies, s, look=None):
        ctx, mgl, back = self.ctx, self.mgl, _bound(self.ctx)
        size = tuple(int(x) for x in size)
        form, deep, shell, line = self._made()[:4]
        window = np.asarray(window, float)
        cm = float(np.linalg.norm(np.asarray(bodies[0][1])[:3, 1])) if bodies else 1.0
        common = dict(s, eye=tuple(float(x) for x in eye), window=window.T, out_=tuple(map(float, size)), cm=cm, look=np.asarray(np.eye(3) if look is None else look).T, gold=GOLD, ice=BLUE)
        hands = [dict(bones=np.asarray(b).transpose(0, 2, 1), place=np.asarray(m).T) for b, m in bodies]
        T = {k: self._target(k, size, *a) for k, a in dict(form=((4, 4), True), deep=((1,),), lines=((4,),), shells=((4,),), body=((4,),)).items()}
        full = lambda t: (t[1].use(), setattr(ctx, "viewport", (0, 0, *size)))
        ctx.disable(mgl.BLEND | mgl.CULL_FACE)
        try:
            full(T["form"])
            T["form"][1].clear(0, 0, 0, 0, depth=1.0)
            ctx.enable(mgl.DEPTH_TEST)
            self._set(self.form, common)
            for h in hands:
                self._set(self.form, h)
                form.render(mgl.TRIANGLES)
            ctx.disable(mgl.DEPTH_TEST)
            ctx.enable(mgl.BLEND)
            ctx.blend_equation, ctx.blend_func = mgl.FUNC_ADD, (mgl.ONE, mgl.ONE)
            full(T["deep"])                                                # from its front to its back, all of it added up
            T["deep"][1].clear()
            self._set(self.deep, dict(common, puff=0.0))
            for h in hands:
                self._set(self.deep, h)
                deep.render(mgl.TRIANGLES)
            ctx.blend_equation = mgl.MAX
            full(T["shells"])
            T["shells"][1].clear()
            for far, much, tint in SHELLS:
                self._set(self.shell, dict(common, puff=far * (1 + 0.12 * s["breath"]), much=much * s["bright"] * (0.75 + 0.5 * s["breath"]), tint=tint))
                for h in hands:
                    self._set(self.shell, h)
                    shell.render(mgl.TRIANGLES)
            full(T["lines"])
            T["lines"][1].clear()
            T["form"][3].use(0)
            self._set(self.line, dict(common, front=0))
            for h in hands:
                self._set(self.line, h)
                line.render(mgl.TRIANGLE_STRIP, vertices=4, instances=self.count)
        finally:
            ctx.blend_equation, ctx.blend_func = mgl.FUNC_ADD, mgl.DEFAULT_BLENDING
            ctx.disable(mgl.BLEND)
            ctx.disable(mgl.DEPTH_TEST)
        for i, t in enumerate((T["form"][2], T["form"][3], T["deep"][2], T["lines"][2])):
            t.use(i)
        self._run("body", T["body"], form=0, own=1, deep=2, lines=3, **common)
        come = T["lines"]
        for i, k in enumerate((2, 3, 4)):
            small = (max(come[0][0] // k, 2), max(come[0][1] // k, 2))
            a, b = self._target(f"a{i}", small), self._target(f"b{i}", small)
            for src, dst, way in ((come, a, (1.0 / small[0], 0.0)), (a, b, (0.0, 1.0 / small[1])), (b, a, (1.6 / small[0], 0.0)), (a, b, (0.0, 1.6 / small[1]))):
                src[2].use(0)
                self._run("soft", dst, **{"from": 0, "way": way})
            come = b
        at = [window @ np.append((np.asarray(m) @ np.array([0.0, 4.7, -0.5, 1.0]))[:3], 1.0) for _, m in bodies]      # the middle between the palms: from there the rings grow
        at = np.mean([(q[:2] / q[3] * 0.5 + 0.5) * size for q in at if q[3] > 1e-4] or [(size[0] / 2, size[1] / 2)], 0)
        out = self._target("all", size, (4,), False)
        for i, t in enumerate((T["body"], T["lines"], T["shells"], self.targets["b0"], self.targets["b1"], self.targets["b2"])):
            t[2].use(i)
        self._run("all", out, body=0, lines=1, shells=2, g1=3, g2=4, g3=5, heart=(float(at[0]), float(at[1]), s["reach"] * size[1], 0.0), **common)
        if back is not None and hasattr(back.mglo, "use"):              # (it may have been one of ours, of another size)
            back.use()
        return out[2]


def settings(breath, bright=1.0, halo=0.8, grow=1.0, reach=0.62):
    """breath: how many breaths since the beginning, evenly growing; light runs out along the lines once a breath. halo: how strong the rings are; grow: 0..1 how far they have come;
    reach: how large they are, in heights of the picture."""
    return dict(phase=breath % 1.0, age=breath / 16.0 % 1.0, breath=0.5 - 0.5 * math.cos(2 * math.pi * (breath % 1.0)), bright=bright, halo=halo, grow=grow, reach=reach)
