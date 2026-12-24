"""Draws a scene's figures into the real room, and the light things answer with.

    d = Drawer(ctx, models_dir);  tex = d.draw(show, size)          RGBA, straight alpha, for a window or picture of `size`; None while there is nothing to see

    Show        what one frame needs: figures and marks (stage.play.engine.Frame), things (stage.play.room.Room), space (stage.mapping.facing.Space: the walls and the viewer's place)

A figure stands at its place on the wall and out from it towards the viewer, turned by the one rule of stage.mapping.facing. What is inside the wall is not seen. Every thing hides it exactly to the
thing's outline, but the one it stands before. All figures share one target with 4 samples, so a second figure costs its triangles and hardly more."""
import math
import threading
from typing import NamedTuple

import numpy as np

from ..mapping.blocks import _bound
from ..mapping.hiding import GLSL, Veil
from .at import colour

SIZES = 4                      # targets kept: the wall, the picture, the preview, the tab
MARKS = 8                      # answers at once
LOOKS = ("glow", "neon", "solid")
ANSWERS = dict(ripple=1, tremble=2, glow=3, sparks=4)
OWN = dict(wall="ripple", ceiling="ripple", cloth="ripple", leaf="tremble", plant="tremble")      # how a kind of thing answers by itself; the others glow
MOST_TRIANGLES = 200000


class Show(NamedTuple):
    figures: tuple
    marks: tuple
    things: object             # stage.play.room.Room
    space: object
    troupes: dict = {}


_VEIL = GLSL + """
uniform int before, front;       // the one thing it stands before; 1: before everything
float seen(){ if (front == 1 && veil_at().y < 254.5) return 1.0; return veil(float(before)); }"""
VS = """#version 330
in vec3 pos; in vec3 nrm; in vec3 col; in vec2 of; uniform mat4 place, window; uniform vec4 near_; uniform mat3 turn;
out vec3 n; out vec3 c; out vec2 o; out vec3 at;
void main(){ vec4 p = place * vec4(pos, 1.0); n = turn * nrm; c = col; o = of; at = pos; float d = dot(near_, p); vec4 q = window * p; q.z = (2.0 * d - 1.0) * q.w; gl_Position = q; }"""
FS = """#version 330
in vec3 n; in vec3 c; in vec2 o; in vec3 at; uniform vec3 hue; uniform float light, shown; uniform int look; out vec4 f;
""" + _VEIL + """
void main(){ vec3 m = normalize(n); float v = clamp(m.z, 0.0, 1.0), rim = pow(1.0 - v, 2.0), lamp = 0.35 + 0.65 * clamp(dot(m, normalize(vec3(-0.4, 0.7, 0.6))), 0.0, 1.0);
  vec3 own = o.x > 1.5 ? vec3(1.0) : o.x > 0.5 ? vec3(0.02, 0.02, 0.03) : c * mix(hue, vec3(1.0), 0.12), x;
  if (o.x > 0.5 && o.x < 1.5) x = own + 0.10 * hue * rim;
  else if (look == 0) x = own * (0.35 + 0.65 * v + o.y) * (0.65 + 0.7 * light) + hue * rim * 0.9 + vec3(0.25) * pow(v, 6.0) * light;
  else if (look == 1) { float t = at.y * 7.0, g = max(fwidth(t), 1e-4), l = 1.0 - smoothstep(0.7, 1.7, abs(fract(t) - 0.5) / g); x = hue * (smoothstep(0.35, 0.85, 1.0 - v) * 1.25 + 0.65 * l) * (0.6 + 0.6 * light) + (o.x > 1.5 ? vec3(1.0) : vec3(0.0)); }
  else x = own * lamp * (0.7 + 0.5 * light) + hue * rim * 0.35;
  float a = seen() * shown; f = vec4(min(x, vec3(1.0)) * a, a); }"""
HALO_VS = """#version 330
uniform vec4 box; out vec2 q; void main(){ q = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0; gl_Position = vec4(box.xy + q * box.zw, 0.0, 1.0); }"""
HALO_FS = """#version 330
in vec2 q; uniform vec3 hue; uniform float much; out vec4 f;
""" + _VEIL + """
void main(){ float r = dot(q, q); if (r > 1.0) discard; float g = pow(1.0 - r, 3.0); f = vec4(hue * g * much * seen(), 0.0); }"""
FULL = "#version 330\nvoid main(){ gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0, 0.0, 1.0); }"
LAST_FS = ("""#version 330
uniform sampler2D figs; uniform vec2 S; uniform int many;       // S: things' px
uniform vec4 mark[MARKS_], how[MARKS_];              // px of the touch, whose, which answer; age, how much, hue, a number of its own
out vec4 f;
""" + GLSL + """
vec3 hsv(float h){ return clamp(abs(fract(h + vec3(0.0, 2.0, 1.0) / 3.0) * 6.0 - 3.0) - 1.0, 0.0, 1.0) * 0.85 + 0.15; }
float hash(vec2 p){ return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
void main(){ vec4 c = texelFetch(figs, ivec2(gl_FragCoord.xy), 0);
  if (many > 0) { vec2 p = vec2(gl_FragCoord.x, veil_k.y - gl_FragCoord.y) * veil_k.x, w_ = veil_at(); int n = int(w_.y); float d = w_.x, u = S.x / 1280.0; if (d > 0.0) n = 0;
    for (int i = 0; i < many; i++) { int mine = int(mark[i].z), kind = int(mark[i].w); bool wall = mine > 199; if (wall ? n != 0 : (n != mine && kind != 4)) continue;
      float a = how[i].x, much = how[i].y, r = length(p - mark[i].xy), on = smoothstep(0.0, 0.07, a), l = 0.0; vec3 h = hsv(how[i].z);
      if (kind == 1) { float w = (4.0 + 5.0 * a) * u; for (int k = 0; k < 3; k++) { float R = (a - 0.16 * float(k)) * 330.0 * u; if (R > 0.0) l += exp(-pow((r - R) / w, 2.0)) * (1.0 - 0.28 * float(k)); } l *= exp(-1.9 * a); }
      else if (kind == 2) { float q = -d / (7.0 * u) + 1.2 * sin(26.0 * a + r * 0.03 / u) * exp(-2.2 * a); l = (exp(-pow((fract(q) - 0.5) / 0.16, 2.0)) * 0.75 + exp(d / (5.0 * u))) * exp(-1.7 * a); }
      else if (kind == 3) l = (0.30 * exp(-r / (140.0 * u)) + 0.9 * exp(d / (6.0 * u)) * float(!wall) + float(wall) * exp(-r * r / (4200.0 * u * u)) * 0.7) * exp(-1.4 * a);
      else for (int k = 0; k < 16; k++) { float s = how[i].w + float(k), g = 6.2832 * hash(vec2(s, 1.0)), v = (90.0 + 190.0 * hash(vec2(s, 2.0))) * u; vec2 q = mark[i].xy + v * vec2(cos(g), sin(g) - 0.5) * a + vec2(0.0, 150.0 * u * a * a);
        l += exp(-dot(p - q, p - q) / (5.0 * u * u)) * exp(-(1.4 + 1.5 * hash(vec2(s, 3.0))) * a); }
      vec3 add = mix(h, vec3(1.0), 0.35 * clamp(l, 0.0, 1.0)) * clamp(l, 0.0, 1.2) * much * on * (1.0 - smoothstep(1.8, 2.4, a)); c.rgb += add * (1.0 - c.a); c.a = max(c.a, min(max(add.r, max(add.g, add.b)), 1.0) * (1.0 - c.a) + c.a); } }
  float a = clamp(max(c.a, max(c.r, max(c.g, c.b))), 0.0, 1.0); f = a > 0.001 ? vec4(min(c.rgb / a, vec3(1.0)), a) : vec4(0.0); }""").replace("MARKS_", str(MARKS))
LAY_FS = """#version 330
uniform sampler2D pic; uniform float much; out vec4 f;
void main(){ vec4 c = texelFetch(pic, ivec2(gl_FragCoord.xy), 0); float a = c.a * much; f = vec4(c.rgb * a, a); }"""


def put(prog, **values):
    """Sets what the program has of them. (Asking a program `k in prog` goes through all its names each time.)"""
    if not isinstance(prog.extra, dict):
        prog.extra = {k: prog[k] for k in prog}
    for k, v in values.items():
        u = prog.extra.get(k)
        if u is None:
            continue
        if isinstance(v, np.ndarray):
            u.write(v.astype("f4").tobytes())
        else:
            u.value = v


def matrix(space, at, big):
    """(the model's 4 x 4, its turn alone as the viewer sees it, wall, its middle, its radius) for an At."""
    foot, wall = space.wall_at(at.x, at.y)
    r = big * space.half(foot)
    way = space.eye - foot
    way = way / max(math.sqrt(float(way @ way)), 1e-9)
    mid = foot + way * r * (0.95 + 1.5 * at.out)
    L = space.looks(foot, "viewer", wall).T
    (cy, sy), (cp, sp), (cr, sr) = ((math.cos(a), math.sin(a)) for a in (at.yaw, at.pitch, -at.roll))
    R = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1.0]]) @ np.array([[1.0, 0, 0], [0, cp, sp], [0, -sp, cp]]) @ np.array([[cy, 0, sy], [0, 1.0, 0], [-sy, 0, cy]])
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = L @ R * r, mid
    return m, R, wall, mid, r


def _paints(kind):
    """A kind with a painter of its own."""
    from .figures import ALL
    return ALL[kind].painter is not None


class _Meshes:
    """What figures are made of: the kinds' own meshes, and the library's models, read in a thread."""

    def __init__(self, ctx, folder):
        self.ctx, self.folder, self.have, self.lock, self.read, self.busy, self.errors = ctx, folder, {}, threading.Lock(), {}, set(), {}

    def get(self, prog, kind, model):
        from .figures import ALL
        key = model or kind
        got = self.have.get(key)
        if got is not None:
            return got[0]
        if not model:
            spec = ALL[kind]
            if spec.mesh is None:
                return None
            v = spec.mesh()
            data = np.concatenate([v[:, :6], np.ones((len(v), 3), np.float32), v[:, 6:8]], 1)
        else:
            with self.lock:
                data = self.read.pop(key, None)
                if data is None:
                    if key not in self.busy and key not in self.errors and self.folder is not None:
                        self.busy.add(key)
                        threading.Thread(target=self._load, args=(key,), name="figure-model", daemon=True).start()
                    return None
        vbo = self.ctx.buffer(np.ascontiguousarray(data, "f4").tobytes())
        vao = self.ctx.vertex_array(prog, [(vbo, "3f 3f 3f 2f", "pos", "nrm", "col", "of")])
        self.have[key] = (vao, vbo)
        return vao

    def _load(self, name):
        from .. import meshes
        from ..mapping import facing
        try:
            path = meshes.path_of(self.folder, meshes.model_id(name))
            m = meshes.load_glb(path, max_triangles=MOST_TRIANGLES)
            p, n = np.asarray(m.positions, np.float32).reshape(-1, 3), np.asarray(m.normals, np.float32).reshape(-1, 3)
            turn = facing.own(facing.record(path, p)).T.astype(np.float32)
            c = np.asarray(m.colors, np.float32).reshape(-1, np.asarray(m.colors).shape[-1])[:, :3] if m.colors is not None else np.ones_like(p)
            data = np.concatenate([p @ turn, n @ turn, c if len(c) == len(p) else np.ones_like(p), np.zeros((len(p), 2), np.float32)], 1)
            with self.lock:
                self.read[name] = data
        except Exception as ex:                                        # noqa: BLE001  the rest of the scene plays on; the panel says why this one is missing
            self.errors[name] = f"{type(ex).__name__}: {ex}"[:200]
        self.busy.discard(name)

    def release(self):
        for vao, vbo in self.have.values():
            vao.release()
            vbo.release()
        self.have = {}


class Drawer:
    def __init__(self, ctx, models_dir=None, plain=False):
        """plain: for Lean Mode, without smoothed edges and without the light round the figures."""
        import moderngl
        self.plain = plain
        self.ctx, self.mgl = ctx, moderngl
        self.body, self.halo, self.last, self.lay_ = (ctx.program(vertex_shader=v, fragment_shader=f) for v, f in ((VS, FS), (HALO_VS, HALO_FS), (FULL, LAST_FS), (FULL, LAY_FS)))
        self.halo_vao, self.last_vao, self.lay_vao = (ctx.vertex_array(p, []) for p in (self.halo, self.last, self.lay_))
        self.meshes = _Meshes(ctx, models_dir)
        self.veil, self.painters, self.targets = Veil(ctx), {}, {}
        self.seen_from, self.windows = None, {}                         # the walls' matrices, for the space they were worked out for

    def _targets(self, size):
        """(plain texture, target with 4 samples, target of the plain texture, the finished picture, its target) for a size. The wall, the preview and the tab each have their own."""
        got = self.targets.pop(size, None)
        if got is None:
            while len(self.targets) >= SIZES:
                self._free(self.targets.pop(next(iter(self.targets))))
            many = 0 if self.plain else min(4, self.ctx.max_samples)
            fbo = self.ctx.framebuffer([self.ctx.renderbuffer(size, 4, samples=many)], self.ctx.depth_renderbuffer(size, samples=many))
            flat, pic = self.ctx.texture(size, 4), self.ctx.texture(size, 4)
            for t in (flat, pic):
                t.repeat_x = t.repeat_y = False
            pic.filter = (self.mgl.LINEAR, self.mgl.LINEAR)
            got = (flat, fbo, self.ctx.framebuffer([flat]), pic, self.ctx.framebuffer([pic]))
        self.targets[size] = got                                       # the last used is the last
        return got

    @staticmethod
    def _free(t):
        flat, fbo, flat_fbo, pic, pic_fbo = t
        rest = (*fbo.color_attachments, fbo.depth_attachment)
        for o in (fbo, flat_fbo, pic_fbo, flat, pic, *rest):
            o.release()

    _put = staticmethod(put)

    def draw(self, show, size):
        size = (int(size[0]), int(size[1]))
        seen = [d for d in show.figures if d.at.shown > 0.004 and d.big > 0]
        from .figures import ALL
        if show.things is None or min(size) < 1 or not seen and not show.marks and not show.troupes:
            return None
        ctx, gl = self.ctx, self.mgl
        back, port = _bound(ctx), ctx.viewport
        self.veil.load(show.things.cover)
        flat, fbo, flat_fbo, pic, pic_fbo = self._targets(size)
        try:
            fbo.use()
            ctx.viewport = (0, 0, *size)
            fbo.clear(0, 0, 0, 0, depth=1.0)
            self.veil.use(self.body, self.halo, self.last, output=show.things.output, size=size)
            ctx.enable(gl.BLEND)
            for d in sorted(seen, key=lambda d: (d.at.front, d.at.out)):
                self._figure(d, show.space, size)
            for kind, t in show.troupes.items():                       # those that draw themselves, over the others
                ctx.disable(gl.BLEND | gl.DEPTH_TEST)                      # a painter starts from a plain state
                mine = [d for d in seen if d.kind == kind]
                if kind not in self.painters:
                    self.painters[kind] = ALL[kind].painter(ctx, self.veil)
                self.painters[kind].draw(t, mine, show.space, show.things.output, size)
                if getattr(t, "ball", None):
                    self._ball(t.ball, t.hue[0], size)
            ctx.disable(gl.BLEND | gl.DEPTH_TEST | gl.CULL_FACE)
            ctx.copy_framebuffer(flat_fbo, fbo)
            pic_fbo.use()
            ctx.viewport = (0, 0, *size)
            flat.use(2)
            marks = self._marks(show)
            self._put(self.last, figs=2, S=tuple(float(v) for v in show.things.output), many=len(marks))
            if marks:
                pad = marks + [((0.0,) * 4, (0.0,) * 4)] * (MARKS - len(marks))
                self._put(self.last, mark=np.array([m[0] for m in pad]), how=np.array([m[1] for m in pad]))
            self.last_vao.render(gl.TRIANGLES, vertices=3)
        finally:
            ctx.disable(gl.BLEND | gl.DEPTH_TEST | gl.CULL_FACE)
            if back is not None and hasattr(back.mglo, "use"):
                back.use()
            ctx.viewport = port
        return pic

    def _figure(self, d, space, size):
        if _paints(d.kind):
            return
        ctx, gl, a = self.ctx, self.mgl, d.at
        m, turn, wall, mid, r = matrix(space, a, d.big)
        if self.seen_from is not space:
            self.seen_from, self.windows = space, {}
        if wall not in self.windows:
            self.windows[wall] = space.matrix(wall), space.nearness(wall)
        window, near = self.windows[wall]
        hue, before, front = colour(d.hue), int(a.before or 0) if int(a.before or 0) < 256 else 0, int(bool(a.front))
        q = window @ np.append(mid, 1.0)
        out = float(near @ np.append(mid, 1.0))
        if q[3] <= 1e-6:
            return
        if d.look != "solid" and not self.plain:                                          # its light on what is round it
            much = a.shown * a.light * (0.55 if d.look == "glow" else 0.3) * (1.0 if out < 1 else 0.6)
            rx = d.big * (3.2 if d.look == "glow" else 2.0)
            ctx.disable(gl.DEPTH_TEST)
            ctx.blend_func = gl.ONE, gl.ONE
            self._put(self.halo, box=(float(q[0] / q[3]), float(q[1] / q[3]), rx, rx * size[0] / size[1]), hue=hue, much=much, before=before, front=front)
            self.halo_vao.render(gl.TRIANGLE_STRIP, vertices=4)
        vao = self.meshes.get(self.body, d.kind, d.model)
        if vao is None:
            return
        ctx.enable(gl.DEPTH_TEST)
        ctx.blend_func = gl.ONE, gl.ONE_MINUS_SRC_ALPHA
        self._put(self.body, place=m.T, window=window.T, near_=tuple(near), turn=turn.T, hue=hue, light=a.light, shown=a.shown, look=LOOKS.index(d.look) if d.look in LOOKS else 0, before=before, front=front)
        vao.render(gl.TRIANGLES)

    def _ball(self, ball, hue, size):
        """The ball of light that two hands throw: (x, y down, radius in picture widths, how bright), before everything."""
        ctx, gl, (x, y, r, much) = self.ctx, self.mgl, ball
        ctx.disable(gl.DEPTH_TEST | gl.CULL_FACE)
        ctx.enable(gl.BLEND)
        ctx.blend_func = gl.ONE, gl.ONE
        for wide, c, light in ((9.0, colour(hue), 0.45), (3.2, tuple(0.5 + 0.5 * v for v in colour(hue)), 0.9), (1.7, (1.0, 1.0, 1.0), 1.0)):
            self._put(self.halo, box=(2 * x - 1, 1 - 2 * y, 2 * r * wide, 2 * r * wide * size[0] / size[1]), hue=c, much=light * much, before=0, front=1)
            self.halo_vao.render(gl.TRIANGLE_STRIP, vertices=4)

    @staticmethod
    def _marks(show):
        out, (W, H) = [], show.things.output
        by = {t.id: t for t in show.things.all}
        hue = {d.id: d.hue for d in show.figures}
        for k, t in enumerate(show.marks[-MARKS:]):
            thing = by.get(t.thing)
            if thing is None:
                continue
            answer = OWN.get(thing.kind, "glow") if t.answer == "own" else t.answer
            if answer in ANSWERS:
                out.append(((t.x * W, t.y * H, float(thing.n if thing.hides else 255), float(ANSWERS[answer])), (t.age, t.much, hue.get(t.who, 0.5), (t.x * 91.7 + t.y * 37.3) % 50)))
        return out

    def lay(self, tex, target, size, much):
        """The picture over what `target` shows already."""
        if much <= 0.001:
            return
        ctx, gl = self.ctx, self.mgl
        target.use()
        ctx.viewport = (0, 0, *size)
        ctx.enable(gl.BLEND)
        ctx.blend_func = gl.ONE, gl.ONE_MINUS_SRC_ALPHA
        tex.use(0)
        self._put(self.lay_, pic=0, much=float(much))
        self.lay_vao.render(gl.TRIANGLES, vertices=3)
        ctx.disable(gl.BLEND)

    def release(self):
        for t in self.targets.values():
            self._free(t)
        self.targets = {}
        self.meshes.release()
        for p in self.painters.values():
            p.release()
        self.painters = {}
        self.veil.release()
        for o in (self.halo_vao, self.last_vao, self.lay_vao, self.body, self.halo, self.last, self.lay_):
            o.release()
