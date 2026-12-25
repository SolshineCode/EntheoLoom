"""Text cells on the GPU (clip id "gen:text", stage.text): letters as signed distances, sharp at any size.

One worker thread reads the fonts and turns the letters of a text into an atlas of distances (stage.glyphs); the render
thread only looks whether one is ready, uploads it a strip at a time, and draws one quad per letter. A small atlas
comes first and a finer one replaces it when the text is shown large, so a new text appears quickly and then is
as sharp as its size asks. While a text is being made, the cell goes on showing the one it had.

`TextLayers.draw` writes four masks into one picture (fill, fill with outline, glow, shadow) and hands it back;
the pass "gen_text" (FRAGMENT) colours it like any generator, with alpha. Letters are joined with MAX, so overlapping
glows never add up to a brighter seam.

Text is never logged: errors name the kind of failure only.
"""
import logging
import math
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor

import moderngl
import numpy as np

from .. import text as _tx

log = logging.getLogger("stage.render.text")
TIERS = (48, 128, 256)              # atlas letter sizes (em, in texels)
SLACK = 2.0                         # a letter drawn up to this many times larger than its atlas is still sharp
MAX_SIDE = 4096
MAX_TEXELS = 6 * 1024 * 1024        # one atlas: 12 MB at most
KEEP_BYTES = 96 * 1024 * 1024       # all atlases on the GPU
KEEP_TEXTS = 48
GLYPH_BYTES = 48 * 1024 * 1024      # the worker's finished letters: editing a text only makes the new ones
UPLOAD_BYTES = 1024 * 1024          # to the GPU in one frame
WARM_MAX = 24                       # texts of cells that are not playing yet, made ready ahead of their launch
OUTLINE_EM, GLOW_MIN, GLOW_MAX = 0.14, 0.03, 0.40
SHADOW_OFF, SHADOW_SOFT = 0.12, 0.2

VERTEX = """#version 330
in vec4 i_box;                      // left, top, width, height in em from the block's centre
in vec4 i_uv;                       // the letter's cell in the atlas: left, top, right, bottom
in float i_a;
uniform vec2 org;                   // the block's centre (units: the frame is 2 high, y up)
uniform float em;                   // units per em
uniform float aspect, scale, turn, zf;
uniform vec2 tr, zc;
out vec2 t;
flat out vec4 cell;
flat out float la;
void main() {
    vec2 c = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
    vec2 q = org + (i_box.xy + vec2(c.x, -c.y) * i_box.zw) * em;
    float a = turn * 6.283185307179586;
    vec2 v = vec2(cos(a) * q.x - sin(a) * q.y, sin(a) * q.x + cos(a) * q.y) * scale;
    vec2 p = vec2(v.x / aspect + tr.x, v.y + tr.y);
    p = zc + (p - zc) * zf;
    t = mix(i_uv.xy, i_uv.zw, c);
    cell = i_uv;
    la = i_a;
    gl_Position = vec4(p, 0.0, 1.0);
}
"""
MASKS = """#version 330
uniform sampler2D atlas;
uniform float px;                   // screen pixels per em
uniform float outline, glow_r, soft;
uniform vec2 shadow, texel_em;      // the shadow's offset in em; atlas uv per em
in vec2 t;
flat in vec4 cell;
flat in float la;
out vec4 frag;
void main() {
    float d = texture(atlas, t, -0.5).r;
    float fill = clamp(d * px + 0.5, 0.0, 1.0);
    float full = clamp((d + outline) * px + 0.5, 0.0, 1.0);
    float g = clamp(1.0 + d / glow_r, 0.0, 1.0);
    float ds = texture(atlas, clamp(t - vec2(shadow.x, -shadow.y) * texel_em, cell.xy, cell.zw)).r + outline;
    float s = max(soft, 0.7 / px);
    frag = vec4(fill, full, g * g, smoothstep(-s, s, ds)) * la;
}
"""
# the pass gen_text, after shaders.GEN_HEAD
FRAGMENT = """
uniform sampler2D masks;
uniform float u_r, u_g, u_b, u_fill, u_opacity, u_outline, u_outline_r, u_outline_g, u_outline_b;
uniform float u_glow, u_glow_r, u_glow_g, u_glow_b, u_shadow;
vec3 generate(vec2 q) { return vec3(0.0); }
vec4 over(vec4 back, vec3 c, float a) { return vec4(c * a, a) + back * (1.0 - a); }
void main() {
    vec2 p = to_p(uv);
    p = zc + (p - zc) / zf;
    vec2 q = rot(-turn * TAU) * vec2((p.x - tr.x) * aspect, p.y - tr.y) / scale;
    if (abs(q.x) > aspect || abs(q.y) > 1.0) { frag = vec4(0.0); return; }        // the cell's own frame, as a clip's
    vec4 m = texelFetch(masks, ivec2(gl_FragCoord.xy), 0);
    float hollow = 1.0 - m.r * (1.0 - u_fill);                 // letters with no fill are open: the picture shows through
    vec4 c = vec4(0.0);
    c = over(c, vec3(0.0), m.a * u_shadow * hollow);
    c = over(c, vec3(u_glow_r, u_glow_g, u_glow_b), m.b * u_glow * hollow);
    if (u_outline > 0.0) c = over(c, vec3(u_outline_r, u_outline_g, u_outline_b), m.g * hollow);
    c = over(c, vec3(u_r, u_g, u_b), m.r * u_fill);
    c *= u_opacity;
    if (lin_mode > 0.5) c = to_lin(c);
    frag = c * bright;                                         // premultiplied, with alpha: transparent around the letters
}
"""


# ------------------------------------------------------------------------------------------------ the worker's part

class _Worker:
    """Runs on the one worker thread only."""

    def __init__(self, faces=None):
        self._faces = faces
        self._glyphs = OrderedDict()
        self._bytes = 0

    def _glyph(self, face, cluster, px):
        key = (face.name, cluster, px)
        if key in self._glyphs:
            self._glyphs.move_to_end(key)
            return self._glyphs[key]
        try:
            g = face.glyph(cluster, px)
        except Exception as ex:                          # one letter a font cannot draw is left out
            log.warning("a letter of %s could not be drawn: %s", face.name, type(ex).__name__)
            g = None
        self._glyphs[key] = g
        self._bytes += g[0].nbytes if g is not None else 0
        while self._bytes > GLYPH_BYTES and len(self._glyphs) > 1:
            _, old = self._glyphs.popitem(last=False)
            self._bytes -= old[0].nbytes if old is not None else 0
        return g

    def make(self, text, font, px, layout=None):
        """dict(layout, cap, font, missing_font, missing, px, atlas, box, uv, keep): everything the render thread needs."""
        if self._faces is None:
            from ..glyphs import Faces
            self._faces = Faces()
        fs = self._faces
        face, missing_font = fs.main(font)
        if face is None:
            raise RuntimeError("the bundled font is missing")
        lay = layout if layout is not None else _tx.Layout(text, lambda k: face.advance(k) if isinstance(k, str) else k[0].advance(k[1]),
                                                           lambda letters: fs.word(face, letters))
        uniq = list(dict.fromkeys(lay.glyphs))           # (font, letter, found)
        # the atlas has a cap: a text of many different letters gets a coarser one instead of a bigger texture
        while px > TIERS[0] and len(uniq) * (1.7 * px) ** 2 > MAX_TEXELS:
            px = max(TIERS[0], int(px * 0.75))
        while True:
            pics = {k: self._glyph(k[0], k[1], px) for k in uniq}
            atlas, rects = pack({c: g[0] for c, g in pics.items() if g is not None})
            if atlas.size <= 1.5 * MAX_TEXELS and max(atlas.shape) <= MAX_SIDE or px <= 16:
                break
            px = max(16, int(px * 0.75))
        ah, aw = atlas.shape
        box, uv = np.zeros((len(lay.glyphs), 4), np.float32), np.zeros((len(lay.glyphs), 4), np.float32)
        keep = np.zeros(len(lay.glyphs), bool)
        for i, c in enumerate(lay.glyphs):
            g = pics[c]
            if g is None:
                continue
            x, y = rects[c]
            h, w = g[0].shape
            box[i] = (g[1], g[2], w / px, h / px)
            uv[i] = (x / aw, y / ah, (x + w) / aw, (y + h) / ah)
            keep[i] = True
        return dict(layout=lay, cap=face.cap, font=face.name, missing_font=missing_font, px=px, atlas=atlas, box=box, uv=uv, keep=keep,
                    missing=sum(1 for k in uniq if not k[2]))


def pack(pics):
    """{key: 2-D array} -> (one array, {key: (x, y)}): rows of letters, the tallest first. Both sides divide by 8, so that its
    three smaller levels are exact halves. An odd side is each driver's own affair: NVIDIA's moved small letters by a third of a
    pixel and took a tenth of their light."""
    if not pics:
        return np.full((8, 8), -1.0, np.float16), {}
    order = sorted(pics, key=lambda k: -pics[k].shape[0])
    area = sum(p.shape[0] * p.shape[1] for p in pics.values())
    width = min(MAX_SIDE, max(max(p.shape[1] for p in pics.values()), int(math.sqrt(area) * 1.1)))
    width = (width + 7) // 8 * 8
    at, x, y, row = {}, 0, 0, 0
    for k in order:
        h, w = pics[k].shape
        if x + w > width:
            x, y, row = 0, y + row, 0
        at[k] = (x, y)
        x, row = x + w, max(row, h)
    out = np.full(((y + row + 7) // 8 * 8, width), -1.0, np.float16)
    for k, (x, y) in at.items():
        h, w = pics[k].shape
        out[y:y + h, x:x + w] = pics[k]
    return out, at


# ------------------------------------------------------------------------------------------------ the render thread's part

class _Atlas:
    """A finished atlas on its way to, or on, the GPU."""

    def __init__(self, ctx, made):
        self.made, self.rows = made, 0
        a = made["atlas"]
        self.h, self.w = a.shape
        self.nbytes = int(a.nbytes * 4 // 3)
        self.tex = ctx.texture((self.w, self.h), 1, dtype="f2", alignment=2)
        self.tex.repeat_x = self.tex.repeat_y = False
        n = len(made["box"])
        self.buf = ctx.buffer(reserve=max(n, 1) * 36, dynamic=True)
        self.vao = None

    def upload(self, budget):
        """True once the whole atlas is on the GPU; sends at most `budget` bytes now."""
        a = self.made["atlas"]
        if a is None:
            return True
        n = max(1, budget // (2 * self.w))
        part = a[self.rows:self.rows + n]
        self.tex.write(part.tobytes(), viewport=(0, self.rows, self.w, len(part)))
        self.rows += len(part)
        if self.rows < self.h:
            return False
        self.tex.build_mipmaps(0, 3)
        self.tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.made["atlas"] = None
        return True

    def release(self):
        for o in (self.vao, self.buf, self.tex):
            if o is not None:
                o.release()
        self.vao = self.buf = self.tex = None


class _Text:
    def __init__(self):
        self.atlas = None                                # the one drawn
        self.coming = None                               # being uploaded
        self.job = None
        self.asked = 0                                   # the finest atlas asked for so far
        self.failed = False
        self.used = 0.0


class TextLayers:
    """See the module's docstring. `wait` (an offline render, a test) makes a text at once, at its full sharpness, instead of
    on the worker: frame time is not wall time there."""

    def __init__(self, ctx, max_px=TIERS[-1], faces=None):
        self.ctx, self.wait = ctx, False
        self.max_px = max_px
        self._worker = _Worker(faces)
        self._pool = None
        self._texts = OrderedDict()
        self._prog = None
        self._masks = OrderedDict()                      # size -> (texture, framebuffer)
        self._last = OrderedDict()                       # cell -> the key it last showed
        self._budget = UPLOAD_BYTES
        self.issues = OrderedDict()                      # cell -> {font, missing}: what the panel may say

    # ---- texts
    def _submit(self, e, key, px, layout=None):
        e.asked = px
        if self.wait:
            e.job = Future()
            try:
                e.job.set_result(self._worker.make(key[0], key[1], px, layout))
            except Exception as ex:                      # noqa: BLE001  (read, like the worker's, in _entry)
                e.job.set_exception(ex)
            return
        if self._pool is None:
            self._pool = ThreadPoolExecutor(1, thread_name_prefix="stage-text")
        e.job = self._pool.submit(self._worker.make, key[0], key[1], px, layout)

    def _entry(self, key, need_px):
        """The text's entry, its work moved on by one step."""
        e = self._texts.get(key)
        if e is None:
            e = self._texts[key] = _Text()
        self._texts.move_to_end(key)
        e.used = time.monotonic()
        want = next((t for t in TIERS if t * SLACK >= need_px), TIERS[-1])
        want = min(want, self.max_px)
        for _ in range(8 if self.wait else 1):
            if e.job is None and e.coming is None and not e.failed and e.asked < want:
                first = TIERS[0] if e.atlas is None and not self.wait else want      # something to show soon, then the fine one
                self._submit(e, key, first, e.atlas.made["layout"] if e.atlas is not None else None)
            if e.job is not None and e.job.done():
                job, e.job = e.job, None
                try:
                    e.coming = _Atlas(self.ctx, job.result())
                except Exception as ex:                  # noqa: BLE001  a text that cannot be made draws nothing; the show goes on
                    e.failed = True
                    log.warning("a text could not be made: %s", type(ex).__name__)
            if e.coming is not None:
                budget = 1 << 30 if self.wait else self._budget
                if budget > 0:
                    left = e.coming.h - e.coming.rows
                    done = e.coming.upload(budget)
                    self._budget -= min(left * 2 * e.coming.w, budget)
                    if done:
                        if e.atlas is not None:
                            e.atlas.release()
                        e.atlas, e.coming = e.coming, None
            if not self.wait or e.failed or (e.atlas is not None and e.asked >= want and e.coming is None and e.job is None):
                break
        return e

    def begin_frame(self, warm=None):
        """Once a frame: the upload budget, and the texts of the cells that may be launched next."""
        self._budget = UPLOAD_BYTES
        for text, font in (warm or ())[:WARM_MAX]:       # one at a time, at the middle size
            e = self._texts.get((text, font))
            if e is None or (not e.failed and (e.asked < TIERS[1] or e.job is not None or e.coming is not None)):
                if e is not None or self._bytes() < KEEP_BYTES // 2:
                    self._entry((text, font), TIERS[1])
                break
        self._tidy()

    def _bytes(self):
        return sum(a.nbytes for e in self._texts.values() for a in (e.atlas, e.coming) if a is not None)

    def _tidy(self):
        now = time.monotonic()
        while len(self._texts) > KEEP_TEXTS or self._bytes() > KEEP_BYTES:
            k = next((k for k, e in self._texts.items() if now - e.used > 0.5 and (e.job is None or e.job.done())), None)
            if k is None:
                return
            self._drop(self._texts.pop(k))

    @staticmethod
    def _drop(e):
        for a in (e.atlas, e.coming):
            if a is not None:
                a.release()
        e.atlas = e.coming = None

    # ---- drawing
    def _gl(self):
        if self._prog is None:
            self._prog = self.ctx.program(vertex_shader=VERTEX, fragment_shader=MASKS)
            self._prog["atlas"].value = 0
        return self._prog

    def _mask(self, size):
        m = self._masks.get(size)
        if m is None:
            tex = self.ctx.texture(size, 4)              # four 8-bit masks
            tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
            m = self._masks[size] = (tex, self.ctx.framebuffer([tex]))
            while len(self._masks) > 3:
                _, old = self._masks.popitem(last=False)
                old[1].release()
                old[0].release()
        self._masks.move_to_end(size)
        return m

    def draw(self, cell, spec, vals, xf, size):
        """The masks (a texture of `size`) of one text cell, or None: nothing typed, nothing to see yet, or not ready.

        cell   who asks: while a new text is made it keeps the one it had
        spec   {text, font, run, ticks, since} (the plan's draw["text"])
        vals   the evaluated controls
        xf     dict(tr, scale, turn, zc, zf): the draw's place, as every generator gets it"""
        text, font = spec.get("text"), spec.get("font") or ""
        if not isinstance(text, str) or not isinstance(font, str) or not text.strip() or len(text) > 4 * _tx.MAX_TEXT:
            self._last.pop(cell, None)
            self.issues.pop(cell, None)
            return None
        kind = int(vals["anim"])
        if kind == _tx.A_TICKER:
            text = _tx.one_line(text)
        if vals["opacity"] <= 0.0 or vals["size"] <= 0.0:
            return None
        w, h = size
        aspect = w / float(h)
        px = vals["size"] * h * xf["scale"] * xf["zf"]
        if not math.isfinite(px) or px < 0.5:
            return None
        key = (text, font)
        e = self._entry(key, px)
        if e.atlas is None and not e.failed:
            old = self._texts.get(self._last.get(cell))
            if old is None or old.atlas is None:
                return None
            old.used = time.monotonic()
            e = old
        elif e.atlas is None:
            return None
        else:
            self._last[cell] = key
            self._last.move_to_end(cell)
            while len(self._last) > 64:
                self._last.popitem(last=False)
        at, made = e.atlas, e.atlas.made
        if made["missing_font"] or made["missing"]:
            self.issues[cell] = dict(font=made["missing_font"], missing=made["missing"])
            while len(self.issues) > 32:
                self.issues.popitem(last=False)
        else:
            self.issues.pop(cell, None)
        lay = made["layout"]
        x, y, bw, bh = lay.place(vals["align"], vals["spacing"], vals["line"], made["cap"])
        em = 2.0 * vals["size"]
        dx, dy = _tx.travel(kind, float(spec.get("run", 0.0) or 0.0), bw * em, bh * em, aspect)
        letters, whole = _tx.reveal(kind, lay, spec, vals["repeat"] >= 0.5)
        n = len(lay.glyphs)
        if not n or whole <= 0.0:
            return None
        a = np.full(n, whole, np.float32) if letters is None else letters.astype(np.float32) * whole
        show = made["keep"] & (a > 0.002)
        n = int(show.sum())
        if not n:
            return None
        box = made["box"][show].copy()
        box[:, 0] += x[show]
        box[:, 1] += y[show]
        if kind == _tx.A_ONE:                            # each word by itself, in the middle, not where it stands in the line
            box[:, 0] -= 0.5 * float(box[:, 0].min() + (box[:, 0] + box[:, 2]).max())
            box[:, 1] -= y[show] + 0.5 * made["cap"]
        data = np.concatenate([box, made["uv"][show], a[show, None]], axis=1).astype(np.float32)
        p = self._gl()
        if at.vao is None:
            at.vao = self.ctx.vertex_array(p, [(at.buf, "4f 4f 1f/i", "i_box", "i_uv", "i_a")])
        at.buf.write(data.tobytes())
        tex, fbo = self._mask(size)
        p["org"].value = (vals["x"] * aspect + dx, vals["y"] + dy)
        for k, v in (("em", em), ("aspect", aspect), ("scale", xf["scale"]), ("turn", xf["turn"]), ("zf", xf["zf"]), ("tr", xf["tr"]),
                     ("zc", xf["zc"]), ("px", px), ("outline", vals["outline"] * OUTLINE_EM),
                     ("glow_r", GLOW_MIN + (GLOW_MAX - GLOW_MIN) * vals["glow_size"]), ("soft", SHADOW_SOFT * vals["shadow_soft"]),
                     ("shadow", (vals["shadow_x"] * SHADOW_OFF, vals["shadow_y"] * SHADOW_OFF)),
                     ("texel_em", (made["px"] / at.w, made["px"] / at.h))):
            p[k].value = v
        fbo.use()
        fbo.clear(0.0, 0.0, 0.0, 0.0)
        at.tex.use(0)
        ctx = self.ctx
        ctx.enable(moderngl.BLEND)
        ctx.blend_equation = moderngl.MAX
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        try:
            at.vao.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=n)
        finally:
            ctx.blend_equation = moderngl.FUNC_ADD
            ctx.disable(moderngl.BLEND)
        return tex

    def texture_bytes(self):
        return self._bytes() + sum(4 * s[0] * s[1] for s in self._masks)

    def stats(self):
        """Counts only: never the words."""
        return dict(texts=len(self._texts), loading=sum(1 for e in self._texts.values() if e.job is not None or e.coming is not None),
                    failed=sum(1 for e in self._texts.values() if e.failed), missing_fonts=sum(1 for i in self.issues.values() if i["font"]),
                    missing_letters=sum(i["missing"] for i in self.issues.values()), bytes=self.texture_bytes())

    def release(self):
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None
        for e in self._texts.values():
            self._drop(e)
        self._texts.clear()
        for tex, fbo in self._masks.values():
            fbo.release()
            tex.release()
        self._masks.clear()
        if self._prog is not None:
            self._prog.release()
            self._prog = None
