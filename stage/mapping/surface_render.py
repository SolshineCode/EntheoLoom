"""Multi-surface pass for Stage: draws the program picture onto every mapped surface, black everywhere else.

Copied from surface_render.py (the root program) on 2026-12-06 and adapted for Stage:
  * one picture only (Stage's program picture): the per-surface layer sources (LayerHub, content "layers", hub
    requests, bypass blocking) and the mask-surface label images are dropped;
  * the edge glow no longer samples the picture (the root tinted it with the show's colour at that spot and pulsed it
    with the bass): it is the surface colour, steady, with the slow comets only, so a decoration can never follow
    flashing content (see stage.mapping.output_pass on why mapping must not reintroduce flashing);
  * the find-it overlay is its own pass (render_overlay), drawn over the finished picture with a fade level, and the
    selected surface is marked by a steady highlight instead of the root's marching outline.

The picture is rendered ONCE (the program target). Each enabled surface is then one small draw: a screen-aligned box
around its outline, and a fragment shader that
  * finds the signed distance to the outline polygon (quad, or the N-point mask cut by the quad),
  * maps the pixel through the surface's homography into the picture (full frame / own sub-rect / spanned),
  * applies content mode, brightness, opacity, soft edge (feather) and the edge glow.
Surfaces composite back to front (premultiplied "over"), so overlapping faces hide what is behind them.

    r = SurfaceRenderer(ctx)
    r.render(sset, program_texture, target_fbo, (fb_w, fb_h), t)                 # clears the target to black first
    r.render_overlay(sset, target_fbo, (fb_w, fb_h), level, surface_grid=False)   # outlines + numbers, blended over
"""
import functools
import math

import moderngl
import numpy as np

from . import surfaces as S

MAXP = S.MAX_POLY
SCENE_UNIT, LABEL_UNIT = 0, 11

VS = """
#version 330
in vec2 in_pos;
void main(){ gl_Position = vec4(in_pos, 0.0, 1.0); }
"""

FS = """
#version 330
uniform sampler2D scene; uniform sampler2D label;
uniform mat3 M;                 // framebuffer pixel -> source uv (v up)
uniform mat3 Lm;                // framebuffer pixel -> the surface's own 0..1 square
uniform vec2 poly[%(MAXP)d]; uniform int n;
uniform int content;            // 0 main, 1 solid, 2 edge glow only, 3 black
uniform vec3 color;
uniform float opacity, brightness, feather, glow, lineW, perim, time;
uniform int mode;               // 0 the surface's picture, 1 the find-it overlay only (outline, number, grid)
uniform float ovlA;             // overlay fade level 0..1
uniform float sgrid;            // overlay: 8 x 8 grid inside the surface
uniform float sel;
uniform vec4 labelBox;          // x, y, w, h in pixels (w 0 = no label)
uniform vec2 corner0;           // the quad's TL corner (orientation mark in the overlay)
out vec4 f;
float lineAA(float d, float w){ return 1.0 - smoothstep(w, w + 1.5, d); }
void main(){
  vec2 p = gl_FragCoord.xy;
  vec3 lq = Lm * vec3(p, 1.0);
  vec2 lc = lq.xy / lq.z;                           // the surface's own square (derivatives before any discard)
  vec2 gp = lc * 8.0;
  vec2 fgp = max(fwidth(gp), vec2(1e-6));
  float fw = max(fwidth(lc.x) + fwidth(lc.y), 1e-6);
  // signed distance to the outline (negative inside), arc length of the nearest edge point, nearest vertex
  float d = 1e20, s = 1.0, acc = 0.0, arc = 0.0, dv = 1e20;
  for (int i = 0; i < n; i++) {
    vec2 a = poly[i], b = poly[i + 1 < n ? i + 1 : 0];
    vec2 e = b - a, w = p - a;
    float el = length(e), t = clamp(dot(w, e) / max(dot(e, e), 1e-9), 0.0, 1.0);
    vec2 r = w - e * t;
    float dd = dot(r, r);
    if (dd < d) { d = dd; arc = acc + t * el; }
    acc += el;
    dv = min(dv, dot(w, w));
    bvec3 c = bvec3(p.y >= a.y, p.y < b.y, e.x * w.y > e.y * w.x);
    if (all(c) || all(not(c))) s = -s;
  }
  float inside = -s * sqrt(d);                      // pixels in from the edge
  float cov = clamp(inside + 0.5, 0.0, 1.0);        // 1 px anti-aliased hard edge: whole pixels inside are exactly 1
  if (cov <= 0.0) discard;                          // nothing outside a surface is ever lit

  if (mode == 1) {                                  // find-it overlay: lines over the finished picture
    vec3 C = vec3(0.0); float A = 0.0;
    if (sel > 0.5) { C = color; A = 0.16; }         // the selected surface: a steady tint
    if (sgrid > 0.5) {
      vec2 gd = (0.5 - abs(fract(gp) - 0.5)) / fgp;
      float gl = lineAA(min(gd.x, gd.y), 0.6);
      float dg = lineAA(min(abs(lc.x - lc.y), abs(lc.x + lc.y - 1.0)) / fw, 0.4);
      float ring = lineAA(abs(length(lc - 0.5) - 0.25) / fw, 0.4);
      float cr = lineAA(min(abs(lc.x - 0.5), abs(lc.y - 0.5)) / fw, 0.9);
      float k = max(gl * 0.9, max(max(dg, ring) * 0.6, cr));
      C = mix(C, mix(color, vec3(1.0), max(max(dg, ring), cr)), k); A = max(A, k);
    }
    float ow = sel > 0.5 ? 4.5 : 2.0;
    float ol = lineAA(inside, ow);
    C = mix(C, sel > 0.5 ? mix(color, vec3(1.0), 0.65) : color, ol); A = max(A, ol);
    float dot_ = lineAA(sqrt(dv), 6.0);
    C = mix(C, color, dot_); A = max(A, dot_);                                   // corner dots
    float c0 = lineAA(distance(p, corner0), 9.0);
    C = mix(C, vec3(1.0), c0); A = max(A, c0);                                   // corner 1 (TL) = big white dot
    if (labelBox.z > 0.0) {
      vec2 lt = (p - labelBox.xy) / labelBox.zw;
      if (all(greaterThanEqual(lt, vec2(0.0))) && all(lessThanEqual(lt, vec2(1.0)))) {
        vec4 t = texture(label, lt);
        C = mix(C, t.rgb, t.a); A = max(A, t.a);
      }
    }
    A *= cov * clamp(ovlA, 0.0, 1.0);
    f = vec4(C * A, A);
    return;
  }

  float a = cov;
  if (feather > 0.0) { float k = clamp((inside + 0.5) / (feather + 1.0), 0.0, 1.0); a = k * k * (3.0 - 2.0 * k); }

  vec3 q = M * vec3(p, 1.0);
  vec2 uv = q.xy / q.z;
  vec3 col = content == 0 ? texture(scene, uv).rgb : (content == 1 ? color : vec3(0.0));
  col *= brightness;

  if (glow > 0.0) {
    // a neon frame just inside the edge: hot core line, soft bloom falling into the face, a faint second line, a
    // jewel at every corner, and two comets of light running slowly round the perimeter (each point is passed about
    // every 4.5 s). Steady colour: nothing here follows the picture or the sound. It stays inside the outline.
    float u = arc / max(perim, 1.0);
    float kc = (inside - lineW) / (lineW * 0.75), k2 = (inside - lineW * 5.0) / (lineW * 0.6);
    float core = exp(-kc * kc);
    float halo = exp(-inside / (lineW * 7.0));
    float line2 = exp(-k2 * k2) * 0.22;
    float jewel = exp(-sqrt(dv) / (lineW * 3.5));
    float ph = fract(u * 2.0 - time * 0.11);
    float comet = exp(-(1.0 - ph) * 6.0) + 0.5 * exp(-ph * 40.0);
    vec3 g = color * (core * (0.75 + 1.1 * comet) + halo * 0.34 * (0.6 + 0.9 * comet) + line2 + jewel * 0.9) * 0.8
           + vec3(1.0) * (core * core * 0.55 * (0.5 + comet) + jewel * jewel * 0.6);
    col += g * glow * brightness;
  }
  f = vec4(col * a * opacity, a * opacity);
}
""" % dict(MAXP=MAXP)


@functools.lru_cache(maxsize=4)
def _font(px):
    from PIL import ImageFont
    for name in ("arialbd.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, px)
        except Exception:
            continue
    return ImageFont.load_default()


def label_image(text, color, height=56):
    """RGBA name tag: the text in the surface's colour on a dark rounded plate."""
    from PIL import Image, ImageDraw
    font = _font(int(height * 0.62))
    probe = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    x0, y0, x1, y1 = probe.textbbox((0, 0), text, font=font)
    w = int(x1 - x0 + height * 0.7)
    img = Image.new("RGBA", (max(w, height), height), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    dr.rounded_rectangle((0, 0, img.width - 1, height - 1), radius=height // 4, fill=(0, 0, 0, 215))
    rgb = tuple(int(max(0.0, min(1.0, c)) * 255) for c in color)
    dr.text(((img.width - (x1 - x0)) / 2 - x0, (height - (y1 - y0)) / 2 - y0), text, font=font, fill=rgb + (255,))
    return img


class SurfaceRenderer:
    def __init__(self, ctx):
        self.ctx = ctx
        self.prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
        self.vbo = ctx.buffer(reserve=S.MAX_SURFACES * 4 * 2 * 4, dynamic=True)
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "2f", "in_pos")])
        self._key, self._items = None, []
        self._labels = {}                                # surface id -> (key, texture, (w, h))
        self._blank = ctx.texture((1, 1), 4, bytes(4))
        self.draw_calls = 0

    def _prepare(self, sset, fb):
        key = (id(sset), sset.rev, fb, sset.output, sset.frame_aspect)
        if key == self._key:
            return self._items
        items = sset.render_items(*fb)[:S.MAX_SURFACES]
        verts = np.zeros((S.MAX_SURFACES, 4, 2), dtype="f4")
        for k, it in enumerate(items):
            pts = np.zeros((MAXP, 2), dtype="f4")
            pts[:it["n"]] = it["poly"]
            it["poly_bytes"] = pts.tobytes()
            it["M_bytes"] = np.array(it["M"], dtype="f8").reshape(3, 3).T.astype("f4").tobytes()
            it["L_bytes"] = np.array(it["L"], dtype="f8").reshape(3, 3).T.astype("f4").tobytes()
            s = sset.get(it["id"])
            cx, cy = s["corners"][0]
            it["corner0"] = (cx * fb[0] / sset.output[0], fb[1] - cy * fb[1] / sset.output[1])
            x0, y0, x1, y1 = it["box"]
            nx0, ny0, nx1, ny1 = x0 / fb[0] * 2 - 1, y0 / fb[1] * 2 - 1, x1 / fb[0] * 2 - 1, y1 / fb[1] * 2 - 1
            verts[k] = [(nx0, ny0), (nx1, ny0), (nx0, ny1), (nx1, ny1)]
        self.vbo.write(verts.tobytes())
        self._key, self._items = key, items
        self._prune({s["id"] for s in sset.surfaces})
        return items

    def _prune(self, alive):
        """Release the name tags of surfaces that no longer exist."""
        for sid in [k for k in self._labels if k not in alive]:
            self._labels.pop(sid)[1].release()

    def _label(self, it, index):
        key = (it["name"], it["color"], index)
        have = self._labels.get(it["id"])
        if have is None or have[0] != key:
            if have is not None:
                have[1].release()
            from PIL import Image
            img = label_image(f"{index + 1}  {it['name']}", it["color"]).transpose(Image.FLIP_TOP_BOTTOM)
            tex = self.ctx.texture(img.size, 4, img.tobytes())
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = tex.repeat_y = False
            have = self._labels[it["id"]] = (key, tex, img.size)
        return have

    def _common(self, it):
        prog = self.prog
        prog["M"].write(it["M_bytes"])
        prog["Lm"].write(it["L_bytes"])
        prog["poly"].write(it["poly_bytes"])
        prog["n"].value = it["n"]
        prog["color"].value = it["color"]
        prog["corner0"].value = it["corner0"]
        prog["sel"].value = 1.0 if it["selected"] else 0.0

    def render(self, sset, scene, target, fb, t=0.0, clear=True):
        """Draw every enabled surface of `sset` into `target` (cleared to black first). Returns the number drawn."""
        ctx, prog = self.ctx, self.prog
        fb = (int(fb[0]), int(fb[1]))
        target.use()
        ctx.viewport = (0, 0, fb[0], fb[1])
        if clear:
            target.clear(0.0, 0.0, 0.0, 1.0)
        items = self._prepare(sset, fb)
        if not items:
            return 0
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
        try:
            scene.use(SCENE_UNIT)
            self._blank.use(LABEL_UNIT)
            prog["scene"].value = SCENE_UNIT
            prog["label"].value = LABEL_UNIT
            prog["time"].value = float(t % 3600.0)
            prog["mode"].value = 0
            prog["labelBox"].value = (0.0, 0.0, 0.0, 0.0)
            self.draw_calls = 0
            for k, it in enumerate(items):
                self._common(it)
                prog["content"].value = it["content"]
                prog["opacity"].value = it["opacity"]
                prog["brightness"].value = it["brightness"]
                prog["feather"].value = it["feather"]
                prog["glow"].value = it["glow"]
                prog["lineW"].value = it["line"]
                prog["perim"].value = it["perimeter"]
                self.vao.render(moderngl.TRIANGLE_STRIP, vertices=4, first=4 * k)
                self.draw_calls += 1
        finally:
            ctx.disable(moderngl.BLEND)
            ctx.blend_func = moderngl.DEFAULT_BLENDING
        return len(items)

    def render_overlay(self, sset, target, fb, level=1.0, surface_grid=False):
        """The find-it overlay of every enabled surface (outline in its colour, corner dots, a big white dot on corner
        1, its number and name; the selected one tinted with a thicker, lighter outline; optionally an 8 x 8 grid inside
        each), blended over what `target` already holds, at `level` (0..1). Returns the number drawn."""
        if level <= 0.0:
            return 0
        ctx, prog = self.ctx, self.prog
        fb = (int(fb[0]), int(fb[1]))
        target.use()
        ctx.viewport = (0, 0, fb[0], fb[1])
        items = self._prepare(sset, fb)
        if not items:
            return 0
        order = {s["id"]: i for i, s in enumerate(sset.surfaces)}
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
        try:
            prog["label"].value = LABEL_UNIT
            prog["scene"].value = SCENE_UNIT
            prog["mode"].value = 1
            prog["ovlA"].value = float(min(max(level, 0.0), 1.0))
            prog["sgrid"].value = 1.0 if surface_grid else 0.0
            for k, it in enumerate(items):
                self._common(it)
                _, tex, (lw, lh) = self._label(it, order.get(it["id"], k))
                h = min(40.0, max(14.0, 0.2 * math.sqrt(it["area"])))
                w = h * lw / lh
                prog["labelBox"].value = (it["center"][0] - w / 2, it["center"][1] - h / 2, w, h)
                tex.use(LABEL_UNIT)
                self.vao.render(moderngl.TRIANGLE_STRIP, vertices=4, first=4 * k)
        finally:
            ctx.disable(moderngl.BLEND)
            ctx.blend_func = moderngl.DEFAULT_BLENDING
            prog["mode"].value = 0
        return len(items)

    def release(self):
        for _, tex, _ in self._labels.values():
            tex.release()
        self._labels.clear()
        for obj in (self._blank, self.vao, self.vbo, self.prog):
            obj.release()
