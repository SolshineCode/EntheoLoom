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

A curved surface (stage.mapping.warp) takes the same shader compiled with WARP: the place and the distance to the edge
come from two lookup pictures (stage.mapping.warp_render) instead of the matrices and the loop. That program is made when
the first curved surface is drawn; without one, nothing here differs from before.

    r = SurfaceRenderer(ctx)
    r.render(sset, program_texture, target_fbo, (fb_w, fb_h), t)                 # clears the target to black first
    r.render_overlay(sset, target_fbo, (fb_w, fb_h), level, surface_grid=False)   # outlines + numbers, blended over
"""
import functools
import math

import moderngl
import numpy as np

from . import cutout as K
from . import room as R
from . import surfaces as S
from . import warp_render as WR

MAXP = S.MAX_POLY
SCENE_UNIT, LABEL_UNIT = 0, 11
CUT_UNIT, NEAR_UNIT = 8, 9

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
#ifdef WARP
uniform sampler2D place, edge;  // stage.mapping.warp_render: M and Lm then start from the surface's own square, v down
uniform ivec2 org;
uniform int bent;               // 1: the place picture also says which place of the program picture is shown
uniform float asp;              // the surface's width / height (the test grid's squares)
#endif
#ifdef CUT
uniform sampler2D cutm;         // stage.mapping.cutout: how much of each pixel is inside, and how far inside it lies
#endif
#ifdef ROOM
%(ROOM)s#endif
out vec4 f;
float lineAA(float d, float w){ return 1.0 - smoothstep(w, w + 1.5, d); }
void main(){
  vec2 p = gl_FragCoord.xy;
#ifdef WARP
  ivec2 at = ivec2(p) - org;
  vec4 pl = texelFetch(place, at, 0);
  vec3 P = vec3(pl.xy, 1.0);
#else
  vec3 P = vec3(p, 1.0);
#endif
  vec3 lq = Lm * P;
  vec2 lc = lq.xy / lq.z;                           // the surface's own square (derivatives before any discard)
  vec2 gp = lc * 8.0;
  vec2 fgp = max(fwidth(gp), vec2(1e-6));
  float fw = max(fwidth(lc.x) + fwidth(lc.y), 1e-6);
#ifdef WARP
  vec4 em = texelFetch(edge, at, 0);
  float inside = em.x, dv = em.z * em.z;
#else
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
#endif
  float cov = clamp(inside + 0.5, 0.0, 1.0);        // 1 px anti-aliased hard edge: whole pixels inside are exactly 1
#ifdef CUT
  vec2 hole = texelFetch(cutm, ivec2(p), 0).rg;
  cov = min(cov, hole.r);
  inside = min(inside, hole.g * 255.0 - 0.5);       // the light at the edge and the soft edge follow the free shape
  dv = 1e8;                                         // and it has no corners
#endif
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

#ifdef WARP
  if (mode == 2) {                                  // the test grid, bent with the surface: over a darkened picture
    vec2 c = vec2(lc.x - 0.5, lc.y - 0.5) * vec2(asp, 1.0);          // in surface heights, square where flat
    vec2 w = max(fwidth(c), vec2(1e-6));
    vec2 g = abs(fract(c * 10.0 + 0.5) - 0.5) / 10.0 / w;
    float cr = lineAA(min(abs(c.x) / w.x, abs(c.y) / w.y), 1.0);
    float ring = lineAA(abs(length(c) - 0.45) / max(fwidth(length(c)), 1e-6), 0.8);
    vec3 C = vec3(0.55) * lineAA(min(g.x, g.y), 0.4);
    C = mix(C, vec3(0.10, 0.85, 1.0), ring); C = mix(C, vec3(1.0), cr);
    C = mix(C, vec3(1.0, 0.80, 0.10), lineAA(inside, 2.0));
    float A = max(0.85, max(C.r, max(C.g, C.b)) > 0.3 ? 1.0 : 0.85) * cov * clamp(ovlA, 0.0, 1.0);
    f = vec4(C * A, A);
    return;
  }
#endif

#ifdef WARP
  vec3 q0 = M * P;
  vec2 from = bent == 1 ? vec2(pl.b, 1.0 - pl.a) : q0.xy / q0.z;     // place in the program picture, up
  if (mode == 3) {                                  // the stretch map: projector pixels per picture pixel, blue under 1, green 1, red 4
    vec2 tx = vec2(textureSize(scene, 0));
    vec2 dx = dFdx(from) * tx, dy = dFdy(from) * tx;
    float e = -0.5 * log2(max(abs(dx.x * dy.y - dx.y * dy.x), 1e-9));     // log2 of the enlargement
    vec3 C = e < 0.0 ? mix(vec3(0.1, 0.8, 0.25), vec3(0.15, 0.35, 1.0), clamp(-e, 0.0, 1.0))
                     : mix(mix(vec3(0.1, 0.8, 0.25), vec3(1.0, 0.85, 0.1), clamp(e, 0.0, 1.0)), vec3(1.0, 0.15, 0.1), clamp(e - 1.0, 0.0, 1.0));
    float A = 0.8 * cov * clamp(ovlA, 0.0, 1.0);
    f = vec4(C * A, A);
    return;
  }
#endif
  float a = cov;
  if (feather > 0.0) { float k = clamp((inside + 0.5) / (feather + 1.0), 0.0, 1.0); a = k * k * (3.0 - 2.0 * k); }

#ifdef WARP
  vec2 uv = from;
#else
  vec3 q = M * P;
  vec2 uv = q.xy / q.z;
#endif
  vec3 col = content == 0 ? texture(scene, uv).rgb : (content == 1 ? color : vec3(0.0));
#ifdef ROOM
  col = room_look(p, col);                          // light of its own round the outlines (stage.mapping.room)
#endif
  col *= brightness;

  if (glow > 0.0) {
    // a neon frame just inside the edge: hot core line, soft bloom falling into the face, a faint second line, a
    // jewel at every corner, and two comets of light running slowly round the perimeter (each point is passed about
    // every 4.5 s). Steady colour: nothing here follows the picture or the sound. It stays inside the outline.
#ifdef WARP
    float u = em.y;
#else
    float u = arc / max(perim, 1.0);
#endif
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
""" % dict(MAXP=MAXP, ROOM=R.UNIFORMS + R.GLSL)
FS_WARP = FS.replace("#version 330\n", "#version 330\n#define WARP\n", 1)


def _variant(curved, cut, room):
    """The shader's text for a surface with a grid, a cut-out, a room look: each only what it needs."""
    more = ("#define CUT\n" if cut else "") + ("#define ROOM\n" if room else "")
    return (FS_WARP if curved else FS).replace("#version 330\n", "#version 330\n" + more, 1)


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
        self.maps, self.warp_prog, self.warp_vao = None, None, None      # made with the first curved surface
        self.cuts, self._more = {}, {}                   # surface id -> (key, texture); the programs with a cut-out or a room look
        self.room = None                                 # this frame's room look: dict(ra, rb, rc, rd, tex, output, looks {id: 1 | 2})
        self.warp_error = ""                             # why a curved surface is drawn as its plain quad ("" = it is not)
        self._key, self._items = None, []
        self._labels = {}                                # surface id -> (key, texture, (w, h))
        self._blank = ctx.texture((1, 1), 4, bytes(4))
        self.draw_calls = 0

    def _prepare(self, sset, fb):
        key = (sset, sset.rev, fb, sset.output, sset.frame_aspect)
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
            it["geo"] = self._curved(it, sset, fb) if "warp" in it else None
            it["hole"] = self._cut(it, sset, fb) if "cut" in it else None
            x0, y0, x1, y1 = it["box"]
            nx0, ny0, nx1, ny1 = x0 / fb[0] * 2 - 1, y0 / fb[1] * 2 - 1, x1 / fb[0] * 2 - 1, y1 / fb[1] * 2 - 1
            verts[k] = [(nx0, ny0), (nx1, ny0), (nx0, ny1), (nx1, ny1)]
        self.vbo.write(verts.tobytes())
        self._key, self._items = key, items
        self._prune({s["id"] for s in sset.surfaces})
        if self.maps is not None:
            self.maps.prune({it["id"] for it in items if it["geo"]})
            self.warp_error = "" if all(it["geo"] or "warp" not in it for it in items) else self.warp_error
        return items

    def _curved(self, it, sset, fb):
        """A curved surface's lookup pictures and measures, or None: then its plain quad is drawn this time (`warp_error`
        says why)."""
        try:
            if self.maps is None:
                self.maps = WR.WarpMaps(self.ctx)
                self.warp_prog = self.ctx.program(vertex_shader=VS, fragment_shader=FS_WARP)
                self.warp_vao = self.ctx.vertex_array(self.warp_prog, [(self.vbo, "2f", "in_pos")])
            geo = self.maps.get(it["warp"]["surface"], sset.output, fb)
        except Exception as ex:
            self.warp_error = f"curved surface {it['name']}: {type(ex).__name__}: {ex}"[:200]
            return None
        if geo is None:                                  # off the frame: an empty box draws nothing
            it["box"] = (0, 0, 0, 0)
            return None
        w, h = S.size(it["warp"]["surface"]["corners"])
        it.update(box=geo["box"], area=geo["area"], center=geo["center"], perimeter=geo["perimeter"],
                  line=min(5.0, max(1.5, 0.012 * math.sqrt(geo["area"]))), aspect=w / max(h, 1e-6),
                  M_bytes=np.array(it["warp"]["source"], dtype="f8").T.astype("f4").tobytes(),
                  L_bytes=np.array([[1, 0, 0], [0, -1, 1], [0, 0, 1]], dtype="f8").T.astype("f4").tobytes())
        return geo

    def _cut(self, it, sset, fb):
        """The picture of a cut-out: drawn on the processor in a few ms for a leaf, once per change."""
        key = (repr(it["cut"]["rings"]), sset.output, fb)
        have = self.cuts.get(it["id"])
        if have is None or have[0] != key:
            cover = K.raster(it["cut"], sset.output, fb)
            both = np.dstack([cover, K.distance(cover)])
            if have is not None and have[1].size == fb:
                tex = have[1]
                tex.write(both.tobytes())
            else:
                if have is not None:
                    have[1].release()
                tex = self.ctx.texture(fb, 2, both.tobytes(), alignment=1)
                tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
            have = self.cuts[it["id"]] = (key, tex)
        return have[1]

    def _program(self, it, plain=False):
        """(program, vertex array) for a surface this frame; made the first time that kind is drawn."""
        key = (bool(it["geo"]), bool(it["hole"]), not plain and self.room is not None and it["id"] in self.room["looks"])
        if key == (False, False, False):
            return self.prog, self.vao
        if key == (True, False, False):
            return self.warp_prog, self.warp_vao
        if key not in self._more:
            prog = self.ctx.program(vertex_shader=VS, fragment_shader=_variant(*key))
            self._more[key] = (prog, self.ctx.vertex_array(prog, [(self.vbo, "2f", "in_pos")]))
        return self._more[key]

    def _room_uniforms(self, it, prog, fb):
        r = self.room
        r["tex"].use(NEAR_UNIT)
        prog["near"].value, prog["look"].value = NEAR_UNIT, r["looks"][it["id"]]
        prog["nearK"].value, prog["outK"].value = (1.0 / fb[0], 1.0 / fb[1]), r["output"][0] / fb[0]
        for k in ("ra", "rb", "rc", "rd"):
            prog[k].value = r[k]

    def _prune(self, alive):
        """Release the name tags of surfaces that no longer exist."""
        for sid in [k for k in self.cuts if k not in alive]:
            self.cuts.pop(sid)[1].release()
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

    def _common(self, it, plain=False):
        """Set what every mode needs; returns the program and vertex array this surface is drawn with."""
        geo = it["geo"]
        prog, vao = self._program(it, plain)
        if it["hole"]:
            it["hole"].use(CUT_UNIT)
            prog["cutm"].value = CUT_UNIT
        prog["M"].write(it["M_bytes"])
        prog["Lm"].write(it["L_bytes"])
        if geo:
            geo["place"].use(WR.PLACE_UNIT)
            geo["edge"].use(WR.EDGE_UNIT)
            prog["place"].value, prog["edge"].value = WR.PLACE_UNIT, WR.EDGE_UNIT
            prog["org"].value, prog["asp"].value = geo["box"][:2], it["aspect"]
            prog["bent"].value = int(geo["deep"] == 4)
        else:
            prog["poly"].write(it["poly_bytes"])
            prog["n"].value = it["n"]
        prog["color"].value = it["color"]
        prog["corner0"].value = it["corner0"]
        prog["sel"].value = 1.0 if it["selected"] else 0.0
        return prog, vao

    def _progs(self, items, plain=False):
        """The programs these items use, each once."""
        return list({id(p): p for p in (self._program(it, plain)[0] for it in items)}.values())

    def render(self, sset, scene, target, fb, t=0.0, clear=True):
        """Draw every enabled surface of `sset` into `target` (cleared to black first). Returns the number drawn."""
        ctx = self.ctx
        fb = (int(fb[0]), int(fb[1]))
        items = self._prepare(sset, fb)                  # first: it may draw lookup pictures of its own
        target.use()
        ctx.viewport = (0, 0, fb[0], fb[1])
        if clear:
            target.clear(0.0, 0.0, 0.0, 1.0)
        if not items:
            return 0
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
        try:
            scene.use(SCENE_UNIT)
            self._blank.use(LABEL_UNIT)
            for prog in self._progs(items):
                prog["scene"].value = SCENE_UNIT
                prog["label"].value = LABEL_UNIT
                prog["time"].value = float(t % 3600.0)
                prog["mode"].value = 0
                prog["labelBox"].value = (0.0, 0.0, 0.0, 0.0)
            self.draw_calls = 0
            for k, it in enumerate(items):
                prog, vao = self._common(it)
                if self.room is not None and it["id"] in self.room["looks"]:
                    self._room_uniforms(it, prog, fb)
                prog["content"].value = it["content"]
                prog["opacity"].value = it["opacity"]
                prog["brightness"].value = it["brightness"]
                prog["feather"].value = it["feather"]
                prog["glow"].value = it["glow"]
                prog["lineW"].value = it["line"]
                if not it["geo"]:
                    prog["perim"].value = it["perimeter"]
                vao.render(moderngl.TRIANGLE_STRIP, vertices=4, first=4 * k)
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
        ctx = self.ctx
        fb = (int(fb[0]), int(fb[1]))
        items = self._prepare(sset, fb)
        target.use()
        ctx.viewport = (0, 0, fb[0], fb[1])
        if not items:
            return 0
        order = {s["id"]: i for i, s in enumerate(sset.surfaces)}
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
        try:
            for prog in self._progs(items, True):
                prog["label"].value = LABEL_UNIT
                prog["scene"].value = SCENE_UNIT
                prog["mode"].value = 1
                prog["ovlA"].value = float(min(max(level, 0.0), 1.0))
                prog["sgrid"].value = 1.0 if surface_grid else 0.0
            for k, it in enumerate(items):
                prog, vao = self._common(it, True)
                _, tex, (lw, lh) = self._label(it, order.get(it["id"], k))
                h = min(40.0, max(14.0, 0.2 * math.sqrt(it["area"])))
                w = h * lw / lh
                prog["labelBox"].value = (it["center"][0] - w / 2, it["center"][1] - h / 2, w, h)
                tex.use(LABEL_UNIT)
                vao.render(moderngl.TRIANGLE_STRIP, vertices=4, first=4 * k)
        finally:
            ctx.disable(moderngl.BLEND)
            ctx.blend_func = moderngl.DEFAULT_BLENDING
            for prog in self._progs(items, True):
                prog["mode"].value = 0
        return len(items)

    def render_heat(self, sset, target, fb, level, scene):
        """The stretch map on every curved surface: where its picture is enlarged (yellow, red) or loses detail (blue)."""
        scene.use(SCENE_UNIT)
        return self.render_test_grid(sset, target, fb, level, mode=3)

    def render_test_grid(self, sset, target, fb, level, mode=2):
        """The test grid on every curved surface, bent as its picture is, over a darkened picture (the flat grid of the
        whole window is drawn before this and stays everywhere else). Returns the number drawn."""
        ctx = self.ctx
        fb = (int(fb[0]), int(fb[1]))
        items = self._prepare(sset, fb)
        curved = [(k, it) for k, it in enumerate(items) if it["geo"]]
        if level <= 0.0 or not curved:
            return 0
        target.use()
        ctx.viewport = (0, 0, fb[0], fb[1])
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)
        try:
            for prog in self._progs([it for _, it in curved], True):
                prog["mode"].value = mode
                prog["ovlA"].value = float(min(level, 1.0))
                prog["scene"].value = SCENE_UNIT
            for k, it in curved:
                self._common(it, True)[1].render(moderngl.TRIANGLE_STRIP, vertices=4, first=4 * k)
        finally:
            ctx.disable(moderngl.BLEND)
            ctx.blend_func = moderngl.DEFAULT_BLENDING
            for prog in self._progs([it for _, it in curved], True):
                prog["mode"].value = 0
        return len(curved)

    def release(self):
        for _, tex, _ in self._labels.values():
            tex.release()
        self._labels.clear()
        for _, tex in self.cuts.values():
            tex.release()
        self.cuts.clear()
        for prog, vao in self._more.values():
            vao.release()
            prog.release()
        self._more.clear()
        if self.maps is not None:
            self.maps.release()
        for obj in (o for o in (self.warp_vao, self.warp_prog) if o is not None):
            obj.release()
        for obj in (self._blank, self.vao, self.vbo, self.prog):
            obj.release()
