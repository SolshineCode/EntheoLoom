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
import pickle
import threading

import moderngl
import numpy as np

from . import cutout as K
from . import nearfield as N
from . import room as R
from . import surfaces as S
from . import warp_render as WR

MAXP = S.MAX_POLY
SCENE_UNIT, LABEL_UNIT = 0, 11
CUT_UNIT, NEAR_UNIT, WAYS_UNIT, WALL_UNIT, OVER_UNIT = 8, 9, 10, 11, 12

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
uniform float level;            // the show's master: the picture has it already, a plain colour and the edge glow do not
uniform float opacity, brightness, feather, glow, lineW, perim, time;
uniform float boost;            // 1: as it is; more lifts the dark parts and never clips the bright ones, for a surface that throws back little
uniform float inset;            // pixels the shape is drawn smaller, all round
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
uniform sampler2D cutm;         // stage.mapping.cutout: how much of each pixel is inside, and how far inside it lies (px)
uniform ivec2 cutO, cutS;       // where that picture lies in the window, and its size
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
  inside -= inset;
  float cov = clamp(inside + 0.5, 0.0, 1.0);        // 1 px anti-aliased hard edge: whole pixels inside are exactly 1
#ifdef CUT
  ivec2 cp = ivec2(p) - cutO;
  if (any(lessThan(cp, ivec2(0))) || any(greaterThanEqual(cp, cutS))) discard;
  vec2 hole = texelFetch(cutm, cp, 0).rg;
  inside = min(inside, hole.g - inset);             // the light at the edge and the soft edge follow the free shape
  cov = min(cov, inset > 0.0 ? clamp(hole.g - inset + 0.5, 0.0, 1.0) : hole.r);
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
  vec3 col = content == 0 ? texture(scene, uv).rgb : (content == 1 ? color * level : vec3(0.0));
#ifdef ROOM
  col = look == 0 ? col : look > 13 && look < 17 ? room_form(p, col) : look == 13 || look >= 17 ? room_blocks(p, col) : look > 3 ? thing_look(p, col) : look == 3 ? room_eyes(lc, p, col) : room_look(p, col);     // light of its own from the mapping's shapes (stage.mapping.room)
  if (wallOver > 0.0) col = room_wall(p, col);
#endif
  if (boost > 1.0) col = 1.0 - pow(1.0 - clamp(col, 0.0, 1.0), vec3(boost));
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
    col += g * glow * brightness * level;
  }
  f = vec4(col * a * opacity, a * opacity);
}
""" % dict(MAXP=MAXP, ROOM=R.UNIFORMS + R.GLSL)
HALO_VS = """
#version 330
uniform vec4 box;
void main(){ vec2 p = vec2(gl_VertexID & 1, gl_VertexID >> 1); gl_Position = vec4(mix(box.xy, box.zw, p), 0.0, 1.0); }
"""
HALO_FS = """
#version 330
uniform sampler2D cutm; uniform ivec2 cutO; uniform int dark; uniform float width; uniform vec3 light;
out vec4 f;
void main(){
  float d = -texelFetch(cutm, ivec2(gl_FragCoord.xy) - cutO, 0).g;         // pixels outside the shape
  if (dark == 1) {                                                          // nothing lit beside the thing: black, and soft only at the far side
    float a = 1.0 - smoothstep(width - 0.75, width + 1.25, d);
    f = vec4(0.0, 0.0, 0.0, a);
  } else {                                                                  // a border: brightest at the edge, falling off softly, added to what is there
    float x = clamp(d / width, 0.0, 1.0), a = (1.0 - x) * (1.0 - x) * (1.0 + 0.5 * x);
    // light fades in tiny steps over many pixels: a grain of less than one step keeps bands out of it
    float n = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) - 0.5;
    f = vec4(max(light * a + n / 255.0 * step(0.002, a), 0.0), 0.0);
  }
}
"""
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


def shape_picture(rings, output, fb, pad):
    """((h, w, 2) float16: covered share and signed distance in px, rows from the bottom, its lower left corner in the window), only as large as
    needed; None when nothing of it can be seen."""
    if not rings:
        return None
    x0, y0, x1, y1 = K.box(dict(rings=rings))
    kx, ky = fb[0] / output[0], fb[1] / output[1]
    a, b = max(int(math.floor(x0 * kx)) - pad, -pad), max(int(math.floor(y0 * ky)) - pad, -pad)
    w, h = min(int(math.ceil(x1 * kx)) + pad, fb[0] + pad) - a, min(int(math.ceil(y1 * ky)) + pad, fb[1] + pad) - b
    if w <= 0 or h <= 0:
        return None
    cover = K.raster(dict(rings=[[((x * kx - a), (y * ky - b)) for x, y in r] for r in rings]), (w, h), (w, h))
    return np.dstack([cover.astype(np.float32) / 255.0, np.clip(K.signed(cover), -1000, 1000)]).astype("f2"), (a, fb[1] - b - h)


class Shapes:
    """Works out shape pictures beside the show: always the newest wanted of each surface, one after the other."""

    def __init__(self):
        self.lock, self.todo, self.done, self.busy = threading.Lock(), {}, [], False
        self.asked = {}                                                # surface id -> the key last asked for

    def want(self, sid, key, rings):
        with self.lock:
            if self.asked.get(sid) == key:
                return
            self.asked[sid] = key
            self.todo[sid] = (key, pickle.loads(key[0]))                # its own copy: the mapping goes on changing
            if self.busy:
                return
            self.busy = True
        threading.Thread(target=self._work, name="shapes", daemon=True).start()

    def _work(self):
        while True:
            with self.lock:
                if not self.todo:
                    self.busy = False
                    return
                sid = next(iter(self.todo))
                key, rings = self.todo.pop(sid)
            try:
                made = shape_picture(rings, *key[1:])
            except Exception:                                          # noqa: BLE001  the last shape stays
                continue
            with self.lock:
                self.done.append((sid, key, made))

    def take(self):
        with self.lock:
            out, self.done = self.done, []
        return out


class SurfaceRenderer:
    def __init__(self, ctx):
        self.ctx = ctx
        self.prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
        self.vbo = ctx.buffer(reserve=S.MAX_SURFACES * 4 * 2 * 4, dynamic=True)
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "2f", "in_pos")])
        self.maps, self.warp_prog, self.warp_vao = None, None, None      # made with the first curved surface
        self.cuts, self._more = {}, {}                   # surface id -> (key, texture); the programs with a cut-out or a room look
        self.later, self.shapes = False, Shapes()        # True in a running show: new shapes are worked out beside it
        self.steady = False                              # the flash limiter is in force: nothing may make its picture's changes larger
        self.halo, self.level = None, 1.0                # the program for what lies round a surface; how bright light of our own may be (master)
        self.room = None                                 # this frame's room look: dict(ra, rb, rc, rd, tex, output, looks {id: 1 | 2})
        self.warp_error = ""                             # why a curved surface is drawn as its plain quad ("" = it is not)
        self._key, self._items = None, []
        self._labels = {}                                # surface id -> (key, texture, (w, h))
        self._blank = ctx.texture((1, 1), 4, bytes(4))
        self.draw_calls = 0

    def _prepare(self, sset, fb):
        key = (sset, sset.rev, fb, sset.output, sset.frame_aspect, None if sset.film is None else (id(sset.film[0]), tuple(sset.film[1])))
        fresh = [d for d in self.shapes.take() if self.shapes.asked.get(d[0]) == d[1]]
        for d in fresh:
            self._shape_ready(*d)
        if key == self._key and not fresh:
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
            shape = self._cut(it, sset, fb) if "cut" in it or "surround" in it else None
            it["waits"] = "cut" in it and shape is None      # its shape is not ready: better nothing than a whole square
            it["hole"], it["round"] = shape if "cut" in it else None, shape if "surround" in it else None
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
        """The picture of a free shape, or of the ground round a surface: (texture, its place in the window), or None while there is none yet.
        With `later` set (a show is running) it is worked out in a thread, and the last one is drawn until the new one is ready."""
        s = sset.get(it["id"])
        pad = int(math.ceil(it["surround"][1])) + 4 if "surround" in it else 2
        rings = it["cut"]["rings"] if "cut" in it else N.outline(sset, s)
        key = (pickle.dumps(rings, 4), sset.output, fb, pad)
        have = self.cuts.get(it["id"])
        if have is None or have[0] != key:
            if self.later:
                self.shapes.want(it["id"], key, rings)
                return have and have[1:]
            self._shape_ready(it["id"], key, shape_picture(rings, sset.output, fb, pad))
            have = self.cuts.get(it["id"])
        return have and have[1:]

    def _shape_ready(self, sid, key, made):
        old = self.cuts.pop(sid, None)
        if old is not None:
            old[1].release()
        if made is not None:
            both, org = made
            tex = self.ctx.texture((both.shape[1], both.shape[0]), 2, both.tobytes(), dtype="f2")
            tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
            self.cuts[sid] = (key, tex, org)

    def _ground(self, it, fb, level):
        """What is drawn just outside a surface, on what lies behind it, before the surface itself."""
        tex, org = it["round"]
        if self.halo is None:
            prog = self.ctx.program(vertex_shader=HALO_VS, fragment_shader=HALO_FS)
            self.halo = (prog, self.ctx.vertex_array(prog, []))
        prog, vao = self.halo
        mode, width, bright = it["surround"]
        x0, y0 = org[0] / fb[0] * 2 - 1, org[1] / fb[1] * 2 - 1
        prog["box"].value = (x0, y0, x0 + tex.size[0] / fb[0] * 2, y0 + tex.size[1] / fb[1] * 2)
        tex.use(CUT_UNIT)
        prog["cutm"].value, prog["cutO"].value = CUT_UNIT, org
        prog["dark"].value, prog["width"].value = int(mode == "isolated"), width
        prog["light"].value = tuple(c * bright * it["brightness"] * it["opacity"] * level for c in it["color"])
        vao.render(moderngl.TRIANGLE_STRIP, vertices=4)
        self.draw_calls += 1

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
        if it["id"] in r["walls"]:                       # the walls step back while the things have looks
            prog["ra"].value = (*r["ra"][:2], r["ra"][2] * r["step_back"], r["ra"][3])
        e = r["eyes"].get(it["id"]) if r["looks"][it["id"]] == 3 else None
        prog["wallOver"].value, prog["wallLight"].value = r.get("over", {}).get(it["id"], 0.0), self.level
        prog["ways"].value, prog["tint"].value, prog["wallpic"].value = WAYS_UNIT, r["tint"], WALL_UNIT
        prog["loop_"].value = r.get("loop", 0.0)
        n = r["looks"][it["id"]]
        pic = r.get("neon") if n == R._neon.LOOK else (r.get("forms") or {}).get(n) or r.get("wall")      # a picture for the whole output, made beforehand
        if pic is not None:
            pic.use(WALL_UNIT)
        if "wallover" in prog:
            prog["wallover"].value = OVER_UNIT
            if r.get("wallover") is not None:
                r["wallover"].use(OVER_UNIT)
        if r.get("ways") is not None:
            r["ways"].use(WAYS_UNIT)
        prog["eyeN"].value, prog["re"].value = 0, (1.0, 1.0, r["blink"], 0.0)
        if e is not None:
            prog["eyes"].write(np.asarray(e["eyes"], "f4").tobytes())
            prog["eyeN"].value, prog["watch"].value, prog["grand"].value = e["eyeN"], e["watch"], e["grand"]
            prog["re"].value = (e["re"][0], e["re"][1] * fb[1] / r["output"][1], e["re"][2], e["re"][3])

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

    def light_of(self, it):
        """The extra light of a surface: its own, and while the room look is seen on it what that brings along (stage.mapping.wall_looks). It comes and goes with the look, so nothing jumps."""
        r = self.room
        x = r["extra"].get(it["id"]) if r else None
        return it["boost"] if x is None else it["boost"] + (x - it["boost"]) * min(max(r["ra"][0], 0.0), 1.0)

    def _common(self, it, plain=False):
        """Set what every mode needs; returns the program and vertex array this surface is drawn with."""
        geo = it["geo"]
        prog, vao = self._program(it, plain)
        prog["inset"].value = 0.0 if plain else it["inset"]
        prog["boost"].value = 1.0 if plain or self.steady else self.light_of(it)
        if it["hole"]:
            it["hole"][0].use(CUT_UNIT)
            prog["cutm"].value, prog["cutO"].value, prog["cutS"].value = CUT_UNIT, it["hole"][1], it["hole"][0].size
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
                if it["waits"]:
                    continue
                if it["round"]:
                    self._ground(it, fb, self.level)
                prog, vao = self._common(it)
                if self.room is not None and it["id"] in self.room["looks"]:
                    self._room_uniforms(it, prog, fb)
                prog["content"].value = it["content"]
                prog["opacity"].value = it["opacity"]
                prog["brightness"].value = it["brightness"]
                prog["level"].value = self.level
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
        for _, tex, _ in self.cuts.values():
            tex.release()
        if self.halo is not None:
            self.halo[1].release()
            self.halo[0].release()
            self.halo = None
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
