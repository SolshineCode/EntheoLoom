"""Drawing curved surfaces (stage.mapping.warp): the lookup pictures the surface pass reads.

A curved surface is drawn like a flat one: one box on the screen, one fragment shader. What differs is where the shader
gets a pixel's place from. For a quad it is a 3 x 3 matrix and a loop over the outline; for a curved surface it is read
from two small float pictures of the surface's box, made here ONCE per edit and kept until the surface or the window
changes:

    place   RG32F     (s, t): which point of the surface's picture lands on this projector pixel; RGBA32F when the surface's
                      input side is bent: then also (a, b), the place of the program picture shown there
    edge    RGBA16F   (distance in from the outline in pixels, way round the outline 0..1, distance to the nearest corner, 0)

`place` is a fine mesh (stage.mapping.warp.mesh) drawn with the homography's divisor, so a flat grid gives the quad's own
places to within float precision. Under it lies a band a few pixels wide along the outline, so that the half-covered
pixels of the soft edge have a place too. `edge` is the distance to the curved outline (thinned to within SIMPLIFY px)
cut by the polygon mask, the inside being everything the outline winds round. It is drawn in tiles, each looking only at
the few outline segments that can be nearest to one of its pixels, because it is made again on every frame of a drag.

A folded grid is no special case: the last triangle on a pixel wins, once, before anything is blended.

    maps = WarpMaps(ctx)
    it["maps"] = maps.get(item, sset, (fb_w, fb_h))       # None (with .error set) when the GPU refused: draw the quad
"""
import functools

import moderngl
import numpy as np

from . import surfaces as S
from . import warp as W
from . import warp_layers as L

PLACE_UNIT, EDGE_UNIT, LINES_UNIT = 12, 13, 14
BAND = 3.0                         # px each side of the outline
SIMPLIFY = 0.1                     # px the outline may be off after dropping points
STEP = 128                         # the pictures' sizes are multiples of this, so a drag does not make new ones each frame;
#                                    also the side of the tiles `edge` is drawn in
CORNERS = 36                       # points that count as corners for the glow: four, a mask's, a cut's
ROW = 4096                         # segments per row of the texture that carries them

PLACE_VS = """
#version 330
uniform vec2 org, size;            // the box's corner and the picture's size, framebuffer pixels
in vec3 pos; in vec4 st;
out vec4 v;
void main(){ v = st; gl_Position = vec4(2.0 * (pos.xy - org * pos.z) / size - vec2(pos.z), 0.0, pos.z); }
"""
PLACE_FS = """
#version 330
in vec4 v; out vec4 f;
void main(){ f = v; }
"""
EDGE_VS = """
#version 330
uniform vec2 org, size;
in vec2 pos; in vec4 tile;         // a corner of the tile; its middle, first segment and number of segments
in float turns;
flat out vec2 mid; flat out ivec3 seg;
void main(){
  mid = tile.xy; seg = ivec3(tile.zw, turns);
  gl_Position = vec4(2.0 * (pos - org) / size - 1.0, 0.0, 1.0);
}
"""
EDGE_FS = """
#version 330
uniform sampler2D lines;           // pairs of rows, ROW segments each: a.xy, b.xy; under it the way round at a and at b
uniform vec2 org;
uniform int n_mask;                // the mask's segments are the first ones
uniform vec2 corners[CORNERS]; uniform int n_corners;
flat in vec2 mid; flat in ivec3 seg;
out vec4 f;
ivec2 at(int i, int k){ return ivec2(i % %(ROW)d, (i / %(ROW)d) * 2 + k); }
float cross2(vec2 a, vec2 b){ return a.x * b.y - a.y * b.x; }
// Distance to the segments from..to and the way round at the nearest point. `turns` is how often the outline winds round
// `c`; every segment crossed on the way from there to p changes it by one.
void walk(int from, int to, vec2 p, vec2 c, inout int turns, out float d, out float arc){
  d = 1e20; arc = 0.0;
  for (int i = from; i < to; i++) {
    vec4 l = texelFetch(lines, at(i, 0), 0);
    vec2 e = l.zw - l.xy, w = p - l.xy;
    float t = clamp(dot(w, e) / max(dot(e, e), 1e-9), 0.0, 1.0);
    vec2 r = w - e * t;
    if (dot(r, r) < d) { d = dot(r, r); vec4 m = texelFetch(lines, at(i, 1), 0); arc = mix(m.x, m.y, t); }
    if ((cross2(p - c, l.xy - c) > 0.0) != (cross2(p - c, l.zw - c) > 0.0)) {
      bool now = cross2(e, w) > 0.0, was = cross2(e, c - l.xy) > 0.0;
      if (now != was) turns += now ? 1 : -1;
    }
  }
  d = sqrt(d);
}
void main(){
  vec2 p = gl_FragCoord.xy + org;
  float d, arc; int turns = seg.z;
  walk(seg.x, seg.x + seg.y, p, mid, turns, d, arc);
  float inside = turns != 0 ? d : -d;
  if (n_mask > 0) {
    float d2, arc2; int t2 = 0;
    walk(0, n_mask, p, vec2(-1e5, -98765.0), t2, d2, arc2);          // from far outside
    float in2 = t2 != 0 ? d2 : -d2;
    if (in2 < inside) { inside = in2; arc = arc2; }
  }
  float dv = 1e20;
  for (int i = 0; i < n_corners; i++) dv = min(dv, distance(p, corners[i]));
  f = vec4(clamp(inside, -4096.0, 4096.0), arc, min(dv, 4096.0), 0.0);
}
""".replace("%(ROW)d", str(ROW)).replace("CORNERS", str(CORNERS))


def simplify(p, tol=SIMPLIFY):
    """Which points of an evenly drawn curve to keep so that it stays within `tol` of the full one (both ends always):
    every 16th, 8th ... as many as it takes."""
    n = len(p) - 1
    for step in (n, 16, 8, 4, 2):
        if step > n:
            continue
        keep = np.unique(np.r_[np.arange(0, n, step), n])
        k = np.minimum(np.searchsorted(keep, np.arange(n + 1), side="right") - 1, len(keep) - 2)
        a, e = p[keep[k]], p[keep[k + 1]] - p[keep[k]]
        t = np.clip(((p - a) * e).sum(1) / np.maximum((e * e).sum(1), 1e-12), 0.0, 1.0)
        if np.hypot(*(p - a - t[:, None] * e).T).max() <= tol:
            return keep
    return np.arange(n + 1)


def _segments(p):
    """Closed line -> (segments [n, 4], way round at both ends [n, 4], length)."""
    q = np.roll(p, -1, axis=0)
    n = np.hypot(*(q - p).T)
    total = max(float(n.sum()), 1e-6)
    end = np.cumsum(n) / total
    return np.hstack([p, q]), np.stack([end - n / total, end, 0 * n, 0 * n], axis=1), total


@functools.lru_cache(maxsize=32)
def _topology(rows, cols):
    """Index tables of a rows x cols mesh: its border (clockwise from the top left), and all triangles with the band's first."""
    at = np.arange(rows * cols).reshape(rows, cols)
    ring = np.array(W._ring(at))
    n = len(ring)
    k = np.arange(n)[:, None] * 4
    q = (4 * n + at[:-1, :-1]).reshape(-1, 1)
    return ring, np.concatenate([(k + (0, 1, 2, 0, 2, 3)).ravel(), (q + (0, 1, cols + 1, 0, cols + 1, cols)).ravel()]).astype("i4")


def geometry(s, output, fb):
    """Everything about a curved surface in framebuffer pixels, y up (pure numpy): vertices, triangles, outline."""
    sx, sy = fb[0] / output[0], fb[1] / output[1]
    st, q = W.mesh(s)
    rows, cols = st.shape[:2]
    if s["warp"].get("input"):
        st = np.concatenate([st, L.input_at(s["warp"], st[0, :, 0], st[:, 0, 1])], axis=2)
    deep = st.shape[2]
    q = np.stack([q[..., 0] * sx, fb[1] * q[..., 2] - q[..., 1] * sy, q[..., 2]], axis=2)
    ring, tris = _topology(rows, cols)
    rq, rst = q.reshape(-1, 3)[ring], st.reshape(-1, deep)[ring]
    line = rq[:, :2] / np.maximum(rq[:, 2:], W.W_MIN)
    # the band under the mesh: along each side of the outline, a little longer than the segment at both ends
    nxt = np.roll(line, -1, axis=0)
    e = nxt - line
    more = BAND / np.maximum(np.hypot(*e.T), 1e-6)[:, None]
    e = e * more
    side = np.stack([-e[:, 1], e[:, 0]], axis=1)
    band = np.stack([line - e - side, line - e + side, nxt + e + side, nxt + e - side], axis=1).reshape(-1, 2)
    far = np.roll(rst, -1, axis=0)
    go = (far - rst) * np.minimum(more, 2.0)               # the place runs on with it
    band_st = np.stack([rst - go, rst - go, far + go, far + go], axis=1).reshape(-1, deep)
    verts = np.concatenate([np.hstack([band, np.ones((len(band), 1)), band_st]),
                            np.concatenate([q, st], axis=2).reshape(-1, 3 + deep)]).astype("f4")
    if deep == 2:
        verts = np.hstack([verts, np.zeros((len(verts), 2), "f4")])
    # outline: each of the four sides thinned by itself, so the corners stay
    cuts = [0, cols - 1, cols - 1 + rows - 1, 2 * (cols - 1) + rows - 1, len(line)]
    closed = np.vstack([line, line[:1]])
    kept = np.concatenate([closed[a:b + 1][simplify(closed[a:b + 1])[:-1]] for a, b in zip(cuts, cuts[1:])])
    corners = [tuple(line[c]) for c in cuts[:4]]
    if s["warp"].get("cut"):                                   # an outline in the picture takes the place of the whole surface's
        H = np.array(W.to_px_matrix(s))
        p = np.hstack([L.cut_path(s["warp"]), np.ones((len(s["warp"]["cut"]) * L.CUT_STEPS, 1))]) @ H.T
        kept = np.stack([p[:, 0] / np.maximum(p[:, 2], W.W_MIN) * sx, fb[1] - p[:, 1] / np.maximum(p[:, 2], W.W_MIN) * sy], axis=1)
        corners = [tuple(v) for v in kept[::L.CUT_STEPS]]
    seg, way, length = _segments(kept)
    n_out, x0, y0, x1, y1 = len(seg), *kept.min(axis=0), *kept.max(axis=0)
    if s["shape"] == "poly" and len(s["mask"]) >= 3:
        m = np.array([(x * sx, fb[1] - y * sy) for x, y in s["mask"]])
        mseg, mway, length = _segments(m)
        seg, way = np.vstack([seg, mseg]), np.vstack([way, mway])
        corners += [tuple(p) for p in m]
        x0, y0, x1, y1 = *np.maximum(m.min(axis=0), (x0, y0)), *np.minimum(m.max(axis=0), (x1, y1))
        area = abs(S.signed_area(m.tolist()))
    else:
        area = abs(S.signed_area(kept.tolist()))
    box = (max(0, int(np.floor(x0)) - 1), max(0, int(np.floor(y0)) - 1), min(fb[0], int(np.ceil(x1)) + 1), min(fb[1], int(np.ceil(y1)) + 1))
    mid = q[rows // 2, cols // 2]
    return dict(verts=verts, tris=tris, seg=seg, way=way, n_out=n_out, corners=corners, box=box, area=area, perimeter=length,
                deep=deep,
                center=(float((x0 + x1) / 2), float((y0 + y1) / 2)) if len(seg) > n_out or s["warp"].get("cut") else (float(mid[0] / mid[2]), float(mid[1] / mid[2])))


def tiles(geo, size):
    """The tiles of the `edge` picture: (corners and what each tile needs [n, 6, 7], the segments they name [m, 8]). A
    pixel's nearest segment is always among those within the middle's own distance plus the tile's diagonal."""
    x0, y0 = geo["box"][:2]
    cx, cy = np.meshgrid(x0 + STEP * (np.arange(size[0] // STEP) + 0.5), y0 + STEP * (np.arange(size[1] // STEP) + 0.5))
    # off the pixel raster and off round numbers, so that no segment's end lies exactly on a line from the middle to a pixel
    c = np.stack([cx.ravel() + 0.137, cy.ravel() + 0.0913], axis=1)
    a, b = geo["seg"][:geo["n_out"], :2], geo["seg"][:geo["n_out"], 2:]
    e, w = b - a, c[:, None] - a[None]
    t = np.clip((w * e).sum(2) / np.maximum((e * e).sum(1), 1e-9), 0.0, 1.0)
    d = np.sqrt(((w - t[..., None] * e) ** 2).sum(2))
    near = d <= d.min(axis=1, keepdims=True) + STEP * 1.42 + 1.0
    left = e[None, :, 0] * w[..., 1] - e[None, :, 1] * w[..., 0]
    turns = ((a[None, :, 1] <= c[:, None, 1]) & (b[None, :, 1] > c[:, None, 1]) & (left > 0)).sum(1) \
        - ((a[None, :, 1] > c[:, None, 1]) & (b[None, :, 1] <= c[:, None, 1]) & (left < 0)).sum(1)
    n_mask = len(geo["seg"]) - geo["n_out"]
    count = near.sum(1)
    first = n_mask + np.concatenate([[0], np.cumsum(count)[:-1]])
    named = np.hstack([geo["seg"], geo["way"]])
    named = np.concatenate([named[geo["n_out"]:], named[near.nonzero()[1]]])
    h = STEP / 2.0
    mid = np.stack([cx.ravel(), cy.ravel()], axis=1)
    out = np.empty((len(c), 6, 7), "f4")
    out[..., :2] = mid[:, None] + np.array([(-h, -h), (h, -h), (h, h), (-h, -h), (h, h), (-h, h)])
    out[..., 2:4], out[..., 4], out[..., 5], out[..., 6] = c[:, None], first[:, None], count[:, None], turns[:, None]
    return out, named


class WarpMaps:
    """The lookup pictures of every curved surface on one GL context."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.place = ctx.program(vertex_shader=PLACE_VS, fragment_shader=PLACE_FS)
        self.edge = ctx.program(vertex_shader=EDGE_VS, fragment_shader=EDGE_FS)
        self.have = {}                                     # surface id -> dict(key, geo, size, tex, fbo)
        self.builds = 0
        self.error = ""

    def get(self, s, output, fb):
        """The surface's geometry with its two pictures (`place`, `edge`), made anew only when something changed. None
        when it lies wholly off the frame."""
        w = s["warp"]
        key = (fb, output, tuple(map(tuple, s["corners"])), s["shape"], tuple(map(tuple, s["mask"])), W.look_key(w))
        old = self.have.get(s["id"])
        if old is not None and old["key"] == key:
            return old["geo"]
        geo = geometry(s, output, fb)
        x0, y0, x1, y1 = geo["box"]
        if x1 <= x0 or y1 <= y0:
            return None
        size = tuple(-(-n // STEP) * STEP for n in (x1 - x0, y1 - y0))
        if old is not None and old["size"] == size and old["geo"]["deep"] == geo["deep"]:
            tex, fbo = old["tex"], old["fbo"]
        else:
            self.drop(s["id"])
            tex, fbo = self._pictures(size, geo["deep"])
        try:
            self._draw(geo, size, fbo)
        except BaseException:
            self.have.pop(s["id"], None)
            _release(tex, fbo)
            raise
        geo.update(place=tex[0], edge=tex[1], verts=None, tris=None, seg=None, way=None)
        self.have[s["id"]] = dict(key=key, geo=geo, size=size, tex=tex, fbo=fbo)
        self.builds += 1
        return geo

    def _pictures(self, size, deep=2):
        tex, fbo = [], []
        try:
            for comps, kind in ((deep, "f4"), (4, "f2")):
                t = self.ctx.texture(size, comps, dtype=kind)
                tex.append(t)
                t.filter = (moderngl.NEAREST, moderngl.NEAREST)
                t.repeat_x = t.repeat_y = False
                fbo.append(self.ctx.framebuffer([t]))
        except BaseException:
            _release(tex, fbo)
            raise
        return tex, fbo

    def _draw(self, geo, size, fbo):
        ctx, org = self.ctx, tuple(float(v) for v in geo["box"][:2])
        ctx.disable(moderngl.BLEND | moderngl.CULL_FACE | moderngl.DEPTH_TEST)
        tmp = []
        try:
            tmp.append(ctx.buffer(geo["verts"].tobytes()))
            tmp.append(ctx.buffer(geo["tris"].tobytes()))
            tmp.append(ctx.vertex_array(self.place, [(tmp[0], "3f 4f", "pos", "st")], tmp[1]))
            self.place["org"].value, self.place["size"].value = org, tuple(float(v) for v in size)
            fbo[0].use()
            ctx.viewport = (0, 0, *size)
            fbo[0].clear()
            tmp[2].render(moderngl.TRIANGLES)
            quads, named = tiles(geo, size)
            rows = -(-len(named) // ROW)
            data = np.zeros((rows, ROW, 8), "f4")
            data.reshape(-1, 8)[:len(named)] = named
            wide = ROW if rows > 1 else len(named)
            data = data[:, :wide].reshape(rows, wide, 2, 4).transpose(0, 2, 1, 3)
            tmp.append(ctx.texture((wide, rows * 2), 4, np.ascontiguousarray(data).tobytes(), dtype="f4"))
            tmp[-1].filter = (moderngl.NEAREST, moderngl.NEAREST)
            tmp[-1].use(LINES_UNIT)
            e = self.edge
            e["lines"].value, e["org"].value, e["size"].value = LINES_UNIT, org, tuple(float(v) for v in size)
            e["n_mask"].value = len(geo["seg"]) - geo["n_out"]
            pts = (geo["corners"] + [(0.0, 0.0)] * CORNERS)[:CORNERS]
            e["corners"].value, e["n_corners"].value = [tuple(map(float, p)) for p in pts], min(len(geo["corners"]), CORNERS)
            tmp.append(ctx.buffer(quads.tobytes()))
            tmp.append(ctx.vertex_array(e, [(tmp[-1], "2f 4f 1f", "pos", "tile", "turns")]))
            fbo[1].use()
            ctx.viewport = (0, 0, *size)
            tmp[-1].render(moderngl.TRIANGLES)
        finally:
            for obj in reversed(tmp):
                obj.release()

    def drop(self, sid):
        old = self.have.pop(sid, None)
        if old is not None:
            _release(old["tex"], old["fbo"])

    def prune(self, alive):
        for sid in [k for k in self.have if k not in alive]:
            self.drop(sid)

    def release(self):
        self.prune(())
        for obj in (self.place, self.edge):
            obj.release()


def _release(tex, fbo):
    for obj in (*fbo, *tex):
        obj.release()
