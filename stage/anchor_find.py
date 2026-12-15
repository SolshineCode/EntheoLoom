"""Pictures of a model made with numpy alone (no window, no GPU), and finding a face's anchors from its shape.

`raster` draws the triangles in a flat view (stage.anchors.View) into a depth picture and a shaded one. `picture` makes
of that what a person or a vision model places anchors in: a grey picture with a labelled pixel grid and numbered
markers. `auto_find` looks for two eyes and a mouth in the shape alone (the fallback and the cross-check of the agent's
placing, stage.anchor_agent): the plane the model mirrors itself in, the two deepest mirrored pits in the upper part of
the front, and the lowest wide hollow on the middle line below them. It reports how sure it is, and it is often not.
"""
import math

import numpy as np

from . import anchors as _an

GRID = 64                       # a labelled grid line every this many pixels
SAMPLES = 4.0                   # points drawn per pixel of a triangle's picture (at random: a few pixels are still missed)
SPECK = 0.04                    # a pixel this much deeper than the middle one of its neighbourhood was missed: it shows the back
MAX_POINTS = 6_000_000
PIECE = 250_000                 # points made at a time (what bounds the memory of one picture)
TRIS = 100_000                  # triangles looked at at a time


def tris_of(mesh):
    """The triangles (n x 3 x 3) of a loaded model (stage.meshes.load_glb), in Stage's normalised space, as the 32-bit
    numbers the file holds (half the memory; the ray casts widen a piece at a time)."""
    return np.asarray(mesh.positions, np.float32).reshape(-1, 3, 3)


def raster(tris, view, seed=1):
    """(depth, shade) of the triangles in `view`: depth is how far towards the eye the nearest surface is at each pixel
    (NaN where the picture is empty), shade 0..1 a lit grey. Each triangle is drawn as points spread over it (enough
    for its size in the picture), the nearest to the eye kept per pixel; pinholes are closed from their neighbours.
    The points are made PIECE points at a time in 32-bit numbers, so a model of half a million triangles costs tens
    of megabytes here, not hundreds."""
    tris = np.asarray(tris, np.float32).reshape(-1, 3, 3)
    n, size = len(tris), view.size
    depth = np.full((size, size), np.nan, np.float32)
    shade = np.zeros((size, size), np.float32)
    if not n:
        return depth, shade
    k = np.float32(size / (2.0 * view.reach))
    right, up, eye = (np.asarray(v, np.float32) for v in (view.right, view.up, view.eye))
    light = np.array([-0.35, 0.45, 0.82]) @ np.stack([view.right, view.up, view.eye])
    light = (light / np.linalg.norm(light)).astype(np.float32)
    rng = np.random.default_rng(seed)
    which = np.full(size * size, -1, np.int64)                   # the triangle each pixel shows
    flat = depth.reshape(-1)
    counts = np.empty(n, np.int64)                               # points per triangle
    for a in range(0, n, TRIS):                                  # (no array of every triangle's edges: a piece at a time)
        t = tris[a:a + TRIS]
        area = 0.5 * np.abs(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) @ eye) * k * k      # in pixels, as seen
        counts[a:a + TRIS] = np.ceil(area * SAMPLES).astype(np.int64) + 1
    total = int(counts.sum())
    if total > MAX_POINTS:                                       # far too many for the picture: thin all alike
        counts = np.maximum((counts * (MAX_POINTS / total)).astype(np.int64), 1)
    for a in range(0, n, TRIS):
        t = tris[a:a + TRIS]
        e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        count = counts[a:a + TRIS]
        ends = np.cumsum(count)
        b0 = 0
        while b0 < len(t):                                       # triangles b0..b1 of this piece: PIECE points or fewer
            base = int(ends[b0 - 1]) if b0 else 0
            b1 = max(int(np.searchsorted(ends, base + PIECE, side="right")), b0 + 1)
            idx = np.repeat(np.arange(b0, b1), count[b0:b1])
            u, v = rng.random(len(idx), np.float32), rng.random(len(idx), np.float32)
            flip = u + v > 1.0
            u[flip], v[flip] = 1.0 - u[flip], 1.0 - v[flip]
            p = t[idx, 0] + e1[idx] * u[:, None] + e2[idx] * v[:, None]
            px = np.floor(size / 2.0 + (p @ right) * k).astype(np.int32)
            py = np.floor(size / 2.0 - (p @ up) * k).astype(np.int32)
            z = p @ eye
            ok = (px >= 0) & (px < size) & (py >= 0) & (py < size)
            pix, z, idx = (py[ok] * size + px[ok]), z[ok], idx[ok]
            order = np.lexsort((z, pix))
            pix, z, idx = pix[order], z[order], idx[order]
            last = np.r_[pix[1:] != pix[:-1], True] if len(pix) else np.zeros(0, bool)      # the nearest point of each pixel
            pix, z, idx = pix[last], z[last], idx[last]
            cur = flat[pix]
            better = np.isnan(cur) | (z > cur)
            flat[pix[better]] = z[better]
            which[pix[better]] = a + idx[better]
            b0 = b1
    drawn = np.nonzero(which >= 0)[0]
    t = tris[which[drawn]]
    nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1), 1.0e-12)[:, None]
    lit = 0.25 + 0.6 * np.clip(np.abs(nrm @ light), 0.0, 1.0) + 0.15 * np.abs(nrm @ eye)
    shade.reshape(-1)[drawn] = lit
    def around(a, fill):
        pad = np.pad(a, 1, constant_values=fill)
        return np.stack([pad[1 + dy:1 + dy + size, 1 + dx:1 + dx + size] for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    with np.errstate(all="ignore"):                              # a pixel the front's points missed shows what lies behind
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(around(depth, np.nan), 0)
        meds = np.median(around(shade, 0.0), 0)
    speck = ~np.isnan(depth) & (depth < med - SPECK)
    depth[speck] = med[speck]
    shade[speck] = meds[speck]
    for _ in range(2):                                           # pinholes: an empty pixel with five or more drawn neighbours
        empty = np.isnan(depth)
        pad = np.pad(depth, 1, constant_values=np.nan)
        pads = np.pad(shade, 1)
        stack = np.stack([pad[1 + dy:1 + dy + size, 1 + dx:1 + dx + size] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dx or dy])
        stacks = np.stack([pads[1 + dy:1 + dy + size, 1 + dx:1 + dx + size] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dx or dy])
        have = ~np.isnan(stack)
        cnt = have.sum(0)
        fill = empty & (cnt >= 5)
        if not fill.any():
            break
        best = np.where(have, stack, -np.inf).max(0)
        depth[fill] = best[fill]
        shade[fill] = (np.where(have, stacks, 0.0).sum(0) / np.maximum(cnt, 1))[fill]
    return depth, shade


def picture(tris, view, marks=(), grid=True, origin=(0, 0), canvas=None, drawn=None):
    """A PIL picture of the model in `view` with a labelled pixel grid and numbered `marks` ([(label, point)]). With
    `canvas` (a PIL image) it is pasted there at `origin` and the grid's labels count the canvas's pixels, so several
    views share one picture and one set of coordinates. `drawn`: raster()'s answer for this view, when it is at hand."""
    from PIL import Image, ImageDraw
    depth, shade = raster(tris, view) if drawn is None else drawn
    size = view.size
    z = np.nan_to_num(depth, nan=0.0)
    span = np.nanmax(depth) - np.nanmin(depth) if np.isfinite(depth).any() else 1.0
    near = (z - (np.nanmin(depth) if np.isfinite(depth).any() else 0.0)) / max(span, 1.0e-6)
    g = np.where(np.isnan(depth), 0.07, np.clip(shade * (0.55 + 0.45 * near), 0.0, 1.0))
    img = Image.fromarray((g * 255).astype(np.uint8), "L").convert("RGB")
    out = canvas if canvas is not None else Image.new("RGB", (size, size))
    ox, oy = origin
    out.paste(img, (ox, oy))
    d = ImageDraw.Draw(out)
    if grid:
        first = lambda o: ((o + GRID - 1) // GRID) * GRID      # noqa: E731
        for gx in range(first(ox), ox + size, GRID):
            d.line([(gx, oy), (gx, oy + size - 1)], fill=(70, 110, 150), width=1)
            d.text((gx + 2, oy + 1), str(gx), fill=(255, 220, 90))
        for gy in range(first(oy), oy + size, GRID):
            d.line([(ox, gy), (ox + size - 1, gy)], fill=(70, 110, 150), width=1)
            d.text((ox + 1, gy + 1), str(gy), fill=(255, 220, 90))
        d.rectangle([ox, oy, ox + size - 1, oy + size - 1], outline=(200, 200, 200))
    return draw_marks(out, view, marks, origin)


def draw_marks(img, view, marks, origin=(0, 0)):
    """Numbered `marks` ([(label, point)]) drawn into a picture of `view` that lies at `origin` of `img`. Returns img."""
    from PIL import ImageDraw
    d = ImageDraw.Draw(img)
    ox, oy = origin
    for label, p in marks:
        x, y = view.pixel(p)
        x, y = ox + float(x), oy + float(y)
        d.ellipse([x - 7, y - 7, x + 7, y + 7], outline=(255, 60, 60), width=2)
        d.line([(x - 11, y), (x + 11, y)], fill=(255, 60, 60))
        d.line([(x, y - 11), (x, y + 11)], fill=(255, 60, 60))
        d.text((x + 9, y - 16), str(label), fill=(90, 255, 120))
    return img


SWAP_FAR = 3.0                  # the eye of the test below stands this far out (the model's radius is 1)
SWAP_GAP = 0.01                 # one side must see the anchors this much better than the other to decide by sight


def eyes_swapped(tris, points):
    """Are eye_l and eye_r the wrong way round? By the naming rule (eye_l is the eye on the picture's left when the
    face looks at you) stage.anchors.front(points) must point OUT of the surface. True: it points in (swap them);
    False: it points out; None: it cannot be told (not a face, or the shape does not say).
    First by sight: from far out along the front each anchor should be the first thing a ray meets; from behind there
    is the rest of the head (or the mask's thickness) in the way. When both sides see them equally well (one open
    sheet of triangles), by the way the triangles at the anchors face."""
    try:
        names, p = _an.clean(points)
    except (_an.AnchorError, TypeError, ValueError, AttributeError):
        return None
    if tuple(names) != tuple(_an.FACE):
        return None
    tris = np.asarray(tris, np.float64).reshape(-1, 3, 3)
    if not len(tris):
        return None
    f = _an.front(p)
    miss, turn = [0.0, 0.0], []
    for q in p:
        for side, way in enumerate((f, -f)):
            got = _an.ray_hit(tris, q + way * SWAP_FAR, -way, index=True)
            if got is None:
                miss[side] += SWAP_FAR
                continue
            miss[side] += float(np.linalg.norm(got[0] - q))
            if side == 0:
                t = tris[got[1]]
                n = np.cross(t[1] - t[0], t[2] - t[0])
                ln = float(np.linalg.norm(n))
                if ln > 1.0e-12:
                    turn.append(float(n @ f) / ln)
    miss = [m / len(p) for m in miss]
    if miss[0] + SWAP_GAP < miss[1]:
        return False
    if miss[1] + SWAP_GAP < miss[0]:
        return True
    if not turn:
        return None
    mean = sum(turn) / len(turn)
    return False if mean > 0.2 else True if mean < -0.2 else None


SWAPPED = "eye_l and eye_r look swapped: eye_l is the eye on the picture's left when the face looks at you"


NEAR_PX = 16                    # a pixel this near the model's picture still means the model (a hand or an agent is that exact)


def pick_near(tris, view, px, py, depth=None):
    """The surface point under pixel (px, py) of `view`, or, when the pixel is just off the model (or its ray slips
    through a hole), under the nearest drawn pixel within NEAR_PX. None when the model is not near. `depth` is
    raster(tris, view)[0] if the caller has it."""
    hit = view.pick(tris, px, py)
    if hit is not None:
        return hit
    if depth is None:
        depth = raster(tris, view)[0]
    ys, xs = np.nonzero(~np.isnan(depth))
    if not len(xs):
        return None
    d2 = (xs + 0.5 - px) ** 2 + (ys + 0.5 - py) ** 2
    for i in np.argsort(d2)[:40]:
        if d2[i] > NEAR_PX ** 2:
            break
        hit = view.pick(tris, xs[i] + 0.5, ys[i] + 0.5)
        if hit is not None:
            return hit
    return None


# ------------------------------------------------------------------ the shape alone
def _box(a, r):
    """A box blur of radius r pixels (edges repeat)."""
    r = int(max(r, 1))
    p = np.pad(a, r, mode="edge")
    c = np.cumsum(np.cumsum(p, 0), 1)
    c = np.pad(c, ((1, 0), (1, 0)))
    n = 2 * r + 1
    h, w = a.shape
    return (c[n:n + h, n:n + w] - c[:h, n:n + w] - c[n:n + h, :w] + c[:h, :w]) / float(n * n)


def mirror_plane(tris, up=(0.0, 1.0, 0.0), cells=28):
    """(normal, point, score 0..1) of the upright plane the model mirrors itself in best: the share of its filled
    cells (a coarse grid) that are filled again after mirroring. Tried every 3 degrees round `up`, and a little to
    either side of the middle of the box."""
    tris = np.asarray(tris, np.float64).reshape(-1, 3, 3)
    pts = tris.mean(1)
    if len(pts) > 40000:
        pts = pts[:: len(pts) // 40000 + 1]
    up = np.asarray(up, np.float64) / np.linalg.norm(up)
    ax = np.cross(up, [1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.cross(up, [0.0, 0.0, 1.0])
    ax /= np.linalg.norm(ax)
    ay = np.cross(up, ax)
    lo, hi = pts.min(0) - 1.0e-6, pts.max(0) + 1.0e-6
    mid = (lo + hi) / 2.0
    ext = float((hi - lo).max())

    def cells_of(p):
        q = np.floor((p - mid) / ext * cells + cells / 2.0).astype(np.int64)
        ok = ((q >= 0) & (q < cells)).all(1)
        q = q[ok]
        return q[:, 0] * cells * cells + q[:, 1] * cells + q[:, 2]

    own = np.zeros(cells ** 3, bool)
    own[cells_of(pts)] = True
    filled = max(int(own.sum()), 1)
    best = (None, None, -1.0)
    for deg in range(0, 180, 3):
        n = math.cos(math.radians(deg)) * ax + math.sin(math.radians(deg)) * ay
        for off in (-0.06, -0.03, 0.0, 0.03, 0.06):
            c = mid + n * off * ext
            m = pts - 2.0 * ((pts - c) @ n)[:, None] * n
            score = float(own[cells_of(m)].sum()) / max(len(m), 1)
            if score > best[2]:
                best = (n, c, score)
    return best


def _face_in(tris, front, up, plane_pt, size=256):
    """Two eyes and a mouth in the view from `front`: (points {name: xyz} or None, strength)."""
    vw = _an.views(front, up, size)["front"]
    depth, _ = raster(tris, vw)
    solid = ~np.isnan(depth)
    if solid.sum() < 200:
        return None, 0.0
    d = np.where(solid, depth, np.nanmin(depth))
    pit = _box(d, size // 9) - _box(d, size // 50)              # > 0 where the surface lies deeper than its surroundings
    inner = _box(solid.astype(float), size // 40) > 0.98        # not at the outline
    pit = np.where(inner, pit, -1.0)
    rows = np.nonzero(solid.any(1))[0]
    cols = np.nonzero(solid.any(0))[0]
    top, bot, wide = int(rows[0]), int(rows[-1]), int(cols[-1] - cols[0])
    high = bot - top
    x0 = int(round(float(vw.pixel(plane_pt)[0])))
    reach = min(x0, size - 1 - x0)
    if reach < 8:
        return None, 0.0
    left = pit[:, x0 - reach:x0][:, ::-1]                        # column j: j + 1 pixels left of the middle line
    right = pit[:, x0 + 1:x0 + 1 + reach]
    both = np.minimum(left, right)                               # a pit on both sides
    y0, y1 = top + int(0.15 * high), top + int(0.62 * high)
    j0, j1 = max(int(0.07 * wide), 3), min(int(0.42 * wide), reach - 1)
    if y1 <= y0 or j1 <= j0:
        return None, 0.0
    band = both[y0:y1, j0:j1]
    iy, ij = np.unravel_index(int(np.argmax(band)), band.shape)
    eye_s = float(band[iy, ij])
    ey, dx = y0 + iy, j0 + ij + 1
    sep = 2 * dx
    m0, m1 = ey + int(0.45 * sep), min(ey + int(2.4 * sep), bot - int(0.04 * high))
    if eye_s <= 0.0 or m1 - m0 < 3:
        return None, 0.0
    half = max(int(0.30 * sep), 2)
    strip = np.array([pit[y, max(x0 - half, 0):x0 + half + 1].mean() for y in range(m0, m1)])
    peak = float(strip.max())
    if peak <= 0.0:
        return None, 0.0
    cand = [i for i in range(len(strip)) if strip[i] >= 0.6 * peak and strip[i] == strip[max(i - 3, 0):i + 4].max()]
    my = m0 + (max(cand) if cand else int(np.argmax(strip)))     # the lowest wide hollow
    mouth_s = float(strip[my - m0])
    picks = dict(eye_l=(x0 - dx, ey), eye_r=(x0 + dx, ey), mouth=(x0, my))
    pts = {}
    for name, (x, y) in picks.items():
        hit = vw.pick(tris, x + 0.5, y + 0.5)
        if hit is None:
            return None, 0.0
        pts[name] = hit
    return pts, eye_s + 0.5 * mouth_s


def auto_find(tris, up=(0.0, 1.0, 0.0)):
    """A face's anchors from the shape alone: dict(points {eye_l, eye_r, mouth: [x, y, z]}, confidence 0..1, notes).
    The model is taken to stand upright (`up`). It finds the mirror plane, looks at the model from both ends of it,
    and takes the side with the stronger pair of mirrored pits (eye sockets, orbits) above a wide hollow on the middle
    line (the mouth; on a skull often the nose opening). Raises AnchorError when it finds no such thing. Confidence is
    low by design when the mirror plane is weak or the pits are shallow: check the result by eye."""
    tris = np.asarray(tris, np.float64).reshape(-1, 3, 3)
    if len(tris) < 20:
        raise _an.AnchorError("the model has too few triangles to look for a face in")
    n, c, sym = mirror_plane(tris, up)
    upv = np.asarray(up, np.float64) / np.linalg.norm(up)
    f = np.cross(n, upv)
    f /= np.linalg.norm(f)
    found = []
    for front in (f, -f):
        pts, strength = _face_in(tris, front, upv, c)
        if pts is not None:
            found.append((strength, pts, front))
    if not found:
        raise _an.AnchorError("no pair of mirrored hollows over a wide one was found: place the anchors by hand")
    found.sort(key=lambda r: -r[0])
    strength, pts, front = found[0]
    rival = found[1][0] if len(found) > 1 else 0.0
    try:
        _an.clean({k: [float(x) for x in v] for k, v in pts.items()})
    except _an.AnchorError as ex:
        raise _an.AnchorError(f"what was found is not usable ({ex}): place the anchors by hand") from None
    depth_part = min(strength / 0.06, 1.0)                       # pits about 3 % of the model's radius deep count as clear
    sure = (strength - rival) / max(strength, 1.0e-9)            # how much better than the back of the head
    conf = round(float(min(max(sym, 0.0), 1.0) * depth_part * (0.5 + 0.5 * sure)), 3)
    notes = [f"mirror plane score {sym:.2f}", f"hollow strength {strength:.3f} (the other side {rival:.3f})"]
    points = {k: [round(float(x), 5) for x in v] for k, v in pts.items()}
    if eyes_swapped(tris, points) is True:                       # found from behind (a mask's hollows show from the back too):
        points = dict(points, eye_l=points["eye_r"], eye_r=points["eye_l"])     # the eyes are named for the outside
        front = -np.asarray(front)
        notes.append("found from behind: the eyes are named for the outside of the surface")
    return dict(points=points, confidence=conf, notes=notes, front=[round(float(x), 4) for x in front])
