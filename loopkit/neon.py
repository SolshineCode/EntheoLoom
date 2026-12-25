"""Neon from a picture: any drawing becomes glass tubes full of light on black.

    lines = trace(rgba)                 the tubes: smooth curves with a colour at every point
    light = draw(lines, size)           (H, W, 3) float32, 0..1, black where nothing is
    Tubes(lines, size).light(running(phase))      the same with light that runs along the tubes, a loop
    rgba  = to_rgba(light)              straight RGBA whose picture over black is that light

Black strokes become lines, along their middle. Large black areas become outlines. The colour is what lies beside the line in the picture; beside grey it is white.
A drawing in light strokes on black works the same way round. A picture without strokes, a photo or flat colours, gives the edges in it.

The tubes are drawn from curves, not from the picture's own pixels: they have the same width everywhere and no steps, at any size."""
import functools
import math
from typing import NamedTuple

import numpy as np

SIDE = 1000.0                  # all lengths below are for a picture whose longer side is this
THICK = 24                     # ink wider than this is an area, not a stroke
TUBE = 2.1                     # half the width of a tube
LEAST = 14                     # shorter lines are dust
GAP = 14                       # two ends that look at each other over less than this are one line that was interrupted
BESIDE = 4 * TUBE              # and a line that runs along another one closer than this, two widths of a tube, is the same line
GLOWS = ((3.2, 0.55), (9.0, 0.42), (26.0, 0.30))      # the glow round a tube: how far, how much
NEUTRAL = (1.0, 0.93, 0.84)    # a tube with no colour beside it: warm white
WORK = 1600                    # the picture is looked at at most this large; the lines can be drawn at any size


class Line(NamedTuple):
    at: object                 # (points, 2) x, y, as shares of the picture's longer side
    colour: object             # (points, 3) 0..1, the strongest of the three 1
    closed: bool


def _ell(d):
    import cv2
    d = max(int(round(d)), 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d | 1, d | 1))


def _thin(mask):
    """The middle line of every stroke, one pixel wide (Zhang and Suen)."""
    a = np.pad(mask.astype(np.uint8), 1)
    while True:
        gone = 0
        for step in (0, 1):
            ys, xs = np.nonzero(a)
            n = [a[ys + dy, xs + dx] for dy, dx in ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))]
            many = sum(x.astype(int) for x in n)
            turns = sum(((n[i] == 0) & (n[(i + 1) % 8] == 1)).astype(int) for i in range(8))
            up, right, down, left = n[0], n[2], n[4], n[6]
            free = (up * right * down == 0) & (right * down * left == 0) if step == 0 else (up * right * left == 0) & (up * down * left == 0)
            off = (many >= 2) & (many <= 6) & (turns == 1) & free
            a[ys[off], xs[off]] = 0
            gone += int(off.sum())
        if not gone:
            return a[1:-1, 1:-1] > 0


_ROUND = ((-1, 0), (0, 1), (1, 0), (0, -1), (-1, 1), (1, 1), (1, -1), (-1, -1))


def _paths(skel):
    """The curves a one-pixel-wide drawing is made of: [(points as (x, y), closed)], cut where lines meet."""
    on = {(int(y), int(x)) for y, x in zip(*np.nonzero(skel))}

    def beside(p):
        y, x = p
        got = [(y + dy, x + dx) for dy, dx in _ROUND[:4] if (y + dy, x + dx) in on]
        for dy, dx in _ROUND[4:]:                                          # a corner counts only where no straight neighbour leads there already
            if (y + dy, x + dx) in on and (y + dy, x) not in on and (y, x + dx) not in on:
                got.append((y + dy, x + dx))
        return got

    links = {p: beside(p) for p in on}
    knots = [p for p in on if len(links[p]) != 2]
    used, out = set(), []

    def walk(a, b):
        path = [a, b]
        used.add((a, b))
        used.add((b, a))
        while len(links[path[-1]]) == 2 and path[-1] != a:
            nxt = [q for q in links[path[-1]] if q != path[-2]]
            if not nxt or (path[-1], nxt[0]) in used:
                break
            used.add((path[-1], nxt[0]))
            used.add((nxt[0], path[-1]))
            path.append(nxt[0])
        return path

    for k in sorted(knots):
        for q in links[k]:
            if (k, q) not in used:
                p = walk(k, q)
                out.append((p, p[0] == p[-1] and len(p) > 8, len(links[p[0]]) == 1, len(links[p[-1]]) == 1))
    for p in sorted(on):                                                   # rings that meet nothing
        if len(links[p]) == 2 and all((p, q) not in used for q in links[p]):
            w = walk(p, links[p][0])
            out.append((w, w[0] == w[-1], False, False))
    return [(np.array([(x, y) for y, x in p], float), c, a, b) for p, c, a, b in out]


def _joined(paths, reach):
    """Two curves that go on into each other where lines meet become one, so that a tube does not break at every crossing."""
    paths = [list(p[:2]) for p in paths]
    way = lambda p, e: (lambda d: d / max(math.hypot(*d), 1e-9))((p[0] - p[min(reach, len(p) - 1)]) if e == 0 else (p[-1] - p[-1 - min(reach, len(p) - 1)]))
    ends = {}
    for i, (p, closed) in enumerate(paths):
        if not closed:
            for e in (0, 1):
                ends.setdefault(tuple(p[-e].round().astype(int)), []).append((i, e, way(p, e)))
    pairs = []
    for place in ends.values():
        for a in range(len(place)):
            for b in range(a + 1, len(place)):
                (i, e, u), (j, f, v) = place[a], place[b]
                if i != j:
                    pairs.append((float(u @ v), i, e, j, f))
    taken, link = set(), {}
    for c, i, e, j, f in sorted(pairs):
        if c < -0.75 and (i, e) not in taken and (j, f) not in taken:
            taken |= {(i, e), (j, f)}
            link[(i, e)], link[(j, f)] = (j, f), (i, e)
    done, out = set(), []
    for i in range(len(paths)):
        if i in done:
            continue
        cur, end, seen = i, 0, {i}                                         # back to the beginning of the chain
        while (cur, end) in link and link[(cur, end)][0] not in seen:
            cur, e = link[(cur, end)]
            end = 1 - e
            seen.add(cur)
        ring = (cur, end) in link and link[(cur, end)][0] in seen and len(seen) > 1
        chain, first = [], cur
        while True:
            done.add(cur)
            p = paths[cur][0]
            chain.append(p if end == 0 else p[::-1])
            nxt = link.get((cur, 1 - end))
            if nxt is None or nxt[0] in done:
                break
            cur, end = nxt
        pts = np.concatenate([chain[0]] + [c[1:] for c in chain[1:]])
        out.append((pts, bool(paths[first][1] if len(chain) == 1 else ring and np.hypot(*(pts[0] - pts[-1])) < 2)))
    return out


def _end(p, e, reach):
    """(the end of a curve, which way it looks there)."""
    a, b = (p[0], p[min(reach, len(p) - 1)]) if e == 0 else (p[-1], p[-1 - min(reach, len(p) - 1)])
    return a, (a - b) / max(math.hypot(*(a - b)), 1e-9)


def _bridged(curves, gap, reach):
    """Ends that nearly meet and look at each other are joined, the nearest first; a curve whose own two ends do so becomes a ring."""
    curves = [list(c) for c in curves]
    while True:
        ends = [(i, e, *_end(p, e, reach)) for i, (p, closed) in enumerate(curves) if not closed for e in (0, 1)]
        best = None
        if ends:
            at, way = np.array([x[2] for x in ends]), np.array([x[3] for x in ends])
            d = np.hypot(*(at[:, None] - at[None]).transpose(2, 0, 1))
            own = np.array([x[0] for x in ends])
            ok = (d < np.where(own[:, None] == own[None], 3 * gap, gap)) & (way @ way.T < -0.35)      # (a ring's own two ends may be farther apart)
            np.fill_diagonal(ok, False)
            for a, b in zip(*np.nonzero(np.triu(ok))):
                i, j = ends[a][0], ends[b][0]
                if i == j and np.hypot(*np.diff(curves[i][0], axis=0).T).sum() < 6 * max(d[a, b], gap):
                    continue
                if best is None or d[a, b] < best[0]:
                    best = d[a, b], i, ends[a][1], j, ends[b][1]
        if best is None:
            return [tuple(c) for c in curves]
        _, i, e, j, g = best
        if i == j:
            curves[i][1] = True
        else:
            p, q = curves[i][0], curves[j][0]
            curves[i][0] = np.concatenate([p if e == 1 else p[::-1], q if g == 0 else q[::-1]])
            del curves[j]


def _around(edges, unit):
    """The outlines of the things that the edges enclose, always closed: whatever the picture's border cannot reach without crossing an edge."""
    import cv2
    h, w = edges.shape
    r = max(int(3 * unit), 1)
    wall = cv2.dilate(np.pad(edges.astype(np.uint8), r + 2), _ell(2 * r + 1))      # small breaks in an edge are closed
    out = 1 - wall
    seen = out.copy()
    cv2.floodFill(seen, None, (0, 0), 2)
    inside = cv2.erode((seen != 2).astype(np.uint8), _ell(2 * r + 1))
    inside = cv2.morphologyEx(inside, cv2.MORPH_OPEN, _ell(9 * unit))              # a line that hangs on it is no part of it
    got, _ = cv2.findContours(inside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return [(c[:, 0].astype(float) - (r + 2), True) for c in got if cv2.contourArea(c) > 0.004 * w * h]


def _once(curves, size, near, least, before=()):
    """A line that runs along another, longer one closer than `near` is taken out there; what is left of it ends on the other one. before: curves that come before all
    others, however long those are: nothing is taken out of them."""
    import cv2
    w, h = size
    long_ = lambda p: float(np.hypot(*np.diff(p, axis=0).T).sum())
    turn = np.zeros((h, w, 2), np.float32)                                 # which way the lines that are there already run: twice the angle, so that both ways are the same
    out = []
    for number, (p, closed) in enumerate([*before, *sorted(curves, key=lambda c: -long_(c[0]))]):
        p = _even(p, closed)
        n = len(p)
        q = np.roll(p, -3, 0) - np.roll(p, 3, 0) if closed else np.gradient(p, axis=0)
        k = 2 * np.arctan2(q[:, 1], q[:, 0])
        k = np.stack([np.cos(k), np.sin(k)], 1)
        x, y = np.clip(p.round().astype(int), 0, (w - 1, h - 1)).T
        twice = (turn[y, x] * k).sum(1) > 0.55
        if number < len(before) or not twice.any():
            kept = [(p, closed)]
        else:
            if closed:
                first = int(np.argmax(twice))
                p, twice = np.roll(p, -first, 0), np.roll(twice, -first)
            free, kept = np.concatenate([[False], ~twice, [False]]), []
            for a, b in zip(np.flatnonzero(~free[:-1] & free[1:]), np.flatnonzero(free[:-1] & ~free[1:])):
                c = p[a:b]
                if long_(c) <= least:
                    continue
                there = np.concatenate([q for q, _ in out])                 # it runs into the line that goes on, and does not stop short of it
                for e, cut in ((0, a > 0 or closed), (-1, b < n or closed)):
                    if cut:
                        d = np.hypot(*(there - c[e]).T)
                        if d.min() < 2.5 * near:
                            k = min(int(3 * near), len(c) - 1)            # gently, over a stretch of it
                            pull = np.linspace(1, 0, k + 1)[:, None] ** 2 * (there[d.argmin()] - c[e])
                            c = c.copy()
                            if e == 0:
                                c[:k + 1] += pull
                            else:
                                c[-k - 1:] += pull[::-1]
                kept.append((_even(c, False), False))
        for c, ring in kept:
            for i in range(0, len(c), 5):
                a, b = c[i], c[min(i + 5, len(c) - 1)] if not ring else c[(i + 5) % len(c)]
                v = 2 * math.atan2(b[1] - a[1], b[0] - a[0])
                cv2.line(turn, tuple(int(t) for t in a.round()), tuple(int(t) for t in b.round()), (math.cos(v), math.sin(v)), max(int(round(2 * near)), 1))
            out.append((c, ring))
    return out


def _even(p, closed, step=1.0):
    """The same curve with points at equal distances."""
    q = np.concatenate([p, p[:1]]) if closed and np.hypot(*(p[0] - p[-1])) > 1e-9 else p
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
    n = max(int(round(s[-1] / step)), 2)
    t = np.linspace(0, s[-1], n + 1)
    out = np.stack([np.interp(t, s, q[:, k]) for k in range(q.shape[1])], 1)
    return out[:-1] if closed else out


def _smooth(p, closed, much):
    """The curve without the picture's pixel steps: a soft mean along it. Its ends stay."""
    r = min(int(3 * much), (len(p) - 1) // 2 if not closed else len(p) - 1)
    if r < 1:
        return p
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / much) ** 2)
    w /= w.sum()
    if closed:
        q = np.concatenate([p[-r:], p, p[:r]])
    else:                                                                 # carried on past its ends, turned round them
        q = np.concatenate([2 * p[0] - p[r:0:-1], p, 2 * p[-1] - p[-2:-r - 2:-1]])
    return np.stack([np.convolve(q[:, k], w, "valid") for k in range(p.shape[1])], 1)


def _ink(L, solid, unit):
    """(what is ink, whether it is dark): strokes and black areas, or light strokes on a black ground."""
    import cv2
    k = _ell(THICK * unit * 1.6)
    ground = np.where(solid, L, 1.0).astype(np.float32)
    dark = (cv2.morphologyEx(ground, cv2.MORPH_CLOSE, k) - ground)
    ground2 = np.where(solid, L, 0.0).astype(np.float32)
    light = (ground2 - cv2.morphologyEx(ground2, cv2.MORPH_OPEN, k))
    seen = max(int(solid.sum()), 1)
    black = float(((L < 0.3) & solid).sum()) / seen
    if black > 0.55 and float((light > 0.3).sum()) > 0.6 * float((dark > 0.3).sum()):
        return (light > 0.3) & solid, False
    return solid & ((L < 0.22) | ((dark > 0.28) & (L < 0.55))), True


def _beside(rgb, known, unit):
    """At every spot the colour of what is near it and not ink, the nearest most; and how colourful that is."""
    import cv2
    sat = rgb.max(2) - rgb.min(2)
    w = known * (0.04 + sat)                                               # a colour speaks louder than grey
    num, den = np.zeros_like(rgb), np.zeros(rgb.shape[:2], np.float32)
    for s in (4, 9, 22):
        s_ = s * unit
        much = (4 / s) ** 2.5
        num += much * cv2.GaussianBlur(rgb * w[..., None], (0, 0), s_)
        den += much * cv2.GaussianBlur(w, (0, 0), s_)
    c = num / np.maximum(den, 1e-6)[..., None]
    top = np.maximum(c.max(2, keepdims=True), 1e-4)
    c = c / top
    low = c.min(2, keepdims=True)
    colourful = np.clip((1 - low - 0.10) / 0.22, 0, 1)
    pure = c - 0.72 * low
    pure = pure / np.maximum(pure.max(2, keepdims=True), 1e-4)
    return np.where(den[..., None] > 1e-5, pure * colourful + np.array(NEUTRAL, np.float32) * (1 - colourful), np.array(NEUTRAL, np.float32)).astype(np.float32)


def _edges(rgb, solid, unit, high=None):
    """Where the colours change, as lines one pixel wide: for flat colours without a stroke round them, and for a picture without any."""
    import cv2
    a = (rgb * solid[..., None] * 255).astype(np.uint8)
    a = cv2.GaussianBlur(cv2.bilateralFilter(a, 7, 45, 7), (0, 0), 1.6 * unit)
    got = np.zeros(a.shape[:2], np.uint8)
    for ch in cv2.split(cv2.cvtColor(a, cv2.COLOR_RGB2LAB)):
        gx, gy = cv2.Sobel(ch, cv2.CV_32F, 1, 0), cv2.Sobel(ch, cv2.CV_32F, 0, 1)
        g = np.hypot(gx, gy)
        top = high or max(float(np.percentile(g, 96)), 24.0)
        got |= cv2.Canny(gx.astype(np.int16), gy.astype(np.int16), 0.4 * top, top, L2gradient=True)
    got = cv2.morphologyEx(got, cv2.MORPH_CLOSE, _ell(5 * unit))           # the same edge, found in two of the three, is one
    return _thin(got > 0)


def trace(rgba, colour=None):
    """[Line]: the tubes in a picture (H, W, 3 or 4, uint8). colour: (r, g, b) 0..1 for all, instead of the picture's own. ValueError when there is nothing in it."""
    import cv2
    a = np.asarray(rgba)
    if a.ndim != 3 or a.shape[2] not in (3, 4) or a.dtype != np.uint8 or min(a.shape[:2]) < 8:
        raise ValueError("this is no picture")
    longer = max(a.shape[:2])
    f = min(1.0, WORK / longer)
    f = max(f, min(700 / longer, 4.0))                                     # a tiny picture is looked at larger
    a = a.astype(np.float32) / 255
    al = a[..., 3] if a.shape[2] == 4 else np.ones(a.shape[:2], np.float32)
    rgb = a[..., :3] * al[..., None]
    if f != 1.0:
        size = (max(int(round(a.shape[1] * f)), 8), max(int(round(a.shape[0] * f)), 8))
        how = cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC
        rgb, al = cv2.resize(rgb, size, interpolation=how), np.clip(cv2.resize(al, size, interpolation=how), 0, 1)
    rgb = np.clip(rgb / np.maximum(al, 1e-3)[..., None], 0, 1).astype(np.float32)
    solid = al > 0.5
    unit, longer = max(rgb.shape[:2]) / SIDE, max(rgb.shape[:2])
    L = rgb @ np.array([0.30, 0.59, 0.11], np.float32)
    L = np.maximum(L, 0.85 * rgb.max(2) * (rgb.max(2) > 0.45))             # a full blue or red is a colour, no ink
    L = cv2.GaussianBlur(L, (0, 0), 0.8 * unit)
    ink, dark = _ink(L, solid, unit)
    ink = ink.astype(np.uint8)
    curves = []
    blob = cv2.morphologyEx(np.pad(ink, 40), cv2.MORPH_OPEN, _ell(THICK * unit))[40:-40, 40:-40] if dark else np.zeros_like(ink)
    n, lab, st, _ = cv2.connectedComponentsWithStats(blob)
    for i in range(1, n):                                                  # a bit of a fat crossing is no area
        if st[i, cv2.CC_STAT_AREA] < 2.2 * (THICK * unit) ** 2:
            blob[lab == i] = 0
    grown = cv2.morphologyEx(cv2.dilate(blob, _ell(7 * unit)) & ink, cv2.MORPH_OPEN, _ell(0.6 * THICK * unit))      # its corners, but not the strokes that touch it
    strokes = ink & (1 - cv2.dilate(grown, _ell(3 * unit)))
    skel = _thin(cv2.morphologyEx(strokes, cv2.MORPH_CLOSE, _ell(2 * unit)) > 0)
    paths = _paths(skel)
    paths = [p for p in paths if not ((p[2] != p[3]) and len(p[0]) < 0.6 * THICK * unit)]      # short hairs that thinning leaves at a stroke's side
    curves += _joined(paths, max(int(9 * unit), 3))
    shapes, _ = cv2.findContours(np.pad(grown, 1), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    h, w = ink.shape
    for c in shapes:
        c = c[:, 0].astype(float) - 1
        border = (c[:, 0] <= 1) | (c[:, 1] <= 1) | (c[:, 0] >= w - 2) | (c[:, 1] >= h - 2)      # the picture's own frame is no line
        if not border.any():
            curves.append((c, True))
        elif not border.all():
            c, border = np.roll(c, -int(np.argmax(border)), 0), np.roll(border, -int(np.argmax(border)))
            cut = np.flatnonzero(np.diff(np.concatenate([[1], border.astype(int), [1]])))
            curves += [(c[i:j], False) for i, j in zip(cut[::2], cut[1::2]) if j - i > 2]
    long_ = lambda c: float(np.hypot(*np.diff(c[0], axis=0).T).sum())
    curves = _once(_bridged(curves, GAP * unit, max(int(6 * unit), 3)), (w, h), BESIDE * unit, 3 * LEAST * unit)
    curves = [c for c in curves if long_(c) >= LEAST * unit]
    known = (solid & (cv2.dilate(ink, _ell(3 * unit)) == 0)).astype(np.float32)
    bare = sum(map(long_, curves)) < 0.35 * longer                         # no drawing: a photo or flat colours
    rims = []
    if dark:
        found = _edges(rgb, solid, unit, None if bare else 70.0 / unit)
        if not bare:                                                       # beside a stroke it is the stroke's own side
            found &= cv2.dilate(ink, _ell(11 * unit)) == 0
        lines = _bridged(_joined(_paths(found), max(int(9 * unit), 3)), GAP * unit, max(int(6 * unit), 3))
        near = (1.7 if bare else 1.0) * BESIDE * unit                      # (a vein in a photo has two edges, and is one line)
        rims = [c for c in _once(lines, (w, h), near, 3 * LEAST * unit, _around(found, unit) if bare else ()) if long_(c) >= (0.04 if bare else 0.06) * longer]
    if not curves and not rims:
        raise ValueError("there are no lines or edges in this picture")
    field = _beside(rgb, known, unit) if dark else _beside(rgb, ink.astype(np.float32), unit)
    out = []
    look = lambda f, p: np.stack([cv2.remap(f[..., k], p[:, 0].astype(np.float32), p[:, 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1) for k in range(3)], 1).astype(float)
    flat = cv2.GaussianBlur(rgb, (0, 0), 2 * unit) if rims else None
    some = rgb[known > 0][::max(int(known.sum()) // 6000, 1)] if rims else None
    common = lambda q: float((np.abs(some - np.median(q, 0)).max(1) < 0.12).mean())      # how much of the picture has this colour
    for i, (p, closed) in enumerate(curves + rims):
        p = _smooth(_even(p, closed), closed, 3.2 * unit)
        if colour is not None:
            c = np.broadcast_to(np.asarray(colour, float) / max(max(colour), 1e-6), (len(p), 3)).copy()
        else:
            if i < len(curves):
                c = look(field, p)
            else:                                                          # between two flat colours: the rarer one, for that is the thing and not its ground
                d = np.gradient(p, axis=0)
                n = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(np.hypot(*d.T), 1e-6)[:, None] * 7 * unit
                a, b = look(flat, p + n), look(flat, p - n)
                c, o = (a, b) if common(a) <= common(b) else (b, a)
                sat = lambda q: q.max(1) - q.min(1)
                grey = np.clip((0.16 - sat(c)) / 0.08, 0, 1) * np.clip((sat(o) - 0.16) / 0.08, 0, 1)      # but never the grey one where a colour is beside it
                c = c + grey[:, None] * (o - c)
                top = np.maximum(c.max(1, keepdims=True), 1e-3)
                c = c / top - 0.72 * (c / top).min(1, keepdims=True) if float(np.median(1 - (c / top).min(1))) > 0.2 else np.broadcast_to(np.array(NEUTRAL), c.shape)
            c = np.clip(_smooth(c.astype(float), closed, 7 * unit), 0, None)
            c /= np.maximum(c.max(1, keepdims=True), 1e-6)
        out.append(Line((p + 0.5) / longer, c, closed))
    return out


class Tubes:
    """The tubes at one size. Where they lie is worked out once, `light` is quick after that: for light that moves."""

    def __init__(self, lines, size, tube=1.0):
        w, h = self.size = size
        self.unit = unit = max(w, h) / SIDE
        half = max(TUBE * unit * tube, 0.75)
        reach = int(math.ceil(half + 2))
        dy, dx = (a.ravel() for a in np.mgrid[-reach:reach + 1, -reach:reach + 1])
        self.lines, spots, points, body, round_, count = lines, [], [], [], [], 0
        for line in lines:
            p = np.asarray(line.at) * max(w, h)
            n = len(p)
            if line.closed:
                p = np.concatenate([p, p[:1]])
            a, d = p[:-1], np.diff(p, axis=0)
            ln = np.maximum((d * d).sum(1), 1e-12)
            base = np.floor(0.5 * (p[:-1] + p[1:])).astype(int)
            at, far, who = [], [], []
            for oy, ox in zip(dy, dx):
                X, Y = base[:, 0] + ox, base[:, 1] + oy
                qx, qy = X + 0.5 - a[:, 0], Y + 0.5 - a[:, 1]
                t = np.clip((qx * d[:, 0] + qy * d[:, 1]) / ln, 0, 1)
                r = np.hypot(qx - t * d[:, 0], qy - t * d[:, 1])
                ok = np.flatnonzero((X >= 0) & (X < w) & (Y >= 0) & (Y < h) & (r < half + 0.5))
                at.append(Y[ok] * w + X[ok])
                far.append(r[ok])
                who.append((ok + (t[ok] > 0.5)) % n)
            at, far, who = map(np.concatenate, (at, far, who))
            order = np.lexsort((far, at))                                  # of all the places of this tube near a pixel the nearest
            at, far, who = at[order], far[order], who[order]
            first = np.ones(len(at), bool)
            first[1:] = at[1:] != at[:-1]
            at, far, who = at[first], far[first], who[first]
            spots.append(at)
            points.append(who + count)
            body.append(np.clip(half + 0.5 - far, 0, 1))
            round_.append(np.sqrt(np.clip(1 - (np.minimum(far, half) / (half + 0.35)) ** 2, 0, 1)))      # a tube is brightest along its middle
            count += n
        self.at, self.point = np.concatenate(spots), np.concatenate(points)
        r = np.concatenate(round_)
        self.much, self.hot = (np.concatenate(body) * (0.35 + 0.65 * r)).astype(np.float32), (0.80 * r ** 4).astype(np.float32)
        self.colour = np.concatenate([np.asarray(l.colour, np.float32) for l in lines])
        self.order = np.argsort(self.at, kind="stable")                    # tubes that cross: the brighter one is seen
        s = self.at[self.order]
        self.first = np.flatnonzero(np.concatenate([[True], s[1:] != s[:-1]])) if len(s) else np.zeros(0, int)
        self.places = s[self.first]

    def _spread(self, v):
        out = np.zeros((self.size[0] * self.size[1], 3), np.float32)
        if len(self.places):
            out[self.places] = np.maximum.reduceat(v[self.order], self.first, axis=0)
        return out.reshape(self.size[1], self.size[0], 3)

    def light(self, bright=None, glow=1.0):
        """(H, W, 3) float32 in 0..1. bright(line's number, line) -> how strongly each of its points shines, 0..1."""
        import cv2
        (w, h), unit = self.size, self.unit
        c = self.colour
        if bright is not None:
            c = c * np.concatenate([np.asarray(bright(i, l), np.float32) for i, l in enumerate(self.lines)])[:, None]
        tint = c[self.point]
        hot = (self.hot * tint.max(1))[:, None]
        sent = self._spread(self.much[:, None] * tint)                     # the pure colour it sends out; the glass itself is lighter
        out = self._spread(self.much[:, None] * (tint * (1 - self.hot[:, None]) + hot)) * 0.92
        pad = int(3.2 * GLOWS[-1][0] * unit) + 1
        for s, much in GLOWS:                                               # each wider and fainter
            s_ = s * unit
            k = max(int(s_ / 3), 1)                                        # a wide glow is worked out small
            if k == 1:
                g = cv2.GaussianBlur(sent, (0, 0), s_, borderType=cv2.BORDER_CONSTANT)
            else:
                big = cv2.copyMakeBorder(sent, 0, (-h) % k + pad // k * k, 0, (-w) % k + pad // k * k, cv2.BORDER_CONSTANT)
                small = cv2.resize(big, (big.shape[1] // k, big.shape[0] // k), interpolation=cv2.INTER_AREA)
                g = cv2.resize(cv2.GaussianBlur(small, (0, 0), s_ / k, borderType=cv2.BORDER_CONSTANT), (big.shape[1], big.shape[0]), interpolation=cv2.INTER_LINEAR)[:h, :w]
            out = cv2.scaleAdd(g, much * glow * (s / 3.2) ** 0.75, out)
        top = cv2.max(cv2.max(out[..., 0], out[..., 1]), out[..., 2])
        k = np.clip((top - 0.004) / 0.012, 0, 1)                           # the ground stays black
        high = top > 0.8                                                   # and strong light bends off and keeps its colour
        k[high] = (0.8 + 0.2 * (1 - np.exp(-(top[high] - 0.8) / 0.2))) / top[high]
        out = cv2.multiply(out, cv2.merge([k, k, k]))
        return out


def draw(lines, size, bright=None, tube=1.0, glow=1.0):
    """The light of all the tubes once. size: (width, height); the rest as in Tubes."""
    return Tubes(lines, size, tube).light(bright, glow)


def running(phase, calm=0.42):
    """`bright` for light that runs along the tubes; phase 0..1 is one loop, and 1 is 0 again."""
    def bright(i, line):
        n = len(line.at)
        p = np.concatenate([line.at, line.at[:1]]) if line.closed else line.at
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        waves = max(int(round(s[-1] / 0.55)), 1)                           # whole waves, so that a ring has no seam
        x = waves * s[:n] / max(s[-1], 1e-9) - phase + 0.618 * i
        return calm + (1 - calm) * (0.5 + 0.5 * np.cos(2 * np.pi * x)) ** 2
    return bright


def to_rgba(light, seed=0):
    """Straight RGBA, uint8: over black it is that light, over a picture it lies on it like light. With a little noise in place of bands."""
    import cv2
    light = np.asarray(light, np.float32)
    h, w = light.shape[:2]
    top = cv2.min(cv2.max(cv2.max(light[..., 0], light[..., 1]), light[..., 2]), 1.0)
    al = cv2.multiply(np.floor(cv2.scaleAdd(top, 255.0, _grain(h, w, seed))), (top > 0).astype(np.float32))
    al = al.astype(np.uint8)
    much = cv2.max(top, 1e-6)
    col = cv2.divide(light, cv2.merge([much] * 3), scale=255.0, dtype=cv2.CV_8U)
    out = np.empty((h, w, 4), np.uint8)
    out[..., :3], out[..., 3] = col, al
    out[al == 0] = 0
    return out


@functools.lru_cache(maxsize=2)
def _grain(h, w, seed):
    """Noise just below one step of brightness, the same in every frame."""
    return (np.random.default_rng(seed).random((h, w)) * 0.9999).astype(np.float32)


MODES = ("still", "run")
RUN_SIDE = 1440                # a moving one is at most this large: all its frames are played from the disk; and a small picture is drawn this large


def parse_mode(v):
    """None (off), "still" or "run"."""
    if v is None or v is False or v in ("", "off"):
        return None
    if v not in MODES:
        raise ValueError(f"neon must be one of {', '.join(MODES)}, got {v!r}")
    return v


def _size(rgba, side):
    """(width, height) to draw at: the picture's own, or larger for a small one, for curves lose nothing by it."""
    h, w = rgba.shape[:2]
    f = max(min(RUN_SIDE, side or RUN_SIDE) / max(w, h), 1.0) if side else 1.0
    return max(int(round(w * f)), 1), max(int(round(h * f)), 1)


def frames(rgba, count, side=None):
    """The picture as neon, `count` frames of a loop in which light runs along the tubes: straight RGBA, one at a time."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    tubes = Tubes(trace(rgba), _size(rgba, side))
    one = lambda k: to_rgba(tubes.light(running(k / count)))
    with ThreadPoolExecutor(4) as pool:                                     # several frames at once, given out in their order, and never many ahead
        ahead = deque()
        for k in range(count):
            ahead.append(pool.submit(one, k))
            if len(ahead) >= 6:
                yield ahead.popleft().result()
        while ahead:
            yield ahead.popleft().result()


def neonize(rgba, colour=None, side=None):
    """A picture (straight RGBA or RGB, uint8) as neon: straight RGBA of the same size. side: a small one is drawn larger, up to this."""
    return to_rgba(draw(trace(rgba, colour), _size(rgba, side)))
