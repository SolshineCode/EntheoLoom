"""Curved surfaces: a grid of points that bends a mapping surface, for domes, columns and curved walls. No GL.

A surface without a grid is what it always was: a quad pinned by its four corners. With one it carries

    "warp": {"on": bool, "cols": 1..16, "rows": 1..16, "curve": "smooth" | "straight",
             "shape": {"kind", "amount"} | null, "pts": [[u, v] x (cols + 1) * (rows + 1)]}      row by row, TL first

RELATIVE TO THE CORNERS. `pts` are places in the surface's own 0..1 square, u right and v down; the corners' homography H
puts them on the projector. So the flat grid is u = i / cols, v = j / rows; a moved corner carries the whole curve with
it; and a flat grid shows exactly the picture the four corners alone show. The grid's own corners always are (0, 0),
(1, 0), (0, 1), (1, 1): moving one of them moves the surface's corner. `on: false` keeps the grid for later and draws the
plain quad.

THE CURVE. Picture position (s, t) lands on S(s, t), a tensor product of one-dimensional curves through the points:
Catmull-Rom ("smooth": no kink at a grid line; the missing neighbour beyond each end is the quadratic continuation, so
three points in an arc give a true parabola) or straight lines ("straight": every cell is bilinear). Both leave a flat
grid flat and pass through every point.

FOLDS. A grid may be pulled over itself. It is then still drawn (stage.mapping.warp_render: each projector pixel shows
one place of the picture, nothing is drawn twice, and what is outside the outline stays black); `folded` lists the cells
so the editor can mark them. Refused are only a corner move that folds the quad, and moves that would take a point out of
the overscan or behind the quad's horizon.

numpy is imported inside the functions that need it, so that reading and checking a mapping file does not.
"""
import functools
import math

MAX_CELLS = 16
MAX_WARPED = 16                    # curved surfaces per output: each keeps a lookup picture of its box on the GPU
MAX_UNIT = 1000.0                  # points further than this many surface sizes away are not a grid
W_MIN = 0.02                       # the homography's divisor: at or under this a point is at the quad's horizon
MESH = 96                          # drawn segments across a surface (at least)
CURVES = ("smooth", "straight")
MODES = ("corners", "grid")
SYMS = ("none", "lr", "tb", "both")
SHAPES = ("flat", "column", "dome", "arch", "wave")
SHAPE_MIN = dict(flat=(1, 1), column=(6, 2), dome=(4, 4), arch=(6, 2), wave=(8, 2))    # cells a shape needs to look like itself
DEFAULT_CELLS = 4
UNIT = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))                                # TL, TR, BR, BL
OPS = ("warp", "warp_points", "warp_nudge", "warp_reset", "warp_shape")


class Points(tuple):
    """Grid points, ((u, v), ...). Never changed in place, so a copy of a surface (each undo step takes several) shares
    them instead of copying up to 289 pairs."""

    def __deepcopy__(self, memo):
        return self


def _surfaces():
    from . import surfaces                                 # surfaces imports this module
    return surfaces


def active(s):
    """The surface is drawn through its grid."""
    w = s.get("warp")
    return bool(w and w["on"])


def index(w, i, j):
    return j * (w["cols"] + 1) + i


def corner_of(w, i, j):
    """0..3 (TL, TR, BR, BL) when grid point (i, j) is a corner of the surface, else None."""
    if i not in (0, w["cols"]) or j not in (0, w["rows"]):
        return None
    return {(0, 0): 0, (1, 0): 1, (1, 1): 2, (0, 1): 3}[(int(i > 0), int(j > 0))]


def flat(cols, rows):
    return Points((i / cols, j / rows) for j in range(rows + 1) for i in range(cols + 1))


def new(cols=DEFAULT_CELLS, rows=DEFAULT_CELLS, curve="smooth"):
    return dict(on=True, cols=cols, rows=rows, curve=curve, shape=None, pts=flat(cols, rows))


# ---------------------------------------------------------------------------------------------- the curve

@functools.lru_cache(maxsize=256)
def _basis(n, params, curve):
    import numpy as np
    x = np.asarray(params, float) * n
    k = np.clip(np.floor(x).astype(int), 0, n - 1)
    t = x - k
    r = np.arange(len(x))
    if curve == "straight" or n == 1:
        B = np.zeros((len(x), n + 1))
        B[r, k] = 1.0 - t
        B[r, k + 1] = t
        return B
    ext = np.zeros((len(x), n + 3))                        # columns -1 .. n + 1
    ext[r, k] = 0.5 * (-t ** 3 + 2 * t ** 2 - t)
    ext[r, k + 1] = 0.5 * (3 * t ** 3 - 5 * t ** 2 + 2)
    ext[r, k + 2] = 0.5 * (-3 * t ** 3 + 4 * t ** 2 + t)
    ext[r, k + 3] = 0.5 * (t ** 3 - t ** 2)
    B = ext[:, 1:-1].copy()
    for col, a, b, c in ((ext[:, 0], 0, 1, 2), (ext[:, -1], n, n - 1, n - 2)):      # the point beyond: 3 P0 - 3 P1 + P2
        B[:, a] += 3 * col
        B[:, b] -= 3 * col
        B[:, c] += col
    return B


def basis(n, params, curve):
    """Weights of the n + 1 points of a line at each parameter 0..1: shape (len(params), n + 1)."""
    return _basis(int(n), tuple(float(p) for p in params), curve)


def _array(w):
    import numpy as np
    return np.array(w["pts"], float).reshape(w["rows"] + 1, w["cols"] + 1, 2)


def surface_at(w, s, t):
    """S at the grid of parameters t x s: shape (len(t), len(s), 2), in the surface's square."""
    import numpy as np
    across = np.einsum("jkc,bk->jbc", _array(w), basis(w["cols"], s, w["curve"]))
    return np.einsum("aj,jbc->abc", basis(w["rows"], t, w["curve"]), across)


def dense(w, n):
    import numpy as np
    t = np.linspace(0.0, 1.0, n)
    return surface_at(w, t, t)


@functools.lru_cache(maxsize=64)
def _refit(old, new_n, curve):
    """Matrix that takes the old line of points to new_n + 1 new ones whose curve is nearest the old curve (least
    squares over the line, both ends kept)."""
    import numpy as np
    t = np.linspace(0.0, 1.0, 16 * max(old, new_n) + 1)
    D, A = basis(old, t, curve), basis(new_n, t, curve)
    R = np.zeros((new_n + 1, old + 1))
    R[0, 0] = R[-1, -1] = 1.0
    if new_n > 1:
        R[1:-1] = np.linalg.pinv(A[:, 1:-1]) @ (D - A[:, :1] @ R[:1] - A[:, -1:] @ R[-1:])
    return R


def _points(a):
    """Rounded, with the corners exactly where they belong."""
    rows, cols = a.shape[0] - 1, a.shape[1] - 1
    out = [(round(float(u), 9) + 0.0, round(float(v), 9) + 0.0) for u, v in a.reshape(-1, 2)]
    for i, j in ((0, 0), (cols, 0), (0, rows), (cols, rows)):
        out[j * (cols + 1) + i] = (float(i > 0), float(j > 0))
    return Points(out)


def resample(w, cols, rows):
    """The same shape on another density."""
    import numpy as np
    if (cols, rows) == (w["cols"], w["rows"]):
        return w
    a = _array(w)
    if cols != w["cols"]:
        a = np.einsum("ik,jkc->jic", _refit(w["cols"], cols, w["curve"]), a)
    if rows != w["rows"]:
        a = np.einsum("jk,kic->jic", _refit(w["rows"], rows, w["curve"]), a)
    return dict(w, cols=cols, rows=rows, pts=_points(a))


# ---------------------------------------------------------------------------------------------- starting shapes

def shape_at(kind, amount, s, t):
    """Where a starting shape puts the point of the flat grid (s, t). `amount` -1..1, 0 is flat, the corners never move."""
    x, y = 2.0 * s - 1.0, 2.0 * t - 1.0
    if kind == "column":
        # a picture wrapped evenly round a pillar, seen from the front and from above or below: columns of the picture
        # crowd together toward the sides, and both edges sag (amount > 0) or rise (amount < 0) the same way
        phi = math.radians(70.0) * abs(amount)
        if phi < 1e-6:
            return s, t
        c = math.cos(phi)
        return 0.5 + 0.5 * math.sin(phi * x) / math.sin(phi), t + 0.2 * amount * (math.cos(phi * x) - c) / (1.0 - c)
    if kind == "dome":                                     # every edge bulges out (amount < 0: in), the middle grows
        return s + 0.15 * amount * x * (1.0 - y * y), t + 0.15 * amount * y * (1.0 - x * x)
    if kind == "arch":                                     # the top edge rises to an arch, the bottom stays straight
        return s, t - 0.35 * amount * (1.0 - x * x) * (1.0 - t)
    if kind == "wave":                                     # a flag: one full wave across
        return s, t + 0.12 * amount * math.sin(2.0 * math.pi * s)
    return s, t


def shaped(w, kind, amount):
    """`w` (or None) bent into a starting shape. The grid gets finer when the shape needs it, never coarser."""
    import numpy as np
    w = w or new()
    lo = SHAPE_MIN[kind]
    cols, rows = max(w["cols"], lo[0]), max(w["rows"], lo[1])
    pts = [[shape_at(kind, amount, i / cols, j / rows) for i in range(cols + 1)] for j in range(rows + 1)]
    return dict(w, on=True, cols=cols, rows=rows, pts=_points(np.array(pts)), shape=dict(kind=kind, amount=amount))


# ---------------------------------------------------------------------------------------------- folds

@functools.lru_cache(maxsize=128)
def _folded(cols, rows, curve, pts):
    import numpy as np
    k = 6
    n, m = cols * k, rows * k
    P = surface_at(dict(cols=cols, rows=rows, curve=curve, pts=pts), np.arange(n + 1) / n, np.arange(m + 1) / m)
    a, b, c, d = P[:-1, :-1], P[:-1, 1:], P[1:, 1:], P[1:, :-1]

    def area(p, q, r):                                     # signed, 1 on a flat grid
        return ((q - p)[..., 0] * (r - p)[..., 1] - (q - p)[..., 1] * (r - p)[..., 0]) * n * m
    lo = np.min([area(a, b, c), area(a, c, d), area(b, c, d), area(a, b, d)], axis=0)
    bad = (lo <= 1e-3).reshape(rows, k, cols, k).any(axis=(1, 3))
    return tuple((int(i), int(j)) for j, i in zip(*bad.nonzero()))


def folded(w):
    """[[col, row], ...] of the cells where the grid folds over itself (or is squeezed flat). Corner moves cannot
    change the answer: a convex quad's homography keeps every orientation."""
    return [list(c) for c in _folded(w["cols"], w["rows"], w["curve"], w["pts"])]


@functools.lru_cache(maxsize=128)
def _crosses(cols, rows, curve, pts):
    import numpy as np
    w = dict(cols=cols, rows=rows, curve=curve, pts=pts)
    a = np.array(_ring(surface_at(w, np.arange(4 * cols + 1) / (4 * cols), np.arange(4 * rows + 1) / (4 * rows))))
    b = np.roll(a, -1, axis=0)
    e = b - a

    def side(p):                                           # [segment, point]
        d = p[None] - a[:, None]
        return e[:, None, 0] * d[..., 1] - e[:, None, 1] * d[..., 0]
    apart = side(a) * side(b) < -1e-18
    return bool((apart & apart.T).any())


def outline_crosses(w):
    """The outline runs across itself. A grid with no folded cell and no crossing outline covers nothing twice."""
    return _crosses(w["cols"], w["rows"], w["curve"], w["pts"])


# ---------------------------------------------------------------------------------------------- on the projector

def _ring(P):
    """The border of an array of points [row, col], clockwise from the top left, no point twice."""
    return [*P[0, :-1], *P[:-1, -1], *P[-1, :0:-1], *P[:0:-1, 0]]


def to_px_matrix(s):
    """The surface's square -> projector pixels (3 x 3, bottom right 1, so the divisor is positive on the quad)."""
    return _surfaces().homography(UNIT, s["corners"])


def _div(H, p):
    return H[2][0] * p[0] + H[2][1] * p[1] + H[2][2]


def point_px(s, i, j):
    """Projector position of grid point (i, j)."""
    w = s["warp"]
    return _surfaces().apply_h(to_px_matrix(s), w["pts"][index(w, i, j)])


def points_px(s):
    """Every grid point on the projector, or None when one lies at or behind the quad's horizon."""
    H, S = to_px_matrix(s), _surfaces()
    out = []
    for p in s["warp"]["pts"]:
        if _div(H, p) <= W_MIN:
            return None
        out.append(S.apply_h(H, p))
    return out


def inside_overscan(s, clamp):
    """Every point is in front of the horizon and within the overscan (`clamp`: the set's own; half a pixel's grace)."""
    pts = points_px(s)
    return pts is not None and all(abs(a - b) <= 0.5 for p in pts for a, b in zip(p, clamp(p)))


def mesh(s, seg=MESH):
    """The drawn mesh of a curved surface: (st, xyw). st [row, col, 2] is the place in the picture, xyw [row, col, 3]
    the homogeneous projector position: linear interpolation of st with this divisor is exact on a flat grid."""
    import numpy as np
    w = s["warp"]
    a = np.linspace(0, 1, w["cols"] * -(-seg // w["cols"]) + 1)
    b = np.linspace(0, 1, w["rows"] * -(-seg // w["rows"]) + 1)
    P = surface_at(w, a, b)
    H = np.array(to_px_matrix(s))
    xyw = np.concatenate([P, np.ones(P.shape[:2] + (1,))], axis=2) @ H.T
    return np.stack(np.meshgrid(a, b), axis=2), xyw


def pick(s, x, y):
    """Which place (s, t) of the picture the surface shows at a projector pixel, or None."""
    import numpy as np
    st, q = mesh(s, 48)
    p = q[..., :2] / np.maximum(q[..., 2:], W_MIN)
    quad = [(p[:-1, :-1], st[:-1, :-1]), (p[:-1, 1:], st[:-1, 1:]), (p[1:, 1:], st[1:, 1:]), (p[1:, :-1], st[1:, :-1])]
    at = np.array((x, y), float)
    for tri in ((0, 1, 2), (0, 2, 3)):
        (a, sa), (b, sb), (c, sc) = (quad[k] for k in tri)
        e, f, g = b - a, c - a, at - a
        det = e[..., 0] * f[..., 1] - e[..., 1] * f[..., 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            m = (g[..., 0] * f[..., 1] - g[..., 1] * f[..., 0]) / det
            n = (e[..., 0] * g[..., 1] - e[..., 1] * g[..., 0]) / det
        hit = np.argwhere((det != 0) & (m >= -1e-9) & (n >= -1e-9) & (m + n <= 1 + 1e-9))
        if len(hit):
            j, i = hit[-1]
            r = sa[j, i] + m[j, i] * (sb - sa)[j, i] + n[j, i] * (sc - sa)[j, i]
            return (float(r[0]), float(r[1]))
    return None


# ---------------------------------------------------------------------------------------------- commands

def clean(raw):
    """A surface's `warp` from untrusted JSON; ValueError when it is not a grid."""
    S = _surfaces()
    if not isinstance(raw, dict):
        raise ValueError("'warp' must be an object")
    cols, rows = S._int(raw.get("cols"), 1, MAX_CELLS, "cols"), S._int(raw.get("rows"), 1, MAX_CELLS, "rows")
    pts = raw.get("pts")
    if not isinstance(pts, (list, tuple)) or len(pts) != (cols + 1) * (rows + 1):
        raise ValueError("'pts' must hold (cols + 1) x (rows + 1) points")
    out = []
    for k, p in enumerate(pts):
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ValueError("a grid point must be [u, v]")
        u, v = (S._num(x, -MAX_UNIT, MAX_UNIT, "pts") for x in p)
        i, j = k % (cols + 1), k // (cols + 1)
        out.append((float(i > 0), float(j > 0)) if i in (0, cols) and j in (0, rows) else (u, v))
    shape = raw.get("shape")
    if shape is not None:
        if not isinstance(shape, dict):
            raise ValueError("'shape' must be an object or null")
        shape = dict(kind=S._choice(shape.get("kind"), SHAPES, "shape"), amount=S._num(shape.get("amount"), -1.0, 1.0, "amount"))
    return dict(on=S._flag(raw.get("on", True), "on"), cols=cols, rows=rows,
                curve=S._choice(raw.get("curve", "smooth"), CURVES, "curve"), shape=shape, pts=Points(out))


def _ij(p, n, what):
    S = _surfaces()
    if not isinstance(p, (list, tuple)) or len(p) != n:
        raise ValueError(f"'{what}' must be a list of [{'column, row, x, y' if n == 4 else 'column, row'}]")
    return [S._int(p[0], 0, MAX_CELLS, "column"), S._int(p[1], 0, MAX_CELLS, "row")]


def _list(v, what):
    if not isinstance(v, (list, tuple)) or not 1 <= len(v) <= (MAX_CELLS + 1) ** 2:
        raise ValueError(f"'{what}' must be a list of grid points")
    return v


def validate(op, c, out, big):
    """The fields of one warp command into `out` (surfaces.validate_cmd)."""
    S = _surfaces()
    if op == "warp":
        n = len(out)
        for k, fn in (("mode", lambda v: S._choice(v, MODES, "mode")), ("cols", lambda v: S._int(v, 1, MAX_CELLS, "cols")),
                      ("rows", lambda v: S._int(v, 1, MAX_CELLS, "rows")), ("curve", lambda v: S._choice(v, CURVES, "curve"))):
            if k in c:
                out[k] = fn(c[k])
        if len(out) == n:
            raise ValueError("'warp' needs mode, cols, rows or curve")
    elif op == "warp_points":
        out["pts"] = [_ij(p, 4, "pts") + [S._num(p[2], -big, big, "x"), S._num(p[3], -big, big, "y")] for p in _list(c.get("pts"), "pts")]
    elif op == "warp_nudge":
        out["sel"] = [_ij(p, 2, "sel") for p in _list(c.get("sel"), "sel")]
        out["dx"], out["dy"] = S._num(c.get("dx"), -big, big, "dx"), S._num(c.get("dy"), -big, big, "dy")
    elif op == "warp_reset":
        if c.get("sel") is not None:
            out["sel"] = [_ij(p, 2, "sel") for p in _list(c["sel"], "sel")]
        for k in ("row", "col"):
            if c.get(k) is not None:
                out[k] = S._int(c[k], 0, MAX_CELLS, k)
    elif op == "warp_shape":
        out["shape"] = S._choice(c.get("shape"), SHAPES, "shape")
        out["amount"] = S._num(c.get("amount", 0.5), -1.0, 1.0, "amount")
    if op in ("warp_points", "warp_nudge"):
        out["sym"] = S._choice(c.get("sym", "none"), SYMS, "sym")


def edit(sset, s, op, c):
    """Apply one checked warp command to surface `s` of `sset`. False (or ValueError) refuses it; the caller restores."""
    w = s.get("warp")
    if op == "warp":
        if w is None:
            if c.get("mode") == "corners":
                return False
            w = new(c.get("cols", DEFAULT_CELLS), c.get("rows", DEFAULT_CELLS))
        w = dict(w, on=c["mode"] == "grid") if "mode" in c else dict(w)
        w = dict(resample(w, c.get("cols", w["cols"]), c.get("rows", w["rows"])))
        w["curve"] = c.get("curve", w["curve"])
    elif op == "warp_shape":
        w = shaped(w, c["shape"], c["amount"])
    elif w is None or not w["on"]:
        return False
    elif op == "warp_reset":
        w = _reset(w, c)
    else:
        goal = c.get("pts")
        if op == "warp_nudge":
            here = points_px(s)
            if here is None or any(i > w["cols"] or j > w["rows"] for i, j in c["sel"]):
                return False
            goal = [(i, j, here[index(w, i, j)][0] + c["dx"], here[index(w, i, j)][1] + c["dy"]) for i, j in c["sel"]]
        w = _place(sset, s, w, goal, c.get("sym", "none"))
        if w is None:
            return False
    if w["on"] and not active(s) and sum(active(x) for x in sset.surfaces) >= MAX_WARPED:
        return False
    s["warp"] = w
    return not w["on"] or inside_overscan(s, sset._clamp)


def _reset(w, c):
    """The named points (`sel`, a `row`, a `col`; none named: all) back on the flat grid."""
    named = any(k in c for k in ("sel", "row", "col"))
    sel = {tuple(p) for p in c.get("sel", ())}
    pts = [q if not named or (k % (w["cols"] + 1), k // (w["cols"] + 1)) in sel
           or k // (w["cols"] + 1) == c.get("row") or k % (w["cols"] + 1) == c.get("col") else p
           for k, (p, q) in enumerate(zip(w["pts"], flat(w["cols"], w["rows"])))]
    return dict(w, pts=Points(pts), shape=None)


def _place(sset, s, w, goal, sym):
    """`w` with grid points moved to projector positions. The surface's corners among them go first (they carry the
    rest), then each other point goes exactly where it was asked to, and its mirror image follows (`sym`; the first
    named of a pair leads; points on an axis stay on it; corners are never mirrored)."""
    S = _surfaces()
    if any(i > w["cols"] or j > w["rows"] for i, j, _, _ in goal):
        return None
    goal = [(i, j, *sset._clamp((x, y))) for i, j, x, y in goal]
    corners = [list(p) for p in s["corners"]]
    for i, j, x, y in goal:
        k = corner_of(w, i, j)
        if k is not None:
            corners[k] = [x, y]
    if corners != s["corners"] and not sset._put(s, corners, False, check_warp=False):
        return None
    H = to_px_matrix(s)
    inv = S.invert3(H)
    pts, done = list(w["pts"]), set()
    lr, tb = sym in ("lr", "both"), sym in ("tb", "both")
    for i, j, x, y in goal:
        if corner_of(w, i, j) is not None or (i, j) in done:
            continue
        u, v = S.apply_h(inv, (x, y))
        if not (abs(u) <= MAX_UNIT and abs(v) <= MAX_UNIT) or _div(H, (u, v)) <= W_MIN:
            return None
        if lr and 2 * i == w["cols"]:
            u = 0.5
        if tb and 2 * j == w["rows"]:
            v = 0.5
        for mi in ((False, True) if lr else (False,)):
            for mj in ((False, True) if tb else (False,)):
                at = (w["cols"] - i if mi else i, w["rows"] - j if mj else j)
                if at not in done:
                    done.add(at)
                    pts[index(w, *at)] = (round(1.0 - u if mi else u, 9) + 0.0, round(1.0 - v if mj else v, 9) + 0.0)
    return dict(w, pts=Points(pts), shape=None if done else w["shape"])
