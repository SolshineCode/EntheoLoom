"""What a curved surface can carry beyond its even grid (stage.mapping.warp): lines anywhere, handles, fine offsets, pins, a
free outline and a bent input side. Every one is an optional key of the surface's `warp`; without it nothing changes.

    "us", "vs"     where the grid's columns and rows lie in the picture, 0 .. 1 rising (absent: evenly)
    "handles"      [[column, row, "h" | "v", in_u, in_v, out_u, out_v], ...]: Bezier handles of a point, as offsets from it
                   in the surface's square. "h" bends the line that runs across, "v" the one that runs down
    "fine"         {"cols", "rows", "pts": [[du, dv], ...]}: a second grid of offsets on top. It stays when the big one is changed
    "pins"         [[s, t, du, dv], ...]: picture places anywhere, pulled by an offset. Between them the picture follows as a thin
                   bending plate (a thin-plate spline); the surface's four corners hold still
    "cut"          [[s, t], ...]: an outline of 3 to 24 points in the picture. It is part of the picture, so it bends with it
    "input"        {"cols", "rows", "pts": [[a, b], ...]}: which place of the program picture is shown at each point, 0 .. 1

One function, S(s, t) = big grid + fine offsets + pins, says where picture place (s, t) lands in the surface's square. Drawing,
the limiter's weights, folds, picking and the scan all use it, so each layer works in all of them.

Curves are cubic Hermite pieces: through every point, with the tangent of the parabola through three neighbours unless a handle
says otherwise. On evenly spaced lines that is exactly the Catmull-Rom curve of the plain grid."""
import functools
import math

SHAPING = ("us", "vs", "handles", "fine", "pins")          # change S
EXTRAS = SHAPING + ("cut", "input")
MAX_PINS = 64
MAX_CUT = 24
CUT_STEPS = 10                 # drawn pieces of one side of a cut
GAP = 0.01                     # grid lines stay this far apart in the picture
HANDLE_MAX = 4.0               # a handle's length, in surface sizes


def shaped(w):
    return any(k in w for k in SHAPING)


def knots(w, axis):
    """The places of the grid's columns ("us") or rows ("vs") in the picture."""
    if axis in w:
        return tuple(w[axis])
    n = w["cols" if axis == "us" else "rows"]
    return tuple(k / n for k in range(n + 1))


@functools.lru_cache(maxsize=256)
def _pieces(at, x, straight):
    """(H0, HL, HR): weights of the points, of the tangent leaving each point and of the one arriving, for places x."""
    import numpy as np
    at, x = np.asarray(at), np.asarray(x, float)
    n = len(at) - 1
    k = np.clip(np.searchsorted(at, x, side="right") - 1, 0, n - 1)
    h = np.diff(at)[k]
    t = (x - at[k]) / h
    r = np.arange(len(x))
    out = [np.zeros((len(x), n + 1)) for _ in range(3)]
    if straight:
        out[0][r, k], out[0][r, k + 1] = 1 - t, t
        return tuple(out)
    out[0][r, k], out[0][r, k + 1] = 2 * t ** 3 - 3 * t ** 2 + 1, -2 * t ** 3 + 3 * t ** 2
    out[1][r, k], out[2][r, k + 1] = h * (t ** 3 - 2 * t ** 2 + t), h * (t ** 3 - t ** 2)
    return tuple(out)


@functools.lru_cache(maxsize=128)
def _tangents(at):
    """Matrix from a line's points to the tangent at each: the parabola through three neighbours."""
    import numpy as np
    n = len(at) - 1
    h = np.diff(np.asarray(at))
    D = np.zeros((n + 1, n + 1))
    if n == 1:
        D[:, 0], D[:, 1] = -1 / h[0], 1 / h[0]
        return D
    for k in range(1, n):
        a, b = h[k - 1], h[k]
        D[k, k - 1], D[k, k], D[k, k + 1] = -b / (a * (a + b)), (b - a) / (a * b), a / (b * (a + b))
    a, b = h[0], h[1]
    D[0, :3] = -(2 * a + b) / (a * (a + b)), (a + b) / (a * b), -a / (b * (a + b))
    a, b = h[-1], h[-2]
    D[n, n - 2:] = a / (b * (a + b)), -(a + b) / (a * b), (2 * a + b) / (a * (a + b))
    return D


def _sum(rows, A, cols, grid):
    import numpy as np
    if grid:
        return np.stack([rows @ A[..., k] @ cols.T for k in range(A.shape[2])], axis=2)
    return np.einsum("nkc,nk->nc", np.tensordot(rows, A, axes=1), cols)


def _big(w, s, t, grid):
    """The big grid with its own lines and handles."""
    import numpy as np
    us, vs, straight = knots(w, "us"), knots(w, "vs"), w["curve"] == "straight"
    P = np.array(w["pts"], float).reshape(len(vs), len(us), 2)
    a0, al, ar = _pieces(us, tuple(map(float, s)), straight)
    b0, bl, br = _pieces(vs, tuple(map(float, t)), straight)
    if straight:
        return _sum(b0, P, a0, grid)
    Ds, Dt = _tangents(us), _tangents(vs)
    across, down = np.einsum("jkc,ik->jic", P, Ds), np.einsum("ij,jkc->ikc", Dt, P)
    twist = np.einsum("jkc,ik->jic", down, Ds)
    leave, arrive, fall, land = across, across, down, down
    if w.get("handles"):
        leave, arrive, fall, land = (v.copy() for v in (leave, arrive, fall, land))
        for i, j, axis, iu, iv, ou, ov in w["handles"]:
            at, k, (go, come) = (us, i, (leave, arrive)) if axis == "h" else (vs, j, (fall, land))
            if k + 1 < len(at):
                go[j, i] = np.array((ou, ov)) * 3 / (at[k + 1] - at[k])
            if k > 0:
                come[j, i] = -np.array((iu, iv)) * 3 / (at[k] - at[k - 1])
    all_ = np.concatenate([np.concatenate(row, axis=1) for row in ((P, leave, arrive), (fall, twist, twist), (land, twist, twist))])
    return _sum(np.hstack([b0, bl, br]), all_, np.hstack([a0, al, ar]), grid)          # one product for all the pieces


# ---------------------------------------------------------------------------------------------- what lies on top

def _spline(r2):
    import numpy as np
    return np.where(r2 > 1e-18, 0.5 * r2 * np.log(np.maximum(r2, 1e-18)), 0.0)


HOLD = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0))


@functools.lru_cache(maxsize=64)
def _plate(pins):
    """(centres, weights, plane) of the thin plate through the pins, the corners held."""
    import numpy as np
    c = np.array(HOLD + tuple((p[0], p[1]) for p in pins))
    d = np.array([(0.0, 0.0)] * 4 + [(p[2], p[3]) for p in pins])
    n = len(c)
    A = np.zeros((n + 3, n + 3))
    A[:n, :n] = _spline(((c[:, None] - c[None]) ** 2).sum(-1)) + 1e-9 * np.eye(n)
    A[:n, n:] = np.hstack([np.ones((n, 1)), c])
    A[n:, :n] = A[:n, n:].T
    x = np.linalg.lstsq(A, np.vstack([d, np.zeros((3, 2))]), rcond=None)[0]
    return c, x[:n], x[n:]


@functools.lru_cache(maxsize=3)
def _pull(centres, s, t):
    """The plate's bending terms on the grid t x s. They depend on where the pins sit in the picture, not on how far they are
    pulled, so a drag does not work them out again."""
    import numpy as np
    c = np.array(centres)
    r2 = (np.array(s)[None, :, None] - c[:, 0]) ** 2 + (np.array(t)[:, None, None] - c[:, 1]) ** 2
    return _spline(r2)


def _on_grid(w, s, t):
    """`_on_top` on the grid t x s, much faster: (len(t), len(s), 2)."""
    import numpy as np

    from . import warp as W
    s, t = np.asarray(s, float), np.asarray(t, float)
    out = np.zeros((len(t), len(s), 2))
    f = w.get("fine")
    if f:
        P = np.array(f["pts"], float).reshape(f["rows"] + 1, f["cols"] + 1, 2)
        out += _sum(W.basis(f["rows"], t, "smooth"), P, W.basis(f["cols"], s, "smooth"), True)
    if w.get("pins"):
        c, x, plane = _plate(tuple(map(tuple, w["pins"])))
        out += _pull(tuple(map(tuple, c.tolist())), tuple(s.tolist()), tuple(t.tolist())) @ x
        out += plane[0] + s[None, :, None] * plane[1] + t[:, None, None] * plane[2]
    return out


def _on_top(w, st):
    """What fine offsets and pins add at places st (..., 2)."""
    import numpy as np

    from . import warp as W
    q = st.reshape(-1, 2)
    out = np.zeros_like(q)
    f = w.get("fine")
    if f:
        P = np.array(f["pts"], float).reshape(f["rows"] + 1, f["cols"] + 1, 2)
        out += _sum(W.basis(f["rows"], q[:, 1], "smooth"), P, W.basis(f["cols"], q[:, 0], "smooth"), False)
    if w.get("pins"):
        c, x, plane = _plate(tuple(map(tuple, w["pins"])))
        out += _spline(((q[:, None] - c[None]) ** 2).sum(-1)) @ x + np.hstack([np.ones((len(q), 1)), q]) @ plane
    return out.reshape(st.shape)


def surface_at(w, s, t):
    import numpy as np
    out = _big(w, s, t, True)
    if w.get("fine") or w.get("pins"):
        out = out + _on_grid(w, s, t)
    return out


def at_points(w, st):
    """S at scattered picture places (n, 2)."""
    import numpy as np
    st = np.asarray(st, float).reshape(-1, 2)
    out = _big(w, st[:, 0], st[:, 1], False)
    return out + _on_top(w, st) if w.get("fine") or w.get("pins") else out


def offsets(w):
    """What lies on top of each point of the big grid: [(du, dv)], zero without fine offsets and pins."""
    import numpy as np
    if not (w.get("fine") or w.get("pins")):
        return [(0.0, 0.0)] * len(w["pts"])
    st = np.array([(u, v) for v in knots(w, "vs") for u in knots(w, "us")])
    return [tuple(p) for p in _on_top(w, st).tolist()]


# ---------------------------------------------------------------------------------------------- the input side

def input_at(w, s, t):
    """Which place of the program picture (0..1, down) each of the places t x s shows."""
    import numpy as np

    from . import warp as W
    g = w["input"]
    P = np.array(g["pts"], float).reshape(g["rows"] + 1, g["cols"] + 1, 2)
    return _sum(W.basis(g["rows"], t, "smooth"), P, W.basis(g["cols"], s, "smooth"), True)


def input_points(w, st):
    import numpy as np

    from . import warp as W
    g = w["input"]
    st = np.asarray(st, float).reshape(-1, 2)
    P = np.array(g["pts"], float).reshape(g["rows"] + 1, g["cols"] + 1, 2)
    return _sum(W.basis(g["rows"], st[:, 1], "smooth"), P, W.basis(g["cols"], st[:, 0], "smooth"), False)


def cut_path(w):
    """The cut's outline in the surface's square, each side as CUT_STEPS pieces: (n, 2)."""
    import numpy as np

    from . import warp as W
    c = np.array(w["cut"], float)
    t = np.arange(CUT_STEPS)[:, None] / CUT_STEPS
    st = np.concatenate([a + (b - a) * t for a, b in zip(c, np.roll(c, -1, axis=0))])
    return W.at_points(w, st)


# ---------------------------------------------------------------------------------------------- from JSON

def clean(raw, cols, rows):
    """The optional keys of a warp from untrusted JSON; ValueError when one is not usable."""
    from . import surfaces as S
    from . import warp as W
    out = {}

    def pairs(v, what, n, lo, hi, size=2):
        if not isinstance(v, (list, tuple)) or not (len(v) == n if isinstance(n, int) else n[0] <= len(v) <= n[1]):
            raise ValueError(f"'{what}' has the wrong number of points")
        if any(not isinstance(p, (list, tuple)) or len(p) != size for p in v):
            raise ValueError(f"'{what}' must hold lists of {size} numbers")
        return W.Points(tuple(S._num(x, lo, hi, what) for x in p) for p in v)

    for key, n in (("us", cols), ("vs", rows)):
        if raw.get(key) is not None:
            v = raw[key]
            if not isinstance(v, (list, tuple)) or len(v) != n + 1:
                raise ValueError(f"'{key}' must hold one place for each line")
            v = tuple(S._num(x, 0.0, 1.0, key) for x in v)
            if v[0] != 0.0 or v[-1] != 1.0 or any(b - a < 0.5 * GAP for a, b in zip(v, v[1:])):
                raise ValueError(f"'{key}' must rise from 0 to 1")
            out[key] = W.Points(v)
    if raw.get("handles"):
        hs, seen = [], set()
        if not isinstance(raw["handles"], (list, tuple)) or len(raw["handles"]) > 2 * (W.MAX_CELLS + 1) ** 2:
            raise ValueError("'handles' must be a list")
        for h in raw["handles"]:
            if not isinstance(h, (list, tuple)) or len(h) != 7 or h[2] not in ("h", "v"):
                raise ValueError("a handle must be [column, row, 'h' or 'v', in u, in v, out u, out v]")
            key = (S._int(h[0], 0, cols, "handles"), S._int(h[1], 0, rows, "handles"), h[2])
            if key in seen:
                raise ValueError("two handles for one line of one point")
            seen.add(key)
            hs.append((*key, *(S._num(x, -HANDLE_MAX, HANDLE_MAX, "handles") for x in h[3:])))
        out["handles"] = W.Points(hs)
    if raw.get("fine") is not None:
        f = raw["fine"]
        if not isinstance(f, dict):
            raise ValueError("'fine' must be an object")
        c, r = S._int(f.get("cols"), 1, W.MAX_CELLS, "fine"), S._int(f.get("rows"), 1, W.MAX_CELLS, "fine")
        out["fine"] = dict(cols=c, rows=r, pts=_held(pairs(f.get("pts"), "fine", (c + 1) * (r + 1), -W.MAX_UNIT, W.MAX_UNIT), c, r))
    if raw.get("pins"):
        p = pairs(raw["pins"], "pins", (1, MAX_PINS), -W.MAX_UNIT, W.MAX_UNIT, 4)
        if any(not (0 <= q[0] <= 1 and 0 <= q[1] <= 1) for q in p) or any(math.hypot(a[0] - b[0], a[1] - b[1]) < 0.004 for k, a in enumerate(p) for b in p[:k]):
            raise ValueError("pins must lie in the picture, not on top of each other")
        out["pins"] = p
    if raw.get("cut"):
        c = pairs(raw["cut"], "cut", (3, MAX_CUT), 0.0, 1.0)
        if not S.is_simple([(x * 1000, y * 1000) for x, y in c]):
            raise ValueError("the outline must not cross itself")
        out["cut"] = c
    if raw.get("input") is not None:
        g = raw["input"]
        if not isinstance(g, dict):
            raise ValueError("'input' must be an object")
        c, r = S._int(g.get("cols"), 1, W.MAX_CELLS, "input"), S._int(g.get("rows"), 1, W.MAX_CELLS, "input")
        out["input"] = dict(cols=c, rows=r, pts=pairs(g.get("pts"), "input", (c + 1) * (r + 1), 0.0, 1.0))
    return out


def _held(pts, cols, rows):
    """Offsets with the four corners at zero: the surface's corners are moved as corners."""
    from . import warp as W
    return W.Points((0.0, 0.0) if k % (cols + 1) in (0, cols) and k // (cols + 1) in (0, rows) else p for k, p in enumerate(pts))


# ---------------------------------------------------------------------------------------------- measures

def parts_px(s, n=12):
    """Where the corners of n x n parts of a surface's picture lie on the projector: (n + 1, n + 1, 2)."""
    import numpy as np

    from . import warp as W
    t = np.linspace(0, 1, n + 1)
    P = W.surface_at(s["warp"], t, t) if W.active(s) else np.stack(np.meshgrid(t, t), axis=2)
    q = np.concatenate([P, np.ones(P.shape[:2] + (1,))], axis=2) @ np.array(W.to_px_matrix(s), float).T
    return q[..., :2] / np.maximum(q[..., 2:], W.W_MIN)


def stretch(s, matrix, program, n=12):
    """How much each of n x n parts of a surface enlarges the picture: projector pixels per picture pixel, along each side,
    averaged. 1 shows every pixel once; 2 shows each twice as wide and high; under 1 details are lost. [n rows of n]."""
    import numpy as np

    from . import warp as W
    t = np.linspace(0, 1, n + 1)
    H, q = np.array(W.to_px_matrix(s), float), parts_px(s, n)
    if W.active(s) and s["warp"].get("input"):
        uv = input_at(s["warp"], t, t)
    else:
        m = np.stack(np.meshgrid(t, t), axis=2)
        m = np.concatenate([m, np.ones(m.shape[:2] + (1,))], axis=2) @ (np.array(matrix, float) @ H).T
        uv = m[..., :2] / m[..., 2:]

    def area(a):
        e, f = a[1:, 1:] - a[:-1, :-1], a[1:, :-1] - a[:-1, 1:]
        return 0.5 * np.abs(e[..., 0] * f[..., 1] - e[..., 1] * f[..., 0])
    return np.sqrt(area(q) / np.maximum(area(uv * np.array(program, float)), 1e-9))


def describe(s, chosen=False):
    """What an editor needs to draw a surface whose shape the plain grid's own maths does not give: places on the projector, to
    a tenth of a pixel. `chosen`: the surface being edited also gets its handles."""
    import numpy as np

    from . import warp as W
    w, H = s["warp"], np.array(W.to_px_matrix(s))
    out = {}

    def px(p):
        p = np.asarray(p, float).reshape(-1, 2)
        q = np.hstack([p, np.ones((len(p), 1))]) @ H.T
        return np.round(q[:, :2] / np.maximum(q[:, 2:], W.W_MIN), 1).tolist()
    if shaped(w):
        us, vs = knots(w, "us"), knots(w, "vs")
        x, y = W._within(us, 8), W._within(vs, 8)
        out["lines"] = dict(rows=[px(p) for p in W.surface_at(w, x, vs)], cols=[px(p) for p in W.surface_at(w, us, y).transpose(1, 0, 2)])
        if w.get("fine"):
            f = w["fine"]
            t = [np.linspace(0, 1, 6 * f[k] + 1) for k in ("cols", "rows")]
            out["fine"] = dict(points=px(W._total(w, "fine")), rows=[px(p) for p in W.surface_at(w, t[0], np.arange(f["rows"] + 1) / f["rows"])],
                               cols=[px(p) for p in W.surface_at(w, np.arange(f["cols"] + 1) / f["cols"], t[1]).transpose(1, 0, 2)])
        if w.get("pins"):
            out["pins"] = px(W.at_points(w, [p[:2] for p in w["pins"]]))
    if w.get("cut"):
        out["cut"] = px(cut_path(w))
        out["cut_points"] = px(W.at_points(w, w["cut"]))
    if shaped(w) or chosen:
        out["points"] = px(W._total(w, "big"))
    if chosen and w["curve"] == "smooth":
        from .warp_edit import handle_places
        out["handles"] = {f"{i},{j}": d for (i, j), d in handle_places(s, 1).items()}
    return out
