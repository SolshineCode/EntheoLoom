"""The edits of a curved surface beyond dragging the points of its even grid (stage.mapping.warp_layers says what each means).
Pure, applied by surfaces.SurfaceSet like every other mapping command, so each is one undo step.

    warp_line     do "add" axis "col" | "row", at? 0..1       a grid line anywhere; the shape stays (default: in the widest gap;
                  with x, y: through that projector place)
                  do "remove" axis, i         do "move" axis, i, at
    warp_handle   i, j, axis "h" | "v", side "in" | "out", x, y, free?      a Bezier handle to a projector place; the opposite
                  one turns with it unless `free`.   i, j, clear true          that point's handles go
    warp_fine     cols, rows: a second, finer grid of offsets on top.   clear true: gone.   merge true: worked into the big grid
    warp_pin      do "add" x, y | "move" i, x, y | "nudge" i, dx, dy | "remove" i | "clear"
    warp_cut      pts [[x, y], ...] projector places inside the surface, or clear true
    warp_input    cols, rows: bend which part of the picture is shown (starts from the part shown now).   clear true
    warp_even     the picture is spread evenly along the curves, so it does not bunch up or stretch
    warp_put      warp: a whole warp at once (presets, paste)
    warp_ab       do "keep" | "swap" | "drop": a second warp of the same surface to compare with
`warp_points`, `warp_nudge` and `warp_reset` take `layer`: big (default), fine or input."""
import copy
import math

from . import warp_layers as L

OPS = ("warp_line", "warp_handle", "warp_fine", "warp_pin", "warp_cut", "warp_input", "warp_even", "warp_put", "warp_ab")
LAYERS = ("big", "fine", "input")


def _mods():
    from . import surfaces, warp
    return surfaces, warp


def validate(op, c, out, big):
    S, W = _mods()

    def num(k, lo=-big, hi=big):
        return S._num(c.get(k), lo, hi, k)

    def clear():
        if c.get("clear") is not None:
            out["clear"] = S._flag(c["clear"], "clear")
        return out.get("clear", False)
    if op == "warp_line":
        out["do"], out["axis"] = S._choice(c.get("do"), ("add", "remove", "move"), "do"), S._choice(c.get("axis"), ("col", "row"), "axis")
        if out["do"] != "add":
            out["i"] = S._int(c.get("i"), 1, W.MAX_CELLS - 1, "i")
        if out["do"] == "move" or c.get("at") is not None:
            out["at"] = num("at", 0.0, 1.0)
        elif c.get("x") is not None or c.get("y") is not None:
            out["x"], out["y"] = num("x"), num("y")
    elif op == "warp_handle":
        out["i"], out["j"] = S._int(c.get("i"), 0, W.MAX_CELLS, "i"), S._int(c.get("j"), 0, W.MAX_CELLS, "j")
        if not clear():
            out["axis"], out["side"] = S._choice(c.get("axis"), ("h", "v"), "axis"), S._choice(c.get("side"), ("in", "out"), "side")
            out["x"], out["y"] = num("x"), num("y")
            out["free"] = S._flag(c.get("free", False), "free")
    elif op in ("warp_fine", "warp_input"):
        if op == "warp_fine" and c.get("merge") is not None:
            out["merge"] = S._flag(c["merge"], "merge")
        if not clear() and not out.get("merge"):
            out["cols"], out["rows"] = (S._int(c.get(k), 1, W.MAX_CELLS, k) for k in ("cols", "rows"))
    elif op == "warp_pin":
        out["do"] = S._choice(c.get("do"), ("add", "move", "nudge", "remove", "clear"), "do")
        if out["do"] in ("move", "nudge", "remove"):
            out["i"] = S._int(c.get("i"), 0, L.MAX_PINS - 1, "i")
        for k in {"add": ("x", "y"), "move": ("x", "y"), "nudge": ("dx", "dy")}.get(out["do"], ()):
            out[k] = num(k)
    elif op == "warp_cut":
        if not clear():
            v = c.get("pts")
            if not isinstance(v, (list, tuple)) or not 3 <= len(v) <= L.MAX_CUT or any(not isinstance(p, (list, tuple)) or len(p) != 2 for p in v):
                raise ValueError(f"'pts' must be 3..{L.MAX_CUT} points")
            out["pts"] = [[S._num(p[0], -big, big, "x"), S._num(p[1], -big, big, "y")] for p in v]
    elif op == "warp_put":
        out["warp"] = W.clean(c.get("warp"))
    elif op == "warp_ab":
        out["do"] = S._choice(c.get("do"), ("keep", "swap", "drop"), "do")


def apply(sset, s, op, c):
    """The surface's new warp for one checked command; None refuses it. ValueError carries the reason."""
    S, W = _mods()
    if op == "warp_ab":
        return _ab(s, c["do"])
    if op == "warp_put":
        return copy.deepcopy(c["warp"])
    w = s.get("warp")
    if op == "warp_input" and (w is None or not w["on"]):
        if c.get("clear"):
            return None
        w = dict(w, on=True) if w else W.new(1, 1)               # a flat surface may bend its input side too
    if w is None or not w["on"]:
        raise ValueError("this surface has no grid: send 'warp' with mode 'grid' first")
    return globals()["_" + op[5:]](sset, s, w, c)


def _without(w, *keys):
    return {k: v for k, v in w.items() if k not in keys}


# ---------------------------------------------------------------------------------------------- lines

def _line(sset, s, w, c):
    import numpy as np
    S, W = _mods()
    col = c["axis"] == "col"
    key, other, count = ("us", "vs", "cols") if col else ("vs", "us", "rows")
    at, cross = list(L.knots(w, key)), L.knots(w, other)
    P = np.array(w["pts"], float).reshape(w["rows"] + 1, w["cols"] + 1, 2)
    P = P if col else P.transpose(1, 0, 2)                         # P[along the line, which line]
    base = _without(w, "fine", "pins")

    def on_curve(x):
        q = W.surface_at(base, [x], cross) if col else W.surface_at(base, cross, [x])
        return q.reshape(-1, 2)
    hs = list(w.get("handles", ()))
    which = 0 if col else 1

    def shifted(from_, by):
        return [tuple(v + by if k == which and v >= from_ else v for k, v in enumerate(h)) for h in hs]
    if c["do"] == "add":
        if w[count] >= W.MAX_CELLS:
            raise ValueError(f"a grid has at most {W.MAX_CELLS} cells each way")
        x = c.get("at")
        if "x" in c:
            st = W.pick(s, c["x"], c["y"])
            if st is None:
                raise ValueError("a line must be put on the picture")
            x = min(max(float(st[0 if col else 1]), 0.0), 1.0)
        if x is None:
            k = int(np.argmax(np.diff(at)))
            x = (at[k] + at[k + 1]) / 2
        if min(abs(x - v) for v in at) < L.GAP:
            raise ValueError("there is a line already")
        k = int(np.searchsorted(at, x))
        P = np.insert(P, k, on_curve(x), axis=1)
        at.insert(k, float(x))
        hs = shifted(k, 1)
        n = w[count] + 1
    else:
        k = c["i"]
        if k >= w[count]:
            raise ValueError("only a line between the edges can be removed or moved")
        if c["do"] == "remove":
            P = np.delete(P, k, axis=1)
            at.pop(k)
            hs = [h for h in hs if h[which] != k]
            hs = [tuple(v - 1 if i == which and v > k else v for i, v in enumerate(h)) for h in hs]
            n = w[count] - 1
        else:
            x = min(max(c["at"], at[k - 1] + L.GAP), at[k + 1] - L.GAP)
            P = P.copy()
            P[:, k] = on_curve(x)
            at[k] = float(x)
            hs = [h for h in hs if h[which] != k]
            n = w[count]
    P = P if col else P.transpose(1, 0, 2)
    out = dict(_without(w, key, "handles"), shape=None, pts=W._points(P))
    out[count] = n
    if any(abs(v - i / n) > 1e-9 for i, v in enumerate(at)):
        out[key] = W.Points(round(v, 9) for v in at)
    if hs:
        out["handles"] = W.Points(hs)
    return out


# ---------------------------------------------------------------------------------------------- handles

def handles_px(s):
    """Where every point's handles are on the projector: (places [row, column, h | v, in | out, 2], which of them exist). A point
    without handles of its own shows where the curve's own tangents would put them."""
    import numpy as np
    S, W = _mods()
    w = s["warp"]
    us, vs = np.array(L.knots(w, "us")), np.array(L.knots(w, "vs"))
    P = np.array(w["pts"], float).reshape(len(vs), len(us), 2)
    ac, dn = np.einsum("jkc,ik->jic", P, L._tangents(tuple(us.tolist()))), np.einsum("ij,jkc->ikc", L._tangents(tuple(vs.tolist())), P)
    du, dv = np.diff(us), np.diff(vs)
    A = np.zeros(P.shape[:2] + (2, 2, 2))
    A[:, 1:, 0, 0], A[:, :-1, 0, 1] = -ac[:, 1:] * du[None, :, None] / 3, ac[:, :-1] * du[None, :, None] / 3
    A[1:, :, 1, 0], A[:-1, :, 1, 1] = -dn[1:] * dv[:, None, None] / 3, dn[:-1] * dv[:, None, None] / 3
    for i, j, axis, *v in w.get("handles", ()):
        A[j, i, "hv".index(axis)] = np.array(v).reshape(2, 2)
    there = np.ones(A.shape[:4], bool)
    there[:, 0, 0, 0] = there[:, -1, 0, 1] = there[0, :, 1, 0] = there[-1, :, 1, 1] = False
    q = A + (P + np.array(L.offsets(w)).reshape(P.shape))[:, :, None, None]
    q = np.concatenate([q, np.ones(q.shape[:-1] + (1,))], axis=-1) @ np.array(W.to_px_matrix(s)).T
    return q[..., :2] / np.maximum(q[..., 2:], W.W_MIN), there


def handle_places(s, digits=None):
    """`handles_px` by point: {(i, j): {"h": [in, out], "v": [in, out]}}, each [x, y], or None at an edge."""
    q, there = handles_px(s)
    q, there = (q if digits is None else q.round(digits)).tolist(), there.tolist()
    return {(i, j): {a: [q[j][i][n][k] if there[j][i][n][k] else None for k in (0, 1)] for n, a in enumerate("hv")}
            for j in range(len(q)) for i in range(len(q[0]))}


def _handle(sset, s, w, c):
    import numpy as np
    S, W = _mods()
    i, j = c["i"], c["j"]
    if i > w["cols"] or j > w["rows"]:
        raise ValueError(f"the grid has columns 0..{w['cols']} and rows 0..{w['rows']}")
    hs = [h for h in w.get("handles", ()) if c.get("clear") is not True or (h[0], h[1]) != (i, j)]
    if not c.get("clear"):
        if w["curve"] == "straight":
            raise ValueError("handles bend smooth lines: set the lines to smooth first")
        axis, side = c["axis"], c["side"]
        k, n = (i, w["cols"]) if axis == "h" else (j, w["rows"])
        if (side == "in" and k == 0) or (side == "out" and k == n):
            raise ValueError("there is no line on that side")
        H = W.to_px_matrix(s)
        x, y = sset._clamp((c["x"], c["y"]))
        u = S.apply_h(S.invert3(H), (x, y))
        if W._div(H, u) <= W.W_MIN:
            return None
        top = L.offsets(w)[W.index(w, i, j)]
        p = w["pts"][W.index(w, i, j)]
        new = np.array(u) - top - p
        new *= min(1.0, L.HANDLE_MAX / max(float(np.hypot(*new)), 1e-9))
        have = handle_places(s)[(i, j)][axis]
        inv = S.invert3(H)

        def offset(q):
            return np.array(S.apply_h(inv, q)) - top - p if q else np.zeros(2)
        a, b = offset(have[0]), offset(have[1])
        if side == "in":
            a, other = new, b
        else:
            b, other = new, a
        if not c.get("free") and np.hypot(*other) > 0 and np.hypot(*new) > 1e-9:
            turned = -new / np.hypot(*new) * np.hypot(*other)        # the opposite one stays opposite, at its own length
            a, b = (a, turned) if side == "in" else (turned, b)
        hs = [h for h in hs if h[:3] != (i, j, axis)] + [(i, j, axis, *(round(float(v), 9) for v in (*a, *b)))]
    out = dict(_without(w, "handles"), shape=None)
    if hs:
        out["handles"] = W.Points(hs)
    return out


# ---------------------------------------------------------------------------------------------- fine offsets, pins, cut, input

def _fine(sset, s, w, c):
    import numpy as np
    S, W = _mods()
    f = w.get("fine")
    if c.get("clear"):
        return _without(w, "fine") if f else None
    if c.get("merge"):
        if not f:
            return None
        cols, rows = max(w["cols"], f["cols"]), max(w["rows"], f["rows"])
        return dict(W.resample(_without(w, "pins"), cols, rows, force=True), **({"pins": w["pins"]} if w.get("pins") else {}), shape=None)
    cols, rows = c["cols"], c["rows"]
    t = [(i / cols, j / rows) for j in range(rows + 1) for i in range(cols + 1)]
    pts = np.zeros((len(t), 2))
    if f:
        if (cols, rows) == (f["cols"], f["rows"]):
            return None
        pts = L._on_top(dict(fine=f), np.array(t))
    return dict(w, fine=dict(cols=cols, rows=rows, pts=L._held(W.Points(tuple(round(float(v), 9) for v in p) for p in pts), cols, rows)))


def _pin(sset, s, w, c):
    import numpy as np
    S, W = _mods()
    pins, do = list(w.get("pins", ())), c["do"]
    if do == "clear":
        return _without(w, "pins") if pins else None
    if do != "add" and c["i"] >= len(pins):
        raise ValueError("there is no such pin")
    H = W.to_px_matrix(s)
    if do == "add":
        if len(pins) >= L.MAX_PINS:
            raise ValueError(f"at most {L.MAX_PINS} pins")
        st = W.pick(s, c["x"], c["y"])
        if st is None:
            raise ValueError("a pin must be put on the picture")
        if any(math.hypot(p[0] - st[0], p[1] - st[1]) < 0.01 for p in list(pins) + [(*h, 0, 0) for h in L.HOLD]):
            raise ValueError("there is a pin already, or a corner")
        d = L._on_top(dict(pins=pins), np.array([st]))[0] if pins else (0.0, 0.0)
        pins.append((*(round(v, 9) for v in st), *(round(float(v), 9) for v in d)))      # where the picture is now: nothing moves
    elif do == "remove":
        pins.pop(c["i"])
    else:
        a, b, du, dv = pins[c["i"]]
        now = W.at_points(w, [(a, b)])[0]
        x, y = (c["x"], c["y"]) if do == "move" else (v + d for v, d in zip(S.apply_h(H, now), (c["dx"], c["dy"])))
        u = S.apply_h(S.invert3(H), sset._clamp((x, y)))
        if W._div(H, u) <= W.W_MIN:
            return None
        pins[c["i"]] = (a, b, round(du + u[0] - float(now[0]), 9), round(dv + u[1] - float(now[1]), 9))
    return dict(w, pins=W.Points(pins)) if pins else _without(w, "pins")


def _cut(sset, s, w, c):
    S, W = _mods()
    if c.get("clear"):
        return _without(w, "cut") if w.get("cut") else None
    st = [W.pick(s, x, y) or _nearest(s, x, y) for x, y in c["pts"]]
    if not S.is_simple([(a * 1000, b * 1000) for a, b in st]):
        raise ValueError("the outline must not cross itself")
    return dict(w, cut=W.Points(tuple(round(min(max(v, 0.0), 1.0), 9) for v in p) for p in st))


def _nearest(s, x, y):
    """The picture place whose projector place is nearest to one outside the picture."""
    import numpy as np
    S, W = _mods()
    st, q = W.mesh(s, 48)
    p = q[..., :2] / np.maximum(q[..., 2:], W.W_MIN)
    j, i = np.unravel_index(((p - (x, y)) ** 2).sum(2).argmin(), p.shape[:2])
    return tuple(float(v) for v in st[j, i])


def _input(sset, s, w, c):
    import numpy as np
    S, W = _mods()
    g = w.get("input")
    if c.get("clear"):
        return _without(w, "input") if g else None
    cols, rows = c["cols"], c["rows"]
    t = np.array([(i / cols, j / rows) for j in range(rows + 1) for i in range(cols + 1)])
    if g:
        if (cols, rows) == (g["cols"], g["rows"]):
            return None
        pts = L.input_points(w, t)
    elif s["source"]["mode"] in ("span", "place", "seen"):
        raise ValueError("a spanned surface shows its place in the shared picture: choose Whole frame or Own part first")
    else:
        x, y, a, b = s["source"]["rect"] if s["source"]["mode"] == "rect" else (0.0, 0.0, 1.0, 1.0)
        pts = np.array([x, y]) + t * (a, b)
    return dict(w, input=dict(cols=cols, rows=rows, pts=W.Points(tuple(round(min(max(float(v), 0.0), 1.0), 9) for v in p) for p in pts)))


# ---------------------------------------------------------------------------------------------- even spacing, A and B

def _even(sset, s, w, c):
    """Slide every point along its own line until equal parts of the picture take equal lengths on the wall."""
    import numpy as np
    S, W = _mods()
    if w["cols"] == 1 and w["rows"] == 1:
        return None
    H = np.array(W.to_px_matrix(s))
    us, vs = np.array(L.knots(w, "us")), np.array(L.knots(w, "vs"))
    d = np.linspace(0, 1, 241)
    now = _without(w, "handles", "fine", "pins")

    def slide(P, where):
        """P (lines, dense, 2): the places along each line at the shares `where` of its length on the projector."""
        q = np.concatenate([P, np.ones(P.shape[:2] + (1,))], axis=2) @ H.T
        q = q[..., :2] / np.maximum(q[..., 2:], W.W_MIN)
        run = np.concatenate([np.zeros((len(P), 1)), np.cumsum(np.hypot(*np.moveaxis(np.diff(q, axis=1), 2, 0)), axis=1)], axis=1)
        return np.array([[np.interp(where * r[-1], r, p[:, k]) for k in (0, 1)] for r, p in zip(run, P)]).transpose(0, 2, 1)
    for _ in range(4):
        P = slide(W.surface_at(now, d, vs), us)                      # along the rows
        now = dict(now, pts=W._points(P))
        P = slide(W.surface_at(now, us, d).transpose(1, 0, 2), vs)   # along the columns
        now = dict(now, pts=W._points(P.transpose(1, 0, 2)))
    extra = {k: w[k] for k in ("fine", "pins") if w.get(k)}
    return dict(now, **extra, shape=None)


def _ab(s, do):
    S, W = _mods()
    if do == "drop":
        if "warp_b" not in s:
            return None
        s.pop("warp_b")
        return s.get("warp") or False
    if do == "keep":
        s["warp_b"] = copy.deepcopy(s["warp"]) if s.get("warp") else dict(W.new(1, 1), on=False)
        return s.get("warp") or False
    if "warp_b" not in s:
        raise ValueError("there is no B yet: keep one first")
    b, s["warp_b"] = s["warp_b"], (s.get("warp") or dict(W.new(1, 1), on=False))
    return b
