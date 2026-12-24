"""Multi-surface projection mapping for Stage: the model (pure Python: no numpy, no GL).

Copied from surfaces.py (the root program) on 2026-12-06 and adapted for Stage. Stage imports nothing from the root
program. What changed against the source:
  * the picture a surface shows is ONE picture: Stage's program output (the compositor's final picture at the program
    size). The root program's per-surface layer sources (LAYER_SOURCES, LayerHub, content "layers", the `looks` and
    `set_layers` ops) are dropped, and so are mask surfaces (shape "mask", label images made by AUTO MAP, groups):
    AUTO MAP is not ported (see AUTOMAP_PORT.md);
  * a set may be EMPTY: no surfaces means the program picture goes to the window exactly as without mapping (the root
    program always kept one surface). `remove` may take the last one; `clear` removes all of them;
  * ops renamed to Stage's contract: `del` is `remove`, `corner` is `move_corner`; the overlay op is gone (calibration
    aids are runtime switches of stage.mapping.outputs: `grid`, `outline`, `pattern`), and so are `save` (the store
    autosaves), `fullscreen` and the legacy corner-pin bridge (mapping.json in the root's old 4-corner format);
  * brightness is 0..1 (the root allowed 0..2): a gain above 1 would let the mapping amplify flicker that the flash
    limiter judged too small to hold (see stage.mapping.output_pass);
  * span mode lays the program picture over the span box at the PROGRAM's aspect ratio (the root used the output's,
    because its picture was rendered at the output size);
  * OutputGate falls back to the direct (unmapped) picture instead of the root's single corner pin.

A SurfaceSet is an ordered list of surfaces. Each surface is a quad (4 output corners in projector pixels) that shows
a part of the program picture, optionally cut by an N-point polygon mask, so several boxes and sculpture faces each
get their own warped piece of the picture and everything else stays black.

Coordinates
  projector pixels, origin TOP-LEFT, x right, y down, in the set's `output` size (the output window's size).
  Quad corner order: 0 TL, 1 TR, 2 BR, 3 BL (clockwise on screen).

A surface (as saved in mapping.json, one list per output; see stage.mapping.outputs)
  {"id": 1, "name": "Box front", "order": 0, "enabled": true,
   "shape": "quad" | "poly",            poly = the quad's picture cut by `mask`
   "corners": [[x, y] x 4],             TL, TR, BR, BL
   "mask": [[x, y] x 3..8],             projector pixels, straight edges (used when shape is "poly")
   "source": {"mode": "full" | "rect" | "span" | "place" | "seen", "rect": [x, y, w, h]},   rect in 0..1 of the program, y down
   "content": "main" | "solid" | "glow" | "black",
   "color": [r, g, b],                  0..1: identification colour, solid fill, edge-glow tint
   "opacity": 0..1, "brightness": 0..1, "glow": 0..1, "feather": px,
   "warp": {...}}                       only on a surface that was given a grid (curved surfaces): stage.mapping.warp
   "auto": {...}                        only on a surface a scan made: stage.mapping.measured

  source "span": every surface in span mode is a window onto ONE picture laid over the bounding box of all of them,
  so the image runs continuously from face to face as if they were one canvas.
"""
import copy
import math

from . import cutout as _cutout
from . import hiding as _hiding
from . import measured as _measured
from . import room as _room
from . import warp as _warp

VERSION = 1
DEFAULT_OUTPUT = (1280, 800)
MAX_SURFACES = 64
MAX_MASK = 8
MAX_POLY = 16            # clipped polygon points the renderer accepts
UNDO_DEPTH = 20
MAX_NAME = 40
MAX_FEATHER = 200.0
# What a surface is in the room. A look made for walls stops at the ceiling; auto: worked out from how the surfaces lie on each other.
ROLES = ("auto", "wall", "ceiling", "cloth", "object")
# Just outside a surface: nothing special, a border of light on what lies behind it, or a dark margin so that no light falls beside it.
SURROUNDS = ("none", "border", "isolated")
MAX_INSET, MAX_SURROUND = 60.0, 200.0
# optional fields and what they are when not written down
EXTRAS = dict(look="auto", look_own=None, role="auto", inset=0.0, surround="none", surround_width=None, surround_level=0.8, boost=1.0, fairy="auto")
MAX_BOOST = 4.0
SURROUND_WIDTH = dict(none=0.0, border=24.0, isolated=5.0)
MAX_BRIGHTNESS = 1.0     # Stage: a dimmer only (the root allowed 2.0), see the module notes
OVERSCAN = 0.5           # corners may sit this far (in frame sizes) outside the projector frame
MIN_CROSS = 4.0          # px^2: smallest corner cross product of a usable quad (about 2 px x 2 px)
CORNER_NAMES = ("TL", "TR", "BR", "BL")
SHAPES = ("quad", "poly")
SOURCE_MODES = ("full", "rect", "span", "place", "seen")
CONTENTS = ("main", "solid", "glow", "black")       # order = shader index
# distinct, projector-friendly identification colours (assigned by id)
COLORS = [(1.0, 0.25, 0.70), (0.10, 0.85, 1.0), (1.0, 0.80, 0.10), (0.35, 1.0, 0.35), (0.65, 0.40, 1.0), (1.0, 0.45, 0.15),
          (0.20, 0.55, 1.0), (0.85, 1.0, 0.20), (1.0, 0.30, 0.30), (0.20, 1.0, 0.75), (1.0, 0.55, 0.90), (0.75, 0.75, 0.75)]


# ---------------------------------------------------------------------------------------------- geometry

def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def edge_lengths(pts):
    """Length of edge i (from point i to point i+1), in the units of the points."""
    n = len(pts)
    return [math.hypot(pts[(i + 1) % n][0] - pts[i][0], pts[(i + 1) % n][1] - pts[i][1]) for i in range(n)]


def angle_at(a, b, c):
    """Angle ABC in degrees (0..180)."""
    v1, v2 = _sub(a, b), _sub(c, b)
    d = math.hypot(*v1) * math.hypot(*v2)
    if d <= 0.0:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / d))))


def signed_area(pts):
    """Shoelace area; positive for clockwise-on-screen winding (y down)."""
    n = len(pts)
    return 0.5 * sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n))


def interior_angles(pts):
    """Interior angle at every vertex, degrees. Reflex corners of a concave polygon read above 180."""
    n, sign = len(pts), 1.0 if signed_area(pts) >= 0 else -1.0
    out = []
    for i in range(n):
        a, b, c = pts[(i - 1) % n], pts[i], pts[(i + 1) % n]
        ang = angle_at(a, b, c)
        out.append(360.0 - ang if _cross(_sub(b, a), _sub(c, b)) * sign < 0 else ang)
    return out


def centroid(pts):
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


def bbox(pts):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def is_convex(pts, eps=MIN_CROSS):
    """Strictly convex polygon, either winding (a mirrored quad is a legitimate mapping)."""
    n = len(pts)
    if n < 3:
        return False
    zs = [_cross(_sub(pts[(i + 1) % n], pts[i]), _sub(pts[(i + 2) % n], pts[(i + 1) % n])) for i in range(n)]
    return all(z > eps for z in zs) or all(z < -eps for z in zs)


def is_simple(pts):
    """No two non-adjacent edges cross, and the polygon has some area."""
    n = len(pts)
    if n < 3 or abs(signed_area(pts)) < MIN_CROSS:
        return False

    def hit(p1, p2, p3, p4):
        d1, d2 = _cross(_sub(p4, p3), _sub(p1, p3)), _cross(_sub(p4, p3), _sub(p2, p3))
        d3, d4 = _cross(_sub(p2, p1), _sub(p3, p1)), _cross(_sub(p2, p1), _sub(p4, p1))
        return d1 * d2 < 0 and d3 * d4 < 0

    for i in range(n):
        for j in range(i + 2, n):
            if (j + 1) % n == i:
                continue
            if hit(pts[i], pts[(i + 1) % n], pts[j], pts[(j + 1) % n]):
                return False
    return True


def point_in_poly(p, pts):
    inside, n = False, len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        if (a[1] > p[1]) != (b[1] > p[1]) and p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]:
            inside = not inside
    return inside


def rotation(quad):
    """Tilt of the quad in degrees: mean direction of the top (TL-TR) and bottom (BL-BR) edges.
    Positive = clockwise on screen."""
    t, b = _sub(quad[1], quad[0]), _sub(quad[2], quad[3])
    return math.degrees(math.atan2(t[1] + b[1], t[0] + b[0]))


def skew(quad):
    """How far the quad's two mid-lines are from perpendicular, degrees (0 for any rectangle or keystone-only
    trapezoid; positive = leaning right at the top)."""
    mt, mb = centroid(quad[0:2]), centroid(quad[2:4])
    ml, mr = centroid((quad[0], quad[3])), centroid((quad[1], quad[2]))
    h, v = _sub(mr, ml), _sub(mb, mt)
    d = (math.hypot(*h) * math.hypot(*v)) or 1.0
    return math.degrees(math.acos(max(-1.0, min(1.0, (h[0] * v[0] + h[1] * v[1]) / d)))) - 90.0


def size(quad):
    """(mean width, mean height) of the quad."""
    e = edge_lengths(quad)
    return ((e[0] + e[2]) / 2.0, (e[1] + e[3]) / 2.0)


def aspect(quad):
    w, h = size(quad)
    return w / h if h > 0 else 0.0


def keystone(quad):
    """(horizontal %, vertical %): top vs bottom edge and right vs left edge, as a percentage of the mean."""
    e = edge_lengths(quad)
    w, h = (e[0] + e[2]) / 2.0, (e[1] + e[3]) / 2.0
    return ((e[0] - e[2]) / (w or 1.0) * 100.0, (e[1] - e[3]) / (h or 1.0) * 100.0)


def rotate_pts(pts, deg, about=None):
    """Rotate points by deg (clockwise on screen) about a point (default: their centroid)."""
    cx, cy = about if about is not None else centroid(pts)
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return [[cx + (x - cx) * c - (y - cy) * s, cy + (x - cx) * s + (y - cy) * c] for x, y in pts]


def square_up(quad, level=False):
    """The nearest rectangle: same centre, area, aspect and tilt (level=True also removes the tilt)."""
    cx, cy = centroid(quad)
    asp, area = aspect(quad) or 1.0, abs(signed_area(quad))
    h = math.sqrt(area / asp)
    w = h * asp
    flip = -1.0 if signed_area(quad) < 0 else 1.0          # keep a mirrored quad mirrored
    rect = [[cx - w / 2, cy - flip * h / 2], [cx + w / 2, cy - flip * h / 2], [cx + w / 2, cy + flip * h / 2], [cx - w / 2, cy + flip * h / 2]]
    return rect if level else rotate_pts(rect, rotation(quad), (cx, cy))


def with_angle(quad, i, deg):
    """Corner i slides along the line from the midpoint of its two neighbours until its interior angle is deg."""
    a, c = quad[(i - 1) % 4], quad[(i + 1) % 4]
    m = ((a[0] + c[0]) / 2.0, (a[1] + c[1]) / 2.0)
    d = _sub(quad[i], m)
    n = math.hypot(*d) or 1.0
    d = (d[0] / n, d[1] / n)
    lo, hi = 1e-3, 1e5
    for _ in range(70):
        mid = (lo + hi) / 2.0
        if angle_at(a, (m[0] + d[0] * mid, m[1] + d[1] * mid), c) > deg:
            lo = mid
        else:
            hi = mid
    out = [list(p) for p in quad]
    out[i] = [m[0] + d[0] * lo, m[1] + d[1] * lo]
    return out


def with_edge(quad, i, length):
    """Edge i keeps its start corner and direction; its end corner moves to make the length."""
    a, j = quad[i], (i + 1) % 4
    b = quad[j]
    n = math.hypot(b[0] - a[0], b[1] - a[1]) or 1.0
    out = [list(p) for p in quad]
    out[j] = [a[0] + (b[0] - a[0]) / n * length, a[1] + (b[1] - a[1]) / n * length]
    return out


def describe(quad, output=DEFAULT_OUTPUT):
    """Every live readout of one quad, for the panel and for tests."""
    w, h = size(quad)
    kh, kv = keystone(quad)
    return dict(px=[[float(x), float(y)] for x, y in quad],
                pct=[[x / output[0] * 100.0, y / output[1] * 100.0] for x, y in quad],
                angles=interior_angles(quad), edges=edge_lengths(quad), rotation=rotation(quad), skew=skew(quad),
                aspect=aspect(quad), keystone=[kh, kv], width=w, height=h, area=abs(signed_area(quad)),
                center=list(centroid(quad)))


# ---- 3x3 projective maths (row-major nested lists)

def _solve(a, b):
    """Gaussian elimination with partial pivoting. Raises ValueError when singular."""
    n = len(b)
    m = [list(map(float, a[i])) + [float(b[i])] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            raise ValueError("singular")
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            if f:
                for k in range(col, n + 1):
                    m[r][k] -= f * m[col][k]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (m[i][n] - sum(m[i][k] * x[k] for k in range(i + 1, n))) / m[i][i]
    return x


def homography(src, dst):
    """3x3 matrix H with H * (x, y, 1) ~ (u, v, 1) for the four point pairs src[i] -> dst[i].
    Raises ValueError for a degenerate set (three points in a line)."""
    a, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    h = _solve(a, b)
    return [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]]


def apply_h(H, p):
    x, y = p
    w = H[2][0] * x + H[2][1] * y + H[2][2]
    if abs(w) < 1e-12:
        return (math.inf, math.inf)
    return ((H[0][0] * x + H[0][1] * y + H[0][2]) / w, (H[1][0] * x + H[1][1] * y + H[1][2]) / w)


def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def invert3(m):
    (a, b, c), (d, e, f), (g, h, i) = m
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-18:
        raise ValueError("singular")
    return [[(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
            [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
            [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det]]


def clip_poly(subject, clip):
    """Sutherland-Hodgman: the part of polygon `subject` inside the CONVEX polygon `clip`."""
    sign = 1.0 if signed_area(clip) >= 0 else -1.0
    out = [tuple(map(float, p)) for p in subject]
    n = len(clip)
    for i in range(n):
        a, b = clip[i], clip[(i + 1) % n]
        e = _sub(b, a)
        inp, out = out, []
        if not inp:
            break

        def side(p):
            return _cross(e, _sub(p, a)) * sign

        for k in range(len(inp)):
            p, q = inp[k], inp[(k + 1) % len(inp)]
            sp, sq = side(p), side(q)
            if sp >= 0:
                out.append(p)
            if (sp >= 0) != (sq >= 0):
                t = sp / (sp - sq)
                out.append((p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t))
    clean = []
    for p in out:                                         # drop repeated points
        if not clean or math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 1e-6:
            clean.append(p)
    if len(clean) > 1 and math.hypot(clean[0][0] - clean[-1][0], clean[0][1] - clean[-1][1]) <= 1e-6:
        clean.pop()
    return clean

# ---------------------------------------------------------------------------------------------- validation

def _num(v, lo, hi, what):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"'{what}' must be a finite number")
    return min(hi, max(lo, float(v)))


def _int(v, lo, hi, what):
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise ValueError(f"'{what}' must be an integer in {lo}..{hi}")
    return v


def _pt(p, output, what="point"):
    if not isinstance(p, (list, tuple)) or len(p) != 2:
        raise ValueError(f"'{what}' must be [x, y]")
    return [_num(p[0], -OVERSCAN * output[0], (1 + OVERSCAN) * output[0], what),
            _num(p[1], -OVERSCAN * output[1], (1 + OVERSCAN) * output[1], what)]


def _pts(raw, output, lo, hi, what):
    if not isinstance(raw, (list, tuple)) or not lo <= len(raw) <= hi:
        raise ValueError(f"'{what}' must be a list of {lo}..{hi} points" if lo != hi else f"'{what}' must be {lo} points")
    return [_pt(p, output, what) for p in raw]


def _name(v):
    if not isinstance(v, str):
        raise ValueError("'name' must be text")
    v = "".join(ch for ch in v if ch.isprintable()).strip()[:MAX_NAME]
    if not v:
        raise ValueError("'name' must not be empty")
    return v


def _color(v):
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise ValueError("'color' must be [r, g, b]")
    return [_num(x, 0.0, 1.0, "color") for x in v]


def _rect(v):
    if not isinstance(v, (list, tuple)) or len(v) != 4:
        raise ValueError("'rect' must be [x, y, w, h]")
    x, y = _num(v[0], 0.0, 0.98, "rect"), _num(v[1], 0.0, 0.98, "rect")
    return [x, y, min(_num(v[2], 0.02, 1.0, "rect"), 1.0 - x), min(_num(v[3], 0.02, 1.0, "rect"), 1.0 - y)]


def _choice(v, options, what):
    if v not in options:
        raise ValueError(f"'{what}' must be one of {', '.join(options)}")
    return v


def _flag(v, what):
    if not isinstance(v, bool):
        raise ValueError(f"'{what}' must be true or false")
    return v


# field name in a "set" command -> cleaner
_FIELDS = {
    "enabled": lambda v: _flag(v, "enabled"),
    "opacity": lambda v: _num(v, 0.0, 1.0, "opacity"),
    "brightness": lambda v: _num(v, 0.0, MAX_BRIGHTNESS, "brightness"),
    "glow": lambda v: _num(v, 0.0, 1.0, "glow"),
    "feather": lambda v: _num(v, 0.0, MAX_FEATHER, "feather"),
    "content": lambda v: _choice(v, CONTENTS, "content"),
    "shape": lambda v: _choice(v, SHAPES, "shape"),
    "src": lambda v: _choice(v, SOURCE_MODES, "src"),
    "rect": _rect,
    "color": _color,
    "look": lambda v: _choice(v, _room.LOOKS, "look"),
    "look_own": lambda v: None if v is None else _choice(v, _room.LOOKS, "look_own"),      # its own choice, put aside while the room look dresses everything (op "dress")
    "role": lambda v: _choice(v, ROLES, "role"),
    "fairy": lambda v: _choice(v, _hiding.CHOICES, "fairy"),
    "inset": lambda v: _num(v, 0.0, MAX_INSET, "inset"),
    "surround": lambda v: _choice(v, SURROUNDS, "surround"),
    "surround_width": lambda v: _num(v, 0.0, MAX_SURROUND, "surround_width"),
    "boost": lambda v: _num(v, 1.0, MAX_BOOST, "boost"),
    "surround_level": lambda v: _num(v, 0.0, 1.0, "surround_level"),
}
_ID = 1 << 30
EDIT_OPS = ("add", "dup", "remove", "clear", "rename", "move", "set", "move_corner", "nudge", "corners", "shift", "mask",
            "mask_add", "mask_del", "cut", "square", "angle", "edge", "rotate", "reset", "replace", "dress") + _warp.OPS
# runtime ops, handled by the store (stage.mapping.outputs): selection, history, calibration aids, edge blending
STORE_OPS = ("select", "undo", "redo", "grid", "outline", "pattern", "blend", "heat", "wall")
NAMED_OPS = ("warp_save", "warp_load", "warp_forget", "warp_copy", "warp_paste")     # warps kept by name, and the clipboard
OPS = EDIT_OPS + STORE_OPS + NAMED_OPS
BIG = 1e5
# calibration aids and edge blending (their behaviour lives in stage.mapping.outputs / output_pass)
PATTERNS = ("none", "black", "white")
EDGES = ("left", "right", "top", "bottom")
MAX_OUTPUTS = 8
BLEND_MAX_WIDTH = 4096.0          # px of the output (also clamped to half the output's size when applied)
BLEND_GAMMA = (0.5, 4.0)
BLEND_LIFT = (0.0, 0.25)


def validate_cmd(c, output=DEFAULT_OUTPUT):
    """Normalized copy of one {"cmd": "surf", "op": ...} command; ValueError if malformed.
    Only finite, typed, bounded values reach the store. Positions are bounded loosely here and clamped to the real
    output size when applied. Unknown fields are dropped."""
    if not isinstance(c, dict) or c.get("op") not in OPS:
        raise ValueError("'op' must be one of " + ", ".join(OPS))
    op = c["op"]
    out = {"cmd": "surf", "op": op}
    if "output" in c:
        out["output"] = _int(c["output"], 0, MAX_OUTPUTS - 1, "output")
    wide = (BIG / (1 + OVERSCAN), BIG / (1 + OVERSCAN))     # _pt clamps to +-1.5x this: just "finite and sane"
    if op in ("undo", "redo"):
        return out
    if op == "wall":                                      # which 3D model pushes the living wall ("" for none)
        if "hold" in c:                                   # keep the picture that is on the wall now, for a photo of it (stage.mapping.seen)
            out["hold"] = _flag(c["hold"], "hold")
            return out
        if "rise" in c:                                   # the shape comes up, stays and sinks (stage.mapping.room.State.raise_)
            out["rise"] = _choice(c["rise"], ("go", "stop"), "rise")
            return out
        v = c.get("model")
        if not isinstance(v, str) or len(v) > 64 or any(ch not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for ch in v):
            raise ValueError("'model' must be the name of a 3D model in the library's models folder, or empty")
        out["model"] = v
        return out
    if op in ("grid", "heat"):
        out["on"] = _flag(c.get("on"), "on")
        return out
    if op == "outline":
        out["on"] = _flag(c.get("on"), "on")
        if "surface_grid" in c:
            out["surface_grid"] = _flag(c["surface_grid"], "surface_grid")
        return out
    if op == "pattern":
        out["kind"] = _choice(c.get("kind"), PATTERNS, "kind")
        return out
    if op == "blend":
        out["edge"] = _choice(c.get("edge"), EDGES, "edge")
        n = 0
        for k, lo, hi in (("width", 0.0, BLEND_MAX_WIDTH), ("gamma",) + BLEND_GAMMA, ("lift",) + BLEND_LIFT):
            if k in c:
                out[k] = _num(c[k], lo, hi, k)
                n += 1
        if not n:
            raise ValueError("'blend' needs width, gamma or lift")
        return out
    g = c.get("g")
    if g is not None:
        if isinstance(g, bool) or not isinstance(g, (int, str)) or len(str(g)) > 24:
            raise ValueError("'g' must be a short gesture id")
        out["g"] = g
    if op == "add":
        if c.get("name") is not None:
            out["name"] = _name(c["name"])
        return out
    if op == "clear":
        return out
    if op == "dress":
        out["on"] = _flag(c.get("on"), "on")
        return out
    if op == "replace":                                   # whole-set import (the panel's "paste layout")
        if not isinstance(c.get("surfaces"), list) or not 1 <= len(c["surfaces"]) <= MAX_SURFACES:
            raise ValueError("'surfaces' must be a list")
        out["surfaces"] = [clean_surface(s, wide, strict=True) for s in c["surfaces"]]
        return out
    if op in ("warp_save", "warp_load", "warp_forget"):
        out["name"] = _name(c.get("name"))
        if op == "warp_forget":
            return out
    out["id"] = _int(c.get("id"), 0, _ID, "id")
    if op == "rename":
        out["name"] = _name(c.get("name"))
    elif op == "move":
        out["to"] = _int(c.get("to"), 0, MAX_SURFACES - 1, "to")
    elif op == "set":
        n = 0
        for k, fn in _FIELDS.items():
            if k in c:
                out[k] = fn(c[k])
                n += 1
        if not n:
            raise ValueError("'set' needs at least one field")
    elif op in ("move_corner", "nudge"):
        out["m"] = bool(c.get("m", False)) if isinstance(c.get("m", False), bool) else False
        out["i"] = _int(c.get("i"), 0, (MAX_MASK if out["m"] else 4) - 1, "i")
        if op == "move_corner":
            out["x"], out["y"] = _num(c.get("x"), -BIG, BIG, "x"), _num(c.get("y"), -BIG, BIG, "y")
        else:
            out["dx"], out["dy"] = _num(c.get("dx"), -BIG, BIG, "dx"), _num(c.get("dy"), -BIG, BIG, "dy")
    elif op == "corners":
        out["pts"] = _pts(c.get("pts"), wide, 4, 4, "pts")
    elif op == "mask":
        out["pts"] = _pts(c.get("pts"), wide, 3, MAX_MASK, "pts")
    elif op == "shift":
        out["dx"], out["dy"] = _num(c.get("dx"), -BIG, BIG, "dx"), _num(c.get("dy"), -BIG, BIG, "dy")
    elif op == "mask_add":
        if c.get("i") is not None:
            out["i"] = _int(c["i"], 0, MAX_MASK - 1, "i")
    elif op == "mask_del":
        out["i"] = _int(c.get("i"), 0, MAX_MASK - 1, "i")
    elif op == "cut":
        out["do"] = _choice(c.get("do"), _cutout.OPS, "do")
        if out["do"] == "on":
            out["on"] = _flag(c.get("on"), "on")
        else:
            out["r"] = _int(c.get("r"), 0, _cutout.MAX_RINGS - 1, "r")
            if out["do"] != "ring_del":
                out["i"] = _int(c.get("i"), 0, _cutout.MAX_POINTS - 1, "i")
            if out["do"] == "move":
                out["x"], out["y"] = _num(c.get("x"), -BIG, BIG, "x"), _num(c.get("y"), -BIG, BIG, "y")
    elif op == "square":
        out["level"] = bool(c.get("level", False)) if isinstance(c.get("level", False), bool) else False
    elif op == "angle":
        out["i"], out["deg"] = _int(c.get("i"), 0, 3, "i"), _num(c.get("deg"), 1.0, 179.0, "deg")
    elif op == "edge":
        out["i"], out["len"] = _int(c.get("i"), 0, 3, "i"), _num(c.get("len"), 4.0, BIG, "len")
    elif op in _warp.OPS:
        _warp.validate(op, c, out, BIG)
    elif op == "rotate":
        out["deg"] = _num(c.get("deg"), -360.0, 360.0, "deg")
    return out


def full_quad(output):
    w, h = float(output[0]), float(output[1])
    return [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]


def new_surface(sid, output=DEFAULT_OUTPUT, name=None, corners=None):
    return dict(id=int(sid), name=name or f"Surface {sid}", order=0, enabled=True, shape="quad",
                corners=[list(map(float, p)) for p in (corners or full_quad(output))], mask=[],
                source=dict(mode="full", rect=[0.0, 0.0, 1.0, 1.0]), content="main",
                color=list(COLORS[(int(sid) - 1) % len(COLORS)]), opacity=1.0, brightness=1.0, glow=0.0, feather=0.0)


# Which fields of a surface hold places on the projector's picture. When the picture is moved back onto the wall (stage.rig.drift.turned) all of the first must go along, or the
# numbers move and the light does not. A new field belongs in one of the two: tests/stage/test_rig_turned.py fails until it is there.
PLACES = ("corners", "mask", "cut", "warp", "warp_b", "auto")
NO_PLACES = ("id", "name", "order", "enabled", "shape", "source", "content", "color", "opacity", "brightness", "glow", "feather", *EXTRAS)


def _drop_defaults(s):
    """Defaults of the optional fields are not written down: a file without them stays as it was."""
    for k, v in EXTRAS.items():
        if k in s and s[k] == v:
            s.pop(k)


def surround(s):
    """(mode, width in projector px, level) of what is drawn just outside a surface; None for nothing."""
    mode = s.get("surround", "none")
    w = s.get("surround_width")
    w = SURROUND_WIDTH[mode] if w is None else w
    return None if mode == "none" or w <= 0 else (mode, w, s.get("surround_level", EXTRAS["surround_level"]))


def clean_surface(raw, output=DEFAULT_OUTPUT, strict=False):
    """One surface from untrusted JSON -> normalized dict. Raises ValueError if it cannot be used.
    Optional fields fall back to their defaults (strict=True: a present but malformed field raises)."""
    if not isinstance(raw, dict):
        raise ValueError("surface must be an object")
    corners = _pts(raw.get("corners"), output, 4, 4, "corners")
    if not is_convex(corners):
        raise ValueError("corners must form a convex quad")
    sid = raw.get("id", 1)
    if isinstance(sid, bool) or not isinstance(sid, int) or not 0 <= sid <= _ID:
        if strict:
            raise ValueError("'id' must be a small positive integer")
        sid = 0                                            # from_dict gives it a free id
    s = new_surface(sid, output, corners=corners)
    if "name" not in raw and sid == 0:
        s["name"] = "Surface"

    def opt(key, fn, dst=None, sub=None):
        src = raw.get(sub, {}) if sub else raw
        if not isinstance(src, dict) or key not in src:
            return
        try:
            val = fn(src[key])
        except ValueError:
            if strict:
                raise
            return
        if sub:
            s[sub][dst or key] = val
        else:
            s[dst or key] = val

    opt("name", _name)
    for k in ("enabled", "opacity", "brightness", "glow", "feather", "content", "shape", "color", *EXTRAS):
        opt(k, _FIELDS[k])
    _drop_defaults(s)
    opt("order", lambda v: _int(v, -_ID, _ID, "order"))
    opt("mode", _FIELDS["src"], sub="source")
    opt("rect", _rect, sub="source")
    opt("mask", lambda v: [] if v == [] else _pts(v, output, 3, MAX_MASK, "mask"))
    if s["mask"] and not is_simple(s["mask"]):
        if strict:
            raise ValueError("mask must not cross itself")
        s["mask"] = []
    if s["shape"] == "poly" and not s["mask"]:
        s["mask"] = [list(p) for p in corners]
    if raw.get("cut") is not None:                         # a free shape with holes (stage.mapping.cutout)
        try:
            s["cut"] = _cutout.clean(raw["cut"], output)
        except ValueError:
            if strict:
                raise
    if raw.get("warp") is not None:                        # a grid that cannot be used leaves the plain quad
        try:
            s["warp"] = _warp.clean(raw["warp"])
            if s["warp"]["on"] and _warp.points_px(s) is None:
                raise ValueError("the grid reaches behind the surface's horizon")
        except ValueError:
            if strict:
                raise
            s.pop("warp", None)
    if raw.get("warp_b") is not None:                      # the other side of an A/B comparison
        try:
            s["warp_b"] = _warp.clean(raw["warp_b"])
        except ValueError:
            if strict:
                raise
    if raw.get("auto") is not None:                        # what a scan found; without it the surface counts as made by hand
        try:
            s["auto"] = _measured.clean(raw["auto"], output)
        except (ValueError, TypeError, KeyError):
            if strict:
                raise ValueError("'auto' must hold what a scan found") from None
    return s


# ---------------------------------------------------------------------------------------------- the set

class SurfaceSet:
    """Ordered surfaces + selection + undo, for ONE output. All edits go through apply() (a validated command).
    Empty is allowed (Stage then shows the program picture unmapped)."""

    def __init__(self, output=DEFAULT_OUTPUT, surfaces=None, sel=None, frame_aspect=None):
        self.output = (int(output[0]), int(output[1]))
        self.surfaces = surfaces if surfaces else []
        self.film = None                                   # source "seen": (blocks.Geometry, the viewer's place), set by the output pass
        self.frame_aspect = frame_aspect                   # the program picture's aspect (span mode); None: the output's
        self._renumber()
        self.sel = sel if any(s["id"] == sel for s in self.surfaces) else (self.surfaces[0]["id"] if self.surfaces else None)
        self.rev = 0                                       # bumps on every change (render / panel caches)
        self.dirty = False                                 # unsaved edits
        self._undo, self._redo, self._gesture = [], [], None
        self.extra = {}                                    # other venue data of this output that shares the undo stack
        #                                                    (stage.mapping.objects: calibrated objects and the lens)

    # ---- construction / persistence
    @classmethod
    def from_dict(cls, raw, output=None):
        """Raises ValueError when the document is not a usable surface list. Sets `lossy` when surfaces were dropped."""
        if not isinstance(raw, dict) or not isinstance(raw.get("surfaces"), list):
            raise ValueError("not a surface list")
        out = raw.get("output", raw.get("size", output or DEFAULT_OUTPUT))
        if (not isinstance(out, (list, tuple)) or len(out) != 2
                or any(isinstance(v, bool) or not isinstance(v, int) or not 16 <= v <= 16384 for v in out)):
            raise ValueError("bad output size")
        surfs, seen, dropped = [], set(), max(0, len(raw["surfaces"]) - MAX_SURFACES)
        for item in raw["surfaces"][:MAX_SURFACES]:
            try:
                s = clean_surface(item, out)
            except ValueError:
                dropped += 1
                continue                                   # one broken surface does not take the others down
            while s["id"] in seen or s["id"] < 1:
                s["id"] = max(seen, default=0) + 1
            seen.add(s["id"])
            surfs.append(s)
            if "warp" not in s and item.get("warp") is not None:
                dropped += 1
        surfs.sort(key=lambda s: s["order"])
        obj = cls(out, surfs, raw.get("sel"))
        obj.lossy = dropped > 0                            # the file holds more than we could use: keep a copy of it
        return obj

    def to_dict(self):
        return dict(output=list(self.output), sel=self.sel, surfaces=copy.deepcopy(self.surfaces))

    # ---- lookups
    def _renumber(self):
        for i, s in enumerate(self.surfaces):
            s["order"] = i

    def get(self, sid):
        return next((s for s in self.surfaces if s["id"] == sid), None)

    def selected(self):
        return self.get(self.sel) or (self.surfaces[0] if self.surfaces else None)

    def enabled(self):
        return [s for s in self.surfaces if s["enabled"] and s["opacity"] > 0.0]

    def polygon(self, s):
        """The visible outline of a surface in pixels: the quad, or the mask cut by the quad."""
        if s["shape"] == "poly" and len(s["mask"]) >= 3:
            poly = clip_poly(s["mask"], s["corners"])
            if len(poly) >= 3 and abs(signed_area(poly)) >= MIN_CROSS:
                return poly[:MAX_POLY]
            return []
        return [tuple(p) for p in s["corners"]]

    def span_box(self):
        """(x0, y0, w, h) in pixels of the virtual canvas all span-mode surfaces share: the smallest box of the
        program picture's aspect ratio that covers every one of them (so the picture is never stretched)."""
        # every span-mode surface counts, on or off: switching one face off mid-show must not rescale or shift
        # the picture on the others
        pts = [p for s in self.surfaces if s["source"]["mode"] == "span" for p in self.polygon(s)]
        if not pts:
            return (0.0, 0.0, float(self.output[0]), float(self.output[1]))
        x0, y0, x1, y1 = bbox(pts)
        w, h = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
        asp = self.frame_aspect if self.frame_aspect else self.output[0] / self.output[1]
        cw, ch = (w, w / asp) if w / h >= asp else (h * asp, h)
        return ((x0 + x1 - cw) / 2.0, (y0 + y1 - ch) / 2.0, cw, ch)

    def source_matrix(self, s):
        """3x3 M: projector pixel (x, y down) -> source (u, v) with (0, 0) the TOP-left of the program picture."""
        mode = s["source"]["mode"]
        if mode in ("span", "place"):                      # place: a film made from the projector's place (stage.rig.roomout) lies over its whole picture
            x0, y0, cw, ch = self.span_box() if mode == "span" else (0.0, 0.0, *map(float, self.output))
            return [[1.0 / cw, 0.0, -x0 / cw], [0.0, 1.0 / ch, -y0 / ch], [0.0, 0.0, 1.0]]
        if mode == "seen":                                 # a film made for the viewers' place, carried onto the wall this surface lies on
            M = self._film_matrix(s)
            return M if M is not None else [[1.0 / self.output[0], 0.0, 0.0], [0.0, 1.0 / self.output[1], 0.0], [0.0, 0.0, 1.0]]
        H = homography(s["corners"], [(0, 0), (1, 0), (1, 1), (0, 1)])
        if mode == "rect":
            x, y, w, h = s["source"]["rect"]
            return matmul([[w, 0.0, x], [0.0, h, y], [0.0, 0.0, 1.0]], H)
        return H

    def _film_matrix(self, s):
        if self.film is None:
            return None
        from . import blocks as B
        g, eye = self.film
        poly = self.polygon(s)
        c = (sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly))
        wall = int(B.on_walls(g, [c])[1][0])
        if wall < 0:
            return None
        try:
            return B.film_matrix(g, B.film_camera(g, eye), wall).tolist()
        except ValueError:
            return None

    def local_matrix(self, s):
        """Projector pixel -> the surface's own 0..1 square (TL origin), whatever its source mode."""
        return homography(s["corners"], [(0, 0), (1, 0), (1, 1), (0, 1)])

    def pick(self, x, y):
        """Topmost enabled surface under a projector pixel -> (surface, (u, v) in the source frame) or None."""
        for s in reversed(self.enabled()):
            if _cutout.active(s) and not _cutout.inside(s["cut"], x, y):
                continue
            if _warp.active(s):
                st = _warp.pick(s, x, y)
                cut = s["warp"].get("cut")
                if st is None or (s["shape"] == "poly" and not point_in_poly((x, y), s["mask"])) or (cut and not point_in_poly(st, cut)):
                    continue
                if s["warp"].get("input"):
                    from .warp_layers import input_points
                    return s, tuple(float(v) for v in input_points(s["warp"], [st])[0])
                return s, apply_h(self.source_matrix(s), apply_h(_warp.to_px_matrix(s), st))
            poly = self.polygon(s)
            if len(poly) >= 3 and point_in_poly((x, y), poly):
                try:
                    return s, apply_h(self.source_matrix(s), (x, y))
                except ValueError:
                    return None
        return None

    def describe_all(self):
        """Geometry readouts of every surface (describe() of its quad), for the panel."""
        out = {s["id"]: describe(s["corners"], self.output) for s in self.surfaces}
        for s in self.surfaces:
            if _warp.active(s):                            # cells of the grid that fold over themselves
                out[s["id"]].update(folded=_warp.folded(s["warp"]), crossing=_warp.outline_crosses(s["warp"]))
        return out

    def state(self):
        """What the panel needs: the document plus runtime flags."""
        d = self.to_dict()
        d.update(rev=self.rev, undo=len(self._undo), redo=len(self._redo), dirty=self.dirty)
        return d

    # ---- undo
    def _snap(self):
        return (copy.deepcopy(self.surfaces), self.sel, copy.deepcopy(self.extra))

    def _restore(self, snap):
        self.surfaces, self.sel = snap[0], snap[1]
        if len(snap) > 2:
            self.extra = snap[2]

    def edit_extra(self, extra, gesture=None):
        """Replace `extra` as ONE undo step of this output (undo and redo then carry it with the surfaces). Edits that share a
        `gesture` are one step together."""
        self._push(gesture)
        self.extra = extra
        self._gesture = gesture
        self._changed()

    def _push(self, gesture):
        """Remember the state before an edit. Edits that share a gesture key (one drag, one key-repeat run,
        one typed field) collapse into a single undo step."""
        if gesture is not None and gesture == self._gesture and self._undo:
            return
        self._undo.append(self._snap())
        del self._undo[:-UNDO_DEPTH]
        self._redo.clear()
        self._gesture = gesture

    def _changed(self):
        self.rev += 1
        self.dirty = True

    def undo(self):
        if not self._undo:
            return False
        self._redo.append(self._snap())
        self._restore(self._undo.pop())
        self._gesture = None
        self._changed()
        return True

    def redo(self):
        if not self._redo:
            return False
        self._undo.append(self._snap())
        self._restore(self._redo.pop())
        self._gesture = None
        self._changed()
        return True

    # ---- edits
    def _clamp(self, p):
        w, h = self.output
        return [min((1 + OVERSCAN) * w, max(-OVERSCAN * w, float(p[0]))), min((1 + OVERSCAN) * h, max(-OVERSCAN * h, float(p[1])))]

    def apply(self, c):
        """Apply one validated command (see validate_cmd). Returns True if anything changed. Never raises:
        an edit that would fold a quad, cross a mask or leave nothing on screen is refused."""
        try:
            return bool(self._apply(c))
        except (KeyError, ValueError, TypeError, IndexError):
            return False

    def _apply(self, c):
        op = c.get("op")
        if op == "undo":
            return self.undo()
        if op == "redo":
            return self.redo()
        if op == "select":
            if self.get(c["id"]) is None or self.sel == c["id"]:
                return False
            self.sel = c["id"]
            self.rev += 1
            return True
        if op not in EDIT_OPS:
            return False
        sid = c.get("id")
        gesture = None if c.get("g") is None else (op, sid, c.get("i"), c.get("m"), c["g"])
        before = self._snap()
        if not self._edit(op, c):
            self._restore(before)
            return False
        after = self._snap()
        self._restore(before)
        if after[0] == before[0] and after[1] == before[1]:
            return False
        self._push(gesture)
        self._restore(after)
        self._renumber()
        self._changed()
        return True

    def _edit(self, op, c):
        W, H = self.output
        if op == "add":
            if len(self.surfaces) >= MAX_SURFACES:
                return False
            sid = max((s["id"] for s in self.surfaces), default=0) + 1
            k = (len(self.surfaces) % 6) * 0.04              # new surfaces cascade so they never hide each other
            x0, y0, w, h = (0.30 + k) * W, (0.28 + k) * H, 0.34 * W, 0.34 * H
            s = new_surface(sid, self.output, c.get("name"), [[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]])
            self.surfaces.append(s)
            self.sel = sid
            return True
        if op == "clear":                                # Stage: back to the unmapped picture in one step (undoable)
            if not self.surfaces:
                return False
            self.surfaces, self.sel = [], None
            return True
        if op == "dress":                                # the room look on every surface, and back: each keeps what was chosen for it
            for s in self.surfaces:
                if c["on"] and s.get("look", "auto") != "auto":
                    s["look_own"] = s.pop("look")
                elif not c["on"] and s.get("look_own"):
                    s["look"] = s.pop("look_own")
            return True
        if op == "replace":
            surfs, seen = [], set()
            for raw in c["surfaces"]:
                s = clean_surface(raw, self.output, strict=True)
                while s["id"] in seen or s["id"] < 1:
                    s["id"] = max(seen, default=0) + 1
                seen.add(s["id"])
                surfs.append(s)
            self.surfaces = surfs
            self.sel = surfs[0]["id"]
            return True
        s = self.get(c["id"])
        if s is None:
            return False
        if op == "dup":
            if len(self.surfaces) >= MAX_SURFACES:
                return False
            if _warp.active(s) and sum(_warp.active(x) for x in self.surfaces) >= _warp.MAX_WARPED:
                return False
            d = copy.deepcopy(s)
            d["id"] = max(x["id"] for x in self.surfaces) + 1
            d["name"] = (s["name"] + " copy")[:MAX_NAME]
            d["color"] = list(COLORS[(d["id"] - 1) % len(COLORS)])
            d.pop("auto", None)                                  # a copy is made by hand: a new scan leaves it alone
            # one offset for every point (per-point clamping folded a copy near the overscan edge flat): 24 px down
            # right, turned back on an axis where that would pass the overscan, so the copy keeps its shape
            W, H = self.output
            pts = d["corners"] + d["mask"] + ((_warp.points_px(d) or []) if _warp.active(d) else [])
            offs = []
            for ax, size in ((0, W), (1, H)):
                hi, lo = (1 + OVERSCAN) * size, -OVERSCAN * size
                o = 24.0 if max(p[ax] for p in pts) + 24.0 <= hi else -24.0
                if min(p[ax] for p in pts) + o < lo:
                    o = 0.0
                offs.append(o)
            d["corners"] = [[p[0] + offs[0], p[1] + offs[1]] for p in d["corners"]]
            d["mask"] = [[p[0] + offs[0], p[1] + offs[1]] for p in d["mask"]]
            if d.get("cut"):
                d["cut"] = _cutout.moved(d["cut"], *offs)
            self.surfaces.insert(self.surfaces.index(s) + 1, d)
            self.sel = d["id"]
            return True
        if op == "remove":                               # Stage: the last one may go too (no surfaces = unmapped)
            i = self.surfaces.index(s)
            self.surfaces.pop(i)
            if self.sel == s["id"]:
                self.sel = self.surfaces[min(i, len(self.surfaces) - 1)]["id"] if self.surfaces else None
            return True
        if op == "rename":
            s["name"] = c["name"]
            return True
        if op == "move":
            self.surfaces.remove(s)
            self.surfaces.insert(min(max(int(c["to"]), 0), len(self.surfaces)), s)
            return True
        if op == "set":
            for k in ("enabled", "opacity", "brightness", "glow", "feather", "content", "shape", "color", *EXTRAS):
                if k in c:
                    s[k] = copy.deepcopy(c[k])
            if "look" in c:
                s.pop("look_own", None)                      # chosen anew by hand: that counts
            _drop_defaults(s)
            s["brightness"] = min(s["brightness"], MAX_BRIGHTNESS)
            if "src" in c:
                s["source"]["mode"] = c["src"]
            if "rect" in c:
                s["source"]["rect"] = list(c["rect"])
            if s["shape"] == "poly" and len(s["mask"]) < 3:
                s["mask"] = [list(p) for p in s["corners"]]
            if c.get("content") == "glow" and s["glow"] <= 0.0:
                s["glow"] = 1.0                              # "outline only" with the outline at 0 would be a black face
            return True
        if op in ("move_corner", "nudge"):
            pts = s["mask"] if c.get("m") else s["corners"]
            i = c["i"]
            if i >= len(pts):
                return False
            new = [c["x"], c["y"]] if op == "move_corner" else [pts[i][0] + c["dx"], pts[i][1] + c["dy"]]
            trial = [list(p) for p in pts]
            trial[i] = self._clamp(new)
            return self._put(s, trial, bool(c.get("m")))
        if op == "corners":
            return self._put(s, [self._clamp(p) for p in c["pts"]], False)
        if op == "mask":
            ok = self._put(s, [self._clamp(p) for p in c["pts"]], True)
            if ok:
                s["shape"] = "poly"
            return ok
        if op == "shift":
            dx, dy = c["dx"], c["dy"]
            for key in ("corners", "mask"):                  # the whole surface moves rigidly, or not at all
                moved = [[p[0] + dx, p[1] + dy] for p in s[key]]
                if any(self._clamp(p) != p for p in moved):
                    return False
                s[key] = moved
            if s.get("cut"):
                s["cut"] = _cutout.moved(s["cut"], dx, dy)
            return not _warp.active(s) or _warp.inside_overscan(s, self._clamp)
        if op == "mask_add":
            if len(s["mask"]) < 3:
                s["mask"] = [list(p) for p in s["corners"]]
            if len(s["mask"]) >= MAX_MASK:
                return False
            lens = edge_lengths(s["mask"])
            i = c.get("i")
            i = lens.index(max(lens)) if i is None or i >= len(lens) else i     # default: split the longest edge
            a, b = s["mask"][i], s["mask"][(i + 1) % len(s["mask"])]
            s["mask"].insert(i + 1, [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0])
            s["shape"] = "poly"
            return True
        if op == "mask_del":
            if len(s["mask"]) <= 3 or c["i"] >= len(s["mask"]):
                return False
            trial = [p for k, p in enumerate(s["mask"]) if k != c["i"]]
            return self._put(s, trial, True)
        if op == "cut":
            new = _cutout.edit(s["cut"], c["do"], dict(c, **(dict(zip("xy", self._clamp([c["x"], c["y"]]))) if "x" in c else {}))) if s.get("cut") else None
            if new is None or new == s["cut"]:
                return False
            s["cut"] = new
            return True
        if op == "square":
            return self._put(s, [self._clamp(p) for p in square_up(s["corners"], bool(c.get("level")))], False)
        if op == "angle":
            return self._put(s, [self._clamp(p) for p in with_angle(s["corners"], c["i"], c["deg"])], False)
        if op == "edge":
            return self._put(s, [self._clamp(p) for p in with_edge(s["corners"], c["i"], c["len"])], False)
        if op == "rotate":                                    # absolute tilt
            turned = rotate_pts(s["corners"], c["deg"] - rotation(s["corners"]))
            if any(self._clamp(p) != [float(p[0]), float(p[1])] for p in turned):
                return False
            return self._put(s, turned, False)
        if op == "reset":
            s["corners"], s["mask"], s["shape"] = full_quad(self.output), [], "quad"
            s.pop("warp", None)
            s.pop("warp_b", None)
            s.pop("auto", None)
            s.pop("cut", None)
            return True
        if op in _warp.OPS:
            return _warp.edit(self, s, op, c)
        return False

    def _put(self, s, pts, mask, check_warp=True):
        if mask:
            if not 3 <= len(pts) <= MAX_MASK or not is_simple(pts):
                return False
            s["mask"] = pts
        else:
            if len(pts) != 4 or not is_convex(pts):
                return False
            s["corners"] = pts
            if check_warp and _warp.active(s) and not _warp.inside_overscan(s, self._clamp):
                return False                               # the grid goes with the corners: it must stay reachable too
        return True

    # ---- render data
    def render_items(self, fb_w, fb_h):
        """Everything the renderer needs per enabled surface, in draw order, in FRAMEBUFFER pixels with y UP
        (gl_FragCoord): polygon, scissor box, matrices (row-major 9-tuples: pixel -> source uv with v up, and
        pixel -> the surface's own 0..1 square), look values. Pure maths, so it is tested without a GPU."""
        if fb_w <= 0 or fb_h <= 0:
            return []                                      # minimised window: nothing to draw, nothing to divide by
        sx, sy = fb_w / self.output[0], fb_h / self.output[1]
        to_px = [[1.0 / sx, 0.0, 0.0], [0.0, -1.0 / sy, fb_h / sy], [0.0, 0.0, 1.0]]     # gl pixel -> output pixel (y down)
        flip = [[1.0, 0.0, 0.0], [0.0, -1.0, 1.0], [0.0, 0.0, 1.0]]                      # v down -> v up
        items = []
        for s in self.enabled():
            curved = _warp.active(s)
            poly = self.polygon(s)
            if len(poly) < 3:
                if not curved:
                    continue
                poly = [tuple(p) for p in s["corners"]]
            try:
                M = matmul(flip, matmul(self.source_matrix(s), to_px))
                L = matmul(flip, matmul(self.local_matrix(s), to_px))
            except ValueError:
                continue
            gl = [(x * sx, fb_h - y * sy) for x, y in poly]
            x0, y0, x1, y1 = bbox(gl)
            box = (max(0, int(math.floor(x0)) - 1), max(0, int(math.floor(y0)) - 1),
                   min(fb_w, int(math.ceil(x1)) + 1), min(fb_h, int(math.ceil(y1)) + 1))
            if (box[2] <= box[0] or box[3] <= box[1]) and not curved:
                continue                                     # wholly off the projector
            area = abs(signed_area(gl))
            glow = s["glow"] if s["content"] != "glow" or s["glow"] > 0 else 1.0
            items.append(dict(id=s["id"], name=s["name"], poly=gl, n=len(gl), box=box,
                              M=tuple(v for row in M for v in row), L=tuple(v for row in L for v in row),
                              content=CONTENTS.index(s["content"]), color=tuple(s["color"]), opacity=s["opacity"],
                              brightness=min(s["brightness"], MAX_BRIGHTNESS), glow=glow,
                              feather=s["feather"] * (sx + sy) / 2.0,
                              perimeter=sum(edge_lengths(gl)), area=area, center=centroid(gl),
                              line=min(5.0, max(1.5, 0.012 * math.sqrt(area))), selected=s["id"] == self.sel))
            if _cutout.active(s):
                items[-1]["cut"] = s["cut"]
            k = (sx + sy) / 2.0
            items[-1]["inset"] = s.get("inset", 0.0) * k
            items[-1]["boost"] = s.get("boost", 1.0)
            if surround(s):
                mode, width, level = surround(s)
                items[-1]["surround"] = (mode, width * k, level)
            if curved:                                       # drawn by stage.mapping.warp_render
                items[-1]["warp"] = dict(surface=s, source=matmul(flip, matmul(self.source_matrix(s), _warp.to_px_matrix(s))))
        return items


# ---------------------------------------------------------------------------------------------- render side

class OutputGate:
    """Which output path the renderer takes this frame, so one bad moment never costs the mapping for the night.

      "skip"     the framebuffer is 0 x 0 (window minimised / mid re-plug): draw nothing, count nothing
      "mapped"   draw every surface
      "direct"   the program picture straight to the window: either that is all there is (no surfaces, no blend),
                 or the mapping pass failed MAX_FAILS frames in a row (mode "fallback"). From a fallback the mapped
                 path is tried again every RETRY_S, for as long as it takes.
    """
    MAX_FAILS = 5
    RETRY_S = 2.0

    def __init__(self):
        self.fails, self.retry_at, self.mode, self.error = 0, 0.0, "direct", ""

    def plan(self, fb, mapped, have_renderer, now):
        if fb[0] <= 0 or fb[1] <= 0:
            return "skip"
        if not mapped or not have_renderer:
            self.mode = "direct"
            return "direct"
        if self.fails >= self.MAX_FAILS and now < self.retry_at:
            self.mode = "fallback"
            return "direct"
        return "mapped"

    def ok(self):
        self.fails, self.mode, self.error = 0, "mapped", ""

    def failed(self, now, error=""):
        """Record a failed mapped draw. Returns the line to log."""
        self.fails += 1
        self.error = str(error)[:200]
        if self.fails >= self.MAX_FAILS:
            self.fails, self.retry_at, self.mode = self.MAX_FAILS, now + self.RETRY_S, "fallback"
            return f"[stage] mapping failed: unmapped picture, trying again in {self.RETRY_S:.0f} s ({self.error})"
        return f"[stage] mapping failed ({self.fails}/{self.MAX_FAILS}), unmapped picture this frame ({self.error})"
