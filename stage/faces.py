"""The faces of a 3D model, and what each one shows. Pure numpy; read off the render thread.

`read` finds a model's faces: the ones a shape's file names (stage.shapes), else flat or gently curved parts, split where the
surface turns by more than CREASE degrees. Each face has its own place 0..1 across and down, upright and seen from outside, and
its size, so a picture on it is neither turned nor stretched. `edges` are the lines where faces meet: what a person sees on the
real object, and drags in the Mapping view.

A model's `wrap` says what its faces show (saved with the room, stage.mapping.objects):

    {"<face number>": {"show": "picture" | "colour" | "off",
                       "fit": "fill" (cut to the face) | "fit" (all of it, bars round it) | "stretch",
                       "rect": [x, y, w, h],  the part of the clip, 0..1, y from the top
                       "turn": 0..3 quarter turns clockwise, "flip": bool, "bright": 0..1, "color": [r, g, b]}}

Only what differs from DEFAULT is kept; a face without an entry shows the whole clip, cut to fit."""
import math

import numpy as np

CREASE = 30.0                  # degrees: a sharper turn than this is where one face ends
MAX_FACES = 64                 # with their own content; smaller ones after that share the last number
MAX_TRIANGLES = 300_000        # a heavier model (a scan) gets six faces by the way it looks, not by its creases
MAX_EDGES = 400
SHOWS = ("picture", "colour", "off")
FITS = ("fill", "fit", "stretch")
DEFAULT = dict(show="picture", fit="fill", rect=[0.0, 0.0, 1.0, 1.0], turn=0, flip=False, bright=1.0, color=[1.0, 1.0, 1.0])
SIDES = ("right", "left", "top", "bottom", "front", "back")


# ---------------------------------------------------------------------------------------------- finding them

def _weld(pos):
    """Each corner's vertex number, corners at one place sharing it."""
    key = np.round(np.asarray(pos, float) * 1.0e5).astype(np.int64)
    return np.unique(key, axis=0, return_inverse=True)[1].reshape(-1, 3)


def _normals(t):
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    ln = np.linalg.norm(n, axis=1)
    return n / np.maximum(ln, 1e-30)[:, None], ln / 2


def _pairs(tri):
    """(sides [m, 2] of vertex numbers, the triangle each belongs to), sorted so equal sides follow each other."""
    s = np.sort(tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    owner = np.repeat(np.arange(len(tri)), 3)
    k = np.lexsort((s[:, 1], s[:, 0]))
    return s[k], owner[k]


def _flood(n, a, b):
    """Groups of n things joined by the pairs a - b: a number for each, by repeatedly taking the smaller one."""
    label = np.arange(n)
    while True:
        low = np.minimum(label[a], label[b])
        new = label.copy()
        np.minimum.at(new, a, low)
        np.minimum.at(new, b, low)
        new = new[new]
        if (new == label).all():
            return label
        label = new


def _regions(pos):
    """A face number for each triangle, the biggest face first."""
    t = pos.reshape(-1, 3, 3)
    n, area = _normals(t)
    if len(t) > MAX_TRIANGLES:
        a = np.abs(n).argmax(1)
        return 2 * a + (n[np.arange(len(n)), a] < 0), list(SIDES)
    s, owner = _pairs(_weld(pos))
    same = (s[1:] == s[:-1]).all(1)
    a, b = owner[1:][same], owner[:-1][same]
    smooth = (n[a] * n[b]).sum(1) > math.cos(math.radians(CREASE))
    group = _flood(len(t), a[smooth], b[smooth])
    ids, inv = np.unique(group, return_inverse=True)
    size = np.bincount(inv, area)
    rank = np.empty(len(ids), int)
    rank[np.argsort(-size, kind="stable")] = np.arange(len(ids))
    return np.minimum(rank[inv], MAX_FACES - 1), None


def _side_name(n):
    a = int(np.abs(n).argmax())
    return SIDES[2 * a + (n[a] < 0)]


def _unroll(p, n, w):
    """(uv, width, height) of one face's corners: laid flat as seen from outside, or unrolled round the upright axis when it
    bends more than a third of a turn. `n` its triangles' normals, `w` their areas."""
    mean = (n * w[:, None]).sum(0)
    ln = float(np.linalg.norm(mean))
    if ln < 0.6 * w.sum():
        mid = (p.min(0) + p.max(0)) / 2
        q = p - mid
        a = np.arctan2(q[:, 0], q[:, 2]).reshape(-1, 3)
        a = a - 2 * np.pi * np.round((a - a[:, :1]) / (2 * np.pi))        # a triangle across the back stays in one piece
        r = np.hypot(q[:, 0], q[:, 2]).max()
        u = a.reshape(-1) / (2 * np.pi) + 0.5
        h = max(float(np.ptp(p[:, 1])), 1e-9)
        return np.stack([u, (p[:, 1].max() - p[:, 1]) / h], 1), 2 * np.pi * r, h
    m = mean / ln
    up = np.array([0.0, 1.0, 0.0]) - m[1] * m
    if np.linalg.norm(up) < 0.2:                                   # a floor or a ceiling: the back is up, seen from the front
        up = np.array([0.0, 0.0, -1.0 if m[1] > 0 else 1.0])
        up = up - (up @ m) * m
    up = up / np.linalg.norm(up)
    right = np.cross(up, m)
    x, y = p @ right, p @ up
    wide, high = max(float(np.ptp(x)), 1e-9), max(float(np.ptp(y)), 1e-9)
    return np.stack([(x - x.min()) / wide, (y.max() - y) / high], 1), wide, high


def read(mesh, extras=None):
    """dict(ids: a face number for each triangle, uv: [corners, 2] across and down its face, faces: [{name, w, h, at, normal}]).
    Widths and heights are in the model's own units (radius 1); `at` is a face's middle."""
    pos = np.asarray(mesh.positions, float).reshape(-1, 3)
    named = (extras or {}).get("stage_faces")
    parts = getattr(mesh, "parts", None)
    if (isinstance(named, list) and parts is not None and mesh.uvs is not None and 0 < len(named) <= MAX_FACES and len(parts) * 3 == len(pos)
            and int(np.max(parts)) + 1 == len(named) and all(isinstance(f, dict) for f in named)):
        ids, uv = np.asarray(parts, int), np.asarray(mesh.uvs, float)
        names = [str(f.get("name", ""))[:24] for f in named]
        mm = float((extras or {}).get("stage_radius_mm") or 0.0)
        sizes = [(f["w"] / mm, f["h"] / mm) if mm > 0 and all(isinstance(f.get(k), (int, float)) and f[k] > 0 for k in "wh") else None for f in named]
    else:
        ids, names = _regions(pos)
        uv, sizes = np.zeros((len(pos), 2)), None
    t = pos.reshape(-1, 3, 3)
    n, area = _normals(t)
    out, count = [], int(ids.max()) + 1
    for k in range(count):
        on = ids == k
        if not on.any():
            out.append(dict(name=(names[k] if names else str(k + 1)), w=1.0, h=1.0, at=[0.0, 0.0, 0.0], normal=[0.0, 0.0, 1.0]))
            continue
        c = np.repeat(on, 3)
        a = area[on]
        m = (n[on] * a[:, None]).sum(0)
        m = m / max(np.linalg.norm(m), 1e-12)
        if sizes is None or sizes[k] is None:
            got, w, h = _unroll(pos[c], n[on], a)
            if sizes is None:
                uv[c] = got
        else:
            w, h = sizes[k]
        at = (t[on].mean(1) * a[:, None]).sum(0) / max(a.sum(), 1e-12)
        out.append(dict(name=names[k] if names else f"{k + 1} {_side_name(m)}", w=round(float(w), 5), h=round(float(h), 5),
                        at=np.round(at, 4).tolist(), normal=np.round(m, 4).tolist()))
    return dict(ids=ids.astype(np.int32), uv=uv.astype(np.float32), faces=out)


def edges(mesh, most=MAX_EDGES, sides=False):
    """The lines where the surface turns sharply or ends, [[[x, y, z], [x, y, z]], ...]: straight runs joined, longest first. With
    `sides` also, for each line, the normals of the one or two faces it borders (which say from where it can be seen)."""
    pos = np.asarray(mesh.positions, float).reshape(-1, 3)
    if len(pos) // 3 > MAX_TRIANGLES:
        return ([], []) if sides else []
    tri = _weld(pos)
    n, area = _normals(pos.reshape(-1, 3, 3))
    tri, n = tri[area > 0], n[area > 0]
    where = np.zeros((int(tri.max()) + 1, 3)) if len(tri) else np.zeros((0, 3))
    where[tri.ravel()] = pos.reshape(-1, 3, 3)[area > 0].reshape(-1, 3)
    s, owner = _pairs(tri)
    start = np.r_[True, (s[1:] != s[:-1]).any(1)]
    first = np.nonzero(start)[0]
    count = np.diff(np.r_[first, len(s)])
    keep = count != 2
    two = first[~keep]
    sharp = (n[owner[two]] * n[owner[two + 1]]).sum(1) < math.cos(math.radians(CREASE))
    segs = np.concatenate([s[first[keep]], s[two[sharp]]])
    if len(segs) > 20000:
        return ([], []) if sides else []
    by = [[n[owner[a]]] for a in first[keep]] + [[n[owner[a]], n[owner[a + 1]]] for a in two[sharp]]
    lines = _join(segs.tolist(), where, most, by)
    return ([q for q, _ in lines], [s for _, s in lines]) if sides else [q for q, _ in lines]


def _join(segs, where, most, by):
    """Runs of segments that go straight on, as one line each, with the normals `by` of its first piece."""
    at = {}
    for k, (a, b) in enumerate(segs):
        at.setdefault(a, []).append(k)
        at.setdefault(b, []).append(k)
    used, out = [False] * len(segs), []

    def on(v, way, k):
        """The unused segment that leaves v the same way, and its far end."""
        for j in at[v]:
            if j != k and not used[j]:
                a, b = segs[j]
                w = b if a == v else a
                d = where[w] - where[v]
                ln = np.linalg.norm(d)
                if ln > 0 and d @ way > 0.99995 * ln:
                    return j, w
        return None, None
    for k, (a, b) in enumerate(segs):
        if used[k]:
            continue
        used[k] = True
        ends = [a, b]
        for side in (1, 0):
            way = where[ends[side]] - where[ends[1 - side]]
            way = way / max(np.linalg.norm(way), 1e-12)
            j, w = on(ends[side], way, k)
            while j is not None:
                used[j] = True
                ends[side] = w
                j, w = on(w, way, j)
        out.append((float(np.linalg.norm(where[ends[0]] - where[ends[1]])), ends, by[k]))
    out.sort(key=lambda e: -e[0])
    lines, seen = [], set()
    for ln, e, nn in out:                                           # a long face against several short ones gives a line twice
        line = [np.round(where[v], 5).tolist() for v in e]
        key = frozenset(tuple(q) for q in line)
        if ln > 1e-4 and key not in seen:
            seen.add(key)
            lines.append((line, [np.round(v, 3).tolist() for v in nn]))
    return lines[:most]


# ---------------------------------------------------------------------------------------------- what they show

def _num(v, lo, hi, what):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
        raise ValueError(f"'{what}' must be a number from {lo:g} to {hi:g}")
    return round(float(v), 5)


def clean_face(c):
    """What a command or a file sets for one face, checked; ValueError says what is wrong. Unknown keys are dropped."""
    out = {}
    for k, among in (("show", SHOWS), ("fit", FITS)):
        if c.get(k) is not None:
            if c[k] not in among:
                raise ValueError(f"'{k}' must be one of " + ", ".join(among))
            out[k] = c[k]
    if c.get("turn") is not None:
        if isinstance(c["turn"], bool) or c["turn"] not in (0, 1, 2, 3):
            raise ValueError("'turn' must be 0, 1, 2 or 3 quarter turns")
        out["turn"] = int(c["turn"])
    if c.get("flip") is not None:
        if not isinstance(c["flip"], bool):
            raise ValueError("'flip' must be true or false")
        out["flip"] = c["flip"]
    if c.get("bright") is not None:
        out["bright"] = _num(c["bright"], 0.0, 1.0, "bright")
    for k, n in (("rect", 4), ("color", 3)):
        if c.get(k) is not None:
            v = c[k]
            if not isinstance(v, (list, tuple)) or len(v) != n:
                raise ValueError(f"'{k}' must be a list of {n} numbers")
            out[k] = [_num(x, 0.0, 1.0, k) for x in v]
    if "rect" in out:
        x, y, w, h = out["rect"]
        if w < 0.02 or h < 0.02 or x + w > 1.0001 or y + h > 1.0001:
            raise ValueError("'rect' must be a part of the picture: x, y, width and height, 0.02 or more, inside 0..1")
    return out


def clean_wrap(raw):
    """A model's wrap from untrusted JSON; ValueError when it is not usable."""
    if not isinstance(raw, dict):
        raise ValueError("not a wrap")
    out = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k.isdigit() or not 0 <= int(k) < MAX_FACES or not isinstance(v, dict):
            raise ValueError("bad face")
        f = {a: b for a, b in clean_face(v).items() if b != DEFAULT[a]}
        if f:
            out[str(int(k))] = f
    return out


def matrix(face, spec, aspect):
    """The 2 x 3 rows that take a place on the face (across, down, 0..1) to a place in the clip (0..1, down), and whether what
    falls outside the part shown is left black. `aspect` is the clip's width / height, `face` has w and h."""
    s = {**DEFAULT, **(spec or {})}
    x, y, w, h = s["rect"]
    # about the middle, in the face's own proportions: turn and mirror first, so "wide" means wide as the picture lies
    odd = s["turn"] % 2 == 1
    fw, fh = (face["h"], face["w"]) if odd else (face["w"], face["h"])
    want, have = fw / max(fh, 1e-9), aspect * w / h
    kx = ky = 1.0
    if s["fit"] != "stretch":
        r = want / max(have, 1e-9)
        if (r > 1) == (s["fit"] == "fill"):
            ky = 1 / r                                              # a face wider than the picture: its height is cut (or, to fit, ...)
        else:
            kx = r
    q = {0: ((1, 0), (0, 1)), 1: ((0, 1), (-1, 0)), 2: ((-1, 0), (0, -1)), 3: ((0, -1), (1, 0))}[s["turn"]]
    m = np.array(q, float)                                         # centred place on the face -> centred place in the upright picture
    if s["flip"]:
        m[0] = -m[0]
    m = np.diag([kx * w, ky * h]) @ m
    c = np.array([x + w / 2, y + h / 2]) - m @ (0.5, 0.5)
    return np.hstack([m, c[:, None]]), s["fit"] == "fit"


def uniforms(faces, wrap, aspect):
    """Three arrays of 64 x 4 floats for the shader: (row u, show), (row v, brightness), (colour, 1 when bars are left)."""
    a, b, c = (np.zeros((MAX_FACES, 4), np.float32) for _ in range(3))
    a[:, 0] = b[:, 1] = b[:, 3] = 1.0
    c[:, :3] = 1.0
    for k, f in enumerate(faces[:MAX_FACES]):
        s = {**DEFAULT, **((wrap or {}).get(str(k)) or {})}
        m, bars = matrix(f, s, aspect)
        x, y, w, h = s["rect"]
        a[k], b[k] = (*m[0], SHOWS.index(s["show"])), (*m[1], s["bright"])
        c[k] = (*s["color"], 1.0 if bars else 0.0)
    return a, b, c


# ---------------------------------------------------------------------------------------------- light that knows the faces

BEATS_EACH = 2.0               # one face lights every two beats: at most 1.5 a second at 180 BPM
RISE = 0.35                    # beats a face takes to come up; it is dim again when the next one is due


def beat_face(beat, count, seed=7):
    """Which face the beat has reached and how far it is lit: (number, 0..1). Every face has its turn before one comes again, and
    none follows itself. Smooth both ways, so nothing jumps."""
    if count < 1 or not math.isfinite(beat):
        return 0, 0.0
    step, t = divmod(beat, BEATS_EACH)
    turn, k = divmod(int(step), count)

    def order(n):
        p = np.random.default_rng((seed, n & 0xFFFF)).permutation(count)
        return p
    now = order(turn)
    if count > 1 and k == 0 and order(turn - 1)[-1] == now[0]:
        k = 1
    elif count > 1 and k == 1 and order(turn - 1)[-1] == now[0]:
        k = 0
    up = min(t / RISE, 1.0)
    down = max(1.0 - max(t - RISE, 0.0) / (BEATS_EACH - RISE), 0.0)
    ease = lambda x: x * x * (3 - 2 * x)                            # noqa: E731
    return int(now[k]), float(ease(up) * ease(down))


def sweep_place(beat, beats=8.0):
    """Where the travelling band of light is, in model radii along its way: from out of sight on one side to out of sight on
    the other in eight beats, then again."""
    return -1.7 + 3.4 * ((beat / beats) % 1.0)
