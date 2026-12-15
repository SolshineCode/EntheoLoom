"""Anchors: three named points on a 3D model that a morph lines up with the next model's (DESIGN.md "Morph anchors").

Two faces that morph into each other should meet eye to eye and mouth to mouth. Each model may carry three anchors in
a small file beside it (`<name>.anchors.json` in the models folder: data, never code):

    {"version": 1, "space": "stage", "points": {"eye_l": [x, y, z], "eye_r": [...], "mouth": [...]},
     "provenance": {"method": "agent" | "geometry" | "hand", "agent": "...", "confidence": 0..1, "date": "2026-12-15",
                    "notes": [...]}}

The points are in the model's normalised space (what Stage draws: the bounding box centred, the furthest vertex at
radius 1). Names: `eye_l`, `eye_r`, `mouth` for a face or skull (eye_l is the eye on the LEFT OF THE PICTURE when the
face looks at you), or `a`, `b`, `c` for anything else (wing tips and feet, the ends of a temple). Two models line up
when their names are the same set.

This module is pure numpy: the file, the validity check, the similarity (scale, turn, move) that carries one triangle
onto another, its easing back to nothing over a morph, ray casting on the triangles (a click or an agent's pixel in a
flat view becomes a point of the surface). Finding anchors from the shape alone is stage.anchor_find, with a vision
agent stage.anchor_agent.
"""
import datetime
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np

VERSION = 1
FACE = ("eye_l", "eye_r", "mouth")
GENERIC = ("a", "b", "c")
NAME_SETS = (FACE, GENERIC)
SUFFIX = ".anchors.json"
BAK = ".bak"
BOUND = 1.08                    # anchors lie on the model: no further out than this (the model's radius is 1)
MIN_EDGE = 0.02                 # two anchors nearer than this are one point
MIN_SINE = 0.12                 # the triangle's smallest angle must be wider than about 7 degrees: three points in a line fix no turn
SCALE_RANGE = (0.4, 2.5)        # an alignment never scales the incoming model beyond this
METHODS = ("agent", "geometry", "hand")


class AnchorError(ValueError):
    pass


# ------------------------------------------------------------------ the three points
def clean(points):
    """{name: (x, y, z)} of three anchors, checked: one of the name sets, finite, on the model, not in a line.
    Returns (names, 3 x 3 array in the set's order). Raises AnchorError with a reason a person can act on."""
    if not isinstance(points, dict) or len(points) != 3:
        raise AnchorError("anchors are three named points")
    names = next((s for s in NAME_SETS if set(points) == set(s)), None)
    if names is None:
        raise AnchorError("the names must be eye_l, eye_r, mouth (a face or skull) or a, b, c (anything else)")
    out = np.zeros((3, 3))
    for i, n in enumerate(names):
        p = points[n]
        if not isinstance(p, (list, tuple)) or len(p) != 3 or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in p):
            raise AnchorError(f"{n} must be three numbers")
        out[i] = [float(v) for v in p]
    if not np.isfinite(out).all():
        raise AnchorError("an anchor is not a finite number")
    if float(np.linalg.norm(out, axis=1).max()) > BOUND:
        raise AnchorError("an anchor lies outside the model (its radius is 1)")
    e = np.array([np.linalg.norm(out[1] - out[0]), np.linalg.norm(out[2] - out[1]), np.linalg.norm(out[0] - out[2])])
    if float(e.min()) < MIN_EDGE:
        raise AnchorError("two anchors are the same point")
    area2 = float(np.linalg.norm(np.cross(out[1] - out[0], out[2] - out[0])))
    es = np.sort(e)
    if area2 / (es[2] * es[1]) < MIN_SINE:
        raise AnchorError("the three anchors lie in a line: they fix no turn")
    return names, out


def path_of(models_dir, name):
    return Path(models_dir) / (str(name) + SUFFIX)


def load(models_dir, name):
    """The anchors file of model `name` (a bare name, already checked by stage.meshes) as dict(names, points (3 x 3),
    provenance), or None when there is none or it is not valid (a broken file lines nothing up; it never stops a show)."""
    try:
        d = json.loads(path_of(models_dir, name).read_text("utf-8"))
        names, pts = clean(d.get("points"))
    except (OSError, ValueError, AttributeError):
        return None
    prov = d.get("provenance") if isinstance(d.get("provenance"), dict) else {}
    return dict(names=names, points=pts, provenance=prov)


def provenance(method, confidence=None, agent=None, notes=(), date=None):
    if method not in METHODS:
        raise AnchorError("method must be agent, geometry or hand")
    p = dict(method=method, date=date or datetime.date.today().isoformat())
    if agent:
        p["agent"] = str(agent)[:64]
    if confidence is not None:
        p["confidence"] = round(min(max(float(confidence), 0.0), 1.0), 3)
    if notes:
        p["notes"] = [str(n)[:200] for n in notes][:12]
    return p


def save(models_dir, name, points, prov=None):
    """Write the anchors file (checked first; written whole or not at all). `points` None removes it. The file that
    was there is kept beside it as `<name>.anchors.json.bak` (one step back: a placing that went wrong, or an
    agent's, can be undone by hand). Returns the path."""
    path = path_of(models_dir, name)
    if points is not None:
        names, pts = clean(points)
    try:
        os.replace(path, path.with_name(path.name + BAK)) if points is None else \
            shutil.copyfile(path, path.with_name(path.name + BAK))
    except FileNotFoundError:
        pass
    if points is None:
        return path
    doc = dict(version=VERSION, space="stage", points={n: [round(float(v), 5) for v in pts[i]] for i, n in enumerate(names)},
               provenance=prov if isinstance(prov, dict) else provenance("hand"))
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1), "utf-8")
    os.replace(tmp, path)
    return path


# ------------------------------------------------------------------ lining one triangle up with another
def solve(src, dst):
    """The similarity (scale s, rotation R, move t: q = s R p + t) that carries the three points `src` onto `dst` as
    well as a turn, one scale and a move can (least squares, Umeyama 1991), always a proper rotation: the side the
    triangle faces is carried too, so a face stays a face and is not turned inside out."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    var = float((a * a).sum() / len(src))
    if var < 1.0e-12:
        raise AnchorError("the anchors are one point")
    cov = b.T @ a / len(src)
    u, d, vt = np.linalg.svd(cov)
    sgn = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sgn[2] = -1.0
    r = u @ np.diag(sgn) @ vt
    s = float((d * sgn).sum() / var)
    return s, r, md - s * r @ ms


def front(pts):
    """The way a face looks (a unit vector), from its anchors in their name set's order: by the naming rule (eye_l is
    the eye on the picture's LEFT when the face looks at you, the mouth below) it is the side the triangle shows
    eye_l -> eye_r -> mouth clockwise to. For a, b, c the same rule gives the side the triangle is "seen" from."""
    pts = np.asarray(pts, np.float64)
    n = np.cross(pts[1] - pts[0], (pts[0] + pts[1]) / 2.0 - pts[2])
    return n / max(float(np.linalg.norm(n)), 1.0e-12)


def facing(pts, offset=0.0):
    """The 3D model clip's own controls that show a model with these anchors face-on and upright: dict(turn, tilt,
    roll), `turn` and `roll` in half turns (-1..1), `tilt` in quarter turns (-1..1), for the renderer's view (heading
    about the upright axis, then tilt, then roll; the camera looks along -z: stage.render.models.model_view). The front
    is `front(pts)`; up is from the third anchor to the middle of the first two (mouth to eyes). `offset` is added to
    the heading (0.14 is a three-quarter view, 25 degrees). None when the points say no direction."""
    try:
        p = np.asarray(pts, np.float64)
        if p.shape != (3, 3) or not np.isfinite(p).all():
            return None
    except (TypeError, ValueError):
        return None
    n = np.cross(p[1] - p[0], (p[0] + p[1]) / 2.0 - p[2])
    if float(np.linalg.norm(n)) < 1.0e-9:
        return None
    f = n / np.linalg.norm(n)
    turn = math.atan2(-f[0], f[2])
    tilt = math.atan2(f[1], math.hypot(f[0], f[2]))
    cy, sy, cx, sx = math.cos(turn), math.sin(turn), math.cos(tilt), math.sin(tilt)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    up = rx @ ry @ ((p[0] + p[1]) / 2.0 - p[2])
    roll = math.atan2(-up[0], up[1])
    t = (turn / math.pi + float(offset) + 1.0) % 2.0 - 1.0
    return dict(turn=t, tilt=min(max(tilt / (math.pi / 2.0), -1.0), 1.0), roll=min(max(roll / math.pi, -1.0), 1.0))


def align(incoming, outgoing):
    """dict(s, r, t, clamped, error) for a morph from `outgoing` to `incoming` (each a 3 x 3 array in its name set's
    order): the similarity that puts the incoming model's anchors on the outgoing model's. Always a turn, never a
    mirror image: a face stays a face, and (both named by the same rule, see `front`) it keeps looking the way the
    other one looks. Three points cannot tell a face from the same face seen from behind, so there is no guessing
    here: the tools that place anchors name them from the picture (stage.anchor_agent.upright, the Anchors sheet).
    `clamped`: the scale was outside SCALE_RANGE and was held (a whole figure against a head: the faces then meet in
    place and angle, not in size). `error`: how far apart the anchors still are."""
    inc, out = np.asarray(incoming, np.float64), np.asarray(outgoing, np.float64)
    s, r, t = solve(inc, out)
    s2 = min(max(s, SCALE_RANGE[0]), SCALE_RANGE[1])
    if s2 != s:                                       # the held scale turns about the triangles' middles
        t = out.mean(0) - s2 * r @ inc.mean(0)
    err = float(np.linalg.norm((s2 * (r @ inc.T)).T + t - out, axis=1).max())
    return dict(s=s2, r=r, t=t, clamped=s2 != s, error=err)


def _rotvec(r):
    c = min(max((float(np.trace(r)) - 1.0) / 2.0, -1.0), 1.0)
    ang = math.acos(c)
    if ang < 1.0e-9:
        return np.zeros(3)
    if math.pi - ang < 1.0e-6:                        # half a turn: the axis from the symmetric part
        m = (r + np.eye(3)) / 2.0
        ax = np.sqrt(np.maximum(np.diag(m), 0.0))
        i = int(np.argmax(ax))
        ax = m[i] / max(ax[i], 1.0e-12)
        return ax / np.linalg.norm(ax) * ang
    ax = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / (2.0 * math.sin(ang))
    return ax * ang


def _rot(v):
    ang = float(np.linalg.norm(v))
    if ang < 1.0e-12:
        return np.eye(3)
    k = v / ang
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def matrix(al, w=1.0, pivot=None):
    """The 4 x 4 matrix of `w` (0..1) of an alignment: w 1 the whole of it, w 0 nothing (the identity), and between
    them the turn about one axis at an even rate, the scale by even ratios and the move in a straight line of the
    `pivot` (the incoming model's anchor middle: it is what the eye follows)."""
    w = min(max(float(w), 0.0), 1.0)
    s = math.exp(w * math.log(al["s"]))
    r = _rot(w * _rotvec(al["r"]))
    pivot = np.zeros(3) if pivot is None else np.asarray(pivot, np.float64)
    goal = al["s"] * al["r"] @ pivot + al["t"]                    # where the pivot ends up at w 1
    here = pivot + w * (goal - pivot)
    m = np.eye(4)
    m[:3, :3] = s * r
    m[:3, 3] = here - s * r @ pivot
    return m


def glide(t):
    """How far the shared frame has gone from the outgoing model's pose (0) to the incoming model's (1) at `t` of the
    change: smoothly, at rest at both ends."""
    t = min(max(float(t), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


class Glide:
    """One aligned change, ready to be asked every frame (`at`): the outgoing and the incoming model's matrices and the
    anchors' middle at `t`. At every moment the two models' anchors lie on each other; at t 0 the outgoing model is in
    its own pose (its matrix the identity) and at t 1 the incoming one is, so the change starts and ends on the plain
    models exactly. Between, the pair glides from the one pose to the other (`glide`, `matrix`)."""

    def __init__(self, al, incoming):
        inc = np.asarray(incoming, np.float64)
        self.al = al
        self.pivot = inc.mean(0)
        self.goal = al["s"] * al["r"] @ self.pivot + al["t"]
        self.rotvec = _rotvec(al["r"])
        self.log_s = math.log(al["s"])
        self.undo = np.linalg.inv(matrix(al, 1.0))             # the outgoing model's space to the incoming model's

    def at(self, t):
        w = 1.0 - glide(t)
        s = math.exp(w * self.log_s)
        tb = np.eye(4)
        tb[:3, :3] = s * _rot(w * self.rotvec)
        here = self.pivot + w * (self.goal - self.pivot)
        tb[:3, 3] = here - tb[:3, :3] @ self.pivot
        return tb @ self.undo, tb, here


def frames(al, incoming, t):
    """(TA, TB): the 4 x 4 matrices the outgoing and the incoming model are drawn with at `t` (see `Glide`)."""
    return Glide(al, incoming).at(t)[:2]


def centre(al, incoming, t):
    """Where the middle of the anchors is at `t`, in the space the models are drawn in (see `Glide`)."""
    return Glide(al, incoming).at(t)[2]


# ------------------------------------------------------------------ rays on the triangles
RAY_PIECE = 100_000             # triangles a ray is tried against at a time (what bounds a cast's memory)


def ray_hit(tris, origin, direction, index=False):
    """The first place the ray origin + k direction (k >= 0) meets the triangles (n x 3 x 3), or None. Moeller-Trumbore,
    RAY_PIECE triangles at a time. With `index`: (the place, which triangle)."""
    tris = np.asarray(tris).reshape(-1, 3, 3)
    o, d = np.asarray(origin, np.float64), np.asarray(direction, np.float64)
    d = d / np.linalg.norm(d)
    best, at = np.inf, -1
    for a in range(0, len(tris), RAY_PIECE):
        t = np.asarray(tris[a:a + RAY_PIECE], np.float64)
        e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        p = np.cross(d, e2)
        det = (e1 * p).sum(1)
        ok = np.abs(det) > 1.0e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = o - t[:, 0]
        u = (tv * p).sum(1) * inv
        q = np.cross(tv, e1)
        v = (q @ d) * inv
        k = (e2 * q).sum(1) * inv
        hit = ok & (u >= -1.0e-9) & (v >= -1.0e-9) & (u + v <= 1.0 + 1.0e-9) & (k >= 0.0)
        if hit.any():
            i = int(np.argmin(np.where(hit, k, np.inf)))
            if float(k[i]) < best:
                best, at = float(k[i]), a + i
    if at < 0:
        return None
    return (o + d * best, at) if index else o + d * best


class View:
    """A flat (orthographic) view of the model: the picture's right, its up and the way from the model to the eye, all
    unit vectors in the model's space, a square `size` pixels each way that shows `reach` each way from the middle."""

    def __init__(self, name, right, up, size=512, reach=1.05):
        self.name, self.size, self.reach = name, int(size), float(reach)
        self.right = np.asarray(right, np.float64) / np.linalg.norm(right)
        self.up = np.asarray(up, np.float64) / np.linalg.norm(up)
        self.eye = np.cross(self.right, self.up)

    def pixel(self, p):
        p = np.asarray(p, np.float64)
        k = self.size / (2.0 * self.reach)
        return np.stack([self.size / 2.0 + (p @ self.right) * k, self.size / 2.0 - (p @ self.up) * k], -1)

    def ray(self, px, py):
        k = (2.0 * self.reach) / self.size
        o = self.right * ((float(px) - self.size / 2.0) * k) + self.up * ((self.size / 2.0 - float(py)) * k) + self.eye * 4.0
        return o, -self.eye

    def pick(self, tris, px, py):
        """The surface point under pixel (px, py), or None where the picture is empty."""
        return ray_hit(tris, *self.ray(px, py))


def views(front, up=(0.0, 1.0, 0.0), size=512):
    """The three views an anchor is placed in: `front` (the eye on the side the face looks to), `side` (a quarter turn
    to the picture's right: the face in profile) and `quarter` (half way between)."""
    f, u = np.asarray(front, np.float64), np.asarray(up, np.float64)
    f = f / np.linalg.norm(f)
    r = np.cross(u, f)
    r = r / np.linalg.norm(r)
    u = np.cross(f, r)
    q = (f + r) / math.sqrt(2.0)
    return dict(front=View("front", r, u, size), side=View("side", -f, u, size), quarter=View("quarter", np.cross(u, q), u, size))


def triangulate(tris, vws, picks):
    """One anchor from pixels in two or more views ({view name: (px, py)}): each pixel's ray is cast on the triangles,
    and the hits should be one place. Returns (point, spread): the hit of the first view named that the others agree
    with best, and how far apart the hits are (0 for one view). None when no ray meets the model."""
    hits = [(n, vws[n].pick(tris, *xy)) for n, xy in picks.items() if n in vws]
    hits = [(n, h) for n, h in hits if h is not None]
    if not hits:
        return None
    if len(hits) == 1:
        return hits[0][1], 0.0
    pts = np.array([h for _, h in hits])
    spread = float(max(np.linalg.norm(a - b) for a in pts for b in pts))
    # a ray may graze past the place and land behind it: the place is the hit the other views' RAYS pass nearest to
    best, best_d = None, None
    for i, (n, h) in enumerate(hits):
        d = 0.0
        for m, xy in picks.items():
            if m == n or m not in vws:
                continue
            o, dr = vws[m].ray(*xy)
            d += float(np.linalg.norm(np.cross(h - o, dr)))
        if best_d is None or d < best_d - 1.0e-12:
            best, best_d = h, d
    return best, spread
