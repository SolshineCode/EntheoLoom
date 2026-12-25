"""The real things a picture falls on, for whatever plays with them: hands that touch them, small creatures that sit on them or hide behind them.

Everything here is worked out from the mapping alone (the shapes, their names and roles), once whenever it changes, beside the show. No graphics card, no camera.
All places are the output's pixels, y down. `place` tells where such a pixel lies in the measured room.

    f = Finder(); f.want(sset); f.now      the render thread's side: the newest Things, or None until the first is ready; never waits
    find(sset)                             the same at once

    Things.items, .walls   tuples of Thing. A thing lies on others (a leaf, a pot, a table), a wall does not. There may be no items; a mapping without any shape is one wall
    Things.label           uint8 (h, w): the n of the thing on top there, or outside of the nearest one; 0 when there are no things
    Things.lit             bool (h, w): some mapped surface is there; beside them nothing is shown
    Things.dist            float32 (h, w): px to that thing's visible outline, + outside, - inside; to a part of a pixel by edge()
    at(x, y)               n of the thing on top there, 0 none               top(x, y)    the Thing or wall on top there, None beside everything
    edge(x, y, n=None)     (px, py, nx, ny, d): the nearest point of an outline, the way out of the thing there, signed distance. n: of that one only
    perches(width)         [Perch(n, x, y, nx, ny, room)]: places on outlines that face up, `width` px apart; room: how far it goes on like that to either side
    named("big leaf")      the Thing or wall somebody means, by id, name, kind or a word for its size or place; None when nothing fits
    place(g, x, y)         (3,) where that pixel falls in the room, and the wall's number. g: blocks.Geometry (room.State.geometry)

What is known of a thing and what is guessed: `kind` comes from its name if that says something, else from its form. `dark` 0..1: how little light it throws back; cloth and
leaves much less than a wall. That is a guess by kind too, no measurement."""
import math
import threading
import time
from typing import NamedTuple

import numpy as np

KINDS = ("leaf", "plant", "ledge", "pot", "thing", "cloth", "ceiling", "wall")
_WORDS = dict(leaf=("leaf", "leaves", "blade", "frond", "petal"), plant=("plant", "bush", "tree", "flower", "fern", "palm", "monstera"),
              ledge=("table", "shelf", "desk", "ledge", "board", "sill", "bench", "cabinet", "sideboard", "piano", "sofa"),
              pot=("pot", "vase", "bowl", "cup", "jar", "glass", "bottle", "basket", "lamp"), cloth=("cloth", "curtain", "blanket", "tapestry", "sheet"))
_DARK = dict(leaf=0.75, plant=0.75, ledge=0.5, pot=0.5, thing=0.5, cloth=1.0, ceiling=0.1, wall=0.0)
_SKIP = frozenset("the a an on at of my".split())


class Leaf(NamedTuple):
    base: tuple                # where it begins, px
    tip: tuple
    width: float               # px, in its middle


class Thing(NamedTuple):
    n: int                     # its number in `label`, 1 and up; walls go on counting after the things
    id: int                    # the surface's
    name: str
    kind: str                  # one of KINDS
    rings: tuple               # closed curves, float (k, 2) each; holes too
    box: tuple                 # x0, y0, x1, y1 of what can be seen of it
    centre: tuple              # a place on it that can be seen, near its middle
    order: int                 # 0 is drawn first: a higher one lies in front of a lower one
    hides: bool                # something can be behind it: things yes, walls no
    axis: tuple                # (x, y) unit length: the way along it, from foot to tip
    foot: tuple                # its two ends, px. A leaf's foot is where it is joined to the rest; else the lower end
    tip: tuple
    long: float                # how many times longer than wide
    area: float                # share of the picture
    dark: float                # 0 throws back light like a wall .. 1 hardly any
    top: tuple                 # its upper edge, ((x, y), ...) from left to right, () when it has none to speak of
    spots: tuple = ()          # (x, y, px to the nearest edge): places on it that can be seen, spread out, the freest first
    leaves: tuple = ()         # Leaf ...: what a plant that was drawn as one shape consists of


class Perch(NamedTuple):
    n: int
    x: float
    y: float
    nx: float
    ny: float
    room: float


def _kind(name, wall, role, long_, w, h, area, leaves, top, fills=1.0):
    words = set("".join(c if c.isalpha() else " " for c in name.lower()).split())
    if role in ("cloth", "ceiling"):
        return role
    for k in KINDS[:4]:
        if words & set(_WORDS[k]):
            return "plant" if k == "leaf" and leaves > 1 else k
    if wall:
        return "cloth" if words & set(_WORDS["cloth"]) else "ceiling" if "ceiling" in words else "wall"
    if leaves > 2 or fills < 0.15 and leaves:                          # a branch: hardly anything of its box is filled
        return "plant"
    if top and w > 1.7 * h:
        return "ledge"
    return "leaf" if long_ > 1.9 else "pot" if area < 0.02 else "thing"


def _axis(pts, joined):
    """(axis, foot, tip, how many times longer than wide) from points spread over a shape; joined: where it hangs on the rest, or None."""
    mid = pts.mean(0)
    val, vec = np.linalg.eigh(np.cov((pts - mid).T) + np.eye(2) * 1e-6)
    a = vec[:, 1]
    if val[1] < 2.0 * val[0]:                                          # hardly longer than wide: it stands upright
        a = np.array([0.0, -1.0])
    to = mid - joined if joined is not None and np.hypot(*(mid - joined)) > 1 else np.array([0.0, -1.0])
    if a @ to < 0 or (abs(a @ to) < 1e-6 and a[0] < 0):
        a = -a
    t = (pts - mid) @ a
    ends = [pts[np.abs(t - np.percentile(t, q)) <= max(0.02 * np.ptp(t), 1.0)].mean(0) for q in (1.0, 99.0)]
    return a, ends[0], ends[1], math.sqrt(max(val[1], 1e-6) / max(val[0], 1e-6))


def _top(mask, x0, y0):
    """The upper edge when it runs fairly level over a good part of the width: what fingers can drum on."""
    h, w = mask.shape
    has = mask.any(0)
    if w < 12 or has.sum() < 8:
        return ()
    xs = np.nonzero(has)[0]
    ys = mask.argmax(0)[xs].astype(float)
    level = np.median(ys)
    ok = np.abs(ys - level - np.polyval(np.polyfit(xs, ys - level, 1), xs)) < max(0.10 * h, 3.0)
    slope = abs(np.polyfit(xs[ok], ys[ok], 1)[0]) if ok.sum() > 8 else 9.0
    if ok.sum() < 0.6 * w or slope > 0.45:
        return ()
    xs, ys = xs[ok], ys[ok]
    k = np.linspace(0, len(xs) - 1, min(24, len(xs))).astype(int)
    return tuple((float(xs[i] + x0 + 0.5), float(ys[i] + y0)) for i in k)


def _spots(pts, deep, most):
    """Places spread over a shape, away from its edges."""
    out, left = [], np.minimum(deep, 0.6 * float(deep.max())) + 1e-3
    free = left.copy()
    for _ in range(most):
        i = int(np.argmax(free))
        if free[i] <= 0.25 * left.max():
            break
        out.append((float(pts[i, 0]), float(pts[i, 1]), float(deep[i])))
        far = np.hypot(*(pts - pts[i]).T)
        free = np.where(far < 1.3 * left[i], 0.0, free)
    return tuple(out)


def _leaves(mask, x0, y0):
    """The leaves of a shape, by stage.mapping.ways, at half size."""
    import cv2
    from . import ways as W
    small = mask[::2, ::2].astype(np.uint8)
    if min(small.shape) < 12:
        return ()
    along, across, leaf, many = W._leaves(small, W._way(small, cv2, np), 0, cv2, np)
    out = []
    for i in range(1, min(many, 48) + 1):
        ys, xs = np.nonzero((leaf == i) & (small > 0))
        if len(ys) < 30:
            continue
        a, c = along[ys, xs], across[ys, xs]
        lo, hi, mid = a < 0.07, a > 0.93, np.abs(a - 0.5) < 0.1
        if not (lo.any() and hi.any() and mid.any()):
            continue
        base, tip = (((xs[m].mean() * 2 + x0 + 1), (ys[m].mean() * 2 + y0 + 1)) for m in (lo, hi))
        size = math.hypot(tip[0] - base[0], tip[1] - base[1])
        out.append(Leaf(tuple(map(float, base)), tuple(map(float, tip)), float(np.ptp(c[mid])) * size))
    return tuple(sorted(out, key=lambda l: -math.hypot(l.tip[0] - l.base[0], l.tip[1] - l.base[1])))


class Things:
    def __init__(self, items, walls, label, dist, output, lit=None):
        self.items, self.walls, self.label, self.dist, self.output = tuple(items), tuple(walls), label, dist, output
        self.lit = lit if lit is not None else np.ones((output[1], output[0]), bool)      # (h, w): where light falls on something that is mapped; a gap of a few px counts as closed
        self.all = self.items + self.walls                               # all[n - 1]
        self._cuts = [dict(rings=t.rings) for t in self.all]

    def at(self, x, y):
        i, j = int(math.floor(x)), int(math.floor(y))
        w, h = self.output
        return int(self.label[j, i]) if 0 <= i < w and 0 <= j < h and self.dist[j, i] < 0 else 0

    def top(self, x, y):
        from .cutout import inside
        n = self.at(x, y)
        if n:
            return self.all[n - 1]
        return next((w for w in reversed(self.walls) if inside(self._cuts[w.n - 1], x, y)), None)

    def _over(self, x, y, t):
        n = self.at(x, y)
        return bool(n) and self.all[n - 1].order >= t.order

    def edge(self, x, y, n=None):
        from .cutout import inside
        if n is None:
            i, j = min(max(int(x), 0), self.output[0] - 1), min(max(int(y), 0), self.output[1] - 1)
            n = int(self.label[j, i])
        if not n:
            return None
        best = None
        for r in self.all[n - 1].rings:
            d = np.roll(r, -1, 0) - r
            t = np.clip((((x, y) - r) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
            q = r + d * t[:, None]
            far = np.hypot(q[:, 0] - x, q[:, 1] - y)
            k = int(np.argmin(far))
            if best is None or far[k] < best[0]:
                best = (float(far[k]), q[k], d[k])
        far, q, d = best
        nx, ny = float(d[1]), float(-d[0])
        s = max(math.hypot(nx, ny), 1e-9)
        nx, ny = nx / s, ny / s
        if inside(self._cuts[n - 1], q[0] + 0.7 * nx, q[1] + 0.7 * ny):
            nx, ny = -nx, -ny
        return float(q[0]), float(q[1]), nx, ny, -far if inside(self._cuts[n - 1], x, y) else far

    def perches(self, width=24.0):
        out = []
        w, h = self.output
        for t in self.items:
            for r in t.rings:
                d = np.roll(r, -1, 0) - r
                s = np.concatenate([[0], np.cumsum(np.hypot(*d.T))])
                loop, many = np.vstack([r, r[:1]]), int(s[-1] / width)
                if many < 3:
                    continue
                q = np.stack([np.interp(np.arange(many) * s[-1] / many, s, loop[:, k]) for k in (0, 1)], 1)
                flat = np.roll(q, -1, 0) - np.roll(q, 1, 0)
                flat /= np.maximum(np.hypot(*flat.T), 1e-9)[:, None]
                up = np.abs(flat[:, 0]) > 0.75
                got = []
                for i in np.nonzero(up)[0]:
                    x, y = q[i]
                    nx, ny = (flat[i, 1], -flat[i, 0]) if flat[i, 0] > 0 else (-flat[i, 1], flat[i, 0])
                    if not (width < x < w - width and width < y < h) or self._over(x, y - 0.4 * width, t) or self.at(x + 3 * -nx, y + 3 * -ny) != t.n:
                        continue                                      # the lower side of it, off the picture, or covered by another thing
                    got.append((i, x, y, float(nx), float(ny)))
                on = {g[0] for g in got}
                for i, x, y, nx, ny in got:
                    side = [next((k for k in range(1, many) if (i + s_ * k) % many not in on), many) for s_ in (-1, 1)]
                    out.append(Perch(t.n, float(x), float(y), nx, ny, min(side) * width))
        return out

    def named(self, what):
        if isinstance(what, (int, float)) and not isinstance(what, bool):
            if not math.isfinite(what):
                return None
            return next((t for t in self.all if t.id == int(what)), None)
        words = [w for w in "".join(c if c.isalnum() else " " for c in str(what).lower()).split() if w not in _SKIP]
        if not words:
            return None
        w, h = self.output
        sizes = {"big": lambda t: t.area, "large": lambda t: t.area, "biggest": lambda t: t.area, "small": lambda t: -t.area, "little": lambda t: -t.area, "left": lambda t: -t.centre[0],
                 "right": lambda t: t.centre[0], "upper": lambda t: -t.centre[1], "top": lambda t: -t.centre[1], "lower": lambda t: t.centre[1], "bottom": lambda t: t.centre[1],
                 "middle": lambda t: -math.hypot(t.centre[0] - w / 2, t.centre[1] - h / 2)}
        names = {t.n: set("".join(c if c.isalnum() else " " for c in t.name.lower()).split()) for t in self.all}

        def fits(t, word):
            if word in names[t.n]:
                return 3
            if word == str(t.id):
                return 2
            kind = next((k for k in KINDS if word in (k, k + "s") or word in _WORDS.get(k, ())), None)
            return 1 if kind == t.kind or word in ("thing", "things", "object") and t.hides else 0
        exact = next((t for t in self.all if t.name.lower() == str(what).strip().lower()), None)
        if exact is not None:
            return exact
        nouns = [x for x in words if x not in sizes]
        some = [(sum(fits(t, x) for x in nouns), t) for t in self.all if all(fits(t, x) for x in nouns)]
        if not some:
            return None
        for x in words:
            if x in sizes and x not in nouns:                          # "big leaf": of all leaves, however they are named
                return max((t for _, t in some), key=sizes[x])
        most = max(s for s, _ in some)
        return max((t for s, t in some if s == most), key=lambda t: t.area)


def place(g, x, y):
    from .blocks import on_walls
    at, who = on_walls(g, np.array([[x, y]], float))
    return (at[0], int(who[0])) if who[0] >= 0 else (np.asarray(g.middle, float), 0)


def find(sset):
    """Things of a mapping. Needs OpenCV."""
    import cv2
    from . import cutout as K
    from .nearfield import rings
    W, H = int(sset.output[0]), int(sset.output[1])
    parts = rings(sset) or [(0, "wall", [[(0, 0), (W, 0), (W, H), (0, H)]])]
    about = {s["id"]: s for s in sset.surfaces}
    order = {k: i for i, k in enumerate(p[0] for p in parts)}
    parts = [p for p in parts if p[1] == "thing"][:200] + [p for p in parts if p[1] != "thing"][:50]
    masks = []
    for sid, kind, rs in parts:                                        # each in its own box
        a = np.concatenate([np.asarray(r, float) for r in rs])
        x0, y0 = (max(int(math.floor(v)) - 1, 0) for v in a.min(0))
        x1, y1 = min(int(math.ceil(a[:, 0].max())) + 1, W), min(int(math.ceil(a[:, 1].max())) + 1, H)
        if x1 - x0 < 3 or y1 - y0 < 3:
            masks.append(None)
            continue
        m = np.asarray(K.raster(dict(rings=[[(x - x0, y - y0) for x, y in r] for r in rs]), (x1 - x0, y1 - y0), (x1 - x0, y1 - y0)))[::-1] > 127
        masks.append((x0, y0, m))
    keep = [k for k, m in enumerate(masks) if m is not None and m[2].sum() >= 30]
    parts, masks = [parts[k] for k in keep], [masks[k] for k in keep]
    on = np.zeros((H, W), np.uint8)
    for n in sorted(range(len(parts)), key=lambda k: order[parts[k][0]]):
        if parts[n][1] == "thing":
            x0, y0, m = masks[n]
            on[y0:y0 + m.shape[0], x0:x0 + m.shape[1]][m] = n + 1
    dist, label = np.full((H, W), float(W + H), np.float32), on.copy()
    if on.any():
        d, lab = cv2.distanceTransformWithLabels((on == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        of = np.zeros(int(lab.max()) + 1, np.uint8)
        of[lab[on > 0]] = on[on > 0]
        label, dist = of[lab], np.maximum(d - 0.5, 0.0).astype(np.float32)
    out = []
    for n, ((sid, kind, rs), (x0, y0, m)) in enumerate(zip(parts, masks), 1):
        time.sleep(0.001)                                              # the show gets its turn
        wall, s = kind != "thing", about.get(sid, {})
        seen = m if wall else on[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] == n
        if wall:                                                       # a wall is seen where nothing lies on it
            seen = m & (on[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] == 0)
        seen = seen if seen.sum() >= 30 else m
        inner = cv2.distanceTransform(np.pad(seen.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        if not wall:
            here = on[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] == n
            dist[y0:y0 + m.shape[0], x0:x0 + m.shape[1]][here] = -np.maximum(inner[here] - 0.5, 0.01)
        step = max(1, int(math.sqrt(seen.sum() / 4000)))
        ys, xs = np.nonzero(seen[::step, ::step])
        pts = np.stack([xs * step + x0 + 0.5, ys * step + y0 + 0.5], 1).astype(float)
        if len(pts) < 4:
            ys, xs = np.nonzero(seen)
            pts = np.stack([xs + x0 + 0.5, ys + y0 + 0.5], 1).astype(float)
        mid = pts.mean(0)
        deep = inner[np.clip((pts[:, 1] - y0).astype(int), 0, m.shape[0] - 1), np.clip((pts[:, 0] - x0).astype(int), 0, m.shape[1] - 1)]
        centre = pts[int(np.argmax(np.minimum(deep, 0.35 * deep.max()) / max(float(deep.max()), 1e-6) - np.hypot(*(pts - mid).T) / (W + H)))]
        joined = None
        if not wall:                                                   # it hangs on what it touches: another thing beside it
            ring = cv2.dilate(np.pad(seen.astype(np.uint8), 4), np.ones((7, 7), np.uint8))[4:-4, 4:-4] > 0
            other = ring & ~seen & (on[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] > 0)
            if other.sum() > 12:
                yy, xx = np.nonzero(other)
                joined = np.array([xx.mean() + x0, yy.mean() + y0])
        a, foot, tip, long_ = _axis(pts, joined)
        ys, xs = np.nonzero(seen)
        box = (int(xs.min()) + x0, int(ys.min()) + y0, int(xs.max()) + x0 + 1, int(ys.max()) + y0 + 1)
        area = float(seen.sum()) / (W * H)
        leaves = () if wall else _leaves(seen, x0, y0)
        top = () if wall else _top(seen, x0, y0)
        fills = float(seen.sum()) / max((box[2] - box[0]) * (box[3] - box[1]), 1)
        if not wall and fills < 0.20:                   # stems with leaves at their ends, drawn as one shape
            from .stories import blades
            got, at = blades(seen, x0, y0)
            if len(got) > len(leaves):
                leaves = tuple(Leaf(*l) for l in got)
                foot = at
        name, role = str(s.get("name") or ""), s.get("role", "auto")
        k = _kind(name, wall, role, long_, box[2] - box[0], box[3] - box[1], area, len(leaves), top, fills)
        out.append(Thing(n, sid, name, k, tuple(np.asarray(r, float) for r in rs), box, tuple(map(float, centre)), order[sid], not wall, tuple(map(float, a)), tuple(map(float, foot)),
                         tuple(map(float, tip)), float(long_), area, _DARK[k], top, _spots(pts, deep, 40 if wall else 12), leaves if k in ("plant", "leaf") else ()))
    lit = np.zeros((H, W), np.uint8)
    for x0, y0, m in masks:
        lit[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] |= m.astype(np.uint8)
    few = max(int(W / 120), 1) * 2 + 1
    lit = cv2.morphologyEx(cv2.copyMakeBorder(lit, few, few, few, few, cv2.BORDER_REPLICATE), cv2.MORPH_CLOSE, np.ones((few, few), np.uint8))[few:-few, few:-few] > 0
    return Things([t for t in out if t.hides], [t for t in out if not t.hides], label, dist, (W, H), lit)


class Finder:
    """Asked every frame, never waits. One for the whole Stage: stage.mapping.room.State.things."""

    def __init__(self, threaded=True):
        self.threaded, self.lock = threaded, threading.Lock()
        self.now, self.error = None, ""
        self._asked, self._next, self._busy, self._done = None, None, False, None      # _done: the job that `now` came from

    def want(self, sset):
        rev = (id(sset), sset.rev, tuple(sset.output))
        if rev == self._asked:
            return self.now
        self._asked = rev
        from .nearfield import key_of
        import pickle
        job = (key_of(sset), pickle.dumps({s["id"]: s.get("name") for s in sset.enabled()}))
        with self.lock:
            self._next = job
            if self._busy:
                return self.now
            self._busy = True
        if self.threaded:
            threading.Thread(target=self._work, name="things", daemon=True).start()
        else:
            self._work()
        return self.now

    def ready(self, sset):
        """Any thread: True when `now` belongs to this very mapping, as it is. The render thread has to have asked for it (want)."""
        with self.lock:
            return not self._busy and self._next is None and self._asked == (id(sset), sset.rev, tuple(sset.output))

    def _work(self):
        import pickle
        from .nearfield import from_key
        while True:
            with self.lock:
                job, self._next = self._next, None
                if job is None:
                    self._busy = False
                    return
            if job == self._done and self.now is not None:             # only the pictures on the shapes changed, not the shapes
                continue
            self._done = job
            try:
                sset = from_key(job[0])
                names = pickle.loads(job[1])                            # our own bytes, made a moment ago in this process
                for s in sset.surfaces:
                    s["name"] = names.get(s["id"]) or ""
                self.now, self.error = find(sset), ""
            except Exception as ex:                                    # noqa: BLE001  without OpenCV, or a broken shape: nobody plays
                self.now, self.error = None, f"{type(ex).__name__}: {ex}"[:200]
