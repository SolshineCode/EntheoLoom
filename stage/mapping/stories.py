"""Small stories of twenty to forty seconds with the real things: a hand touches a plant, and the light goes on from there by itself.

    leaf    A hand comes out of the wall and strokes a leaf from its tip to its stem. The leaf fills with light and trembles; the light runs down the stem, as a drop would, and the pot fills
            with it from below. Then the plant thanks: one after the other its leaves open their veins, and out of its light the room comes back. What one should feel: that the plant was waiting for it, and drinks.
    pot     A hand is laid on the pot, two where there is a wall for both arms. Under it the pot fills with light. When it is full the hands let go, and the light rises through the stems into
            one leaf after the other. What one should feel: warmth that is given, and goes on without the one who gave it.

    play.tell("leaf")     handplay.Player begins it at the next bar; ValueError says what is missing
    pairs(t), pair(t)     (plant, pot) of things.Things, all or the likeliest or None
    way(t, plant, a, pot) float (k, 2): from the place a through the plant's own shape to where it stands in the pot
    Story.frame(dt, t)    once a frame -> Light or None, which stage.mapping.touches gives to the neon's shader

The light only ever starts where a finger truly was, and it stays on the plant and on the pot. Everything follows curves of time without corners: nothing flashes."""
import heapq
import math
from typing import NamedTuple

import numpy as np

STORIES = ("leaf", "pot")
PACE = 1.4                                                              # how much slower the hand comes and leaves than in play
HUSH, BACK = 3.2, 13.0                                                  # seconds in which the room goes dark, before the hand comes; and in which it comes back
STEPS = 16                                                             # places of a way, for the shader
MANY = 3                                                               # ways and leaves at once


class Run(NamedTuple):
    way: np.ndarray            # (STEPS, 2) px
    long: float                # px
    head: float                # how far the light has come, px
    tail: float                # how long it glows behind that, px
    bright: float              # 0..1
    hot: float = 0.0           # 1 golden .. 0 the wall's own colour


NONE = Run(np.zeros((STEPS, 2)), 1.0, 0.0, 1.0, 0.0)


class Light(NamedTuple):
    plant: object              # things.Thing
    pot: object
    level: float               # 0..1, of all of it
    runs: tuple = ()           # Run ...
    blooms: tuple = ()         # leaves that glow: (x px, y px, radius px, 0..1)
    fill: float = 0.0          # how full the pot is
    hush: float = 0.0          # how far the rest of the room has gone dark
    veins: tuple = ()          # (things.Leaf, how far its veins are open 0..1) ...
    back: float = 0.0          # how far the room has come back, from the plant outwards, 0..1
    size: tuple = (1920, 1080)
    gold: tuple = (0.0, 0.0, 1.0, 0.0)      # where a leaf is golden from the touch: x, y, how far (px), how much 0..1


def _gently(x):
    """Nearly even in its middle: for what one shall see happen all the time."""
    x = min(max(x, 0.0), 1.0)
    return 0.6 * x + 0.4 * x * x * (3.0 - 2.0 * x)


def _smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


# ------------------------------------------------------------------ the ways through a plant

class Walk:
    """How far every place of a shape is from one place of it, along the shape. Small gaps are bridged, the middle of a stem is preferred."""

    def __init__(self, mask, most=240):
        import cv2
        self.k = max(int(math.ceil(max(mask.shape) / most)), 1)
        k = self.k
        h, w = (int(math.ceil(v / k)) for v in mask.shape)
        full = np.zeros((h * k, w * k), np.uint8)
        full[:mask.shape[0], :mask.shape[1]] = mask
        small = full.reshape(h, k, w, k).max((1, 3))
        deep = cv2.distanceTransform(np.pad(small, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        near = cv2.dilate(small, np.ones((7, 7), np.uint8)) > 0
        self.on = small > 0
        self.cost = np.where(self.on, 1.0 + 1.5 / (0.5 + deep), np.where(near, 14.0, np.inf))

    def cell(self, x, y):
        ys, xs = np.nonzero(self.on)
        i = int(np.argmin((xs + 0.5 - x / self.k) ** 2 + (ys + 0.5 - y / self.k) ** 2))
        return int(ys[i]), int(xs[i])

    def far(self, x, y):
        """(distance of every cell, the cell before it) from the place nearest to (x, y)."""
        h, w = self.cost.shape
        cost, dist, prev = self.cost.ravel().tolist(), [math.inf] * (h * w), [-1] * (h * w)
        r, c = self.cell(x, y)
        dist[r * w + c], heap = 0.0, [(0.0, r * w + c)]
        around = [(dy, dx, math.hypot(dy, dx)) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
        while heap:
            d, i = heapq.heappop(heap)
            if d > dist[i]:
                continue
            r, c = divmod(i, w)
            for dy, dx, long_ in around:
                y1, x1 = r + dy, c + dx
                if 0 <= y1 < h and 0 <= x1 < w:
                    j = y1 * w + x1
                    q = d + long_ * 0.5 * (cost[i] + cost[j])
                    if q < dist[j]:
                        dist[j], prev[j] = q, i
                        heapq.heappush(heap, (q, j))
        return np.array(dist).reshape(h, w), prev

    def back(self, prev, x, y):
        """(k, 2) px: from the place nearest to (x, y) to where `far` began."""
        w = self.cost.shape[1]
        r, c = self.cell(x, y)
        i, out = r * w + c, []
        while i >= 0:
            out.append(((i % w + 0.5) * self.k, (i // w + 0.5) * self.k))
            i = prev[i]
        return np.array(out, float)


def even(p, n=STEPS, soft=3):
    """A curve without the steps of its cells, in n places at equal distances."""
    p = np.asarray(p, float)
    if len(p) < 2:
        return np.repeat(p[:1], n, 0)
    for _ in range(soft if len(p) > 4 else 0):
        q = np.pad(p, ((1, 1), (0, 0)), mode="edge")
        p = np.concatenate([p[:1], (0.25 * q[:-2] + 0.5 * q[1:-1] + 0.25 * q[2:])[1:-1], p[-1:]])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    u = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(u, s, p[:, 0]), np.interp(u, s, p[:, 1])], 1)


def blades(mask, x0=0, y0=0):
    """([(base, tip, width)], foot) of a branch drawn as one shape: where it is much wider than its stems there is a leaf; its foot is where the ways between the leaves meet. px, as things.Leaf."""
    import cv2
    m = np.pad(mask.astype(np.uint8), 2)
    deep = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    ridge = deep[(deep >= cv2.dilate(deep, np.ones((3, 3), np.uint8)) - 1e-3) & (deep > 0)]
    if len(ridge) < 8:
        return [], None
    r = 1.5 * float(np.median(ridge)) + 0.5                            # wider than most of it
    size = 2 * int(math.ceil(r)) + 1
    wide = cv2.dilate((deep > r).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))) & m
    many, lab, stat, mid = cv2.connectedComponentsWithStats(wide)
    big = [i for i in range(1, many) if max(stat[i, 2:4]) > 5.0 * r and stat[i, 4] > 14.0 * r * r]
    big = sorted(big, key=lambda i: -stat[i, 4])[:6]
    if not big:
        return [], None
    walk = Walk(m)
    fars = {i: walk.far(*mid[i])[0] for i in big}

    def meet(some):
        if len(some) < 3:                                              # two leaves meet anywhere between them: the lowest place of the shape then
            ys, xs = np.nonzero(m)
            return np.array([xs[ys >= ys.max() - 2].mean(), ys.max()], float)
        q = np.unravel_index(int(np.argmin(np.where(walk.on, sum(fars[i] for i in some), np.inf))), walk.on.shape)
        return np.array([(q[1] + 0.5) * walk.k, (q[0] + 0.5) * walk.k])
    foot = meet(big)
    real = [i for i in big if stat[i, 4] > 0.2 * stat[big[0], 4] or math.dist(mid[i], foot) > 1.6 * max(stat[i, 2:4])]      # where stems cross it is wide too: a small spot there is no leaf
    if len(real) < len(big):
        big, foot = real, meet(real)
    far, out = walk.far(*foot)[0], []
    for i in big:
        ys, xs = np.nonzero(lab == i)
        d = far[np.minimum(ys // walk.k, far.shape[0] - 1), np.minimum(xs // walk.k, far.shape[1] - 1)]
        ok = np.isfinite(d)
        if ok.sum() < 20:
            continue
        ys, xs, d = ys[ok], xs[ok], d[ok]
        base, tip = (np.array([xs[s].mean(), ys[s].mean()]) for s in (d <= np.percentile(d, 1.5), d >= np.percentile(d, 98.5)))
        out.append((tuple(map(float, base - 2 + (x0, y0))), tuple(map(float, tip - 2 + (x0, y0))), 2.0 * float(deep[ys, xs].max())))
    return out, tuple(map(float, foot - 2 + (x0, y0)))


def pairs(t, only=None):
    """[(plant, pot), ...]: plants whose leaves are known and what stands under their feet, the likeliest first. only: the surface id of the one or the other."""
    got = []
    w, h = t.output
    for x in t.items:
        if x.kind != "plant" or not x.leaves:
            continue
        x0, y0, x1, y1 = x.box
        ys, xs = np.nonzero((t.label[y0:y1, x0:x1] == x.n) & (t.dist[y0:y1, x0:x1] < 0))
        if not len(ys):
            continue
        for q in t.items:
            wide, high = q.box[2] - q.box[0], q.box[3] - q.box[1]
            if q is x or q.kind in ("leaf", "plant") or q.area * w * h < 0.45 * wide * high or q.box[3] < x.foot[1] + 0.03 * h or only not in (None, x.id, q.id):
                continue
            k = int(np.argmin((xs + x0 - 0.5 * (q.box[0] + q.box[2])) ** 2 + (ys + y0 - q.box[1]) ** 2))
            foot = float(xs[k] + x0) + 0.5, float(ys[k] + y0) + 0.5       # where it goes into this pot
            if foot[1] < x.foot[1] - 0.02 * h:                         # its stems meet lower than that: this only stands behind it
                continue
            d = math.hypot(max(q.box[0] - foot[0], 0.0, foot[0] - q.box[2]), q.box[1] - foot[1])
            if d < 0.16 * h:
                thin = x.area * w * h < 0.2 * (x.box[2] - x.box[0]) * (x.box[3] - x.box[1])
                got.append((not x.name.lower().startswith("plant") and not thin, d, x.n, x._replace(foot=foot), q))      # a branch one sees between is surely a plant; a broad shape may be anything
    return [g[3:] for g in sorted(got, key=lambda g: g[:3])]


def stands(t, x):
    """Whether light from its leaves only ever goes down to its foot. If not, that is no pot but another leaf that hangs on a stem. Takes some milliseconds: in the thread that thinks."""
    ways = [way(t, x, l.base) for l in x.leaves]
    return sum(p[:, 1].max() > x.foot[1] + 0.02 * t.output[1] for p in ways) < 0.5 * len(ways)


def pair(t):
    return next((p for p in pairs(t) if stands(t, p[0])), None)


def _walked(t, x):
    """The plant's Walk and the way from everywhere to its foot, once for a mapping."""
    known = t.__dict__.setdefault("_walked", {})
    if (x.n, x.foot) not in known:
        x0, y0, x1, y1 = x.box
        mask = (t.label[y0:y1, x0:x1] == x.n) & (t.dist[y0:y1, x0:x1] < 0)
        walk = Walk(mask)
        known[x.n, x.foot] = walk, walk.far(x.foot[0] - x0, x.foot[1] - y0)[1]
    return known[x.n, x.foot]


def way(t, x, a, pot=None, n=STEPS):
    """(n, 2) px: from a along the plant to its foot."""
    walk, prev = _walked(t, x)
    return even(walk.back(prev, a[0] - x.box[0], a[1] - x.box[1]) + x.box[:2], n)


def _long(p):
    return max(float(np.hypot(*np.diff(p, axis=0).T).sum()), 1.0)


# ------------------------------------------------------------------ the stories

class Story:
    TOUCH = dict(leaf=3.2, pot=6.6)                                    # seconds the hand stays on it

    def __init__(self, name, play, t, only=None):
        if name not in STORIES:
            raise ValueError("a story is one of " + ", ".join(STORIES))
        self.pairs = pairs(t, only)
        if not self.pairs:
            raise ValueError("this story needs a plant with leaves that stands in a pot; name them so in the mapping if they are there")
        self.name, self.play, self.t = name, play, t
        self.plant, self.pot = self.pairs[0]
        self.plan, self.over, self.level, self.since, self.hush = None, None, 1.0, 0.0, 0.0
        self.leaf, self.ways, self.start = None, (), None
        self.size = tuple(t.output)

    # beside the show: which arm can do it

    def think(self, t, space, hands):
        """(hand, what Player._choose gives) or None: with the first plant that an arm can reach. In the thread that thinks."""
        try:
            for self.plant, self.pot in self.pairs[:6]:
                if stands(t, self.plant):
                    got = self._think(t, space, hands)
                    if got is not None:
                        return got
        finally:
            self.play.size = 1.0
        return None

    def _think(self, t, space, hands):
        from . import arm as A
        from .handplay import Plan, Target
        play, x, pot = self.play, self.plant, self.pot
        w, h = t.output
        inner = lambda l: 0.04 * w < l.tip[0] < 0.96 * w and 0.05 * h < l.tip[1] < 0.95 * h
        leaves = sorted((l for l in x.leaves if inner(l)), key=lambda l: -math.dist(l.base, l.tip) * l.width * _long(way(t, x, l.base)))      # a long way is a drop that one sees run
        self.ways = tuple(way(t, x, l.base, pot) for l in leaves[:MANY])
        self.shown = tuple(leaves[:MANY])
        if self.name == "leaf":
            for l in leaves[:MANY]:
                whole = way(t, x, l.tip, pot, 48)                      # from its tip through its middle to the stem
                k = max(int(np.argmin(np.hypot(*(whole - l.base).T))), 4)
                path = tuple(map(tuple, even(whole[:k + 1], 9, 1)[2:-1].tolist()))
                fits = 2.5 * math.dist(l.base, l.tip) / max(0.5 * w * play.room.values["room_hand_big"], 1.0)      # no giant beside a small leaf
                for play.size in sorted((1.0, 0.86, 0.74, 0.62), key=lambda q: abs(q - fits)):
                    for hand in (int(l.tip[0] > 0.5 * w), int(l.tip[0] <= 0.5 * w)):
                        target = Target(x, *path[0], path=path, long=self.TOUCH["leaf"], pace=PACE, clear=tuple(map(tuple, whole[2:k + 12:2].tolist())))
                        root = play._root_for("stroke", target, hand, t, space, hands)
                        if root is not None:
                            self.leaf = l
                            return hand, ([(hand, target, root, 0.0)], None)
            return None
        x0, y0, x1, y1 = pot.box
        parts, lines = [], []
        for hand in (1, 0):
            for u, v in ((0.12, 0.40), (0.12, 0.55), (0.22, 0.30), (0.30, 0.45), (0.12, 0.25), (0.40, 0.40)):
                at = (x1 - u * (x1 - x0) if hand else x0 + u * (x1 - x0), y0 + v * (y1 - y0))
                target = Target(pot, *map(float, at), long=self.TOUCH["pot"], pace=PACE, answer="none")
                root = play._root_for("hold", target, hand, t, space, hands)
                if root is None:
                    continue
                line = play._line(Plan("hold", hand, target, 0.0, play.spb, root), 0.0, space)
                if lines and A.apart(lines[0], line) <= 0.05:
                    continue
                parts.append((hand, target, root, 0.0))
                lines.append(line)
                break
        return (parts[0][0], (parts, None)) if parts else None

    # once a frame

    def frame(self, dt, t):
        """The light now, None before the hand comes; while it comes the room goes quiet."""
        play = self.play
        if self.over is None and (t is not self.t or not play.on):
            self.over = True                                           # another room, or switched off: it fades
        if self.plan is None and self.over is None:
            self.plan = next((p for p in play.plans.values() if p.name in ("stroke", "hold") and p.target.long > 0 and p.target.thing in (self.plant, self.pot)), None)
            if self.plan is None:
                if all(a[1] is not self for a in play.asked):
                    self.over = True                                   # no arm could do it: play.error says so
                return None
        if self.plan is not None and self.plan.quit is not None and self.start is None:
            self.over = True
        if self.over:
            self.since += dt
        fade = 1.0 - _smooth(self.since / 1.2)
        if self.start is None:
            if self.plan is None:
                return None
            s = (self.play.beat - self.plan.hit) * self.plan.beat
            if self.over or self.plan.done < 1 or s < 0:
                self.hush = max(self.hush, _gently((s + self.plan.come + HUSH) / (HUSH + 0.3))) if not self.over else self.hush
                return Light(self.plant, self.pot, 0.0, hush=self.hush * fade, size=self.size)
            self.start = 0.0
        self.start += dt
        light, end = (self._leaf if self.name == "leaf" else self._pot)(self.start)
        self.level = (1.0 - _smooth((self.start - end) / 6.0)) * fade
        return light._replace(level=self.level, hush=(self.level if self.over else 1.0) * (1.0 - _smooth((light.back - 0.60) / 0.40)),      # with it the softer edges go, and nothing jumps when the story has ended
                              size=self.size)

    def lamp(self):
        """(one end px, the other px, how bright): what shines on the hand now. It wakes with the touch, and grows dim as its light runs off."""
        if self.start is None:
            return (0.0, 0.0), (0.0, 0.0), 0.0
        s = self.start
        if self.name == "leaf":
            off = self.TOUCH["leaf"] - 0.7
            return self.leaf.base, self.leaf.tip, _smooth((s + 0.05) / 1.1) * (1.0 - 0.9 * _smooth((s - off) / 2.6)) * self.level
        x0, y0, x1, y1 = self.pot.box
        full = _smooth((s - 0.3) / 5.0)
        return (0.5 * (x0 + x1), y1 - full * (y1 - y0)), (0.5 * (x0 + x1), float(y1)), (0.25 * _smooth(s / 0.8) + 0.75 * full) * (1.0 - 0.8 * _smooth((s - 6.0) / 3.0)) * self.level

    @property
    def done(self):
        return (self.over is not None and (self.hush == 0.0 or self.since > 1.2)) or (self.start is not None and self.level <= 0.0)

    def _run(self, p, u, seconds):
        long_ = _long(p)
        far = _smooth(u / seconds)
        return Run(p, long_, long_ * far, 0.30 * long_, _smooth(u / 0.9) * (1.0 - _smooth((u - seconds) / 1.6)), 1.0 - _smooth((far - 0.30) / 0.65))

    def _pace(self, p):
        return min(max(_long(p) / (0.062 * self.size[0]), 3.6), 7.0)     # seconds a light takes for a way

    @staticmethod
    def _size(l):
        return math.dist(l.base, l.tip)

    def _finger(self, s):
        """Where the finger is on the leaf, px."""
        from .handplay import _along, _soft
        p = self.plan.target
        return tuple(map(float, _along(p.path or ((p.x, p.y),), _soft(s / max(p.long, 1e-3)))))

    def _glow(self, l, much):
        a, b = np.array(l.base), np.array(l.tip)
        return (*map(float, 0.5 * (a + b)), 0.62 * float(np.hypot(*(b - a))), much)

    def _leaf(self, s):
        l, p = self.leaf, self.ways[self.shown.index(self.leaf)]
        d, off = self._pace(p), self.TOUCH["leaf"] - 0.7
        there = off + 0.80 * d                                         # the curve of the way is nearly flat at its end: it is there before its time is over
        thanks, order = there + 3.6, sorted(range(len(self.shown)), key=lambda k: _long(self.ways[k]))
        opens = [_smooth((s - thanks - 1.3 * order.index(k)) / 2.8) for k in range(len(self.shown))]
        first = _smooth(s / 2.6) * (1.0 - 0.75 * _smooth((s - off - 0.5) / 4.0))      # the leaf that is stroked shows its veins at once, and again in the end
        blooms = [self._glow(q, max(0.55 * o, _smooth(s / 2.6) * (1.0 - 0.85 * _smooth((s - off - 0.5) / 4.0)) if q is l else 0.0)) for q, o in zip(self.shown, opens)]
        last = thanks + 1.3 * (len(order) - 1) + 1.6
        return Light(self.plant, self.pot, 1.0, (self._run(p, s - off, d),) if s > off else (), tuple(blooms), _smooth((s - there) / 5.0),
                     veins=tuple((q, max(o, first) if q is l else o) for q, o in zip(self.shown, opens)), back=_gently((s - last) / BACK), gold=(*self._finger(s), max(self._size(l) * (0.22 + 1.05 * _smooth(s / 2.6)), 1.0), _smooth(s / 0.5) * (1.0 - _smooth((s - off - 0.8) / 3.0)))), last + BACK - 4.5      # its own light fades into the room's

    def _pot(self, s):
        full, runs, blooms, last = 5.4, [], [], 0.0
        for k, (l, p) in enumerate(zip(self.shown, self.ways)):
            d, u = self._pace(p), s - full - 0.7 * k
            last = max(last, full + 0.7 * k + d)
            if u > 0:
                runs.append(self._run(p[::-1], u, d))
            blooms.append(self._glow(l, _smooth((u - 0.80 * d) / 2.6)))
        return Light(self.plant, self.pot, 1.0, tuple(runs), tuple(blooms), _smooth((s - 0.3) / 5.0), veins=tuple((l, b[3]) for l, b in zip(self.shown, blooms)), back=_gently((s - last - 1.2) / BACK)), last + BACK - 3.3


# ------------------------------------------------------------------ for the shader

GLSL = """
uniform vec4 stem[%(N)d], run_[%(M)d], bloom[%(M)d]; uniform vec4 vein[2 * %(M)d], home; uniform vec4 told, fill_, gold;      // ways: x, y, how far along | head, tail, brightness, how golden | leaves that glow: x, y, radius, brightness | how much, clock, the plant, the pot | the light's surface in the pot (px, y down), brightness, how quiet the rest is, the pot's middle | vein: base, tip; half its width, how far open | home: the plant's foot, the circle round it where the room is back, how soft its rim is
vec3 gold_ = vec3(0.0);                                                // light that is golden and not of the wall's colour
vec3 story_(vec2 px, int id, float d, float S){                        // a story's light: d px to the part's outline
  float soft_ = smoothstep(0.0, 1.6, d);                             // light within a leaf ends softly at its edge
  vec3 o = vec3(0.0); bool plant = abs(told.z - float(id)) < 0.5, pot = abs(told.w - float(id)) < 0.5;
  for (int r = 0; r < %(M)d; r++) if (run_[r].z > 0.003) {
    float best = 1e9, at = 0.0;
    for (int j = 1; j < %(K)d; j++) { vec4 a = stem[r * %(K)d + j - 1], b = stem[r * %(K)d + j]; vec2 v = b.xy - a.xy; float u = clamp(dot(px - a.xy, v) / max(dot(v, v), 1e-3), 0.0, 1.0), e = length(px - a.xy - u * v); if (e < best) { best = e; at = mix(a.z, b.z, u); } }
    float x = run_[r].x - at, on = x >= 0.0 ? exp(-x / run_[r].y) : exp(-sq_(x / (0.8 * S))), drop = exp(-sq_(x / (1.6 * S)));
    float hot = run_[r].w;                                             // it sets out golden and cools on its way
    if (plant) { o += vec3(1.6, 0.0, 0.9 * (1.0 - hot)) * on * run_[r].z * exp(-best / (1.6 * S)); gold_ += vec3(1.0, 0.60, 0.20) * 0.8 * hot * on * run_[r].z * exp(-best / (1.6 * S)); }      // the stem itself is lit from within
    float line_1 = run_[r].z * (on * 0.55 * exp(-sq_(best / (0.20 * S))) + drop * (0.9 * exp(-sq_(best / (0.38 * S))) + 0.14 * exp(-best / (1.4 * S)))) * (plant ? 1.0 : 0.6);
    o.y += line_1 * (1.0 - hot); gold_ += vec3(1.0, 0.70, 0.30) * 1.5 * line_1 * hot;
  }
  if (plant) for (int r = 0; r < %(M)d; r++) if (bloom[r].w > 0.003) o += vec3(0.8 * (1.0 - smoothstep(2.6, 4.2, d)), 0.0, (0.42 + 0.35 * exp(-d / (1.2 * S))) * soft_) * bloom[r].w * exp(-sq_(length(px - bloom[r].xy) / bloom[r].z));
  if (plant) for (int r = 0; r < %(M)d; r++) if (vein[2 * r + 1].y > 0.003) {      // a midrib, and veins that leave it to both sides, open from the stem to the tip
    vec2 v = vein[2 * r].zw - vein[2 * r].xy; float l = length(v), u = dot(px - vein[2 * r].xy, v) / (l * l), y = abs(dot(px - vein[2 * r].xy, vec2(-v.y, v.x)) / l), h = vein[2 * r + 1].x, open_ = 1.25 * vein[2 * r + 1].y;
    if (u < -0.08 || u > 1.08 || y > 1.6 * h) continue;
    float q = (u * l - 0.75 * y) / (0.95 * S), e = abs(fract(q) - 0.5) * 0.95 * S * 0.8, there = smoothstep(0.0, 0.18, open_ - u - 0.35 * y / h);
    o += vec3(0.0, (1.00 * exp(-sq_(y / (0.09 * S))) + 0.62 * exp(-sq_(e / (0.065 * S))) * smoothstep(1.5 * h, 0.4 * h, y)) * soft_, 0.22 * soft_) * there; }
  if (pot && fill_.y > 0.003) {
    float x = (px.y - fill_.x) / S + 0.45 * sin(1.6 * told.y) * clamp((px.x - fill_.w) / (4.0 * S), -1.0, 1.0) + 0.20 * sin(px.x / (2.1 * S) + 1.3 * told.y) + 0.08 * sin(px.x / (0.9 * S) - 1.9 * told.y), in_ = smoothstep(-0.25, 0.25, x);
    o += fill_.y * (vec3(0.9, 0.0, 0.16 + 0.34 * exp(-max(x, 0.0) / 2.5)) * in_ + vec3(0.0, 0.30, 0.25) * exp(-sq_(x / 0.32)));
  }
  if (plant || pot) o.yz *= soft_;
  o *= told.x; o.x -= fill_.z * smoothstep(0.0, 1.0, (length(px - home.xy) - home.z) / home.w) * (plant ? mix(0.55, 0.97, smoothstep(2.6, 4.2, d)) : pot ? 0.80 : 0.97);         // the rest of the room is quiet meanwhile
  return o; }
""" % dict(M=MANY, K=STEPS, N=MANY * STEPS)


def uniforms(light, clock=0.0):
    """For GLSL. light: Light or None."""
    stem, run, bloom = np.zeros((MANY * STEPS, 4), "f4"), np.zeros((MANY, 4), "f4"), np.zeros((MANY, 4), "f4")
    vein = np.zeros((2 * MANY, 4), "f4")
    if light is None:
        return dict(stem=stem, run_=run, bloom=bloom, vein=vein, home=(0.0, 0.0, 0.0, 1.0), told=(0.0,) * 4, fill_=(0.0,) * 4, gold=(0.0, 0.0, 1.0, 0.0))
    for k, r in enumerate(light.runs[:MANY]):
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(r.way, axis=0).T))])
        stem[k * STEPS:(k + 1) * STEPS] = np.column_stack([r.way, s, np.zeros(STEPS)])
        run[k] = r.head, r.tail, r.bright, r.hot
    for k, b in enumerate(light.blooms[:MANY]):
        bloom[k] = b
    for k, (l, much) in enumerate(light.veins[:MANY]):
        vein[2 * k], vein[2 * k + 1] = (*l.base, *l.tip), (0.5 * l.width, much, 0.0, 0.0)
    x0, x1 = light.pot.box[0], light.pot.box[2]
    wide = max(math.dist(light.plant.foot, (x, y)) for x in (0, light.size[0]) for y in (0, light.size[1]))      # to the farthest corner
    soft = 0.9 * wide
    home = *light.plant.foot, (wide + soft) * light.back ** 0.72 - soft, soft      # slower towards the rim: what comes back is an area
    y0, y1 = light.pot.box[1], light.pot.box[3]
    y = y1 + 4.0 - (y1 - y0 + 8.0) * light.fill
    return dict(stem=stem, run_=run, bloom=bloom, vein=vein, home=home, gold=light.gold, told=(light.level, clock % 1000.0, light.plant.order + 1.0, light.pot.order + 1.0), fill_=(y, _smooth(light.fill / 0.12), light.hush, 0.5 * (x0 + x1)))
