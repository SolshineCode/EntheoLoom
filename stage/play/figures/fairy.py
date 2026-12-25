"""The fairy as a figure of a scene. Her body, her wings, the dust she leaves and how softly she follows are stage.mapping.fairies and fairy_draw; the scene says where she goes and
what she does there. (Fairies that live by themselves are the Room's own: comp/fairy_on.)"""
import math

from ...mapping import fairies as F, fairy_draw as D
from .. import acts
from ..at import At, colour, hump, ramp
from . import Figure, add

F.ACTS.setdefault("told", lambda u, frm, to, seed=0: to)               # an act that is nothing but "be there, like that"
STYLE = 23                     # where fairy_draw.pack keeps it: 0 soft light, 1 neon lines
POSE = dict(hover="hover", fly="fly", peek="peek", hide="hide", sit="sit", look="wave", knock="wave", push="hover", wave="wave", sleep="sleep", whirl="fly")


class _Life(F.Life):
    def _from(self, n, X, Y):
        """How far a place is from one thing, px. Read from the picture of the things, which is quicker by far than going round its outline and exact enough to say who is free of it."""
        w, h = self.output
        i, j = min(max(int(X), 0), w - 1), min(max(int(Y), 0), h - 1)
        if int(self.cover.label[j, i]) == n:
            return float(self.cover.dist[j, i])
        x0, y0, x1, y1 = self.cover.things.all[n - 1].box if 0 < n <= len(self.cover.things.all) else (X, Y, X, Y)
        return max(math.hypot(max(x0 - X, X - x1, 0.0), max(y0 - Y, Y - y1, 0.0)), float(self.cover.dist[j, i]))


class Troupe:
    """The bodies of all fairies of one scene. No graphics."""

    def __init__(self, seed):
        self.life, self.who = _Life(seed), {}
        self.life.values, self._up = dict(F.DEFAULTS), None

    def step(self, drawn, room, dt, sig, space=None, beat=0.0):
        l = self.life
        l.cover, l.output = room.cover, room.output
        l.t += dt
        l.quick += (min(max(float(sig.get("kick") or 0.0), 0.0), 1.0) - l.quick) * (1 - math.exp(-dt / 0.15))
        gone, W, H = set(self.who) - {d.id for d in drawn}, *room.output
        for i in gone:
            del self.who[i]
        for k, d in enumerate(drawn):
            f, a = self.who.get(d.id), d.at
            pose = POSE.get(a.pose, "hover")
            tall = 2.3 * d.big
            y = a.y - (0.30 * tall if pose in ("sit", "sleep") else 0.0)
            before = a.before
            if a.front and not before:                                 # before whatever is there
                j, i = min(max(int(H / 2 - y * W / 2), 0), H - 1), min(max(int((a.x + 1) * W / 2), 0), W - 1)
                before = int(room.label[j, i]) if room.dist[j, i] < 0.6 * tall * W / 2 and room.label[j, i] != 255 else None
            at = F.At(a.x, y, a.out, a.yaw, a.pitch, -a.roll, tall, None, a.shown, "viewer" if pose in ("wave", "peek", "sit") else None, pose, 1.0, 0.35 + a.light, before or None)
            if f is None:
                f = self.who[d.id] = F.Fairy(k, l.rng, guest=True)
                f.X, f.Y = l.px(at.x, at.y)
            f.size, f.tint, f.t = max(tall, 1e-4), colour(d.hue), 0.0
            f.leg, f.at, f.frm = ("told", 1e9, at, 0), at, at
            l._step(f, dt)
        l.all = list(self.who.values())

    def picture(self, space, neon=False):
        if self._up is None or self._up[0] != (id(space), self.life.output):
            self._up = ((id(space), self.life.output), F.Upright(space, self.life.output))
        return self.life.picture(self._up[1], neon)


class Painter:
    """The graphics card's side: draws a Troupe over what is there."""

    def __init__(self, ctx, veil):
        self.p, self.of = D.Painter(ctx, veil), None

    def draw(self, troupe, drawn, space, output, size):
        rows, dots = troupe.picture(space)
        if rows is not None:
            neon = {id(troupe.who[d.id]): float(d.look == "neon") for d in drawn if d.id in troupe.who}
            rows[:, STYLE] = [neon.get(id(f), 0.0) for f in troupe.life.all if f.at is not None and (f.shown > 0.01 or f.light > 0.01)][:len(rows)]
        if self.of is not troupe:                                      # another scene's dust: the painter remembers what it has sent, not whose it was
            self.of, self.p.sent = troupe, -10 ** 6
        self.p.draw(output, size, rows, dots)

    def release(self):
        self.p.release()


add(Figure("fairy", "Fairy", "a small winged figure that hides, peeks, waves and sleeps; dust falls where she flies", ("glow", "neon"), 0.92, 0.095, None, cost=1.6, troupe=Troupe, painter=Painter))


@acts.act("wave", "Wave to the audience", "waves to the audience", beats=4, only=("fairy", "hands", "hand"), target=False)
def wave(u, a, s, big):
    k = hump(u, 0.0, 0.25, 0.8, 1.0)
    return a._replace(shown=a.shown + (1 - a.shown) * k, yaw=a.yaw * (1 - k), out=a.out + 0.5 * k, size=a.size + (1.15 - a.size) * k, pose="wave" if u < 0.9 else "hover", much=k, light=0.7)


@acts.act("sleep", "Fall asleep on", "falls asleep on", ("ledge", "leaf", "pot", "plant"), 16, ((0.25, "land", 0.4),), only=("fairy",))
def sleep(u, a, s, big):
    at = acts.land(min(u / 0.6, 1.0), a, s, big)
    return at._replace(pose="sleep" if u > 0.30 else at.pose, light=0.65 - 0.35 * ramp(u, 0.3, 0.5), yaw=0.0 if u > 0.3 else at.yaw)


@acts.act("whirl", "Whirl up from", "whirls up from", ("leaf", "plant", "pot", "ledge"), 6, ((0.05, "brush", 0.8),), only=("fairy",))
def whirl(u, a, s, big):
    k, turn = ramp(u, 0.0, 0.15), 4 * math.tau * u
    r = big * (0.7 + 2.2 * u) * k
    return At(a.x + (s.ex - a.x) * k + r * math.cos(turn), min(a.y + (s.ey - a.y) * k + 0.35 * r * math.sin(turn) + 5 * big * ramp(u, 0.15, 1.0), 0.6), 0.4, 0.8 * math.sin(turn), 0.0, 0.3 * math.cos(turn), front=True, pose="whirl", much=1.0, light=1.0)
