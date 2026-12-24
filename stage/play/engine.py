"""The one engine that plays scenes. No graphics and no threads: give it the beat and the things, get where every figure is.

    p = Player(scene)
    f = p.frame(beat, dt, signals, things, events)          once a frame
    f.figures   [Drawn(id, kind, model, at, big, hue, look), ...]      f.touches   [Touch, ...] that begin in this frame      f.ran, f.ended   rule ids      f.marks   touches things still answer

    things      stage.play.room.Room, or None while there is none: nobody acts, the figures wait
    events      ("told", rule), ("key", "3"), ("gesture", name, side)

One figure does one act at a time. What comes meanwhile waits (one deep, at most a bar), or cuts in when the rule says `now`. An act takes over from where the figure is, so nothing
jumps. The same scene, beats and signals give the same play."""
import math
from typing import NamedTuple

from . import acts, figures, moments
from .at import At, ease, mix, spot

LASTS = 2.4                    # seconds a thing answers
FASTEST = 2.6                  # half widths of the picture a second: whoever has to go faster comes a little late
WAIT = 4.0                     # beats a rule waits for its figure
NEAR = dict(leaf=("plant", "thing", "pot"), plant=("leaf", "thing", "pot"), ledge=("pot", "thing", "plant", "leaf"), pot=("ledge", "thing", "plant", "leaf"), thing=("pot", "ledge", "plant", "leaf"),
            cloth=("wall", "thing"), ceiling=("wall",), wall=("ceiling", "cloth"))       # what stands in for a kind that a room does not have


class Touch(NamedTuple):
    thing: int                 # the surface's id
    x: float                   # 0..1 of the picture, y down
    y: float
    how: str
    much: float
    who: str
    age: float
    answer: str


class Doing(NamedTuple):
    rule: str
    act: str
    n: object                  # the thing's number, or None
    start: float               # in beats
    beats: float
    answer: str


class Drawn(NamedTuple):
    id: str
    kind: str
    model: str
    at: At
    big: float
    hue: float
    look: str
    doing: object = None       # Doing, or None while it waits


class Frame(NamedTuple):
    figures: tuple
    touches: tuple
    ran: tuple
    ended: tuple
    troupes: dict = {}         # kind -> its bodies, for kinds that have them
    marks: tuple = ()          # the touches of the last LASTS seconds, with their age: the things still answer


def choose(things, to, seed, turn, near, last):
    """The Thing a target means, or None. turn: how often this rule has run; near: the figure's At; last: the n of the thing it was at last."""
    if things is None or not things.all:
        return None
    if to.get("name"):
        t = next((t for t in things.all if t.name.lower() == to["name"].lower()), None)
        if t is not None:
            return t
    kind = to["kind"]
    some = list(things.items) if kind == "any" else [t for t in things.all if t.kind == kind]
    for k in NEAR.get(kind, ()):
        some = some or [t for t in things.all if t.kind == k]
    some = some or list(things.items or things.all)
    pick = to["pick"]
    if pick == "same" and last is not None:
        t = next((t for t in some if t.n == last), None)
        if t is not None:
            return t
    if pick == "largest":
        return max(some, key=lambda t: t.area)
    if pick == "next":
        return sorted(some, key=lambda t: t.centre[0])[turn % len(some)]
    if pick == "nearest":
        W, H = things.output
        px, py = (near.x + 1) * W / 2, H / 2 - near.y * W / 2
        return min(some, key=lambda t: math.hypot(t.centre[0] - px, t.centre[1] - py))
    if len(some) > 1 and last is not None:                             # not the same one twice running
        some = [t for t in some if t.n != last] or some
    return some[int(seed * len(some)) % len(some)]


class _One:
    """One figure on its way through the scene."""

    def __init__(self, f, seed):
        self.f = f
        self.at, self.rest = None, None                                # now; where it hovers when nothing happens
        self.act = self.rule = self.spot = self.start = self.frm = None
        self.wait, self.last, self.told, self.seed, self.life = None, None, 0, seed, 0.0

    @property
    def big(self):
        return figures.ALL[self.f["kind"]].big * self.f["size"]

    def stop(self):
        if self.act is not None:
            self.act, self.rest = None, self.at


class Player:
    def __init__(self, scene, live=False):
        self.live = live                                               # True: in the show, where a figure may think beside it; False: it waits, and a scene is the same every time
        self.scene, self.clock, self.ones, self.turns, self.map = None, None, {}, {}, None
        self.marks, self.troupes, self.wishes = [], {}, []                # wishes: what the acts that began now ask of the show
        self.load(scene)

    def load(self, scene):
        """Another scene, or the same after a change: who is in both goes on from where it is."""
        same = self.scene is not None and self.scene["seed"] == scene["seed"]
        self.scene = scene
        if not same:
            self.clock = moments.Clock(scene["seed"])
        rules, ones = {r["id"]: r for r in scene["rules"]}, {}
        for f in scene["figures"]:
            o = self.ones.get(f["id"])
            if o is None or o.f["kind"] != f["kind"]:
                o = _One(f, moments.chance(scene["seed"], f["id"]))
            o.f = f
            if o.act is not None and rules.get(o.rule["id"]) != o.rule:    # the act it is in was changed: it begins again when it is due
                o.stop()
            if o.wait is not None and rules.get(o.wait[0]["id"]) != o.wait[0]:
                o.wait = None
            ones[f["id"]] = o
        self.ones, self.turns = ones, {r: self.turns.get(r, 0) if same else 0 for r in rules}

    def _home(self, o, things):
        """Where it is before anything has happened: behind something, or inside the wall."""
        t = choose(things, o.f.get("home") or dict(kind="any", pick="any"), o.seed, 0, At(), None)
        s = spot(things, t, o.seed)
        o.last = t.n
        return At(s.x if s.hides else s.tx, s.y if s.hides else s.ty, 0.0 if s.hides else -1.3, size=0.6, shown=float(s.hides), pose="hide", light=0.3)

    def _begin(self, o, rule, beat, things):
        a, turn = acts.ALL[rule["act"]], self.turns[rule["id"]]
        seed, s = moments.chance(self.scene["seed"], rule["id"], turn, o.f["id"]), None
        if a.target:
            t = choose(things, rule["to"], seed, turn, o.at, o.last)
            if t is None:
                return False
            s, o.last = spot(things, t, seed), t.n
        self.turns[rule["id"]] = turn + 1
        if a.then:
            self.wishes.append(a.then)
        o.act, o.rule, o.spot, o.start, o.frm, o.told, o.life = a, rule, s, beat, o.at, 0, 0.0
        return True

    def frame(self, beat, dt, sig=None, things=None, events=(), bar=moments.BARS, phrase=moments.PHRASE, scale=1.0, space=None):
        """scale: how large all figures are, against their own size. space: stage.mapping.facing.Space, for figures with a body in the room (hands)."""
        c = self.clock
        self.wishes = []
        if things is None:                                             # not yet: nothing has begun, "at the start" is still to come
            return Frame((), (), (), ())
        jumped = c.beat is not None and (beat < c.beat - 1e-3 or beat > c.beat + 8)
        c.step(beat, dt, sig or {}, events, bar, phrase)
        if jumped or self.map is not None and self.map is not things:  # the music was set elsewhere; or the mapping changed: numbers of things mean others now
            for o in self.ones.values():
                o.stop()
                o.last = o.last if self.map is things else None
        self.map = things
        ended, ran, touches, out = [], [], [], []
        for o in self.ones.values():
            if o.at is None:
                o.at = o.rest = self._home(o, things)
            if o.act is not None and beat - o.start >= o.rule["beats"]:
                ended.append(o.rule["id"])
                self._move(o, beat, dt, touches, things)
                o.stop()
        for r in self.scene["rules"]:
            told = ("told", r["id"]) in c.events
            if not told and (r.get("off") or not c.due(r["when"], r["id"], ended)):
                continue
            o = self.ones[r["who"]]
            if o.act is None or told or r.get("now"):
                o.wait = None
                if self._begin(o, r, beat, things):
                    ran.append(r["id"])
            else:
                o.wait = (r, beat)
        for o in self.ones.values():
            if o.act is None and o.wait is not None:
                (r, since), o.wait = o.wait, None
                if beat - since <= WAIT and self._begin(o, r, beat, things):
                    ran.append(r["id"])
            self._move(o, beat, dt, touches, things)
            out.append(Drawn(o.f["id"], o.f["kind"], o.f.get("model", ""), o.at, o.big * o.at.size * scale, o.f["hue"], o.f["look"],
                             Doing(o.rule["id"], o.rule["act"], o.spot.n if o.spot is not None else None, o.start, o.rule["beats"], o.rule["answer"]) if o.act is not None else None))
        kinds = {o.f["kind"] for o in self.ones.values()}
        self.troupes = {k: t for k, t in self.troupes.items() if k in kinds}      # who left the scene is gone with everything of theirs
        for kind in sorted(kinds):
            spec = figures.ALL[kind]
            if spec.troupe is not None:
                if kind not in self.troupes:
                    self.troupes[kind] = spec.troupe(self.scene["seed"])
                    if hasattr(self.troupes[kind], "play"):
                        self.troupes[kind].play.threaded = self.live
                mine = [d for d in out if d.kind == kind]
                told = self.troupes[kind].step(mine, things, dt, sig or {}, space, beat)
                for t in told if getattr(self.troupes[kind], "own_touches", False) else ():
                    doing = getattr(self.troupes[kind], "cue", None) or mine[0].doing      # a touch may come after its rule is over
                    answer = doing.answer if doing is not None else "own"
                    if answer != "none" and t.thing is not None:
                        touches.append(Touch(t.thing, t.x, t.y, t.how, t.much, mine[0].id, 0.0, answer))
        self.marks = [m._replace(age=m.age + dt) for m in self.marks if m.age + dt < LASTS] + touches
        return Frame(tuple(out), tuple(touches), tuple(ran), tuple(ended), self.troupes, tuple(self.marks))

    def _touch(self, o, u, touches, things):
        W, H = things.output
        if getattr(self.troupes.get(o.f["kind"]), "own_touches", False):
            return
        for at, how, much in o.act.touches[o.told:]:
            if u < at:
                break
            o.told += 1
            s = o.spot
            x, y = (s.ex, s.ey) if how == "brush" else (s.tx, s.ty)
            if o.rule["answer"] != "none":
                touches.append(Touch(s.id, 0.5 + 0.5 * x, 0.5 - 0.5 * y * W / H, how, much, o.f["id"], 0.0, o.rule["answer"]))

    def _move(self, o, beat, dt, touches, things):
        if o.act is not None:
            long_ = o.rule["beats"]
            u = min(max((beat - o.start) / long_, 0.0), 1.0)
            at, k = o.act.fn(u, o.frm, o.spot, o.big), ease((beat - o.start) / min(1.0, 0.25 * long_))
            at = mix(o.frm, at, k) if k < 1 else at                    # it takes over from where the figure is
            W, H = things.output
            r, tall = 1.1 * o.big * at.size, H / W                     # nobody leaves the picture
            x, y = min(max(at.x, r - 1), 1 - r), min(max(at.y, r - tall), tall - r)
            dx, dy = x - o.at.x, y - o.at.y
            much = FASTEST * dt / max(math.hypot(dx, dy), 1e-9)
            if much < 1 and dt > 0:
                x, y = o.at.x + dx * much, o.at.y + dy * much
            o.at = at if x == at.x and y == at.y else at._replace(x=x, y=y)
            self._touch(o, u, touches, things)
            return
        k = math.exp(-dt / 0.6)                                        # alive while it waits: it hovers, and every turn it still had dies away
        r = o.rest = o.rest._replace(roll=o.rest.roll * k, yaw=o.rest.yaw * k, pitch=o.rest.pitch * k, much=o.rest.much * k)
        ph, s = math.tau * o.seed, 0.10 * o.big
        o.life = min(o.life + dt, 1.0)
        o.at = r._replace(x=r.x + s * math.sin(0.55 * beat + ph) * o.life, y=r.y + s * math.sin(0.8 * beat + 2 * ph) * o.life, yaw=r.yaw + 0.25 * math.sin(0.31 * beat + ph) * o.life)

    def cannot(self):
        """{rule: words}: what was asked of a figure and it cannot do here."""
        return {r: w for t in self.troupes.values() for r, w in getattr(t, "cannot", {}).items() if any(x["id"] == r for x in self.scene["rules"])}

    def state(self):
        """For the panel: what each figure does now."""
        return {i: dict(rule=o.rule["id"], u=round(min(max((self.clock.beat - o.start) / o.rule["beats"], 0.0), 1.0), 3)) if o.act is not None else None for i, o in self.ones.items()}
