"""Room looks in the grid (stage.mapping.room_layers): what each playing cell remembers from frame to frame: its clock, its fronts, its hands. Nothing here draws."""
from . import room_layers as _over
from .room import DEFAULTS, PLACE, State

CALM = 1.0                     # with the flash limiter a look comes and goes by this much a second, whatever moves its layer: the limiter works on the films and does not see it
KEEP = 120                     # frames a cell is remembered after it was drawn last: a clip that comes back soon goes on where it was


class Cell(State):
    """One cell's look. The room itself, where people sit and what the hands are told come from the show's own (`main`)."""

    leads = False

    def __init__(self, main, kind):
        super().__init__()
        self.main, self.kind, self.seen = main, kind, 0
        self.values, self.much = dict(DEFAULTS), 0.0

    def geometry(self, size):
        return self.main.geometry(size)

    def space(self, size):
        return self.main.space(size)


class Cells:
    def __init__(self, main):
        self.main, self.all, self.tick = main, {}, 0

    def frame(self, items, dt, **how):
        """Gives the items back, the looks among them with their `cell`. how: what room.State.frame wants besides the values."""
        self.tick += 1
        out, main = [], self.main
        place = {k: main.values[k] for k in PLACE}
        calm, step = bool(how.get("limiter")), 0.0 if how.get("frozen") else CALM * min(max(float(dt), 0.0), 0.25)
        if main.values["room_on"] <= 0.002 and any(x.kind == "hands" for x in items):      # else the show's own look has taken the gesture's step already
            main.mudras.frame(0.0 if how.get("frozen") else dt, main.bar, calm)
        for x in items:
            if x.kind not in _over.DRAWN:
                out.append(x)
                continue
            c = self.all.get(x.uid)
            if c is None or c.kind != x.kind:
                c = self.all[x.uid] = Cell(main, x.kind)
            if c.seen != self.tick:                                      # the same clip twice in a transition is one look
                if c.seen != self.tick - 1:
                    c.much = 0.0
                c.seen, c.bar, c.model, c.lean = self.tick, main.bar, main.model, main.lean
                if x.kind == "hands":
                    hands = c.sweeps.hands
                    hands.live, hands.show = main.sweeps.hands.live, main.mudras.tell
                v = _over.values(x.kind, x.source.get("gen"), place)
                if calm:
                    was, new = c.values["room_strength"], v.get("room_strength", DEFAULTS["room_strength"])
                    v["room_strength"] = was + min(max(new - was, -step), step)
                    c.much += min(max(x.much - c.much, -step), step)
                else:
                    c.much = x.much
                c.sweeps.hands.come = main.drop.come
                c.frame(v, dt, **how)
                if not how.get("frozen"):
                    c.sweeps.act = main.drop.act(c.sweeps.act)
                    if main.drop.broke and x.kind == "hands":
                        c.sweeps.cast(sure=True)
            out.append(x._replace(source=dict(x.source, cell=c), much=min(x.much, c.much) if calm and x.much > c.much else c.much if calm else x.much))
        for k in [k for k, c in self.all.items() if self.tick - c.seen > KEEP]:
            del self.all[k]
        return tuple(out)

    def hands(self):
        """The cells with hands that play now."""
        return [c for c in self.all.values() if c.kind == "hands" and c.seen == self.tick]

    def after(self):
        """This frame's picture is drawn: time for the next one's hands."""
        for c in self.all.values():
            if c.seen == self.tick:
                c.after()
