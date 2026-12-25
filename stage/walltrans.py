"""The clockwork of the `blocks` transition (stage.mapping.blocks draws it). Pure Python.

Blocks land one by one until they cover the old scene, a shape may push out of them, then they break away from the shape outwards and the next scene is
behind them. One `Run` serves the whole show: every layer launched with this transition swaps behind the same wall.

    phase   0 no block, SWEEP all have landed, BREAK the first one leaves (halfway: on the beat when the length is in beats), 1 all are gone
    mix     how far the scenes have changed: 0 the old one, 1 the next. It moves only between SWAP[0] and SWAP[1], while the wall is whole.

A run can turn round at any moment: launching the old clip again before the change takes the blocks off again, and another launch after it closes the wall
first. So nothing on the wall ever jumps."""

SWEEP, BREAK = 0.30, 0.50
SWAP = (0.38, 0.48)
LOOK = dict(kind="fade", beats=4)      # how a ready-made wall look comes when nothing else is said: the old one dims, the new one rises
EPS = 1e-6


def _smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


class Run:
    def __init__(self, length, seconds=False, back=False, shows=False, late=0.0, soft=0.35, x=0.0, y=0.0):
        """length: in seconds or beats. back: played the other way round. shows: the wall is there already, so it starts with the push."""
        self.len, self.sec = max(float(length), 1e-3), bool(seconds)
        self.shows, self.back = bool(shows), bool(back) and not shows
        self.t, self.dir, self.fresh = min(max(float(late), 0.0), 0.2 * self.len), 1, True
        self.looked = False                                # another Room look went on behind it
        self.soft, self.x, self.y = float(soft), float(x), float(y)

    @property
    def p(self):
        return min(max(self.t / self.len, 0.0), 1.0)

    @property
    def phase(self):
        p = 1.0 - self.p if self.back else self.p
        return SWEEP + p * (BREAK - SWEEP) / 0.5 if self.shows and p < 0.5 else p

    @property
    def mix(self):
        s = _smooth((self.phase - SWAP[0]) / (SWAP[1] - SWAP[0]))
        return 1.0 - s if self.back else s

    @property
    def over(self):
        return self.t <= 0.0 if self.dir < 0 else self.t >= self.len - EPS

    def step(self, dt, dbeat):
        if self.fresh:                                     # the launch frame already holds the time since the line
            self.fresh = False
            return
        self.t = min(max(self.t + (dt if self.sec else dbeat) * self.dir, 0.0), self.len)

    def frame(self):
        return dict(phase=self.phase, shows=self.shows, soft=self.soft, x=self.x, y=self.y, dir=-self.dir if self.back else self.dir)
