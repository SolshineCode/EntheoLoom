"""The drop: the wall goes dark for the last two beats and bursts open on the next bar line, and hands come out on it. Only time and numbers; nothing here draws, and nothing here knows who pressed it.

It takes hold of what the looks have anyway, how far the eight-bar phrase has opened (neon.Sweeps.played), and lets go of it where the phrase is wide open by itself, so nobody sees the change-over.
FREEZE stops it where it is. BLACKOUT does not stop it: it goes on unseen."""
import math

DARK = 2.0                     # beats
SHUT, LIT = 0.22, 1.6          # how far the wall is lit, in picture widths from the middle: in the dark, and wide open
BURST, CALM = 0.5, 1.0         # seconds from dark to open; with the flash limiter on
COME, OUT = 0.28, 0.62         # hands: so many seconds before the bar line they start, so that the fingers break through on it; so long until they are out
LATE = 0.25                    # beats: a bar line that was missed by more than this (a freeze, a jump of the clock) is not made up for off the beat: the next one counts


def _ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


class Drop:
    def __init__(self):
        self.state = None                                              # None, "waiting", "dark", "open" (it has burst and still holds the wall open)
        self.beat, self.bar, self.bpm, self.long = 0.0, 4.0, 120.0, 4.0      # where the music is, beats a bar, its tempo, beats from one possible drop to the next
        self.target, self.t, self.much, self.calm = None, 0.0, 0.0, False      # on which beat; seconds since the burst; how much it has hold of the wall
        self.broke = False                                             # true in the one frame in which it bursts
        self.hands = None                                              # what is chosen to come out on it (the engine's: a cell)

    def clock(self, beat, bar, bpm):
        ok = lambda x, least: isinstance(x, (int, float)) and math.isfinite(x) and x >= least
        self.beat = float(beat) if ok(beat, -1e12) else self.beat
        self.bar, self.bpm = float(bar) if ok(bar, 1.0) else self.bar, float(bpm) if ok(bpm, 1.0) else self.bpm

    @property
    def dark(self):
        return min(DARK, self.bar)

    def press(self, unit=None, hands=None):
        """On the next line of `unit` beats (a bar, when not given) that leaves room for the dark before it; pressed again before that, it is taken back. Gives the new state."""
        if self.state in ("waiting", "dark"):
            self.state = self.target = self.hands = None
            return None
        self.long = max(float(unit or self.bar), self.bar)
        self.target = math.ceil((self.beat + self.dark) / self.long - 1e-9) * self.long
        self.state, self.t, self.hands = "waiting", 0.0, hands
        return self.state

    def left(self):
        """Beats until it bursts; None when it does not wait."""
        return self.target - self.beat if self.state in ("waiting", "dark") else None

    def frame(self, dt, calm=False, open_=None):
        """One frame of the show; not called while it is frozen. open_: how far the phrase is open by itself."""
        self.broke, self.calm = False, bool(calm)
        left = self.left()
        if left is not None:
            if left < -LATE or left > self.long + self.dark + 1e-6:      # missed, or the clock has jumped
                self.target = math.ceil(self.beat / self.long - 1e-9) * self.long
                left = self.target - self.beat
            self.state = "waiting" if left > self.dark else "dark"
            if left <= 1e-9:
                self.state, self.t, self.broke = "open", 0.0, True
        elif self.state == "open":
            self.t += dt
        if self.state == "dark":
            goal, long_ = 1.0, 0.6 * self.dark * 60.0 / self.bpm
        elif self.state == "open" and (self.t < self.burst or open_ is None or open_ < LIT - 0.05):
            goal, long_ = 1.0, 0.05                                    # it holds the wall open until the phrase is wide open by itself
        else:
            goal, long_ = 0.0, 0.5
            if self.state == "open" and self.much <= 0.0:
                self.state = self.target = self.hands = None
        step = dt / (max(long_, CALM) if self.calm else long_)
        self.much += min(max(goal - self.much, -step), step)

    @property
    def burst(self):
        return CALM if self.calm else BURST

    @property
    def opened(self):
        """0 shut .. 1 wide open: what the drop itself wants."""
        return _ease(self.t / self.burst) if self.state == "open" else 0.0

    def act(self, act):
        """(how much a look is played, how far it is lit, ...) as Sweeps.played gives it, with the drop in it."""
        k = _ease(self.much)
        if k <= 0.0:
            return act
        far = min(act[1], LIT)
        return (act[0] + (max(act[0], 0.7) - act[0]) * k, far + (SHUT + (LIT - SHUT) * self.opened - far) * k, *act[2:])

    @property
    def light(self):
        """For looks without a phrase: how bright they are."""
        return 1.0 - _ease(self.much) * 0.92 * (1.0 - self.opened)

    @property
    def come(self):
        """For hands: None, they do as they like; ("in", most): no further out than that, and never further than a moment ago; ("out", there): exactly so far out."""
        if self.state == "dark":
            s = self.left() * 60.0 / self.bpm
            if s > COME:
                whole = max(self.dark * 60.0 / self.bpm - COME, 1e-3)
                return "in", 1.0 - _ease((whole - (s - COME)) / whole)
            return "out", _ease((COME - s) / self.out)
        if self.state == "open" and self.t < self.out - COME:
            return "out", _ease((COME + self.t) / self.out)
        return None

    @property
    def out(self):
        return OUT * (CALM / BURST) if self.calm else OUT

    def packet(self):
        left = self.left()
        return dict(state=self.state if self.state in ("waiting", "dark") else None, beats=None if left is None else max(int(math.ceil(left - 1e-6)), 0))
