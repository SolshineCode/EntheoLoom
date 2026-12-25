"""When a rule happens.

    clean(when)                     a checked copy
    words(when, scene)              how a sentence begins: "Every 4 bars"
    Clock().step(beat, dt, sig, events)      once a frame; then `due(when, rule id, ended)` says whether the moment came in this frame

Everything is counted from the beat, and what happens "now and then" is drawn from the seed and the number of the bar: two players of one scene do the same."""
import math

BARS, PHRASE = 4.0, 16.0
EVERY = ("beats", "bars", "phrases")
SOUND = ("kick", "snare", "drop", "loud", "quiet")
ALL = EVERY + SOUND + ("sometimes", "start", "gesture", "key", "after", "told")
_FIELDS = dict(dict.fromkeys(EVERY + ("kick", "snare", "sometimes"), ("every",)), gesture=("gesture", "hand"), key=("key",), after=("rule",))


def clean(v):
    if not isinstance(v, dict) or v.get("on") not in ALL:
        raise ValueError(f"when is {{\"on\": one of {', '.join(ALL)}}}")
    on = v["on"]
    allowed = _FIELDS.get(on, ())
    bad = [k for k in v if k != "on" and k not in allowed]
    if bad:
        raise ValueError(f"when {on}: {str(bad[0])[:24]!r} does not belong here")
    out = dict(on=on)
    if "every" in allowed:
        n = v.get("every", 4 if on in ("beats", "bars", "sometimes") else 1)
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 64:
            raise ValueError("every is a whole number from 1 to 64")
        out["every"] = n
    if on == "gesture":
        g, h = v.get("gesture", "any"), v.get("hand", "any")
        if not isinstance(g, str) or not 0 < len(g) <= 24 or not g.replace("_", "").isalnum() or h not in ("any", "left", "right"):
            raise ValueError("when gesture: gesture is a gesture's name, hand is any, left or right")
        out.update(gesture=g, hand=h)
    if on == "key":
        k = v.get("key")
        if not isinstance(k, str) or len(k) != 1 or k not in "0123456789":
            raise ValueError("when key: key is a digit, 0 to 9")
        out["key"] = k
    if on == "after":
        if not isinstance(v.get("rule"), str):
            raise ValueError("when after: rule is the id of another rule")
        out["rule"] = v["rule"]
    return out


def words(w, scene=None):
    on, n = w["on"], w.get("every", 1)
    if on in EVERY:
        return f"Every {on[:-1]}" if n == 1 else f"Every {n} {on}"
    if on in ("kick", "snare"):
        return f"On each {on}" if n == 1 else f"On one {on} in {n}"
    if on == "sometimes":
        return f"Now and then, about every {n} bars" if n > 1 else "Nearly every bar"
    if on == "gesture":
        return "When " + ("my hand" if w["hand"] == "any" else f"my {w['hand']} hand") + (" shows any gesture" if w["gesture"] == "any" else f" shows “{w['gesture'].replace('_', ' ')}”")
    if on == "after":
        ids = [r["id"] for r in (scene or {}).get("rules", [])]
        return f"After rule {ids.index(w['rule']) + 1}" if w["rule"] in ids else "After another rule"
    return dict(drop="When the bass drops", loud="When it gets loud", quiet="When it gets quiet", start="At the start", key=f"When I press {w.get('key')}", told="Only when I tell it to")[on]


def chance(seed, *what):
    """0..1 from whole numbers and texts, the same on every computer."""
    h = 2166136261 ^ (seed & 0xFFFFFFFF)
    for w in what:
        for b in str(w).encode() + b"/":
            h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    h ^= h >> 15
    h = (h * 2246822519) & 0xFFFFFFFF
    h ^= h >> 13
    return h / 4294967296.0


class Clock:
    def __init__(self, seed=1):
        self.seed, self.beat, self.was, self.first = seed, None, None, True
        self.on, self.count, self.high = dict.fromkeys(SOUND, False), dict(kick=0, snare=0), dict(kick=False, snare=False)
        self.bass = self.base = self.level = self.slow = 0.0
        self.last = dict(drop=-99.0, loud=-99.0, quiet=-99.0)
        self.bar, self.phrase, self.events = BARS, PHRASE, ()
        self.over = 0.0                                                  # a loop's length in beats (stage.play.bake); 0: the music goes on and on

    def step(self, beat, dt, sig, events=(), bar=BARS, phrase=PHRASE):
        def get(k):
            v = sig.get(k)
            return min(max(float(v), 0.0), 1.0) if isinstance(v, (int, float)) and v == v else 0.0
        self.first = self.beat is None
        self.was, self.beat = beat - 1e-6 if self.first else self.beat, beat
        if beat < self.was - 1e-3 or beat > self.was + 8:                # the music was set back, or far on: nothing in between is made up for
            self.was = beat - 1e-6
            self.last = {k: min(v, beat - 99) for k, v in self.last.items()}
        self.bar, self.phrase, self.events, self.lines = bar, phrase, tuple(events), {}
        for k in ("kick", "snare"):
            v = get(k)
            self.on[k] = v > 0.5 and not self.high[k]
            self.high[k] = v > (0.3 if self.high[k] else 0.5)
            self.count[k] += self.on[k]
        k = lambda s: 1 - math.exp(-dt / s)
        self.bass += (max(get("low"), 0.7 * get("kick")) - self.bass) * k(0.12)
        self.level += (get("level") - self.level) * k(0.5)
        far = lambda what: beat - self.last[what] >= 8
        self.on["drop"] = self.bass > 0.45 and self.bass > self.base + 0.28 and far("drop")      # deep notes come back after they had been gone
        self.on["loud"] = self.level > 0.45 and self.level > self.slow + 0.18 and far("loud")
        self.on["quiet"] = self.slow > 0.15 and self.level < 0.7 * self.slow - 0.03 and far("quiet")
        for w in self.last:
            if self.on[w]:
                self.last[w] = beat
        self.base += (self.bass - self.base) * k(2.5)
        self.slow += (self.level - self.slow) * k(6.0)

    def _line(self, every):
        """Whether a multiple of `every` beats lies in this frame."""
        got = self.lines.get(every)
        if got is None:
            got = self.lines[every] = math.floor(self.beat / every + 1e-6) > math.floor(self.was / every + (0 if self.first else 1e-6))
        return got

    def due(self, w, rule, ended=()):
        on, n = w["on"], w.get("every", 1)
        if on in EVERY:
            return self._line(n * dict(beats=1.0, bars=self.bar, phrases=self.phrase)[on])
        if on in ("kick", "snare"):
            return self.on[on] and self.count[on] % n == 0
        if on in SOUND:
            return self.on[on]
        if on == "sometimes":
            return self._line(self.bar) and chance(self.seed, rule, int(math.floor((self.beat % self.over if self.over else self.beat) / self.bar + 1e-6))) < 1.0 / n
        if on == "start":
            return self.first
        if on == "after":
            return w["rule"] in ended
        for e in self.events:                                            # ("gesture", name, side), ("key", "3")
            if e[0] == on == "gesture" and w["gesture"] in ("any", e[1]) and w["hand"] in ("any", e[2]) or e[0] == on == "key" and e[1] == w["key"]:
                return True
        return False
