"""The Full show flies 3D models: slow camera moves on a playing model clip (DESIGN.md "Full show flies 3D models").

Pure Python, no GL, no threads, like stage.showpilot. The engine calls `FlightPilot.tick(...)` once per frame and
submits the `set` commands it returns through the ordinary command path, as the Full show's own.

What it does:
- It flies one playing 3D model clip at a time (object mode only: a model that flies through a scene, `fly` on, is
  left alone), with the close-flight controls of the clip: `close` (camera down to the surface), `aim_x` / `aim_y`
  (the spot in the middle of the picture), `orbit` (round that spot), `graze` (look along the surface) and `glide`
  (the camera's smoothing time).
- On a phrase line (every PHRASE_BARS bars for the style) it picks a move: an approach, an orbit, a drift of the aim, a
  pull-back. Loud music and builds favour approaches, quiet music and breaks pull-backs.
- It never jumps. Before anything moves it raises `glide` to at least GLIDE, and then each control walks to its
  target by at most STEP per beat. `orbit` never crosses its wrap.
- A human hand is respected: a control whose value is no longer the one the pilot wrote belongs to whoever moved
  it. The pilot then lets go of that clip for HANDS_OFF_BARS bars and puts nothing back.
- When it stops (the switch, the Full show going off, the clip no longer playing) it puts the clip's own values
  back: the camera controls at once (the camera glides home), `glide` itself LAND_BEATS beats later.
- `events` holds what it decided, for the session log.
"""
import collections
import math
import random

CONTROLS = ("close", "aim_x", "aim_y", "orbit", "graze")
MOVES = ("approach", "orbit", "drift", "pull_back")
RANGE = dict(close=(0.0, 1.0), aim_x=(-1.0, 1.0), aim_y=(-1.0, 1.0), orbit=(-1.0, 1.0), graze=(0.0, 1.0), glide=(0.0, 1.0))
STEP = dict(close=0.03, aim_x=0.025, aim_y=0.025, orbit=0.02, graze=0.03)      # the most a control moves in one beat
PHRASE_BARS = dict(calm=16, flow=8, peak=8)
GLIDE = 0.8                    # the camera smoothing while it flies
HANDS_OFF_BARS = 16            # bars it leaves a clip alone after a human moved one of its flight controls
HOLD_BARS = 32                 # bars the Full show leaves a model's layer alone once the model plays (then it may change it)
LAND_BEATS = 8                 # beats after putting the camera back before `glide` goes back to the clip's own value
SAME = 1e-6


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


class FlightPilot:
    def __init__(self, seed=0):
        self.rng = random.Random(seed)
        self.orbit_reach = 1.0         # how far round the model the orbit may go (1: all the way; a theme show keeps it near the front)
        self.events = collections.deque(maxlen=64)
        self._reset()

    def reset(self):
        """Another show was loaded: nothing of the old one is remembered (no values to put back, no clip to leave alone)."""
        self._reset()

    def _reset(self):
        self._homes, self._mine, self._was = {}, {}, {}        # (clip key, control) -> the clip's own value / what the pilot wrote / the step before
        self._name = {}                                        # clip key -> its clip id
        self._target = {}                                      # control -> where the current move goes (for the clip being flown)
        self._flying, self._move, self._why = None, None, ""
        self._blocked = {}                                     # clip key -> the bar it may be flown again
        self._landing = []                                     # [due beat, key, the clip's own glide]: glide goes back last
        self._beat_i, self._phrase = None, None
        self.reason = ""

    # ---------------------------------------------------------------- what the panel shows
    def packet(self):
        return dict(flying=self._name.get(self._flying) if self._flying is not None else None, move=self._move, reason=self.reason)

    def landing(self):
        return bool(self._landing)

    # ---------------------------------------------------------------- ownership
    def _own(self, key, name, val):
        k = (key, name)
        if k not in self._mine or not isinstance(val, (int, float)):
            return False
        return abs(val - self._mine[k]) < SAME or abs(val - self._was.get(k, self._mine[k])) < SAME

    def _forget(self, key):
        for d in (self._homes, self._mine, self._was):
            for k in [k for k in d if k[0] == key]:
                del d[k]
        self._name.pop(key, None)
        self._landing = [x for x in self._landing if x[1] != key]
        if self._flying == key:
            self._flying, self._move, self._target = None, None, {}

    def _set(self, m, name, value):
        k = (m["key"], name)
        value = round(_clamp(value, *RANGE[name]), 4)
        real = m["values"].get(name)                               # what is there now: the step it is taken from
        self._was[k] = float(real) if isinstance(real, (int, float)) and not isinstance(real, bool) else self._mine.get(k, value)
        self._mine[k] = value
        return dict(cmd="set", path=f"{m['path']}/{name}", value=value, g="flight")

    def held(self, models):
        """[(path, the clip's own value)] of the controls that are away from home and still the pilot's: what stopping
        puts back, and what a saved show holds in place of the flight."""
        by = {m["key"]: m for m in models or () if isinstance(m, dict)}
        out = []
        for (key, name), v in self._mine.items():
            m, home = by.get(key), self._homes.get((key, name))
            if m is None or home is None or abs(v - home) <= 1e-9 or not self._own(key, name, m["values"].get(name)):
                continue
            out.append((f"{m['path']}/{name}", home))
        return sorted(out)

    def _put_back(self, m, beat, out):
        """The camera controls of one clip go home now (those still the pilot's); its glide goes home LAND_BEATS later."""
        key, moved = m["key"], False
        for name in CONTROLS:
            home = self._homes.get((key, name))
            if home is not None and self._own(key, name, m["values"].get(name)) and abs(self._mine[(key, name)] - home) > 1e-9:
                out.append(self._set(m, name, home))
                moved = True
        g = self._homes.get((key, "glide"))
        if g is not None and self._own(key, "glide", m["values"].get("glide")) and abs(self._mine[(key, "glide")] - g) > 1e-9:
            self._landing = [x for x in self._landing if x[1] != key] + [[beat + (LAND_BEATS if moved else 0), key, g]]
        elif not moved:
            self._forget(key)
        return moved

    def restore(self, models, beat=None):
        """Stop flying: commands that put every clip's own camera values back. `glide` follows by itself, LAND_BEATS
        beats later, through `tick` (which must go on being called while `landing()`)."""
        out = []
        beat = self._beat_i if beat is None else beat
        beat = 0 if beat is None else beat
        for m in models or ():
            if isinstance(m, dict) and any(k[0] == m["key"] for k in self._mine):
                self._put_back(m, beat, out)
        known = {m["key"] for m in models or () if isinstance(m, dict)}
        for key in {k[0] for k in self._mine} - known:
            self._forget(key)
        if self._flying is not None or out:
            self.events.append(dict(what="restore", clip=self._name.get(self._flying), controls=len(out)))
        self._flying, self._move, self._target, self._phrase = None, None, {}, None
        self.reason = ""
        return out

    # ---------------------------------------------------------------- per frame
    def tick(self, beat, bar_beats, models, energy=0.5, phase="groove", style="flow", active=True):
        """One frame. `models`: every 3D model clip of the deck, [{key, path ("clip/d/l/c/gen"), name, layer, playing,
        values: {close, aim_x, aim_y, orbit, graze, glide, fly}}] (or a function returning it, called once a beat).
        `active`: the Full show is running (or the co-pilot's idea was taken). Returns `set` commands."""
        bi = math.floor(beat)
        if self._beat_i is not None and bi < self._beat_i:
            self._phrase = None                                    # the beat went back: a new time line
        if bi == self._beat_i:
            return []
        self._beat_i = bi
        if not active and not self._mine and not self._landing:
            return []
        models = models() if callable(models) else models
        models = [m for m in models or () if isinstance(m, dict) and isinstance(m.get("values"), dict)]
        by = {m["key"]: m for m in models}
        bb = bar_beats if bar_beats and bar_beats > 0 else 4.0
        bar = int(beat // bb)
        out = []
        # glide goes home last
        for item in list(self._landing):
            due, key, g = item
            if bi >= due:
                self._landing.remove(item)
                m = by.get(key)
                if m is not None and self._own(key, "glide", m["values"].get("glide")):
                    out.append(self._set(m, "glide", g))
                self._forget(key)
        # a human hand, a clip that is gone or no longer plays
        for key in list({k[0] for k in self._mine}):
            m = by.get(key)
            if m is None:
                self._forget(key)
                continue
            if any(x[1] == key for x in self._landing):
                continue
            touched = [n for n in CONTROLS + ("glide",) if (key, n) in self._mine and not self._own(key, n, m["values"].get(n))]
            if touched:
                self.events.append(dict(what="hands_off", clip=m.get("name"), control=touched[0], bars=HANDS_OFF_BARS))
                self.reason = f"You took the camera ({touched[0]}): it is yours for {HANDS_OFF_BARS} bars"
                for n in touched:                              # that control is the human's now, at the value they gave it;
                    for d in (self._homes, self._mine, self._was):     # the others keep their own values to go back to
                        d.pop((key, n), None)
                if self._flying == key:
                    self._flying, self._move, self._target = None, None, {}
                if not any(k[0] == key for k in self._mine):
                    self._forget(key)
                self._blocked[key] = bar + HANDS_OFF_BARS
            elif not m.get("playing") or m["values"].get("fly"):
                self._put_back(m, bi, out)
                if self._flying == key:
                    self._flying, self._move, self._target = None, None, {}
        if not active:
            return out
        for key in [k for k, until in self._blocked.items() if bar >= until]:
            del self._blocked[key]
        landing = {x[1] for x in self._landing}
        can = [m for m in models if m.get("playing") and not m["values"].get("fly") and m["key"] not in self._blocked and m["key"] not in landing]
        if not can:
            if self._flying is None and not self._blocked:
                self.reason = ""
            return out
        every = PHRASE_BARS.get(style, 8)
        phrase = bar // every
        m = by.get(self._flying) if self._flying in {x["key"] for x in can} else None
        if (m is None or self._move is None or phrase != self._phrase) and bar % every == 0 and beat - bar * bb < 1.0 and phrase != self._phrase:
            self._phrase = phrase
            if m is None:
                m = max(can, key=lambda x: (x.get("layer", 0), str(x["key"])))     # the model on top
            out += self._begin(m, bar, energy, phase, style)
        if m is not None and self._flying == m["key"]:
            for name in CONTROLS:
                tgt = self._target.get(name)
                if tgt is None:
                    continue
                cur = m["values"].get(name)                    # from where the control is, not from what was last sent
                if not isinstance(cur, (int, float)) or isinstance(cur, bool):
                    cur = self._mine.get((m["key"], name), 0.0)
                nv = round(cur + _clamp(tgt - cur, -STEP[name], STEP[name]), 4)
                if abs(nv - tgt) < 1e-6:
                    del self._target[name]
                if abs(nv - cur) > 1e-9:
                    out.append(self._set(m, name, nv))
        return out

    def _begin(self, m, bar, energy, phase, style):
        """Choose the phrase's move for clip `m` and set its targets. Returns the commands that prepare it (glide up)."""
        key, v, out = m["key"], m["values"], []
        if self._flying != key:
            self._flying, self._target = key, {}
        self._name[key] = m.get("name")
        for name in CONTROLS + ("glide",):
            if (key, name) not in self._homes:
                self._homes[(key, name)] = float(v.get(name) or 0.0)
        if float(v.get("glide") or 0.0) < GLIDE - 1e-9 and (key, "glide") not in self._mine:
            out.append(self._set(m, "glide", GLIDE))
        cur = {n: float(v.get(n) or 0.0) for n in CONTROLS}
        near = cur["close"] > 0.45
        loud = energy >= 0.6 or phase in ("build", "drop")
        quiet = energy <= 0.3 or phase == "break"
        r = self.rng
        if near:
            w = dict(orbit=3.0, drift=1.5, pull_back=3.0 if quiet else 0.6 if loud else 1.5, approach=0.0)
        else:
            w = dict(approach=4.0 if loud else 0.5 if quiet else 2.0, orbit=2.0, drift=1.0 if cur["close"] > 0.1 else 0.3, pull_back=0.0)
        if self._move in w and self._move != "orbit":
            w[self._move] *= 0.2                                   # not the same thing twice
        pick, x = MOVES[0], r.random() * sum(w.values())
        for name in MOVES:
            x -= w[name]
            if x < 0:
                pick = name
                break
        t = {}
        if pick == "approach":
            top = 0.9 if style == "peak" else 0.75 if style == "flow" else 0.6
            t["close"] = round(r.uniform(0.5, top), 3)
            t["graze"] = round(r.uniform(0.15, 0.55), 3)
            t["aim_x"], t["aim_y"] = round(r.uniform(-0.25, 0.25), 3), round(r.uniform(-0.2, 0.3), 3)
            why = "the music is building: the camera goes in" if loud else "a slow approach for this phrase"
        elif pick == "orbit":
            span = r.uniform(0.25, 0.5) * (1 if r.random() < 0.5 else -1)
            reach = min(max(float(self.orbit_reach), 0.0), 1.0)
            if not -reach <= cur["orbit"] + span <= reach:
                span = -span                                       # never across the wrap (or past the reach): turn the other way
            t["orbit"] = round(_clamp(cur["orbit"] + span, -reach, reach), 3)
            why = "round the model, " + ("to the right" if span > 0 else "to the left")
        elif pick == "drift":
            t["aim_x"], t["aim_y"] = round(r.uniform(-0.35, 0.35), 3), round(r.uniform(-0.3, 0.3), 3)
            why = "the view wanders over the model"
        else:
            h = self._homes
            t["close"] = round(min(h[(key, "close")], 0.15), 3) if h[(key, "close")] > 0.15 else h[(key, "close")]
            t["graze"], t["aim_x"], t["aim_y"] = h[(key, "graze")], h[(key, "aim_x")], h[(key, "aim_y")]
            why = "the music is quiet: the camera pulls back" if quiet else "back out to see the whole model"
        self._target = {n: tv for n, tv in t.items() if abs(tv - cur[n]) > 1e-6}
        self._move, self._why = pick, why
        self.reason = f"{pick.replace('_', ' ')}: {why}"
        self.events.append(dict(what="move", move=pick, clip=m.get("name"), layer=m.get("layer"), bar=bar, why=why,
                                energy=round(float(energy), 3), phase=phase, style=style, targets=dict(self._target)))
        return out
