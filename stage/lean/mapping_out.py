"""Lean Mode with projection mapping: how large the mapped picture is drawn, and what is turned down when pictures come late.

Mapping draws every surface at the size of the output window. On a small tablet with a full HD projector that is the dearest
part of a frame, so in Lean Mode the surfaces are drawn into a smaller picture that is then stretched over the window once
(`bounded`, used by stage.mapping.output_pass). The mapping itself, its outlines and corners are never changed.

`LeanMapping` watches the time between pictures. When they stay late it turns things down, one step at a time, in this order:

    1 the looks that cost most        4 one layer is left (the lowest that shows something)
    2 all looks (effects)             5 the mapped picture at 854 x 480
    3 two layers are left             6 the mapped picture at 640 x 360

A step that would change nothing now is passed over. Mapping is never switched off. After a calm time one step comes back; if that
was too early it waits twice as long before the next try. Without a mapping, or outside Lean Mode, nothing here runs.
"""
import time

from ..mapping.outputs import bounded
from .gate import HEAVY_EFFECTS

SIZES = {"960x540": (960, 540), "854x480": (854, 480), "640x360": (640, 360)}
CHOICES = ("auto", "full") + tuple(SIZES)
AUTO = "960x540"
STEPS = ("nothing", "heavy looks", "all looks", "third layer", "second layer", "854x480", "640x360")
LATE = 1.35                       # a picture this many times later than planned is late
JUDGE_S, SHARE = 4.0, 0.15        # this share of late pictures within this time: one step down
START_S = 6.0                     # after a start, a load or a pause nothing is judged for so long
CALM_S, CALM_MAX_S = 45.0, 720.0


def clean_setting(v):
    """The remembered choice: {size, ladder}. ValueError in words."""
    if v is None:
        return None
    if not isinstance(v, dict) or not v or set(v) - {"size", "ladder"}:
        raise ValueError("lean_map must be {size, ladder}")
    size, ladder = v.get("size", "auto"), v.get("ladder", True)
    if size not in CHOICES:
        raise ValueError("lean_map size must be one of " + ", ".join(CHOICES))
    if not isinstance(ladder, bool):
        raise ValueError("lean_map ladder must be true or false")
    return dict(size=size, ladder=ladder)


def _shows(layer):
    return isinstance(layer, dict) and not layer.get("fx_layer") and bool(layer.get("draws")) and (layer.get("opacity") or 0) > 0.001


def _less(effects, level):
    if not effects:
        return effects
    return [] if level >= 2 else [e for e in effects if not (isinstance(e, dict) and e.get("type") in HEAVY_EFFECTS)]


def thinner(plan, level):
    """The plan with a level's steps taken: copies, the given plan is never changed."""
    if level <= 0 or not isinstance(plan, dict):
        return plan
    out, layers = dict(plan), []
    out["comp_fx"] = _less(plan.get("comp_fx"), level)
    room = 99 if level < 3 else 2 if level == 3 else 1
    for layer in plan.get("layers") or []:
        if level >= 2 and isinstance(layer, dict) and layer.get("fx_layer"):
            continue
        if _shows(layer):
            if room <= 0:
                continue
            room -= 1
            layer = dict(layer, effects=_less(layer.get("effects"), level),
                         draws=[dict(d, effects=_less(d.get("effects"), level)) if isinstance(d, dict) and d.get("effects") else d for d in layer["draws"]])
        layers.append(layer)
    out["layers"] = layers
    return out


def _cost(plan):
    """What of a plan the first steps could take away: (heavy looks, looks, layers that show something)."""
    chains = [plan.get("comp_fx") or []]
    shown = 0
    for layer in plan.get("layers") or []:
        if not isinstance(layer, dict):
            continue
        shown += _shows(layer)
        if _shows(layer) or layer.get("fx_layer"):
            chains.append(layer.get("effects") or [])
            chains += [d.get("effects") or [] for d in layer.get("draws") or [] if isinstance(d, dict)]
    n = sum(map(len, chains))
    return n - sum(len(_less(c, 1)) for c in chains), n, shown


class LeanMapping:
    """The render thread asks `plan(plan)` before drawing, gives `frame(seconds, visible)` after it and sets `limit()` on the mapping
    output. `packet()` is what the panel and the phone show."""

    def __init__(self, fps=30, setting=None, now=time.monotonic, mapped=lambda: False, loading=lambda: False, scanning=lambda: False, free=lambda: None, log=lambda m: None, room=None):
        self.fps, self.now, self.mapped, self.loading, self.log = float(fps), now, mapped, loading, log
        self.scanning, self.free, self._stopped = scanning, free, False
        self.room, self._room_lean = room, getattr(room, "lean", "")      # the room look (stage.mapping.room) counts as a look
        self.size, self.ladder = "auto", True
        self.level, self.calm, self.on = 0, CALM_S, False
        self._gaps, self._cost, self._raised = [], (0, 0, 0), None
        self._quiet_until = self._since = now()
        self.window = None
        self.configure(setting)

    def configure(self, setting):
        v = clean_setting(setting) or dict(size="auto", ladder=True)
        self.size, self.ladder = v["size"], v["ladder"]
        self._start(0)

    def _start(self, level):
        self.level, self._gaps = level, []
        self._since = self.now()
        self._quiet_until = max(self._quiet_until, self._since + START_S if level == 0 else self._since + 1.0)

    # ---- the render thread
    def stopped(self, plan):
        """During a camera scan: the plan without its show (its clips leave the graphics memory), else None."""
        now = bool(self.scanning())
        if now != self._stopped:
            self._stopped = now
            if now:
                self.free()
                self.log("[stage] lean mapping: the show is stopped for the scan, its clips have left the graphics memory")
            else:
                self._quiet_until = max(self._quiet_until, self.now() + START_S)
        return dict(plan, layers=[], preview=[], comp_fx=[]) if now else None

    def plan(self, plan):
        on = bool(self.mapped())
        if on != self.on:
            self.on, self.calm, self._raised = on, CALM_S, None
            if self.room is not None:
                self.room.lean = self._room_lean
            self._start(0)
        if not on:
            return plan
        self._cost = _cost(plan)
        if self.room is not None:
            lit = self.room.values["room_on"] > 0.002 and self._room_lean != "off"
            self._cost = (self._cost[0], self._cost[1] + lit, self._cost[2])
            self.room.lean = "off" if self.level >= 2 else self._room_lean
        return thinner(plan, min(self.level, 4))

    def limit(self):
        """The size the mapped picture is drawn within, or None for the window's own."""
        if not self.on or self.size == "full" and self.level < 5:
            return None
        base = SIZES[AUTO if self.size in ("auto", "full") else self.size]
        step = SIZES["640x360"] if self.level >= 6 else SIZES["854x480"] if self.level >= 5 else base
        return min(base, step)

    def frame(self, seconds, visible=True):
        if not self.on or not self.ladder:
            return
        if self._stopped:                                        # a scan: the show is not drawn, nothing can be learned from it
            self._gaps = []
            return
        t = self.now()
        if not visible or seconds > 1.0 or self.loading():
            self._gaps, self._quiet_until = [], t + (START_S if self.loading() else 1.0)
            return
        if t < self._quiet_until:
            return
        self._gaps.append((t, seconds))
        while self._gaps and t - self._gaps[0][0] > JUDGE_S:
            self._gaps.pop(0)
        if len(self._gaps) < 8 or t - self._gaps[0][0] < JUDGE_S * 0.8:
            return
        late = sum(g > LATE / self.fps for _, g in self._gaps) / len(self._gaps)
        if late >= SHARE:
            to = self._down()
            if to is not None:
                if self._raised is not None and t - self._raised < 30.0:
                    self.calm = min(CALM_MAX_S, self.calm * 2)
                self._raised = None
                self.log(f"[stage] lean mapping: pictures come late, turned down: {STEPS[to]}")
                self._start(to)
            self._since = t
        elif late > 0.03:
            self._since = t
        elif self.level and t - self._since >= self.calm:
            self._start(self._up())
            self._raised = t
            self.log("[stage] lean mapping: pictures come in time, one step back")

    def _useful(self, k):
        heavy, looks, layers = self._cost
        if k <= 2:
            return bool(heavy if k == 1 else looks)
        if k <= 4:
            return layers > (2 if k == 3 else 1)
        base = SIZES[AUTO if self.size in ("auto", "full") else self.size]
        want = SIZES[STEPS[k]]
        w = self.window
        return want < base and (w is None or w[0] > want[0] or w[1] > want[1])

    def _down(self):
        return next((k for k in range(self.level + 1, len(STEPS)) if self._useful(k)), None)

    def _up(self):
        return next((k for k in range(self.level - 1, 0, -1) if self._useful(k)), 0)

    # ---- in words
    def packet(self):
        if not self.on:
            return dict(on=False, size=self.size, ladder=self.ladder, level=0, words="No mapping is in use.")
        g = [s for _, s in self._gaps]
        fps = len(g) / sum(g) if g and sum(g) > 0 else None
        drawn = bounded(self.limit(), *self.window) if self.window else None
        words = "Measuring..." if fps is None else f"{fps:.0f} pictures a second" + (", in time" if fps >= 0.95 * self.fps else f" instead of {self.fps:.0f}")
        less = []
        if self.level >= 1:
            less.append("costly looks are off" if self.level == 1 else "looks are off")
        if self.level >= 3 and self._cost[2] > 1:
            less.append(f"{'two layers' if self.level == 3 and self._cost[2] > 2 else 'one layer' if self.level >= 4 else 'all layers'} shown")
        if self.level >= 5:
            less.append("the picture is drawn smaller")
        if less:
            words += ". Turned down so that it keeps up: " + ", ".join(less)
        if self.level and self._down() is None and fps is not None and fps < 0.9 * self.fps:
            words += ". Nothing more can be turned down: use fewer or simpler surfaces"
        return dict(on=True, size=self.size, ladder=self.ladder, level=self.level, step=STEPS[self.level], fps=round(fps, 1) if fps else None, drawn=list(drawn) if drawn else None, words=words + ".")
