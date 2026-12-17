"""Hands-on flying: a human steers the camera of the playing 3D model, or the model itself, with held keys, an
on-screen pad or any other source of five axes (DESIGN.md "Hands-on flying").

Pure: no engine, no clock of its own. The engine gives it the playing model clip's values each frame and applies the
`set` commands it returns, so the moves ride the same controls the flight pilot and the panel use (and the renderer's
own smoothing, `fly_glide` and `glide`, on top). Input is five axes, each -1..1:

    x  left / right (A, D)      z  back / forward (S, W)      y  down / up (Q, E)
    lx look left / right        ly look down / up             (arrow keys or J L / K I)

Each axis drives a speed that builds up and dies away (ACCEL_S, DAMP_S: the same curve at any frame rate), and the speed
moves one control of the clip. Which control depends on what is toggled (`mode`) and on the clip (`view`):

Senders repeat held axes at least every HOLD_S (the panel and the window do), or say `for_s`.

    camera, in a fly-through   x lane_x   y lane_y   z along   lx look_x   ly look_y
    camera, round an object    x orbit    y aim_y    z close   lx aim_x    ly graze
    model                      x turn     y roll     z size    lx turn     ly tilt
"""
import math

from . import effects as _fx

MODES = ("camera", "model")
AXES = ("x", "y", "z", "lx", "ly")
ACCEL_S = 0.18                  # seconds for a speed to come two thirds of the way to what the key asks
DAMP_S = 0.30                   # ...and to die away by two thirds when it is let go
FAST, SLOW = 2.0, 0.3           # Shift, Ctrl or Z
IDLE_S = 8.0                    # seconds without input before the flight pilot may fly again
IDLE_RANGE = (1.0, 120.0)
STILL = 0.03                    # a let-go speed under this share of the full speed is rest (about a second after)
HOLD_S = 1.5                    # axes nobody has repeated for this long are let go (a lost panel, a lost focus)
FOR_RANGE = (0.1, 30.0)         # for_s: how long the axes of one command hold instead (an agent's "forward for 3 seconds")
MAX_DT = 0.1                    # a stalled frame moves no further than this much time
# units of the control a second at full input (before FAST / SLOW). The fastest turn, a model with Shift held, is
# 0.2 * 2 = 0.4 of the control's -1..1 a second: 72 degrees a second.
MAP = {
    "fly": dict(x=("lane_x", 0.6), y=("lane_y", 0.6), z=("along", 0.2), lx=("look_x", 0.6), ly=("look_y", 0.6)),
    "object": dict(x=("orbit", 0.2), y=("aim_y", 0.5), z=("close", 0.25), lx=("aim_x", 0.5), ly=("graze", 0.4)),
    "model": dict(x=("turn", 0.2), y=("roll", 0.2), z=("size", 0.35), lx=("turn", 0.2), ly=("tilt", 0.4)),
}
NEAR = 0.75                     # with the camera right on the surface (close 1) it turns and pans at 1 - NEAR of the speed
CORNER = 0.8                    # ...and with graze and an aim at their ends too (the lens scrapes the surface) at a fifth of that
FAST_FROM, FAST_GONE = 0.5, 0.9 # round an object Shift gives less from here on, and nothing from here on, of close, aim or graze
BIG = 0.85                      # a model larger than this (its usual size) turns slower in proportion: a big one sweeps the screen


def near_scale(view, name, values):
    """How much slower a control moves because the picture is close up: the same turn sweeps far more of the screen
    when the camera is on the surface or the model fills the picture."""
    if view == "object" and name in ("orbit", "aim_x", "aim_y", "graze"):
        close = min(max(float(values.get("close", 0.0)), 0.0), 1.0)
        aim = min(max(abs(float(values.get("aim_x", 0.0))), abs(float(values.get("aim_y", 0.0)))), 1.0)
        corner = close * aim * min(max(float(values.get("graze", 0.0)), 0.0), 1.0)
        return (1.0 - NEAR * close) * (1.0 - CORNER * corner)
    if view == "model" and name in ("turn", "roll", "tilt"):
        return min(1.0, BIG / max(float(values.get("size", BIG)), 1e-3))
    return 1.0
CONTROLS = tuple(sorted({n for m in MAP.values() for n, _ in m.values()}))
_P = {p.name: p for p in _fx.MODEL["params"]}
LIMITS = {n: (float(_P[n].lo), float(_P[n].hi), bool(getattr(_P[n], "wrap", False))) for n in CONTROLS}
# key names (lower case; the panel's event.key and the output window's keys are both turned into these)
KEYS = {"w": ("z", 1), "s": ("z", -1), "a": ("x", -1), "d": ("x", 1), "q": ("y", -1), "e": ("y", 1),
        "left": ("lx", -1), "right": ("lx", 1), "up": ("ly", 1), "down": ("ly", -1),
        "j": ("lx", -1), "l": ("lx", 1), "i": ("ly", 1), "k": ("ly", -1)}
KEY_TOGGLE, KEY_MODE, KEY_STOP, KEY_RESET = "v", "c", "space", "r"
CONFIG_KEYS = ("on", "mode", "toggle", "idle_s", "on_output", "axes", "for_s", "fast", "slow", "stop", "reset")
TOGGLES = ("on", "mode")


def axes_from(held):
    """The five axes from the set of key names held down: opposite keys cancel, two keys for one way are one."""
    out = dict.fromkeys(AXES, 0.0)
    for ax in AXES:
        ways = {s for k, (a, s) in KEYS.items() if a == ax and k in held}
        out[ax] = float(sum(ways))
    return out


def view_of(mode, fly):
    return "model" if mode == "model" else ("fly" if fly else "object")


def _bool(c, k):
    v = c[k]
    if not isinstance(v, bool):
        raise ValueError(f"humanfly: {k} must be true or false")
    return v


def fast_scale(view, values):
    """What Shift multiplies the speed by. FAST, except round an object near the ends of close, aim or graze, where
    the picture is a close-up that a fast move would sweep across the whole screen: there it falls to 1."""
    if view != "object":
        return FAST
    e = max(float(values.get("close", 0.0)), abs(float(values.get("aim_x", 0.0))), abs(float(values.get("aim_y", 0.0))),
            float(values.get("graze", 0.0)))
    k = min(max((e - FAST_FROM) / (FAST_GONE - FAST_FROM), 0.0), 1.0)
    return FAST + (1.0 - FAST) * k


class HumanFly:
    def __init__(self):
        self.on, self.mode, self.idle_s, self.on_output = False, "camera", IDLE_S, False
        self.axes = dict.fromkeys(AXES, 0.0)
        self.fast = self.slow = False
        self._vel = dict.fromkeys(AXES, 0.0)
        self._last = -math.inf           # when a hand last asked for something
        self._key, self._name, self._view, self._path = None, None, None, None
        self._home = {}                  # control -> the clip's value before the hand first moved it
        self._reset = False
        self._until = -math.inf          # when the held axes let go by themselves

    # ------------------------------------------------------------------ what the hand asks
    def configure(self, c, now):
        """One `humanfly` command: any of on, mode, idle_s, on_output, axes {x y z lx ly}, fast, slow, stop, reset.
        Checked whole before anything changes (ValueError). Returns True when it was a hand on the controls (it moved,
        stopped, reset or changed mode), which is what holds the flight pilot off."""
        if not isinstance(c, dict):
            raise ValueError("humanfly: not a command")
        extra = sorted(k for k in c if k not in CONFIG_KEYS and k not in ("cmd", "g"))
        if extra:
            raise ValueError(f"humanfly: unknown field {extra[0]}")
        new = {}
        for k in ("on", "on_output", "fast", "slow", "stop", "reset"):
            if k in c:
                new[k] = _bool(c, k)
        if "mode" in c:
            if c["mode"] not in MODES:
                raise ValueError("humanfly: mode must be camera or model")
            new["mode"] = c["mode"]
        if "toggle" in c:
            if c["toggle"] not in TOGGLES or c["toggle"] in new:
                raise ValueError("humanfly: toggle must be on or mode (and not given with it)")
            if c["toggle"] == "on":
                new["on"] = not self.on
            else:
                new["mode"] = MODES[1 - MODES.index(self.mode)]
        if "for_s" in c:
            v = c["for_s"]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not FOR_RANGE[0] <= v <= FOR_RANGE[1]:
                raise ValueError(f"humanfly: for_s must be a number from {FOR_RANGE[0]:g} to {FOR_RANGE[1]:g}")
            if "axes" not in c:
                raise ValueError("humanfly: for_s goes with axes")
        if "idle_s" in c:
            v = c["idle_s"]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not IDLE_RANGE[0] <= v <= IDLE_RANGE[1]:
                raise ValueError(f"humanfly: idle_s must be a number from {IDLE_RANGE[0]:g} to {IDLE_RANGE[1]:g}")
            new["idle_s"] = float(v)
        if "axes" in c:
            a = c["axes"]
            if not isinstance(a, dict) or any(k not in AXES for k in a):
                raise ValueError("humanfly: axes must be an object of x, y, z, lx, ly")
            for k, v in a.items():
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not -1.0 <= v <= 1.0:
                    raise ValueError(f"humanfly: axis {k} must be a number from -1 to 1")
            new["axes"] = {k: float(v) for k, v in a.items()}
        hand = False
        for k in ("on", "on_output", "idle_s", "fast", "slow"):
            if k in new:
                setattr(self, k, new[k])
        if "mode" in new and new["mode"] != self.mode:
            self.mode, hand = new["mode"], True
            self._vel = dict.fromkeys(AXES, 0.0)           # the same keys mean something else now: nothing carries over
        if "axes" in new:
            self.axes.update(new["axes"])
            self._until = now + float(c.get("for_s", HOLD_S))
            hand = hand or any(self.axes.values())
        if new.get("stop"):
            self.axes = dict.fromkeys(AXES, 0.0)
            self._vel = dict.fromkeys(AXES, 0.0)
            hand = True
        if new.get("reset"):
            self._reset, hand = True, True
        if not self.on:                                    # off: the keys are let go, and nothing is held
            self.axes = dict.fromkeys(AXES, 0.0)
            self._vel = dict.fromkeys(AXES, 0.0)
            self.fast = self.slow = False
            self._reset = False
            self._last = -math.inf
            return False
        if hand:
            self._last = now
        return hand

    def moving(self):
        return any(self.axes.values()) or any(self._vel.values())

    def moved(self):
        """The controls the hand has moved on this clip (what R puts back)."""
        return sorted(self._home)

    def holding(self, now):
        """The hand has the controls: it is moving them, or did within the last idle_s seconds."""
        return self.on and (self.moving() or self._reset or now - self._last < self.idle_s)

    # ------------------------------------------------------------------ the frame
    def tick(self, dt, now, target):
        """One frame. `target`: None or dict(key, path, name, fly, values {control: value}) of the playing 3D model.
        Returns the `set` commands that move it."""
        if not self.on or target is None:
            self._vel = dict.fromkeys(AXES, 0.0)
            self._key = None if target is None else self._key
            if target is None:
                self._name = self._path = self._view = None
            return []
        if target["key"] != self._key:                     # another clip came on: start from rest on it
            self._key, self._name = target["key"], target.get("name")
            self._vel = dict.fromkeys(AXES, 0.0)
            self._home = {}
        self._name, self._path = target.get("name"), target["path"]
        view = self._view = view_of(self.mode, target.get("fly"))
        values, path, out = target["values"], target["path"], []
        if self._reset:                                    # back to where the clip was before the hand moved it
            self._reset = False
            self._vel = dict.fromkeys(AXES, 0.0)
            for n, v in self._home.items():
                if abs(values.get(n, v) - v) > 1e-9:
                    out.append(dict(cmd="set", path=f"{path}/{n}", value=v, g="humanfly"))
            self._home = {}
            return out
        dt = min(max(float(dt), 0.0), MAX_DT)
        if any(self.axes.values()):
            if now > self._until:                          # nobody repeated them: let go (HOLD_S, or the command's for_s)
                self.axes = dict.fromkeys(AXES, 0.0)
            self._last = now                               # a key is down: the idle time counts from when it is let go
        mult = (fast_scale(view, values) if self.fast else 1.0) * (SLOW if self.slow else 1.0)
        step = {}
        for ax in AXES:
            name, rate = MAP[view][ax]
            goal = self.axes[ax] * rate * mult
            v = self._vel[ax]
            tau = ACCEL_S if abs(goal) > abs(v) or goal * v < 0 else DAMP_S
            v += (goal - v) * (1.0 - math.exp(-dt / tau)) if dt > 0 else 0.0
            if goal == 0.0 and abs(v) < STILL * rate:      # it comes to rest, it does not creep for seconds
                v = 0.0
            self._vel[ax] = v
            if v:
                step[name] = step.get(name, 0.0) + v * dt * near_scale(view, name, values)
                step.setdefault("_axes_" + name, []).append(ax)
        for name in [n for n in step if not n.startswith("_axes_")]:
            lo, hi, wrap = LIMITS[name]
            cur = float(values.get(name, _P[name].default))
            new = cur + step[name]
            if wrap:
                new = lo + (new - lo) % (hi - lo)
            elif not lo <= new <= hi:
                new = min(max(new, lo), hi)
                for ax in step["_axes_" + name]:           # at the end of its travel: it stops, it does not push
                    self._vel[ax] = 0.0
            if abs(new - cur) > 1e-9:
                self._home.setdefault(name, cur)
                out.append(dict(cmd="set", path=f"{path}/{name}", value=new, g="humanfly"))
        return out

    def packet(self, now):
        return dict(on=self.on, mode=self.mode, active=bool(self.holding(now)), moving=bool(self.on and self.moving()),
                    idle_s=self.idle_s, on_output=self.on_output, target=self._name if self.on else None,
                    path=self._path if self.on else None,
                    view=self._view if self.on else None, fast=self.fast, slow=self.slow,
                    label=("FLY: " + ("MODEL" if self.mode == "model" else "CAMERA")) if self.on else None)
