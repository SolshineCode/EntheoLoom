"""Drivers: the things that can move a control. Pure Python, no GL, no audio device.

A driver is a small validated dict (its spec) plus a `DriverRuntime` that turns the frame's signals into one
number in 0..1. What that number does to a control (add to it, scale it, or own it between two points) is the
spec's `mode`, applied in stage.params.

Kinds:
  audio    follows a sound band (level, low, mid, high, band0..band7, flux), the voice in the music (voice) or the
           room seen by a camera (room.motion, room.crowd, room.x, room.y, room.sway, room.hands) with gain, a floor,
           and separate attack and release times. The release time is what Resolume calls Fall.
  trigger  jumps to 1 on an event (kick, snare, hat, any onset, every beat, every bar, a voice starting) and decays.
  lfo      a repeating shape locked to the beat (or free running in Hz): sine, triangle, saw, ramp, square,
           random (a new value each cycle) and noise (smooth random).
  step     a step sequencer: up to 64 values walked on the beat, with optional glide.
  clip     an envelope drawn over the clip's own position (0..1), so a control can change during the loop.
  macro    one of eight dials.
  transition  the progress of the owning layer's transition (or of the most recent column launch), as a ramp or a
           peak, so a control can ride a transition (Arena's `transition` animation source).

What this module is not: it does not know about layers, clips or effects, and it does no sound analysis.
"""
import math
from collections.abc import Mapping

from . import player as _player
from ._strict import finite

KINDS = ("audio", "eq_band", "sidechain", "trigger", "lfo", "step", "clip", "macro", "transition", "breath")
MODES = ("add", "scale", "range")
CURVES = ("lin", "exp", "log", "scurve")
SOUND_SOURCES = ("level", "low", "mid", "high", "flux") + tuple(f"band{i}" for i in range(8))
# voice: stage.voice (0 when its model is not installed). room.*: stage.roomsense, all 0..1 and all 0 with no camera
# (room.x / room.y are where the movement is, 0.5 = the centre of the picture).
VOICE_SOURCES = ("voice",)
ROOM_SOURCES = ("room.motion", "room.crowd", "room.x", "room.y", "room.sway", "room.hands")
# rx.*: stage.reactivity (multi-band, section-aware reactions; all 0 with reactivity 0)
# hand.*: stage.livehands, a person's hands seen by the camera; all 0..1 and 0 while it is off or no hand is seen
HAND_SOURCES = tuple(f"hand.{s}_{k}" for s in ("left", "right") for k in ("x", "y", "open", "pinch", "speed", "near")) + ("hand.seen",)
RX_SOURCES = ("rx.kick", "rx.snare", "rx.hat", "rx.bass", "rx.mid", "rx.centroid", "rx.energy", "rx.density", "rx.beat",
              "rx.roll", "rx.accent", "rx.phrase", "rx.flash", "rx.drop", "rx.build", "rx.gain")
AUDIO_SOURCES = SOUND_SOURCES + VOICE_SOURCES + ROOM_SOURCES + HAND_SOURCES + RX_SOURCES + _player.SIGNALS        # play.*: what a person plays
TRIGGER_SOURCES = ("kick", "snare", "hat", "onset", "beat", "bar", "voice_start") + _player.TRIGGERS
LFO_SHAPES = ("sine", "triangle", "saw", "ramp", "square", "random", "noise")
LFO_DIRECTIONS = ("one_way", "both")
MOVES_WITH = ("level", "hit")
EQ_LO_HZ, EQ_HI_HZ, EQ_BINS = 20.0, 20000.0, 64
EQ_PRESETS = (
    ("sub", 20.0, 80.0),
    ("kick", 60.0, 150.0),
    ("snare", 150.0, 1200.0),
    ("vocal", 300.0, 3400.0),
    ("hats", 5000.0, 16000.0),
)
# transition: "layer" reads the owning layer's running transition, "comp" the most recent column launch (signals
# `transition` and `comp_transition`, 0..1 while it runs, 0 when nothing runs). ramp = the progress itself, peak =
# 0 at both ends and 1 half way (a blur that is strongest mid-transition).
TRANSITION_SOURCES = ("layer", "comp")
TRANSITION_SHAPES = ("ramp", "peak")
TRANSITION_SIGNALS = {"layer": "transition", "comp": "comp_transition"}
GAIN_MAX, ATTACK_MAX_MS, RELEASE_MAX_MS, DECAY_MAX_MS = 8.0, 2000.0, 5000.0, 10000.0
STEPS_MAX, POINTS_MAX, MACROS = 64, 16, 8
BEATS_PER_BAR = 4.0
COUNTER_KEYS = {"kick": "kick_n", "snare": "snare_n", "hat": "hat_n", "onset": "onset_n", "voice_start": "voice_start_n",
                **_player.COUNTERS}
TAU = 2.0 * math.pi
# breath: a weighted follower. The value has mass: it starts from rest, arrives after about `weight_s`, can overshoot a
# little (`bounce`), lets go `exhale` times more slowly than it takes in, and keeps moving on two slow waves when the
# music is silent (`drift`, the share of the range that belongs to the waves; their periods are `drift_s` and
# `drift_s` times the golden ratio, so they do not line up into an obvious repeat).
BREATH_SETTLE = 3.89          # a critically damped spring covers 90 % of a step after 3.89 / w0 seconds
BREATH_H = 1.0 / 240.0        # integration step (the result does not depend on the frame rate)
PHI = (1.0 + math.sqrt(5.0)) / 2.0


def _f(v, lo, hi, default):
    """A finite float clamped to lo..hi; anything else is the default."""
    f = finite(v)
    return float(default) if f is None else float(min(max(f, lo), hi))


def _pick(v, allowed, what, default=None):
    if v is None and default is not None:
        return default
    if not isinstance(v, str) or v not in allowed:
        raise ValueError(f"driver: unknown {what} {v!r}")
    return v


def default_spec(kind):
    """A sensible starting spec for a kind (what the UI inserts when a driver is added)."""
    return {"audio": dict(kind="audio", source="low"),
            "eq_band": dict(kind="eq_band", lo_hz=120.0, hi_hz=260.0, moves_with="level", attack_ms=5.0, release_ms=200.0),
            "sidechain": dict(kind="sidechain", moves_with="hit", attack_ms=0.0, release_ms=250.0),
            "trigger": dict(kind="trigger", source="kick"),
            "lfo": dict(kind="lfo"), "step": dict(kind="step", steps=[1.0, 0.0, 0.5, 0.0]),
            "clip": dict(kind="clip", points=[[0.0, 0.0], [1.0, 1.0]]), "macro": dict(kind="macro", index=0),
            "transition": dict(kind="transition", source="layer", shape="peak"),
            "breath": dict(kind="breath", source="low", mode="add", amount=0.3)}[kind]


def validate(raw):
    """Clean one driver spec. Raises ValueError for anything that is not a usable driver; numbers are clamped,
    unknown keys dropped. validate(validate(x)) == validate(x)."""
    if not isinstance(raw, dict):
        raise ValueError("driver: not a dict")
    kind = _pick(raw.get("kind"), KINDS, "kind")
    out = dict(kind=kind,
               mode=_pick(raw.get("mode"), MODES, "mode", "add"),
               amount=_f(raw.get("amount"), -1.0, 1.0, 0.5),       # add: share of the control's range, signed
               depth=_f(raw.get("depth"), 0.0, 1.0, 1.0),          # scale: how far silence closes the control
               lo=_f(raw.get("lo"), 0.0, 1.0, 0.0),                # range: the control at 0 and at 1, as a share
               hi=_f(raw.get("hi"), 0.0, 1.0, 1.0),                #        of its range (lo > hi reverses it)
               curve=_pick(raw.get("curve"), CURVES, "curve", "lin"),
               invert=bool(raw.get("invert", False)),
               enabled=bool(raw.get("enabled", True)))
    if kind == "audio":
        out.update(source=_pick(raw.get("source"), AUDIO_SOURCES, "audio source"),
                   gain=_f(raw.get("gain"), 0.0, GAIN_MAX, 1.0),
                   floor=_f(raw.get("floor"), 0.0, 0.95, 0.0),
                   attack_ms=_f(raw.get("attack_ms"), 0.0, ATTACK_MAX_MS, 0.0),
                   release_ms=_f(raw.get("release_ms"), 0.0, RELEASE_MAX_MS, 150.0))
    elif kind == "eq_band":
        lo_hz = _f(raw.get("lo_hz"), EQ_LO_HZ, EQ_HI_HZ - 10.0, 120.0)
        hi_hz = _f(raw.get("hi_hz"), EQ_LO_HZ + 10.0, EQ_HI_HZ, 260.0)
        if hi_hz <= lo_hz:
            hi_hz = min(EQ_HI_HZ, lo_hz + 10.0)
            lo_hz = min(lo_hz, hi_hz - 10.0)
        out.update(lo_hz=lo_hz, hi_hz=hi_hz,
                   moves_with=_pick(raw.get("moves_with"), MOVES_WITH, "eq_band moves_with", "level"),
                   gain=_f(raw.get("gain"), 0.0, GAIN_MAX, 1.0),
                   floor=_f(raw.get("floor"), 0.0, 0.95, 0.0),
                   attack_ms=_f(raw.get("attack_ms"), 0.0, ATTACK_MAX_MS, 5.0),
                   release_ms=_f(raw.get("release_ms"), 0.0, RELEASE_MAX_MS, 200.0))
    elif kind == "sidechain":
        out.update(moves_with=_pick(raw.get("moves_with"), MOVES_WITH, "sidechain moves_with", "hit"),
                   gain=_f(raw.get("gain"), 0.0, GAIN_MAX, 1.0),
                   floor=_f(raw.get("floor"), 0.0, 0.95, 0.0),
                   attack_ms=_f(raw.get("attack_ms"), 0.0, ATTACK_MAX_MS, 0.0),
                   release_ms=_f(raw.get("release_ms"), 0.0, RELEASE_MAX_MS, 250.0))
    elif kind == "trigger":
        out.update(source=_pick(raw.get("source"), TRIGGER_SOURCES, "trigger source"),
                   decay_beats=_f(raw.get("decay_beats"), 0.0, 64.0, 0.5),
                   decay_ms=_f(raw.get("decay_ms"), 0.0, DECAY_MAX_MS, 0.0))      # > 0: use time instead of beats
    elif kind == "lfo":
        out.update(shape=_pick(raw.get("shape"), LFO_SHAPES, "lfo shape", "sine"),
                   sync=_pick(raw.get("sync"), ("beat", "free"), "lfo sync", "beat"),
                   direction=_pick(raw.get("direction"), LFO_DIRECTIONS, "lfo direction", "one_way"),
                   rate_beats=_f(raw.get("rate_beats"), 1.0 / 64.0, 256.0, 4.0),   # beats per cycle
                   rate_hz=_f(raw.get("rate_hz"), 0.001, 30.0, 0.5),               # cycles per second when free
                   phase=_f(raw.get("phase"), 0.0, 1.0, 0.0),
                   width=_f(raw.get("width"), 0.01, 0.99, 0.5),                    # square: share of the cycle high
                   seed=int(_f(raw.get("seed"), 0, 9999, 0)))
    elif kind == "step":
        steps = raw.get("steps")
        if not isinstance(steps, (list, tuple)) or not 1 <= len(steps) <= STEPS_MAX:
            raise ValueError("driver: steps must be a list of 1 to 64 numbers")
        nums = [finite(s) for s in steps]
        if any(n is None for n in nums):
            raise ValueError("driver: steps must be numbers")
        out.update(steps=[min(max(n, 0.0), 1.0) for n in nums],
                   rate_beats=_f(raw.get("rate_beats"), 1.0 / 64.0, 64.0, 1.0),    # beats per step
                   glide=_f(raw.get("glide"), 0.0, 1.0, 0.0))
    elif kind == "clip":
        pts = raw.get("points")
        if not isinstance(pts, (list, tuple)) or not 2 <= len(pts) <= POINTS_MAX:
            raise ValueError("driver: points must be a list of 2 to 16 [x, y] pairs")
        clean = []
        for p in pts:
            if not isinstance(p, (list, tuple)) or len(p) != 2:
                raise ValueError("driver: each point is [x, y]")
            clean.append([_f(p[0], 0.0, 1.0, 0.0), _f(p[1], 0.0, 1.0, 0.0)])
        out.update(points=sorted(clean, key=lambda p: p[0]))     # by x only: a vertical step keeps its order
    elif kind == "transition":
        out.update(source=_pick(raw.get("source"), TRANSITION_SOURCES, "transition source", "layer"),
                   shape=_pick(raw.get("shape"), TRANSITION_SHAPES, "transition shape", "ramp"))
    elif kind == "breath":
        out.update(source=_pick(raw.get("source"), AUDIO_SOURCES, "audio source", "low"),
                   gain=_f(raw.get("gain"), 0.0, GAIN_MAX, 1.0),
                   floor=_f(raw.get("floor"), 0.0, 0.95, 0.0),
                   weight_s=_f(raw.get("weight_s"), 0.1, 4.0, 0.6),      # seconds to cover 90 % of a change
                   bounce=_f(raw.get("bounce"), 0.0, 1.0, 0.15),         # 0 = no overshoot, 1 = a clear swing past
                   exhale=_f(raw.get("exhale"), 1.0, 8.0, 2.0),          # falling is this many times slower
                   drift=_f(raw.get("drift"), 0.0, 1.0, 0.2),            # share of the range that breathes by itself
                   drift_s=_f(raw.get("drift_s"), 4.0, 120.0, 20.0),     # seconds per slow wave
                   seed=int(_f(raw.get("seed"), 0, 9999, 0)))
    else:
        idx = raw.get("index")
        if isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx < MACROS:
            raise ValueError("driver: macro index must be 0 to 7")
        out.update(index=idx)
    return out


def _sig(signals, key):
    """One signal as a finite float in 0..1 (missing, broken or wrong-typed reads as 0)."""
    v = finite(signals.get(key) if isinstance(signals, Mapping) else None)
    return 0.0 if v is None else min(max(v, 0.0), 1.0)


def _raw(signals, key, default):
    v = finite(signals.get(key) if isinstance(signals, Mapping) else None)
    return default if v is None else v


BEAT_MAX = 1.0e12        # a beat counter beyond this is garbage (or a hostile 1e307) and reads as 0


def _beat(signals, default=0.0):
    b = _raw(signals, "beat", None)
    if b is None:
        return default
    return b if abs(b) <= BEAT_MAX else 0.0


def _hash01(seed, n):
    """A repeatable value in 0..1 for an integer cycle number (the random and noise shapes)."""
    x = (int(n) * 374761393 + int(seed) * 668265263 + 1274126177) & 0xFFFFFFFF
    x = ((x ^ (x >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((x ^ (x >> 16)) & 0xFFFFFF) / float(0xFFFFFF)




def eq_bin_range(lo_hz, hi_hz, n=EQ_BINS):
    """Map [lo_hz, hi_hz] (20..20000 Hz) onto [i0, i1) log-spaced bin indices."""
    lo_l = math.log(EQ_LO_HZ)
    span = math.log(EQ_HI_HZ) - lo_l
    f0 = max(EQ_LO_HZ, min(float(lo_hz), EQ_HI_HZ))
    f1 = max(f0, min(float(hi_hz), EQ_HI_HZ))
    i0 = int(max(0, min(n - 1, math.floor((math.log(f0) - lo_l) / span * n))))
    i1 = int(max(i0 + 1, min(n, math.ceil((math.log(f1) - lo_l) / span * n))))
    return i0, i1

def shape_curve(x, curve):
    if curve == "exp":
        return x * x
    if curve == "log":
        return math.sqrt(x)
    if curve == "scurve":
        return x * x * (3.0 - 2.0 * x)
    return x


class DriverRuntime:
    """The moving part of one driver: followers, phases and edge detectors. step() returns 0..1."""

    def __init__(self, spec):
        self.spec = spec
        self.y = 0.0                     # audio follower level / trigger envelope
        self._prev = None                # trigger: previous signal value, or previous beat / bar number
        self._cnt = None                 # trigger: last onset counter value seen
        self._free_n = 0                 # lfo: whole cycles run free (never wrapped, so random values keep going)
        self._free_f = 0.0               # lfo: fractional part of the free-running phase
        self.out = 0.0                   # the last output, for the meters
        self._bx = self._bv = 0.0        # breath: position and speed of the weighted value
        self._bt = 0.0                   # breath: seconds run (the slow waves; never reset by an edit)

    def retune(self, spec):
        """Swap the spec but keep the state when the kind and source are unchanged, so an edit does not make the
        picture jump. A new source starts fresh (no stale edge or counter, no leftover envelope); an lfo that
        changes its sync restarts its free phase."""
        old = self.spec
        if spec["kind"] != old["kind"]:
            self.__init__(spec)
            return
        self.spec = spec
        if spec.get("source") != old.get("source"):
            self.y, self._prev, self._cnt = 0.0, None, None
        if spec["kind"] == "lfo" and spec["sync"] != old["sync"]:
            self._free_n, self._free_f = 0, 0.0

    def step(self, dt, signals):
        s = self.spec
        dt = finite(dt)
        dt = 0.0 if dt is None or dt < 0.0 else min(dt, 1.0)
        x = getattr(self, "_" + s["kind"])(dt, signals, s)
        x = min(max(x, 0.0), 1.0)
        x = shape_curve(x, s["curve"])
        if s["invert"]:
            x = 1.0 - x
        self.out = float(min(max(x, 0.0), 1.0))
        return self.out

    # ---- kinds
    def _audio(self, dt, signals, s):
        raw = min(_sig(signals, s["source"]) * s["gain"], 1.0) if s["gain"] <= 1.0 else \
            min(max(_raw(signals, s["source"], 0.0), 0.0) * s["gain"], 1.0)
        if s["floor"] > 0.0:
            raw = max(0.0, (raw - s["floor"]) / (1.0 - s["floor"]))
        tau = (s["attack_ms"] if raw > self.y else s["release_ms"]) / 1000.0
        if tau <= 0.0:
            self.y = raw
        else:
            self.y += (raw - self.y) * (1.0 - math.exp(-dt / tau))
        return self.y

    def _follow(self, raw, dt, s):
        if s["floor"] > 0.0:
            raw = max(0.0, (raw - s["floor"]) / (1.0 - s["floor"]))
        tau = (s["attack_ms"] if raw > self.y else s["release_ms"]) / 1000.0
        if tau <= 0.0:
            self.y = raw
        else:
            self.y += (raw - self.y) * (1.0 - math.exp(-dt / tau))
        return self.y

    def _eq_band(self, dt, signals, s):
        key = "eq_flux" if s["moves_with"] == "hit" else "eq_spectrum"
        arr = signals.get(key) if isinstance(signals, Mapping) else None
        if isinstance(arr, (list, tuple)) and len(arr) >= 2:
            i0, i1 = eq_bin_range(s["lo_hz"], s["hi_hz"], len(arr))
            chunk = [min(max(finite(v) or 0.0, 0.0), 1.0) for v in arr[i0:i1]]
            val = max(chunk) if s["moves_with"] == "hit" else (sum(chunk) / len(chunk))
        else:
            # fallback when only the 8 coarse bands are supplied in signals
            i0, i1 = eq_bin_range(s["lo_hz"], s["hi_hz"], 8)
            chunk = [_sig(signals, f"band{i}") for i in range(i0, i1)]
            val = max(chunk) if s["moves_with"] == "hit" else (sum(chunk) / len(chunk))
            if s["moves_with"] == "hit":
                prev = 0.0 if self._prev is None else self._prev
                self._prev = val
                val = min(max((val - prev) * 3.0, 0.0), 1.0)
        raw = min(max(val * s["gain"], 0.0), 1.0)
        return self._follow(raw, dt, s)

    def _sidechain(self, dt, signals, s):
        if s["moves_with"] == "hit":
            cnt = _raw(signals, "sidechain.onset_n", None)
            fired = False
            if cnt is not None:
                fired = self._cnt is not None and cnt > self._cnt
                self._cnt = cnt
            flux = _sig(signals, "sidechain.flux")
            raw = 1.0 if fired else min(max(flux * s["gain"], 0.0), 1.0)
            if fired:
                raw = min(max(1.0 * s["gain"], 0.0), 1.0)
        else:
            val = _sig(signals, "sidechain.level")
            raw = min(max(val * s["gain"], 0.0), 1.0)
        return self._follow(raw, dt, s)

    def _trigger(self, dt, signals, s):
        fired, src = False, s["source"]
        if src in ("beat", "bar"):
            beat = _beat(signals, None)
            if beat is not None:
                per = 1.0
                if src == "bar":
                    per = _raw(signals, "beats_per_bar", BEATS_PER_BAR)
                    per = per if per >= 1.0 else BEATS_PER_BAR
                n = math.floor(beat / per)
                fired = self._prev is not None and n > self._prev
                self._prev = n                                   # a backwards jump (resync) just re-arms
        else:
            v = _sig(signals, src)
            cnt = _raw(signals, COUNTER_KEYS[src], None)
            if cnt is not None:
                # monotonic onset counter: every increase is a hit, even two in a row with no gap in the signal
                fired = self._cnt is not None and cnt > self._cnt
                self._cnt = cnt                                  # a counter that went down (restart) just re-arms
            else:
                fired = v > 0.5 and (self._prev is None or self._prev <= 0.5)
                self._cnt = None
            self._prev = v
        if fired:
            self.y = 1.0
            return self.y
        if s["decay_ms"] > 0.0:
            decay = s["decay_ms"] / 1000.0
        else:
            bpm = _raw(signals, "bpm", 120.0)
            decay = s["decay_beats"] * 60.0 / (bpm if bpm > 1.0 else 120.0)
        if decay <= 0.0:
            self.y = 0.0
        else:
            self.y *= math.exp(-3.0 * dt / decay)               # about 5 % left after `decay`
        return self.y

    def _lfo(self, dt, signals, s):
        if s["sync"] == "free":
            f = self._free_f + dt * s["rate_hz"]
            whole = math.floor(f)
            self._free_n += whole
            self._free_f = f - whole
            cyc = self._free_f + s["phase"]
            k = math.floor(cyc)
            n, ph = self._free_n + k, cyc - k
        else:
            cyc = _beat(signals) / s["rate_beats"] + s["phase"]
            n = math.floor(cyc)
            ph = cyc - n
        shape = s["shape"]
        if shape == "sine":
            return 0.5 + 0.5 * math.sin(TAU * ph)
        if shape == "triangle":
            return 1.0 - abs(2.0 * ph - 1.0)
        if shape == "saw":
            return ph
        if shape == "ramp":
            return 1.0 - ph
        if shape == "square":
            return 1.0 if ph < s["width"] else 0.0
        if shape == "random":
            return _hash01(s["seed"], n)
        a, b = _hash01(s["seed"], n), _hash01(s["seed"], n + 1)   # noise: smooth walk between cycle values
        return a + (b - a) * ph * ph * (3.0 - 2.0 * ph)

    def _step(self, dt, signals, s):
        steps = s["steps"]
        pos = _beat(signals) / s["rate_beats"]
        n = math.floor(pos)
        a, b = steps[n % len(steps)], steps[(n + 1) % len(steps)]
        g = s["glide"]
        if g <= 0.0:
            return a
        ph = pos - n
        t = 0.0 if ph < 1.0 - g else (ph - (1.0 - g)) / g       # hold, then glide over the last `g` of the step
        return a + (b - a) * t

    def _clip(self, dt, signals, s):
        x, pts = _sig(signals, "clip_pos"), s["points"]
        if x >= pts[-1][0]:
            return pts[-1][1]
        i = -1                                  # the last point at or left of x: at a vertical step, the later one
        for j, p in enumerate(pts):
            if p[0] <= x:
                i = j
        if i < 0:
            return pts[0][1]
        (x0, y0), (x1, y1) = pts[i], pts[i + 1]    # x1 > x >= x0 here, so no division by zero
        return y0 + (y1 - y0) * (x - x0) / (x1 - x0)

    def _macro(self, dt, signals, s):
        return _sig(signals, f"macro{s['index']}")

    def _breath(self, dt, signals, s):
        raw = min(_sig(signals, s["source"]) * s["gain"], 1.0) if s["gain"] <= 1.0 else             min(max(_raw(signals, s["source"], 0.0), 0.0) * s["gain"], 1.0)
        if s["floor"] > 0.0:
            raw = max(0.0, (raw - s["floor"]) / (1.0 - s["floor"]))
        # letting go: the level the weight follows falls with its own time, so a fall takes about `exhale` times
        # the rise (the spring itself stays symmetric, or a bounce would swing far past on the way down)
        tau = (s["exhale"] - 1.0) * s["weight_s"] / 2.3
        self.y = raw if raw >= self.y or tau <= 0.0 else self.y + (raw - self.y) * (1.0 - math.exp(-dt / tau))
        raw = self.y
        target = raw
        if s["drift"] > 0.0:
            self._bt += dt
            a, b = _hash01(s["seed"], 1), _hash01(s["seed"], 2)          # where each wave starts
            wave = 0.5 + 0.25 * math.sin(TAU * (self._bt / s["drift_s"] + a))                 + 0.25 * math.sin(TAU * (self._bt / (s["drift_s"] * PHI) + b))
            target = s["drift"] * wave + (1.0 - s["drift"]) * raw         # sound owns the rest of the range
        w = BREATH_SETTLE / s["weight_s"]
        zeta = 1.0 - 0.75 * s["bounce"]
        x, v, left = self._bx, self._bv, dt
        while left > 1e-9:                                                # fixed small steps: frame-rate independent
            h = min(BREATH_H, left)
            v += (w * w * (target - x) - 2.0 * zeta * w * v) * h          # semi-implicit Euler: stable at this step
            x += v * h
            left -= h
        if not (math.isfinite(x) and math.isfinite(v)) or abs(x) > 4.0:
            x, v = min(max(target, 0.0), 1.0), 0.0
        self._bx, self._bv = x, v
        return x

    def _transition(self, dt, signals, s):
        x = _sig(signals, TRANSITION_SIGNALS[s["source"]])
        return 1.0 - abs(2.0 * x - 1.0) if s["shape"] == "peak" else x
