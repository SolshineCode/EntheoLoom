"""Params: every control in Stage is one of these, and every one can be driven. Pure Python.

A `Param` is the definition of a control (its range, default and type). `evaluate` turns a base value plus the
outputs of its drivers into the value the renderer uses. A `ParamBank` is a group of controls with their base
values, drivers and driver runtimes: a layer has one, each clip has one, each effect has one.

How drivers combine, always in this order whatever order they were added in:
  1. range drivers own the control: the value becomes a point between their lo and hi (the base is ignored;
     several range drivers are averaged).
  2. scale drivers multiply it: at depth 1 a silent driver closes the control completely.
  3. add drivers move it by a signed share of the control's range.
Then the value is clamped to the range (or wrapped, for cyclic controls such as hue and angles).

What this module is not: it knows nothing about what a control does. The model gives controls their meaning.
"""
import copy
import math
from dataclasses import dataclass

from . import drivers as _dr
from ._strict import finite

MAX_DRIVERS = 4          # per control
KINDS = ("float", "int", "bool")


@dataclass(frozen=True)
class Param:
    name: str
    lo: float
    hi: float
    default: float
    kind: str = "float"
    unit: str = ""
    wrap: bool = False       # cyclic: values wrap around instead of stopping at the ends

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("param: a name is required")
        if self.kind not in KINDS:
            raise ValueError(f"param {self.name}: unknown kind {self.kind!r}")
        nums = (self.lo, self.hi, self.default)
        if any(finite(v) is None for v in nums):
            raise ValueError(f"param {self.name}: lo, hi and default must be finite numbers")
        if not self.lo < self.hi:
            raise ValueError(f"param {self.name}: lo must be below hi")
        if not self.lo <= self.default <= self.hi:
            raise ValueError(f"param {self.name}: default outside lo..hi")

    @property
    def span(self):
        return self.hi - self.lo

    def clean(self, v):
        """Any input -> a legal value: clamped (or wrapped), rounded for int and bool, default when unusable."""
        if isinstance(v, bool):
            v = 1.0 if v else 0.0
        v = finite(v)
        if v is None:
            v = float(self.default)
        top = math.nextafter(self.hi, self.lo)          # the largest value below hi
        if self.wrap:
            # half-open [lo, hi): hi itself (and a rounding that lands on it) reads as the value just below hi
            v = top if v == self.hi else self.lo + (v - self.lo) % self.span
            if v >= self.hi:
                v = top
        else:
            v = min(max(v, self.lo), self.hi)
        if self.kind in ("int", "bool"):
            r = int(min(max(math.floor(v + 0.5), self.lo), self.hi))
            return int(self.lo) if self.wrap and r >= self.hi else r
        return v


def evaluate(param, base, driven):
    """driven = [(spec, x)] with x the driver's output in 0..1. Returns the value the renderer uses."""
    v = finite(base)
    v = float(param.default) if v is None else v
    ranged, scale, add = [], 1.0, 0.0
    for spec, x in driven:
        if not spec.get("enabled", True):
            continue
        x = finite(x)
        x = min(max(0.0 if x is None else x, 0.0), 1.0)
        mode = spec["mode"]
        if mode == "range":
            ranged.append(param.lo + (spec["lo"] + (spec["hi"] - spec["lo"]) * x) * param.span)
        elif mode == "scale":
            scale *= (1.0 - spec["depth"]) + spec["depth"] * x
        else:
            delta = (2.0 * x - 1.0) if spec.get("direction") == "both" else x
            add += spec["amount"] * delta * param.span
    if ranged:
        v = sum(ranged) / len(ranged)
    return param.clean(v * scale + add)


class ParamBank:
    """A group of controls: base values, drivers, and the drivers' runtimes."""

    def __init__(self, params):
        self.params = dict(params)
        self._base = {n: p.default for n, p in self.params.items()}
        self._specs = {n: [] for n in self.params}
        self._rts = {n: [] for n in self.params}
        self.revision = 0        # increments on every edit (base, drivers, load), for cheap change detection

    def _need(self, name):
        if name not in self.params:
            raise KeyError(f"no control named {name!r}")
        return self.params[name]

    # ---- base values
    def set_base(self, name, v):
        self._base[name] = self._need(name).clean(v)
        self.revision += 1

    def base(self, name):
        self._need(name)
        return self._base[name]

    # ---- drivers
    def drivers(self, name):
        self._need(name)
        return copy.deepcopy(self._specs[name])

    def add_driver(self, name, spec):
        self._need(name)
        if len(self._specs[name]) >= MAX_DRIVERS:
            raise ValueError(f"{name}: at most {MAX_DRIVERS} drivers per control")
        spec = _dr.validate(spec)
        self._specs[name].append(spec)
        self._rts[name].append(_dr.DriverRuntime(spec))
        self.revision += 1
        return len(self._specs[name]) - 1

    def update_driver(self, name, i, spec):
        self._need(name)
        spec = _dr.validate(spec)
        if not 0 <= i < len(self._specs[name]):
            raise IndexError(f"{name}: no driver {i}")
        self._specs[name][i] = spec
        self._rts[name][i].retune(spec)
        self.revision += 1

    def remove_driver(self, name, i):
        self._need(name)
        if not 0 <= i < len(self._specs[name]):
            raise IndexError(f"{name}: no driver {i}")
        del self._specs[name][i]
        del self._rts[name][i]
        self.revision += 1

    # ---- per frame
    def values(self, dt, signals, names=None):
        """Advance every driver one frame and return {control: value}. `names` limits it to those controls (the
        others are not advanced), so a caller can evaluate some controls first and feed them to the rest."""
        out = {}
        for name, p in self.params.items():
            if names is not None and name not in names:
                continue
            specs, rts = self._specs[name], self._rts[name]
            if not specs:
                out[name] = p.clean(self._base[name])
                continue
            out[name] = evaluate(p, self._base[name], [(s, rt.step(dt, signals)) for s, rt in zip(specs, rts)])
        return out

    def peek(self):
        """{control: value} as of the last values() call, advancing nothing (safe to call any number of times a
        frame). Reflects edits made since; before any values() call every driver output reads 0."""
        out = {}
        for name, p in self.params.items():
            specs, rts = self._specs[name], self._rts[name]
            out[name] = evaluate(p, self._base[name], [(s, rt.out) for s, rt in zip(specs, rts)])
        return out

    def meters(self):
        """{control: [each driver's last output]} for the controls that have drivers (the UI's activity bars)."""
        return {n: [rt.out for rt in rts] for n, rts in self._rts.items() if rts}

    # ---- files
    def to_json(self):
        return {n: dict(base=self._base[n], drivers=copy.deepcopy(self._specs[n])) for n in self.params}

    def load_json(self, data):
        """Load what fits; anything unknown or broken falls back to the default, never raises."""
        self.revision += 1
        for name, p in self.params.items():
            entry = data.get(name) if isinstance(data, dict) else None
            self._base[name] = p.clean(entry.get("base")) if isinstance(entry, dict) else p.default
            self._specs[name], self._rts[name] = [], []
            raw = entry.get("drivers") if isinstance(entry, dict) else None
            for spec in (raw if isinstance(raw, list) else [])[:MAX_DRIVERS]:
                try:
                    spec = _dr.validate(spec)
                except (ValueError, TypeError, OverflowError):
                    continue
                self._specs[name].append(spec)
                self._rts[name].append(_dr.DriverRuntime(spec))
