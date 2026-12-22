"""What the lights do: the patch, the picture's small colour grid and the frame's signals in, DMX channel bytes out.

Colours here are linear light, 0..1. The picture arrives as a GRID of averages in linear light (stage.render.lightsample).
Faders (the Stage master, the lights master, a fixture's level) are perceptual, as on the screen: half way looks half as
bright, which is 0.5 ** 2.2 of the light. `response` "linear" sends light as it is (most LED fixtures and strips);
"curved" is for fixtures that apply their own dimming curve.

Order: colour (smoothed) x level x Stage master, held by a freeze; x lights master; the opt-in flash limiter; blackout,
which is immediate and comes last. A fixture with a dimmer AND colours gets the brightest part on the dimmer and the
colour at full scale, so their product is the light and fades keep their colour.
"""
import math

import numpy as np

from .. import drivers as _dr
from ..params import Param, evaluate
from ..render import flashlimit as _fl
from . import patch as _p

GRID = (80, 45)                         # the picture's colour grid: across, down
GAMMA = 2.2
LUMA = np.array([0.2126, 0.7152, 0.0722])
_LEVEL = Param("level", 0.0, 1.0, 1.0)
# while the limiter holds a light, its three colours together may move this much a second: one red step (the smallest
# step the standards count) then takes RISE_S / 2, so a full flash takes at least RISE_S
HOLD_RATE = 2.0 * _fl.DELTA_RED / _fl.RISE_S
HUES = 12
VIVID_MAX = 4.0                         # at vivid 1 a colour is this many times further from grey again


def fader(v):
    return max(0.0, min(1.0, float(v))) ** GAMMA


def to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def dominant(cells, last):
    """(colour, hue bin) of the strongest hue among cells (n, 3), weighted by how colourful and bright each is. The bin
    chosen before keeps its place unless another is clearly stronger, so the light does not flicker between two."""
    hi, sat = cells.max(1), np.ptp(cells, axis=1)
    if float(sat.sum()) <= 1e-4 * len(cells):
        return cells.mean(0), None                                    # a grey picture has no hue
    d = np.maximum(sat, 1e-6)
    r, g, b = cells.T
    hue = np.where(hi == r, ((g - b) / d) % 6.0, np.where(hi == g, (b - r) / d + 2.0, (r - g) / d + 4.0)) / 6.0
    k = np.floor(hue * HUES + 0.5).astype(int) % HUES
    score = np.bincount(k, sat, HUES)
    score = score + 0.5 * (np.roll(score, 1) + np.roll(score, -1))
    if last is not None:
        score[last] *= 1.4
    best = int(score.argmax())
    w = np.where((k - best + 1) % HUES <= 2, sat, 0.0)
    return (cells * w[:, None]).sum(0) / max(float(w.sum()), 1e-9), best


class LightLimiter:
    """The opt-in flash limiter for lights, each light on its own: one that flashes faster than the rule allows is held
    near its own average, moving slowly, until it has been calm for RELEASE_S."""

    def __init__(self, n):
        self.n = n
        self.reset()

    def reset(self):
        self.count = _fl.FlashCounter(2 * self.n, np.repeat([_fl.DETECT_Y, _fl.DETECT_RED], self.n),
                                      np.repeat([_fl.DARK_MAX, np.inf], self.n))
        self.until = np.full(self.n, -1e9)
        self.mean = self.out = None
        self.t = 0.0

    def step(self, dt, light, on):
        if not on:
            if self.out is not None:
                self.reset()
            return light
        self.t += dt
        red = np.maximum(light[:, 0] - light[:, 1] - light[:, 2], 0.0)
        self.count.push(self.t, np.concatenate([light @ LUMA, red]))
        hot = self.count.hot(self.t)
        self.until[hot[:self.n] | hot[self.n:]] = self.t + _fl.RELEASE_S
        held = self.until > self.t
        if self.out is None:
            self.mean, self.out = light.copy(), light.copy()
        self.mean += (light - self.mean) * (1.0 - math.exp(-dt / _fl.ENV_TAU_S))
        d = self.mean - self.out
        slow = np.minimum(1.0, HOLD_RATE * dt / np.maximum(np.abs(d).sum(1), 1e-9))
        self.out = np.where(held[:, None], self.out + d * slow[:, None], light)
        return self.out


class _Unit:
    """One fixture, ready to run: its lights are rows a..b of the table."""

    def __init__(self, f, a):
        self.f, self.a = f, a
        self.pixels = _p.pixel_count(f)
        self.b = a + (self.pixels or 1)
        self.tau = f["smooth_ms"] / 1000.0 / 2.303                    # 90 % after smooth_ms
        self.by = _dr.DriverRuntime(f["by"]) if f["by"] else None
        self.strobe_by = _dr.DriverRuntime(f["strobe_by"]) if f["strobe_by"] else None
        self.hue, self.strobe = None, 0.0
        c = f["colour"]
        self.colour = (np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0) ** GAMMA
        self.layout = None if self.pixels else _p.layout(f)
        self._where(f)

    def _where(self, f):
        w, h = GRID
        x0, y0, x1, y1 = f["area"]
        if not self.pixels:
            (x0, x1), (y0, y1) = sorted((x0, x1)), sorted((y0, y1))
            i0, j0 = min(int(x0 * w), w - 1), min(int(y0 * h), h - 1)
            self.cells = (slice(j0, max(j0 + 1, math.ceil(y1 * h - 1e-6))), slice(i0, max(i0 + 1, math.ceil(x1 * w - 1e-6))))
            return
        if f["type"] == "strip":
            t = np.linspace(0.0, 1.0, self.pixels) if self.pixels > 1 else np.array([0.5])
            x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
        else:
            n, m = f["width"], f["height"]
            gx, gy = np.meshgrid((np.arange(n) + 0.5) / n, (np.arange(m) + 0.5) / m)
            if f["serpentine"]:
                gx[1::2] = gx[1::2, ::-1].copy()
            x, y = x0 + (x1 - x0) * gx.ravel(), y0 + (y1 - y0) * gy.ravel()
        gx, gy = np.clip(x * w - 0.5, 0, w - 1), np.clip(y * h - 0.5, 0, h - 1)
        ix, iy = np.minimum(gx.astype(int), w - 2), np.minimum(gy.astype(int), h - 2)
        fx, fy = gx - ix, gy - iy
        self.idx = np.stack([iy * w + ix, iy * w + ix + 1, (iy + 1) * w + ix, (iy + 1) * w + ix + 1])
        self.wt = np.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy])[:, :, None]

    def target(self, grid):
        """The colour(s) it is heading for, or None (no picture yet: stay)."""
        if self.f["follow"] == "colour":
            return self.colour
        if grid is None:
            return None
        if self.pixels:
            c = (grid.reshape(-1, 3)[self.idx] * self.wt).sum(0)
        else:
            cells = grid[self.cells].reshape(-1, 3)
            if self.f["pick"] == "dominant":
                c, self.hue = dominant(cells, self.hue)
            else:
                c = cells.mean(0)
        if self.f["vivid"] > 0.0:                                     # away from grey, as bright as before
            grey = (c @ LUMA)[..., None]
            c = np.maximum(grey + (c - grey) * (1.0 + VIVID_MAX * self.f["vivid"]), 0.0)
            c = c * (grey / np.maximum((c @ LUMA)[..., None], 1e-9))
        c = c * self.f["gain"]
        return c / np.maximum(c.max(-1, keepdims=True), 1.0)          # over full: keep the hue


class Look:
    def __init__(self, fixtures):
        self.units, n = [], 0
        for f in fixtures:
            self.units.append(_Unit(f, n))
            n = self.units[-1].b
        self.colour = np.zeros((n, 3))
        self.held = np.zeros((n, 3))
        self.light = np.zeros((n, 3))                                 # what goes out (the preview shows it)
        self.limiter = LightLimiter(n)
        self.universes = sorted({s[0] for f in fixtures for s in _p.spans(f)})
        for u in self.units:
            if u.pixels:
                places = _p.pixel_places(u.f)
                u.row = np.array([self.universes.index(p[0]) for p in places])
                u.col = np.array([p[1] - 1 for p in places])

    def carry_over(self, old):
        """After an edit: fixtures that are still there go on from where they were, so nothing jumps or goes dark."""
        was = {u.f["id"]: u for u in old.units}
        for u in self.units:
            o = was.get(u.f["id"])
            if o is None or o.b - o.a != u.b - u.a:
                continue
            for k in ("colour", "held", "light"):
                getattr(self, k)[u.a:u.b] = getattr(old, k)[o.a:o.b]
            u.hue, u.strobe = o.hue, o.strobe
            for k in ("by", "strobe_by"):
                r, new = getattr(o, k), getattr(u, k)
                if r is not None and new is not None:
                    r.retune(new.spec)
                    setattr(u, k, r)

    def step(self, dt, grid, signals, master, dark, frozen, limit, lights_master, response):
        """One frame: {universe: 512 channel bytes}."""
        if not frozen:
            for u in self.units:
                f, want = u.f, u.target(grid)
                if want is not None:
                    k = 1.0 if u.tau <= 0.0 else 1.0 - math.exp(-dt / u.tau)
                    self.colour[u.a:u.b] += (want - self.colour[u.a:u.b]) * k
                level = evaluate(_LEVEL, f["level"], [(f["by"], u.by.step(dt, signals))] if u.by else [])
                self.held[u.a:u.b] = self.colour[u.a:u.b] * (fader(level) * fader(master))
                u.strobe = evaluate(_LEVEL, f["strobe"], [(f["strobe_by"], u.strobe_by.step(dt, signals))] if u.strobe_by else [])
        light = self.limiter.step(dt, self.held * fader(lights_master), limit)
        self.light = np.zeros_like(light) if dark else light
        return self.channels(dark, limit, response)

    def channels(self, dark, limit, response):
        out = np.zeros((len(self.universes), 512), np.uint8)
        curve = (lambda v: v ** (1.0 / GAMMA)) if response == "curved" else (lambda v: v)
        for u in self.units:
            light = np.clip(self.light[u.a:u.b], 0.0, 1.0)
            if u.pixels:
                rgbw, order = light, u.f["order"]
                if order == "rgbw":
                    w = light.min(1, keepdims=True)
                    rgbw = np.concatenate([light - w, w], 1)
                v = np.floor(curve(rgbw) * 255.0 + 0.5).astype(np.uint8)
                for i, c in enumerate(order):
                    out[u.row, u.col + i] = v[:, "rgbw".index(c)]
                continue
            r, g, b = (float(x) for x in light[0])
            words = {c[0] for c in u.layout}
            val = dict(strobe=0.0 if dark or limit else u.strobe)
            if words & {"red", "green", "blue"}:
                peak = 1.0
                if "dimmer" in words:
                    val["dimmer"] = peak = max(r, g, b)
                w = min(r, g, b) if "white" in words else 0.0
                for k, x in (("red", r - w), ("green", g - w), ("blue", b - w), ("white", w)):
                    val[k] = x / peak if peak > 0.0 else 0.0
            else:
                val["dimmer"] = y = float(light[0] @ LUMA)
                val["white"] = (1.0 if y > 0.0 else 0.0) if "dimmer" in words else y
            row, i = out[self.universes.index(u.f["universe"])], u.f["address"] - 1
            for word, size, fixed, keep in u.layout:
                if word == "fixed":
                    row[i] = fixed if keep or not dark else 0
                else:
                    x = min(max(val[word], 0.0), 1.0)
                    x = x if word == "strobe" else curve(x)
                    if size == 2:
                        n = int(x * 65535.0 + 0.5)
                        row[i], row[i + 1] = n >> 8, n & 0xFF
                    else:
                        row[i] = int(x * 255.0 + 0.5)
                i += size
        return {n: out[k].tobytes() for k, n in enumerate(self.universes)}

    def preview(self, channels):
        """Per fixture, the light as a screen colour (hex, one after the other for pixels) and its channel values."""
        enc = np.rint(to_srgb(self.light) * 255.0).astype(np.uint8)
        out = []
        for u in self.units:
            d = dict(id=u.f["id"], rgb=enc[u.a:u.b].tobytes().hex())
            if not u.pixels:
                a = u.f["address"] - 1
                d["dmx"] = list(channels[u.f["universe"]][a:a + _p.channel_count(u.f)])
            out.append(d)
        return out
