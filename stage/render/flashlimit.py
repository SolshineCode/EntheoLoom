"""Output flash limiter, the decision half: counts flashes per cell of a coarse grid and decides how hard to hold
the picture. Pure Python and numpy, no GL.

The rule it protects (WCAG 2.x general flash and red flash, ITU-R BT.1702): over any one second, no region of 25 %
or more of the output may show more than 3 flashes. A flash is a pair of opposing transitions. A general transition
is a change of relative luminance (linear light, Rec.709 weights) of 0.10 or more where the darker state is below
0.80. A red transition is a change of 20 / 320 or more in saturated-red energy max(0, R - G - B) (linear light),
measured on pixels whose R / (R + G + B) is 0.8 or more.

What it is: `FlashCounter` follows many series at once (each grid cell's mean luminance and mean saturated-red
energy) and timestamps their opposing transitions. `LimiterLogic` turns those into a hold strength 0..1: a cell is
"hot" when it flashes faster than the rule allows, and when hot cells cover AREA_ON of the grid the strength is 1
on that very frame (no ramp: every frame of a ramp was one more flash shown); when they fall under AREA_OFF it
releases over RELEASE_S.

`Envelope` keeps, per cell, a slow average of the measured luminance (time constant ENV_TAU_S) and, while the
limiter holds, an envelope that follows that average but may move by at most ENV_RATE per second in EITHER
direction (it snaps to the average whenever nothing is held, so a hold never starts from a stale or a dark strobe
frame). For a cell that is flashing, the average a hold starts from is the mean of its last full flash (one light
and one dark phase), not the slow average, which still remembers what was shown before the flashing began and made
the held picture creep for seconds (one more transition on the way).

The onset (review 2026-12-10, F-1). The measurements come back from the GPU late: in batches of two frames, then
0 to 3 frames of readback. Three transitions make a cell hot, so a strobe that flips on every frame has shown
4 + lag transitions (3 + lag in the better batch phase) before this module can know, whatever it does afterwards;
the hold then adds exactly one (the step from the last strobe frame to the held picture) and none after it. That
is within 3 flashes (6 transitions) a second for a readback 0 or 1 frames late and is 7 or 8 transitions for one 2
or 3 frames late (it was 9 to 11 with the ramp); strobes at 15 Hz and slower at 60 fps stay within 6 at every lag.
On the development GPU the readback is 0 frames late: 4 transitions (tests/stage/test_stage_render.py). Closing
the last gap cannot be done here: the hold would have to be decided where the per-pixel counter already is, on the
GPU (the limit pass holding a pixel from its own third transition), or the output delayed by the measuring lag;
both are changes to stage.render.compositor.

What it is not: it draws nothing. stage.render.compositor measures the grid on the GPU (the picture BEFORE the
limiter, so holding the output never hides the flashing from the detector) and applies the hold: the output is
blended toward a held picture with the shown picture's colours and detail whose luminance, per pixel, is the
envelope (interpolated smoothly between cells) plus the pixel's difference from its current cell mean, clamped to
+/- DETAIL_Y. Its saturated-red energy may rise by at most one red step per RISE_S seconds; falls are free.
Black ground is the exception (shaders.LIMIT): a pixel that is black while its cell is lit keeps its own black
until it first shows light in this hold, and is held as above from then on (it adds at most one fall and one rise
per pixel and hold to the bound below).

The guarantee (per pixel, linear luminance): a transition needs a change of DELTA_Y; the detail can supply at most
2 * DETAIL_Y = DELTA_Y / 2 of it, so the envelope must move DELTA_Y / 2 the same way, which takes at least
RISE_S / 2 seconds; a flash (two opposing transitions) takes at least RISE_S. That is the same bound as the earlier
hold (rises capped at one step per RISE_S, falls free), so at full strength the output still cannot make more than
about 1.8 flashes a second whatever comes in, but moving pictures stay visible (as low-contrast detail, colours
intact) instead of smearing, and a hold never locks onto a dark frame.
"""
import math

import numpy as np

GRID = (32, 18)                     # cells across, down
CELLS = GRID[0] * GRID[1]
WINDOW_S = 1.0
DELTA_Y = 0.10                      # the standards' luminance step
DARK_MAX = 0.80
DELTA_RED = 20.0 / 320.0            # the standards' red-energy step
RED_RATIO = 0.8
DETECT_Y = DELTA_Y                   # what a CELL MEAN has to move to count: the standard step itself
DETECT_RED = DELTA_RED
FAST_N, FAST_SPAN_S, FAST_RECENT_S = 3, 0.30, 0.35   # 3 transitions within 0.30 s, the last one recent: hot
COUNT_N = 6                         # or 6 transitions (3 flashes, the most allowed) inside the last second: hot
AREA_ON, AREA_OFF = 0.25, 0.125     # fraction of hot cells to engage (the standard's own 25 %) / to let go
RAMP_ON_S, RELEASE_S = 0.0, 1.5      # 0: full strength on the frame it engages (was 0.06 s, 4 more frames of strobe)
RISE_S = 0.55                       # while held, a full threshold step of rise takes at least this long
SMOOTH_TAU_S = 0.4                  # (the earlier hold's smoothing; rise_caps still reports it)
ENV_TAU_S = 0.25                    # the per-cell average the held luminance follows
ENV_RATE = DELTA_Y / RISE_S         # the held envelope moves at most this much luminance per second, either way
DETAIL_Y = DELTA_Y / 4.0            # held pixels may differ from the envelope by this much (motion stays visible)
# The per-pixel counter (shaders.FLASH_PX): a leaky count of each pixel's transitions with time constant PX_TAU_S; a
# pixel is hot at PX_HOT. Steady flashing at f transitions a second settles near f * PX_TAU_S just after a transition:
# 2 flashes a second (4 transitions, allowed) peaks at 2.5, 3 flashes a second at 3.5; at 10 flashes a second the
# fourth transition (0.15 s in) reaches it.
PX_TAU_S, PX_HOT = 0.5, 2.9


class FlashCounter:
    """Opposing transitions of n series. A transition is an excursion of `th` away from the running extreme in the
    direction opposite to the previous transition (the first may go either way); a rise only counts when the
    darker state is below `dark`, a fall only when the new value is below `dark`."""

    DEPTH = 8

    def __init__(self, n, th, dark=None):
        self.n = n
        self.th = np.broadcast_to(np.asarray(th, np.float64), (n,)).copy()
        self.dark = np.broadcast_to(np.asarray(np.inf if dark is None else dark, np.float64), (n,)).copy()
        self.ext = np.zeros(n)
        self.lo = np.full(n, np.inf)
        self.hi = np.full(n, -np.inf)
        self.up = np.zeros(n, bool)
        self.dn = np.zeros(n, bool)
        self.times = np.full((n, self.DEPTH), -1.0e30)

    def push(self, t, v):
        v = np.clip(np.nan_to_num(np.asarray(v, np.float64).ravel(), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        th, dark = self.th, self.dark
        none = ~(self.up | self.dn)
        np.minimum(self.lo, v, out=self.lo, where=none)
        np.maximum(self.hi, v, out=self.hi, where=none)
        up0 = none & (v - self.lo >= th) & (self.lo < dark)
        dn0 = none & (self.hi - v >= th) & (v < dark) & ~up0
        ext = np.where(self.up, np.maximum(self.ext, v), self.ext)
        ext = np.where(self.dn, np.minimum(ext, v), ext)
        up = (self.dn & (v - ext >= th) & (ext < dark)) | up0
        dn = (self.up & (ext - v >= th) & (v < dark)) | dn0
        tr = up | dn
        if tr.any():
            self.up = (self.up & ~dn) | up
            self.dn = (self.dn & ~up) | dn
            ext = np.where(tr, v, ext)
            self.times[tr, :-1] = self.times[tr, 1:]
            self.times[tr, -1] = t
        self.ext = ext
        return tr

    def counts(self, t):
        return (self.times > t - WINDOW_S).sum(axis=1)

    def hot(self, t):
        """Series flashing faster than the rule allows right now."""
        n = self.counts(t)
        last = self.times[:, -1]
        fast = (n >= FAST_N) & (last - self.times[:, -FAST_N] < FAST_SPAN_S) & (t - last < FAST_RECENT_S)
        return fast | (n >= COUNT_N)


class LimiterLogic:
    """Grid measurements in, hold strength out. Series 0..CELLS-1 are cell luminance, CELLS.. are cell red energy."""

    def __init__(self, cells=CELLS):
        self.cells = cells
        th = np.concatenate([np.full(cells, DETECT_Y), np.full(cells, DETECT_RED)])
        dark = np.concatenate([np.full(cells, DARK_MAX), np.full(cells, np.inf)])
        self.counter = FlashCounter(2 * cells, th, dark)
        self.engaged = False
        self.strength = 0.0
        self.hot_cells = 0
        self.engaged_s = 0.0
        self.events = 0
        self.t_measured = None
        # Optional (CELLS,) numpy array, or (outputs, CELLS) for several projectors (each row judged on its own):
        # the share of the shown frame each cell covers after projection mapping
        # (stage.mapping.coverage). None = the picture is shown as it is measured. With weights the hot area is the
        # larger of the plain share of hot cells and the weighted share, so mapping can only make it engage sooner.
        self.weights = None

    def push(self, t, lum, red, hot_px=None):
        """One measured frame (its own timestamp): per-cell mean luminance and saturated-red energy, linear 0..1, and
        optionally per cell the share of its PIXELS whose own flash rate is too high (the GPU's per-pixel counter:
        a fine pattern that inverts leaves every cell mean still while each pixel flashes)."""
        if not math.isfinite(t):
            return
        v = np.concatenate([np.asarray(lum, np.float64).ravel()[:self.cells],
                            np.asarray(red, np.float64).ravel()[:self.cells]])
        self.counter.push(t, v)
        hot = self.counter.hot(t)
        hot_y, hot_r = hot[:self.cells], hot[self.cells:]
        cells_hot = hot_y | hot_r
        px = None
        if hot_px is not None:
            px = np.clip(np.nan_to_num(np.asarray(hot_px, np.float64).ravel()[:self.cells], nan=1.0), 0.0, 1.0)
            if len(px) != self.cells:
                px = None
            else:
                cells_hot = cells_hot | (px >= 0.5)
        self.hot_cells = int(np.count_nonzero(cells_hot))
        frac = max(np.count_nonzero(hot_y), np.count_nonzero(hot_r)) / float(self.cells)
        if px is not None:
            frac = max(frac, float(px.mean()))       # the screen area whose pixels flash too fast
        wts = self.weights
        if wts is not None and getattr(wts, "ndim", 1) == 1 and len(wts) == self.cells:
            frac = max(frac, float(wts[hot_y].sum()), float(wts[hot_r].sum()))
            if px is not None:
                frac = max(frac, float((wts * px).sum()))
        elif wts is not None and getattr(wts, "ndim", 1) == 2 and wts.shape[1] == self.cells and wts.shape[0] > 0:
            # several outputs (one row per projector): the largest share any one of them shows. (No rows: no mapping.)
            frac = max(frac, float(wts[:, hot_y].sum(1).max()), float(wts[:, hot_r].sum(1).max()))
            if px is not None:
                frac = max(frac, float((wts @ px).max()))
        was = self.engaged
        self.engaged = frac >= (AREA_OFF if was else AREA_ON)
        if self.engaged and not was:
            self.events += 1
        self.t_measured = t

    def step(self, dt):
        """Advance the hold strength by dt seconds of output; returns it."""
        dt = min(max(float(dt) if math.isfinite(dt) else 0.0, 0.0), 0.25)
        if self.engaged:
            self.strength = 1.0 if RAMP_ON_S <= 0.0 else min(1.0, self.strength + dt / RAMP_ON_S)
            self.engaged_s += dt
        else:
            self.strength = max(0.0, self.strength - dt / RELEASE_S)
        return self.strength


class Envelope:
    """Per cell: `mean`, the measured luminance smoothed with ENV_TAU_S, and `env`, the luminance the held picture
    is pinned to (see the module notes)."""

    FLASH_RECENT_S, FLASH_PERIOD_S = 0.5, 1.0    # a cell "is flashing": last transition this recent, a full flash this short

    def __init__(self, cells=CELLS):
        self.cells = cells
        self.mean = None
        self.env = None
        self.t = None
        # the mean of each cell's last full flash: the luminance integrated over the half cycle that is running
        # (_acc, _dur) and over the two that ended last (_half[0] the newer); _n counts the cell's transitions
        self._counter = FlashCounter(cells, DETECT_Y, DARK_MAX)
        self._last = None
        self._acc, self._dur = np.zeros(cells), np.zeros(cells)
        self._half = np.zeros((2, 2, cells))
        self._n = np.zeros(cells, np.int64)
        self._t_tr = np.full(cells, -1.0e30)

    def push(self, t, lum):
        """One measured frame (its own timestamp): per-cell mean luminance, linear 0..1."""
        if not math.isfinite(t):
            return
        v = np.clip(np.nan_to_num(np.asarray(lum, np.float64).ravel()[:self.cells], nan=0.0, posinf=1.0), 0.0, 1.0)
        if self.mean is None or self.t is None:
            self.mean = v.copy()
        else:
            self.mean += (v - self.mean) * (1.0 - math.exp(-max(t - self.t, 0.0) / ENV_TAU_S))
            d = min(max(t - self.t, 0.0), 0.25)                     # the last measurement stood for this long
            self._acc += self._last * d
            self._dur += d
        tr = self._counter.push(t, v)
        if tr.any():                                               # a half cycle ended in these cells
            self._half[1][:, tr] = self._half[0][:, tr]
            self._half[0][0, tr], self._half[0][1, tr] = self._acc[tr], self._dur[tr]
            self._acc[tr] = self._dur[tr] = 0.0
            self._n[tr] += 1
            self._t_tr[tr] = t
        self._last = v
        self.t = t

    def _start(self):
        """What a hold starts from: the slow average, and for a cell that is flashing the mean of its last full flash
        (which then also is the average it goes on from)."""
        dur = self._half[0][1] + self._half[1][1]
        # three transitions: both half cycles lie between transitions (the first one ever "ended" what came before)
        m = (self._n >= 3) & (self.t - self._t_tr < self.FLASH_RECENT_S) & (dur > 0.0) & (dur <= self.FLASH_PERIOD_S)
        if m.any():
            self.mean[m] = np.clip((self._half[0][0, m] + self._half[1][0, m]) / dur[m], 0.0, 1.0)
        return self.mean.copy()

    def step(self, dt, holding):
        """Advance by dt seconds of output; returns the envelope (None before the first measurement)."""
        if self.mean is None:
            return None
        if not holding or self.env is None:
            self.env = self._start()
        else:
            d = ENV_RATE * min(max(float(dt) if math.isfinite(dt) else 0.0, 0.0), 0.25)
            self.env += np.clip(self.mean - self.env, -d, d)
        return self.env


def rise_caps(dt):
    """Per-frame rise limits (luminance, red energy) for the held state, and the smoothing factor."""
    dt = min(max(dt, 0.0), 0.25)
    return DELTA_Y * dt / RISE_S, DELTA_RED * dt / RISE_S, 1.0 - math.exp(-dt / SMOOTH_TAU_S)


def srgb_to_linear(c):
    c = np.clip(np.asarray(c, np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def luminance(rgb):
    """Relative luminance of encoded sRGB pixels (..., 3)."""
    lin = srgb_to_linear(rgb)
    return lin[..., 0] * 0.2126 + lin[..., 1] * 0.7152 + lin[..., 2] * 0.0722


def red_energy(rgb):
    """Saturated-red energy of encoded sRGB pixels (..., 3): max(0, R - G - B) in linear light where R / sum >= 0.8."""
    lin = srgb_to_linear(rgb)
    s = lin.sum(-1)
    ratio = np.where(s > 1e-6, lin[..., 0] / np.maximum(s, 1e-6), 0.0)
    return np.where(ratio >= RED_RATIO, np.maximum(lin[..., 0] - lin[..., 1] - lin[..., 2], 0.0), 0.0)


def count_transitions(values, th, dark=np.inf):
    """Reference (scalar) count: times of opposing transitions of one series, for tests and audits."""
    c = FlashCounter(1, th, dark)
    out = []
    for i, v in enumerate(values):
        if c.push(float(i), [v])[0]:
            out.append(i)
    return out
