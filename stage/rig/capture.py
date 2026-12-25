"""Photographs of what the projector shows, averaged, and thrown away when something moved or the light changed.

    cam = Shooter(light, camera, clock)
    cam.measure_delay()                       how long after the projector the camera shows a change
    pic = cam.photo(picture)                  float32 grey, the mean of `average` frames taken once the picture stands still
"""
import numpy as np

from . import light as L
from .room import Stop, grey

BLOCK = 16                     # camera px: movement is judged on block averages, where noise is small
MOVED = 4.0                    # grey levels a block must change...
MOVED_SHARE = 0.004            # ...and the share of blocks that must, to call it movement
QUIET_S = 3.0                  # still for this long before work goes on
TELL_S = 10.0                  # while it waits it says so this often
PATIENCE_S = 1800.0            # give up waiting for stillness after this
RELIT_S = 60.0                 # other light than before, but steady for this long: it is the room's light now


def blocks(g):
    h, w = g.shape[0] // BLOCK * BLOCK, g.shape[1] // BLOCK * BLOCK
    return g[:h, :w].reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).mean(axis=(1, 3))


def moved(a, b):
    """Share of blocks that changed between two pictures (block averages). What dims or brightens the lit part of a whole
    row alike is a band from the projector's colour wheel, not something moving, and is taken out first."""
    dark = b.min(axis=1, keepdims=True)
    lift = b - dark
    bright = (lift > 0.6 * lift.max(axis=1, keepdims=True)) & (lift > 15.0)
    ratio = np.where(bright, (a - dark) / np.maximum(lift, 1.0), np.nan)
    ratio[~bright.any(axis=1)] = 1.0
    band = np.clip(np.nanmedian(ratio, axis=1, keepdims=True), 0.6, 1.6)
    return float((np.abs(a - dark - lift * band) > MOVED).mean())


class Shooter:
    def __init__(self, light, camera, clock, average=4, guard=None, log=lambda m: None):
        self.light, self.camera, self.clock, self.average = light, camera, clock, average
        self.guard, self.log = guard or (lambda: None), log
        self.delay = 0.25                                 # until measured: generous
        self.frame_s = 1 / 30.0
        self.discarded = 0                                # photos thrown away
        self.waited = 0.0                                 # seconds spent waiting for stillness
        self.noise = 2.0                                  # one frame's noise, grey levels (measured as it goes)
        self.ring = None                                  # (blocks the projector does not light, lowest, highest level)

    # ---- one picture
    def photo(self, picture, average=None, colour=False, fade=L.FADE_S):
        """Show a picture and photograph it. Spoiled frames are never used: it waits for stillness and starts over."""
        end = self.light.show(picture, fade)
        while True:
            self.guard()
            got, why = self._burst(end + self.delay + 1.5 * self.frame_s, average or self.average, colour)
            if got is not None:
                return got
            self.discarded += 1
            self.log(f"photo thrown away: {why}")
            self._wait_until_still()
            end = self.clock.now()

    def _burst(self, ready, n, colour):
        """(mean of n frames, "") or (None, what spoiled it)."""
        first, small, total, sq, k = None, None, None, 0.0, 0
        while k < n:
            f = self.camera.read()
            if f.t < ready:
                continue
            g = grey(f.img)
            if first is None:
                first, small = g, blocks(g)
            else:
                sq += float(np.mean((g[::7, ::7] - first[::7, ::7]) ** 2)) / 2
                if moved(blocks(g), small) > MOVED_SHARE:
                    return None, "movement"
            img = f.img.astype(np.float32) if colour else g
            total = img if total is None else total + img
            k += 1
        if self.ring is not None and not self.ring[1] - 4.0 <= float(np.median(small[self.ring[0]])) <= self.ring[2] + 4.0:
            return None, "the light in the room changed"
        if k > 1:
            self.noise = 0.8 * self.noise + 0.2 * float(np.sqrt(sq / (k - 1)))
        return total / k, ""

    def _wait_until_still(self):
        """Until nothing has moved for QUIET_S and the light is as it was. The projector keeps showing what it shows."""
        t0 = still = steady = self.clock.now()
        last, told = None, t0
        while self.clock.now() - still < QUIET_S:
            self.guard()
            f = self.camera.read()
            b = blocks(grey(f.img))
            if last is None or f.t - last[0] >= 0.25:             # slow movement shows over a quarter of a second
                dim = self.ring is not None and not self.ring[1] - 4.0 <= float(np.median(b[self.ring[0]])) <= self.ring[2] + 4.0
                if last is not None and moved(b, last[1]) > MOVED_SHARE:
                    still = steady = self.clock.now()
                elif dim:
                    still = self.clock.now()
                    if still - steady > RELIT_S:
                        self.ring = None
                        raise Stop("relit", "the light in the room is not what it was, and stays so")
                last = (f.t, b)
                if self.clock.now() - told > (TELL_S if told > t0 else 2.0):
                    told = self.clock.now()
                    self.log(f"Waiting: {'the light in the room has changed' if dim else 'something moves in the view of the webcam'}. It goes on by itself as soon as all is still ({told - t0:.0f} s so far)")
            if self.clock.now() - t0 > PATIENCE_S:
                raise Stop("moving", "something kept moving, or the light kept changing, for half an hour")
        self.waited += self.clock.now() - t0
        if told > t0:
            self.log("Still again: going on")

    def watch(self, seconds):
        """Look without changing anything: the largest share of blocks that differ between frames a quarter second apart."""
        t0, seen, worst = self.clock.now(), [], 0.0
        while self.clock.now() - t0 < seconds:
            f = self.camera.read()
            b = blocks(grey(f.img))
            early = next((c for u, c in reversed(seen) if u <= f.t - 0.25), None)
            if early is not None:
                worst = max(worst, moved(b, early))
            seen = seen[-20:] + [(f.t, b)]
        return worst

    # ---- the camera
    def look(self, seconds):
        """[(time, mean brightness)] of the frames arriving in that time; also measures the time between frames."""
        t0, out = self.clock.now(), []
        while self.clock.now() - t0 < seconds:
            f = self.camera.read()
            out.append((f.t, float(f.img[::9, ::9].mean())))
        if len(out) > 3:
            self.frame_s = float(np.median(np.diff([t for t, _ in out])))
        return out

    def measure_delay(self, swings=4):
        """Seconds from the end of a slow fade between two greys until the last frame that still shows it moving."""
        size = self.light.size
        greys = (L.flat(size, 40), L.flat(size, 200))
        self.light.show(greys[0])
        before = np.mean([v for _, v in self.look(0.8)[-3:]])
        found = []
        for k in range(swings):
            end = self.light.show(greys[(k + 1) % 2], L.MIN_FADE_S)
            seen = self.look(0.8)
            after = np.mean([v for _, v in seen[-3:]])
            if abs(after - before) < 3.0:
                raise Stop("unusable", "the camera does not see the projector's picture change")
            late = [t for t, v in seen if abs(v - after) > 0.04 * abs(after - before)]
            found.append(max((late[-1] if late else end) - end, 0.0))
            before = after
        self.delay = float(np.median(found)) + self.frame_s
        return self.delay

    def expose(self, top=215.0, clipped=0.004, tries=8):
        """Step the exposure until the white picture is bright and not burnt out. Returns (white photo, words if it could not)."""
        last = 0
        for _ in range(tries):
            white = self.photo(L.flat(self.light.size, 255), average=2)
            burnt, bright = float((white >= 250).mean()), float(np.percentile(white, 99))
            step = -1 if burnt > clipped else 1 if bright < 0.55 * top else 0
            if step == 0 or step == -last:
                break
            if not self.camera.exposure(step):
                return white, "the camera does not let its exposure be set any further"
            last = step
            self.look(0.4)
        return white, ""

    def set_ring(self, white, black, lit):
        """Remember how bright the unlit surroundings are: a photo where that changed is thrown away."""
        dark = blocks(lit.astype(np.float32)) == 0
        if dark.mean() < 0.02:
            self.ring = None
            return
        lo, hi = sorted((float(np.median(blocks(black)[dark])), float(np.median(blocks(white)[dark]))))
        self.ring = (dark, lo, hi)
