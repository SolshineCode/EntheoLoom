"""A scan for outdoors and for things that do not keep still: about half a minute, and it never waits for a leaf.

The long scan (stage.rig.scan) throws a photo away when something moves and begins again when the room has changed: right for a wall, endless in a breeze. Here every
picture is taken once. Each stripe is compared with the middle between white and black instead of with its inverse, which halves the pictures. Spots that moved
while it ran are marked (`moved`); stage.rig.form gives them soft edges, and leaves that swung too far give no answer and stay dark.

Only one thing makes it start over: the webcam or the projector itself was moved."""
import numpy as np

from . import light as L
from . import scan as SC
from .aim import direct
from .capture import Shooter
from .room import Stop, grey
from .steady import compare

LEAST = 6.0                    # grey levels between white and black: dark bark throws little back, and averaging makes up for it
SHIFT = 1.2                    # photo px the webcam may have crept
DARK = 40.0                    # below this contrast more frames are averaged


NOTHING = ("the webcam sees almost nothing of the projector's light. Is it pointing at the lit thing? If it is: the thing may be too dark or too wet. "
           "Come closer with the projector, or choose a lighter thing")


class Steady(Shooter):
    """A Shooter that takes what there is, and looks only at what the projector lights: outdoors that may be a thin trunk in a black photo."""
    where = None               # the lit part of the photo, coarsely

    def look(self, seconds):
        t0, out = self.clock.now(), []
        while self.clock.now() - t0 < seconds:
            f = self.camera.read()
            g = grey(f.img[::3, ::3])
            out.append((f.t, float(g.mean() if self.where is None else g[self.where].mean())))
        if len(out) > 3:
            self.frame_s = float(np.median(np.diff([t for t, _ in out])))
        return out

    def find(self):
        """Where the projector's light lands in the photo; brighter until something is seen. Stop when nothing is."""
        self.where, self.delay = None, max(self.delay, 0.9)               # not measured yet: generous
        for k in range(4):
            d = self.photo(L.flat(self.light.size, 255), 2) - self.photo(L.flat(self.light.size, 0), 2)
            lit = d[::3, ::3] >= LEAST
            if lit.mean() >= 0.003:
                self.where = lit
                return
            if not self.camera.exposure(1):
                break
            self.look(0.4)
        raise Stop("unusable", NOTHING)

    def photo(self, picture, average=None, colour=False, fade=L.MIN_FADE_S):
        ready, total, was, n = self.light.show(picture, fade) + self.delay + 1.5 * self.frame_s, 0.0, None, average or self.average
        got = 0
        while got < n:
            self.guard()
            f = self.camera.read()
            if f.t < ready:
                continue
            g = grey(f.img)
            if was is not None:
                self.noise = 0.8 * self.noise + 0.2 * float(np.median(np.abs(g - was)[::5, ::5])) * 1.4826 / 2 ** 0.5
            was, got = g, got + 1
            total = total + (f.img.astype(np.float32) if colour else g)
        return total / n

    def ready(self):
        """Everything before the first scan: the camera's settings, its delay, the exposure. Words when something could not be set."""
        self.camera.lock()
        self.look(0.7)
        self.find()
        try:
            self.measure_delay()
        except Stop as ex:
            if ex.kind != "unusable":
                raise
            self.delay = 0.7                                               # so dark that the change cannot be timed: a generous wait
        white, trouble = self.expose(clipped=0.01)
        black = self.photo(L.flat(self.light.size, 0), 2)
        for _ in range(2):                                             # bark is dark: brighter, as long as little burns out
            span = white - black
            lit = span >= LEAST
            if lit.mean() < 0.003 or np.median(span[lit]) >= 70 or (white >= 250).mean() > 0.01 or not self.camera.exposure(1):
                break
            self.look(0.4)
            white, black = self.photo(L.flat(self.light.size, 255), 2), self.photo(L.flat(self.light.size, 0), 2)
            if (white >= 250).mean() > 0.06:
                self.camera.exposure(-1)
                self.look(0.4)
                break
        return trouble


def pictures(size, cell=L.COARSE):
    """How many pictures one scan shows."""
    return 3 + L.bits(size[0], cell) + L.bits(size[1], cell) + 8


def seconds(cam, cell=L.COARSE):
    """How long one scan will take with this camera."""
    return pictures(cam.light.size, cell) * (max(L.MIN_FADE_S + cam.delay + (2.0 + cam.average) * cam.frame_s, L.MIN_PERIOD_S) + 0.02)


def scan(cam, tries=2):
    """A dict as scan.scan gives it, and `moved`: photo pixels where something moved meanwhile. Stop when it cannot work."""
    for k in range(tries):
        r = _scan(cam)
        if r is not None:
            return r
        cam.log("the webcam or the projector was moved during the scan" + (": once more" if k + 1 < tries else ""))
    raise Stop("moving", "the webcam or the projector moved during every scan. Stand it on something firm, and do not touch the table or the cable")


def _scan(cam, cell=L.COARSE, period=L.PERIOD):
    size, t0, usual = cam.light.size, cam.clock.now(), cam.average
    white_ = cam.photo(L.flat(size, 255), colour=True)
    white = grey(white_)
    black = cam.photo(L.flat(size, 0))
    span = white - black
    lit = span >= LEAST
    if lit.mean() < 0.003:
        raise Stop("unusable", NOTHING)
    try:
        if np.median(span[lit]) < DARK:
            cam.average = max(usual, 8)
        middle = (white + black) / 2
        codes = {(a, b): cam.photo(img) - middle for a, b, img, _ in L.gray_code(size, cell)}
        turns = {(a, k): cam.photo(img) for a, k, img in L.waves(size, period)}
        noise = max(cam.noise, 0.3) / cam.average ** 0.5
        again = cam.photo(L.flat(size, 255))
        cam.light.black()
    finally:
        cam.average = usual
    swing = np.hypot(turns[("x", 0)] - turns[("x", 2)], turns[("x", 1)] - turns[("x", 3)])
    own = direct(swing, span, LEAST)
    kept = compare(white, again, own if own.mean() > 0.003 else lit)
    if kept["shift"] > SHIFT:
        return None
    # white again at the end; and two opposite waves add up to about as much as the other two: unless something moved
    lin = lambda p: (np.clip(p, 0, 255) / 255) ** 2.2
    full = np.maximum(lin(white) - lin(black), 1e-4)
    fuzz = 2.2 * noise * 4 * np.maximum(white, 8) ** 1.2 / 255 ** 2.2
    moved = np.abs(lin(again) - lin(white)) > 0.12 * full + 2 * fuzz
    for a in ("x", "y"):
        moved |= np.abs(turns[(a, 0)] + turns[(a, 2)] - turns[(a, 1)] - turns[(a, 3)]) > 0.30 * np.maximum(span, 0) + 10 * noise
    import cv2
    moved = cv2.blur((moved & lit).astype(np.float32), (5, 5)) > 0.4        # not single pixels
    px, py, raw, sigma = SC.decode(black, white, codes, turns, size, noise, cell, period, least=max(LEAST, 6 * noise))
    dim = SC.glow(white, black)
    ok = SC.without_outliers(px, py, raw & ~dim)
    weak = SC.regained(px, py, ok, sigma, span, dim)
    sigma, ok = np.where(weak, np.maximum(2 * sigma, 0.8), sigma), ok | weak
    if ok.sum() < 300:
        raise Stop("unusable", NOTHING)
    trusted = float((ok & own).sum() / max(own.sum(), 1))
    r = dict(px=px, py=py, ok=ok, weak=weak, sigma=sigma.astype(np.float32), white=white, black=black, photo=white_, size=tuple(size), seconds=cam.clock.now() - t0, discarded=0, noise=float(noise),
             outliers=int((raw & ~ok).sum()), direct=own, moved=moved, steady=kept, lit=float(lit.mean()), trusted=trusted, why=[])
    r["why"] = words(r)
    return r


def words(r):
    """What is wrong with it outdoors, in plain words with what to do, worst first; empty when nothing is."""
    own, say = r["direct"], []
    if not own.any():
        return ["Almost nothing could be measured: too much other light, or the projector is out of focus."]
    span, white, black, ok = r["white"] - r["black"], r["white"], r["black"], r["ok"]
    if (ok & own).sum() < 800:
        say.append("Very little was measured. Come closer, or choose something larger.")
    if np.median(black[own]) > 70:
        say.append("There is other light on it (dusk, a street lamp, the laptop's screen). Wait until it is darker, or shade it.")
    if np.median(span[own]) < 25:
        say.append("It throws back little light: dark or wet bark. It works, with gaps. Projector on its brightest mode, closer, or wipe the wet off.")
    if (white[own] >= 250).mean() > 0.05:
        say.append("Parts of it are too bright for the webcam (something light close by). Those parts have gaps: turn the webcam away from them.")
    if r["trusted"] < 0.5 and not say:
        say.append(f"Only {r['trusted']:.0%} of what is lit could be measured: leaves in the wind, damp, or the projector is out of focus on it.")
    moving = float((r["moved"] & own).sum() / own.sum())
    if moving > 0.05:
        say.append(f"{moving:.0%} of it moved. The still part is used; the rest gets soft edges.")
    return say
