"""A scan for outdoors and for things that do not keep still: about a minute, and it never waits for a leaf.

The long scan (stage.rig.scan) throws a photo away when something moves and begins again when the room has changed: right for a wall, endless in a breeze. Here every
picture is taken once. Spots that moved while it ran are marked (`moved`); stage.rig.form gives them soft edges, and leaves that swung too far give no answer and stay dark.

What a real webcam and a real room do to it, learnt on its first use, when it was wrong and did not say so:

    bands        a webcam reads its picture row by row, and a projector's light flickers: rows are brighter or darker, elsewhere in each photo. So a photo is exposed long
                 (the projected white is made darker instead of the exposure shorter), and what is left is measured row by row and taken out of the waves (`evened`)
    tone curve   it draws a half-lit picture in other tones than a white one: a stripe is compared with its own inverse, never with the middle of white and black
    room light   it drifts: black is photographed three times and what lies between is taken from the two nearest

`judge` says NO, with what to do, when a scan has holes where it cannot have any. The webcam or the projector being moved makes it start over."""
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
TOPS = (255, 200, 155, 120, 95)      # how bright white is projected: darker steps before the exposure is made shorter
FAIR, HOLE = 0.93, 0.0012      # judge: the share of a plain, well lit surface that must be measured; the largest hole in it, as a share of the photo


NOTHING = ("the webcam sees almost nothing of the projector's light. Is it pointing at the lit thing? If it is: the thing may be too dark or too wet. "
           "Come closer with the projector, or choose a lighter thing")


class _Finder(Shooter):
    """Looks only at what the projector lights: outdoors that may be a thin trunk in a black photo."""
    where = None               # the lit part of the photo, coarsely
    top = 255                  # the white that is projected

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
        return self._bright()

    def _bright(self):
        return self.expose()[1]


class Careful(_Finder):
    """For the long scan (`careful`): photos taken while something moves are thrown away, but it does not wait for ever as in a night's run."""

    def within(self, limit, work):
        t0, was = self.clock.now(), self.guard

        def guard():
            was()
            if self.clock.now() - t0 > limit:
                raise Stop("moving", "something keeps moving, so the careful scan cannot be finished")
        self.guard = guard
        try:
            return work()
        finally:
            self.guard = was

    def ready(self):
        return self.within(75.0, super().ready)


class Steady(_Finder):
    """Takes what there is: no photo is thrown away, nothing is waited for."""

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

    def _bright(self):
        """As long an exposure as possible: flicker averages out in it. Too bright: the projector shows a darker white. Words when neither helps."""
        k, longer = 0, True
        for _ in range(9):
            white, black = (self.photo(L.flat(self.light.size, v), 2) for v in (TOPS[k], 0))
            span = white - black
            lit = span >= LEAST
            burnt = float((white[lit] >= 245).mean()) if lit.any() else 0.0
            if burnt > 0.01:
                longer = False
                if k + 1 < len(TOPS):
                    k += 1
                elif self.camera.exposure(-1):
                    k = 1
                    self.look(0.4)
                else:
                    return "parts of it are too bright for the webcam"
            elif longer and k == 0 and lit.any() and np.percentile(white[lit], 98) < 165 and self.camera.exposure(1):
                self.look(0.4)
            else:
                break
        self.top = TOPS[k]
        return ""


def pictures(size, cell=L.COARSE):
    """How many pictures one scan shows."""
    return 6 + 2 * (L.bits(size[0], cell) + L.bits(size[1], cell)) + 8


def seconds(cam, cell=L.COARSE):
    """How long one scan will take with this camera."""
    return pictures(cam.light.size, cell) * (max(L.MIN_FADE_S + cam.delay + (2.0 + cam.average) * cam.frame_s, L.MIN_PERIOD_S) + 0.02)


def scan(cam, tries=2, keep=None):
    """A dict as scan.scan gives it, and `moved`: photo pixels where something moved meanwhile. Stop when it cannot work. keep: a list that gets every photo, for looking into a
    scan afterwards."""
    for k in range(tries):
        r = _scan(cam, keep)
        if r is not None:
            return r
        cam.log("the webcam or the projector was moved during the scan" + (": once more" if k + 1 < tries else ""))
    raise Stop("moving", "the webcam or the projector moved during every scan. Stand it on something firm, and do not touch the table or the cable")


def careful(cam, limit=200.0):
    """The long scan (stage.rig.scan), the most exact one, with this module's verdict. In a wind it would wait for ever: after `limit` seconds it raises Stop("moving")."""
    r = cam.within(limit, lambda: SC.scan(cam))
    r["moved"] = np.zeros_like(r["ok"])
    cam.within(60.0, lambda: brighter(cam, r))
    r["trusted"] = float((r["ok"] & r["direct"]).sum() / max(r["direct"].sum(), 1))
    r["no"] = judge(r)
    r["why"] = words(r)
    return r


def brighter(cam, r, period=L.PERIOD):
    """A second look at what is dark: the waves alone, exposed four times as long (ten pictures, about 20 seconds). Which wave it is, the first scan knew roughly; where in it,
    these say. Changes `r`; bright parts stay as they were measured. Nothing is done when nothing is dark, or when the webcam cannot be opened longer."""
    import cv2
    span, ok = r["white"] - r["black"], r["ok"]
    dim = cv2.blur((r["direct"] | ok).astype(np.float32), (9, 9)) > 0.25
    todo = dim & ~ok & (span >= LEAST) & (span < 70)
    if todo.mean() < 0.004:
        return False
    steps = 0
    while steps < 2 and cam.camera.exposure(1):
        steps += 1
    if not steps:
        return False
    usual, cam.average = cam.average, max(cam.average, 5)
    ring, cam.ring = cam.ring, None
    try:
        cam.look(0.5)
        size = cam.light.size
        white, black = cam.photo(L.flat(size, 255)), cam.photo(L.flat(size, 0))
        turns = {(a, k): cam.photo(img) for a, k, img in L.waves(size, period)}
        noise = max(cam.noise, 0.3) / cam.average ** 0.5
        cam.light.black()
    finally:
        cam.average, cam.ring = usual, ring
        for _ in range(steps):
            cam.camera.exposure(-1)
    good = white < 240
    more = np.clip(white - black, 0, None)
    trust = (r["sigma"] < 8) & (span >= LEAST)
    put, var = [], np.zeros(ok.shape, np.float32)
    for name, a in (("px", "x"), ("py", "y")):
        four, _ = evened([turns[(a, k)] - black for k in range(4)], more, good & (more > 12))
        c, s = (cv2.blur(np.where(good, v, 0).astype(np.float32), (3, 3)) for v in (four[0] - four[2], four[1] - four[3]))
        swing, fine = np.hypot(c, s), np.arctan2(s, c) / (2 * np.pi) * period
        # the first scan's answer, the middle one of the neighbours: holes pull one way in each of the two medians
        lo, hi = (cv2.medianBlur(np.where(trust, r[name], np.float32(e)).astype(np.float32), 5) for e in (-1e4, 1e4))
        rough = (lo + hi) / 2
        good &= (np.abs(hi - lo) < 24) & (swing > 5 * noise)
        x = fine + period * np.rint((rough - fine) / period)
        good &= np.abs(x - rough) < 0.35 * period
        var += (period / (2 * np.pi) * np.sqrt(2.0) * noise / 2.0 / np.maximum(swing, 1e-3)) ** 2      # nine pixels together, and neighbours are not quite independent
        put.append(x)
    new = good & ~ok
    px, py = (np.where(new, x, r[n]).astype(np.float32) for n, x in zip(("px", "py"), put))
    sigma = np.where(new, np.sqrt(var), np.maximum(r["sigma"], 9.0 * ~ok)).astype(np.float32)
    got = SC.regained(px, py, ok, sigma, np.where(new, more, span), SC.glow(black + more, black)) & new
    r.update(px=np.where(got, px, r["px"]), py=np.where(got, py, r["py"]), sigma=np.where(got, np.maximum(sigma, 0.5), r["sigma"]).astype(np.float32), ok=ok | got, weak=r["weak"] | got)
    r["steady"] = dict(r["steady"], brighter=round(float(got.sum() / todo.sum()), 3))
    cam.log(f"a longer look at the dark parts: {got.sum() / todo.sum():.0%} of them measured now")
    return True


def careful_seconds(cam):
    return (15 + 2 * sum(L.bits(n, L.COARSE) for n in cam.light.size)) * (max(L.FADE_S + cam.delay + (1.5 + cam.average) * cam.frame_s, L.MIN_PERIOD_S) + 0.1)


def evened(turns, span, lit):
    """(the four photos of a wave without bands, how strong the bands were). Two opposite waves add up to as much as the other two, in every row; what does not, a band made
    brighter or darker. Only what differs from row to row is taken out: what all rows share is the webcam's tone curve."""
    import cv2
    u = [np.where(lit, t, 0.0).astype(np.float64) for t in turns]
    rows = lambda a: cv2.blur(a.sum(1)[:, None], (1, 5))[:, 0] * 5
    enough = rows(lit.astype(np.float64)) > 5 * 60
    gain = np.ones((4, len(span)))
    for _ in range(3):
        v = [a * g[:, None] for a, g in zip(u, gain)]
        half = sum(v) / 2
        for i, j in ((0, 2), (1, 3)):
            a, b, c, p, q = (rows(x) for x in (v[i] * v[i], v[i] * v[j], v[j] * v[j], v[i] * half, v[j] * half))
            stiff = 0.002 * (a + c) + 1e-6                               # held near 1
            a, c, p, q = a + stiff, c + stiff, p + stiff, q + stiff
            det = np.maximum(a * c - b * b, 1e-6 * a * c + 1e-9)
            for k, g in ((i, (c * p - b * q) / det), (j, (a * q - b * p) / det)):
                gain[k] *= np.where(enough, np.clip(g, 0.6, 1.6), 1.0)
    if enough.any():
        gain /= np.median(gain[:, enough], axis=1, keepdims=True)
        gain[:, ~enough] = 1.0
    strong = float(np.percentile(np.abs(gain[:, enough] - 1), 90)) if enough.any() else 0.0
    return [t * g[:, None].astype(np.float32) for t, g in zip(turns, gain)], strong


def _scan(cam, keep=None, cell=L.COARSE, period=L.PERIOD):
    size, t0, usual, top = cam.light.size, cam.clock.now(), cam.average, cam.top
    blacks, whites = [], []

    def shot(picture, name, **kw):
        p = cam.photo(picture, **kw)
        if keep is not None:
            keep.append((name, p if p.ndim == 2 else grey(p)))
        return p

    def both():
        whites.append((cam.clock.now(), shot(L.flat(size, top), "white")))
        blacks.append((cam.clock.now(), shot(L.flat(size, 0), "black")))
    photo = shot(L.flat(size, top), "white", colour=True)
    whites.append((cam.clock.now(), grey(photo)))
    blacks.append((cam.clock.now(), shot(L.flat(size, 0), "black")))
    span = whites[0][1] - blacks[0][1]
    lit = span >= LEAST
    if lit.mean() < 0.003:
        raise Stop("unusable", NOTHING)
    try:
        if np.median(span[lit]) < DARK:
            cam.average = max(usual, 6)
        codes, turns, at = {}, {}, {}
        for n, (a, b, img, inv) in enumerate(L.gray_code(size, cell, top)):
            codes[(a, b)] = shot(img, f"{a}{b}") - shot(inv, f"{a}{b} inverse")
            if n == L.bits(size[0], cell) - 1:
                both()
        for a, k, img in L.waves(size, period, top=top):
            turns[(a, k)] = shot(img, f"{a} wave {k}")
            at[(a, k)] = cam.clock.now()
        both()
        noise = max(cam.noise, 0.3) / cam.average ** 0.5
        cam.light.black()
    finally:
        cam.average = usual
    white, again = whites[0][1], whites[-1][1]

    def dark(t):
        """The room's own light at that time."""
        k = int(np.clip(np.searchsorted([q for q, _ in blacks], t), 1, len(blacks) - 1))
        (ta, a), (tb, b) = blacks[k - 1], blacks[k]
        f = float(np.clip((t - ta) / max(tb - ta, 1e-6), 0, 1))
        return a * (1 - f) + b * f
    black = np.median([b for _, b in blacks], axis=0).astype(np.float32)
    span = np.maximum(np.median([w for _, w in whites], axis=0) - black, 0).astype(np.float32)
    own = direct(np.hypot(turns[("x", 0)] - turns[("x", 2)], turns[("x", 1)] - turns[("x", 3)]), span, LEAST)
    kept = compare(white, again, own if own.mean() > 0.003 else lit)
    if kept["shift"] > SHIFT:
        return None
    share = lambda a: a / np.maximum(span, 1.0)
    fair = own & (span > 12)
    usual_ = lambda a: np.array([np.median(x[m]) if m.sum() > 60 else 0.0 for x, m in zip(a, fair)])[:, None]
    # white at the end beside white at the start, each row by itself: a band or another light changes a whole row, a leaf does not
    d = share(again - white)
    moved, bands = np.abs(d - usual_(d)) > np.maximum(0.20, 4 * usual_(np.abs(d - usual_(d)))) + 8 * noise / np.maximum(span, 1.0), 0.0
    for a in ("x", "y"):
        four, strong = evened([turns[(a, k)] - dark(at[(a, k)]) for k in range(4)], span, fair)
        turns.update({(a, k): t for k, t in enumerate(four)})
        d = share(four[0] + four[2] - four[1] - four[3])
        moved |= np.abs(d - usual_(d)) > np.maximum(0.30, 4 * usual_(np.abs(d))) + 10 * noise / np.maximum(span, 1.0)
        bands = max(bands, strong)
    import cv2
    moved = cv2.blur((moved & lit).astype(np.float32), (5, 5)) > 0.4        # not single pixels
    px, py, raw, sigma = SC.decode(black, black + span, codes, turns, size, noise, cell, period, least=max(LEAST, 6 * noise))
    dim = SC.glow(black + span, black)
    ok = SC.without_outliers(px, py, raw & ~dim)
    weak = SC.regained(px, py, ok, sigma, span, dim)
    sigma, ok = np.where(weak, np.maximum(2 * sigma, 0.8), sigma), ok | weak
    if ok.sum() < 300:
        raise Stop("unusable", NOTHING)
    trusted = float((ok & own).sum() / max(own.sum(), 1))
    r = dict(px=px, py=py, ok=ok, weak=weak, sigma=sigma.astype(np.float32), white=black + span, black=black, photo=photo, size=tuple(size), seconds=cam.clock.now() - t0, discarded=0, noise=float(noise),
             outliers=int((raw & ~ok).sum()), direct=own, moved=moved, steady=dict(kept, bands=round(bands, 3), top=top), lit=float(lit.mean()), trusted=trusted, why=[])
    r["no"] = judge(r)
    r["why"] = words(r)
    return r


def judge(r):
    """Why this scan must not be used, each with what to do; empty when it may. A plain, evenly lit surface cannot have holes: where it has, something is wrong with the scan
    and not with the surface. On bark and leaves, where gaps are natural, only very little is asked."""
    import cv2
    span, ok, own, say = r["white"] - r["black"], r["ok"], r["direct"], []
    b = cv2.GaussianBlur(np.log(np.maximum(span, 1.0)).astype(np.float32), (0, 0), 1.5)
    gy, gx = cv2.Sobel(b, cv2.CV_32F, 0, 1, scale=1 / 8), cv2.Sobel(b, cv2.CV_32F, 1, 0, scale=1 / 8)
    lit = cv2.morphologyEx((own & (span > 25)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))      # the stripes' own zero lines are no gaps
    plain = cv2.erode(((np.hypot(gx, gy) < 0.03) & (lit > 0)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    seen = cv2.morphologyEx(ok.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    light = r.get("steady", {}).get("light", 1.0)
    hint = " Room light must not change: nobody walks past a lamp or a window, other screens off."
    if plain.mean() > 0.01:
        share = float(seen[plain].mean())
        n, _, stats, _ = cv2.connectedComponentsWithStats((plain & ~seen).astype(np.uint8), connectivity=4)
        hole = max((stats[k, cv2.CC_STAT_AREA] for k in range(1, n)), default=0) / ok.size
        r["fair"], r["hole"] = round(share, 3), round(float(hole), 5)
        if share < FAIR:
            say.append(f"only {share:.0%} of the plain, well lit surfaces was measured, where it should be nearly all." + hint)
        elif hole > HOLE:
            say.append(f"there is a hole of {hole:.1%} of the photo in a plain, well lit surface." + hint)
    if r["trusted"] < 0.25:
        say.append(f"only {r['trusted']:.0%} of what is lit was measured. Darker surroundings, the projector's focus, and closer to the thing.")
    if not 0.75 < light < 1.33:
        say.append(f"the light changed to {light:.0%} during the scan." + hint)
    return say


def dark_part(r):
    """[a sentence] when a large part throws so little light back that it stays unmeasured, with where it is."""
    import cv2
    span, h, w = r["white"] - r["black"], *r["ok"].shape
    dark = (cv2.blur(r["direct"].astype(np.float32), (15, 15)) > 0.3) & (span >= 4) & (span < 60) & (cv2.blur(r["ok"].astype(np.float32), (9, 9)) < 0.3)
    n, lab, stats, mid = cv2.connectedComponentsWithStats(cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
    big = sorted((stats[k, cv2.CC_STAT_AREA], k) for k in range(1, n))[-1:]
    if not big or big[0][0] < 0.004 * h * w:
        return []
    x, y = mid[big[0][1]]
    where = " ".join(p for p in ("upper" if y < h / 3 else "lower" if y > 2 * h / 3 else "", "left" if x < w / 3 else "right" if x > 2 * w / 3 else "") if p) or "middle"
    return [f"A dark or shiny part ({where} of the photo) gave only few answers. The form is rough or has gaps there. Closer, or a brighter projector mode, helps."]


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
    say += dark_part(r)
    if r.get("steady", {}).get("bands", 0) > 0.10:
        say.append("The projector's light flickers in the webcam's picture (bands). They were taken out; projector in another lamp mode may avoid them.")
    moving = float((r["moved"] & own).sum() / own.sum())
    if moving > 0.05:
        say.append(f"{moving:.0%} of it moved. The still part is used; the rest gets soft edges.")
    return say
