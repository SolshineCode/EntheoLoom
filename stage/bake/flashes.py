"""How much a loop flashes, measured on its pictures. The limit is `swings`: how often in the worst second a quarter of the picture or more turns from getting darker to getting brighter
by a tenth, or back, within a fifth of a second (two swings are one flash); what the rest of the picture does meanwhile does not count against it. A clip with more than three is not `safe`: the bake says so, marks it, and
it does not get into a pack. Two more numbers help to see why, because they are two things: `area`, the share of the picture where each spot by itself
changes more than three times in some second (blocks that fly past do that), and `flashes`, how often in the worst second a quarter of the picture or more
gets brighter or darker TOGETHER and back. The guidelines' limit is about the second one.

A flash is a pair of opposite changes of at least a tenth of full brightness (relative luminance), the darker one below 0.8, as the guidelines for
photosensitive viewers count them. They speak of danger from a quarter of the picture on. This measures, it does not protect: people, screens and rooms differ."""
import numpy as np

STEP, DARK, MOST, AREA = 0.10, 0.80, 3, 0.25
CELLS = (48, 27)
FINE = (160, 90)                # for the swings


class Meter:
    def __init__(self):
        self.rows, self.fine, self.white = [], [], []

    @staticmethod
    def _light(rgb):
        import cv2
        return ((cv2.resize(np.ascontiguousarray(rgb), FINE, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0) ** 2.2).mean(-1)

    def add(self, frame):
        """One picture, uint8 RGB or RGBA. A clip with transparency is measured over black, and its swings over white too; the worse one counts."""
        import cv2
        f = np.asarray(frame)
        over = f[..., :3]
        if f.shape[2] == 4:
            over = (over.astype(np.uint16) * f[..., 3:] // 255).astype(np.uint8)
            self.white.append(self._light(over + (255 - f[..., 3:])))       # what lies behind it decides how strongly it flickers: black and white are the two ends
        self.fine.append(self._light(over))
        most = max(1, f.shape[1] // 480)                                   # every so-manieth pixel: a cell still has a hundred or more
        if most > 1:
            f = f[: f.shape[0] // most * most, : f.shape[1] // most * most]
            f = f[most // 2::most, most // 2::most]
        rgb = f[..., :3].astype(np.float32) / 255.0
        if f.shape[2] == 4:
            rgb *= f[..., 3:].astype(np.float32) / 255.0
        lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        self.rows.append(cv2.resize(lin.astype(np.float32), CELLS, interpolation=cv2.INTER_AREA).ravel())

    @staticmethod
    def _swings(pictures, fps, loops):
        """(how many, where) in real time. Every point keeps its own last high and low, and turns when it comes back from them by a tenth; a swing is when a quarter of the picture has
        turned the same way within a fifth of a second. No two pictures a fixed time apart are compared: a strobe of 5 or 10 a second would hide in that."""
        b, k, n = np.array(pictures), max(1, int(round(0.2 * fps))), max(1, int(round(fps)))
        if loops:                                                          # over the seam as well
            b = np.concatenate([b, b[:min(len(b), n + k)]])
        low, high, way = b[0].copy(), b[0].copy(), np.zeros(b[0].shape, np.int8)
        at, now, recent = [], 0, []                                        # recent: [(when, who turned up, who turned down)]
        for i, x in enumerate(b):
            low, high = np.minimum(low, x), np.maximum(high, x)
            up = (way != 1) & (x > low + STEP)
            down = (way != -1) & (x < high - STEP) & ~up
            way[up], way[down] = 1, -1
            high[up], low[down] = x[up], x[down]
            recent = [r for r in recent if r[0] > i - k] + [(i, up, down)]
            for d, who in ((1, 1), (-1, 2)):
                if now != d and np.any([r[who] for r in recent], 0).mean() > AREA:
                    now, recent = d, []
                    at.append(i)
                    break
        most, first = max(((sum(a <= e < a + n for e in at), -a) for a in at), default=(0, 0))
        return most, -first / fps

    def changes(self):
        """How often any one point turns from getting darker to getting brighter, or back, by a tenth in the whole clip: {"black": most, "white": most or None}, by what lies behind it."""
        def most(pictures):
            b = np.array(pictures)
            low, high, way, n = b[0].copy(), b[0].copy(), np.zeros(b[0].shape, np.int8), np.zeros(b[0].shape, np.int32)
            for x in b:
                low, high = np.minimum(low, x), np.maximum(high, x)
                up = (way != 1) & (x > low + STEP)
                down = (way != -1) & (x < high - STEP) & ~up
                n += up | down
                way[up], way[down] = 1, -1
                high[up], low[down] = x[up], x[down]
            return int(n.max())
        return dict(black=most(self.fine), white=most(self.white) if self.white else None)

    def result(self, fps, loops=True):
        """dict(swings: see above, a second, at worst; when: where that second begins, in seconds; safe: not more than three of them, nor `area` over a quarter, nor more than three of these: flashes: a second, together, at worst; area: share of the picture with more than three changes and back in some second, each
        spot by itself; most: in the worst spot; whole: the largest jump of the whole picture's brightness from one picture to the next)."""
        if len(self.rows) < 2:
            return dict(swings=0, when=0.0, flashes=0.0, safe=True, area=0.0, most=0.0, whole=0.0)
        x = np.array(self.rows)
        x = np.concatenate([x, x, x[:1]]) if loops else x
        turns = np.zeros(x.shape, np.int16)
        ref, way = x[0].copy(), np.zeros(x.shape[1], np.int8)
        for i in range(1, len(x)):                                       # the way from extreme to extreme
            v = x[i]
            up = (v - ref >= STEP) & (ref < DARK) & (way <= 0)
            down = (ref - v >= STEP) & (v < DARK) & (way >= 0)
            turns[i] = up.astype(np.int16) - down
            way = np.where(up, 1, np.where(down, -1, way)).astype(np.int8)
            ref = np.where(up | down, v, np.where(way > 0, np.maximum(ref, v), np.where(way < 0, np.minimum(ref, v), ref)))
        c = np.concatenate([np.zeros((1, x.shape[1]), int), np.cumsum(np.abs(turns), 0)])
        n = max(1, int(round(fps)))
        in_second = c[n:] - c[:-n] if len(c) > n else c[-1:]
        per = in_second / 2.0
        worst = per.max(0)
        together = (per > MOST).mean(1).max()
        near = max(1, int(round(0.1 * fps)))                              # together: within a tenth of a second
        share = [np.array([(s * turns[max(0, i - near + 1):i + 1] > 0).any(0).mean() for i in range(len(turns))]) for s in (1, -1)]
        events, last = [], 0
        for i in range(len(turns)):
            more = share[0][i] - share[1][i]                               # as many up as down is no flash of the picture
            way_ = 1 if more >= AREA else -1 if -more >= AREA else 0
            if way_ and way_ != last:
                events.append(i)
                last = way_
        flashes = max((sum(a <= e < a + n for e in events) for a in events), default=0) / 2.0
        whole = float(np.abs(np.diff(x.mean(1))).max())
        swings, when = max((self._swings(b, fps, loops) for b in (self.fine, self.white) if b), key=lambda s: s[0])
        return dict(swings=swings, when=round(when, 2), flashes=flashes, safe=bool(max(swings, flashes) <= MOST and together <= AREA), area=round(float(together), 4), most=round(float(worst.max()), 1), whole=round(whole, 4))
