"""How much a loop flashes, measured on its pictures: the share of the picture that flashes more than three times in some second.

A flash is a pair of opposite changes of at least a tenth of full brightness (relative luminance), the darker one below 0.8, as the guidelines for
photosensitive viewers count them. They speak of danger from a quarter of the picture on. This measures, it does not protect: people, screens and rooms differ."""
import numpy as np

STEP, DARK, MOST, AREA = 0.10, 0.80, 3, 0.25
CELLS = (48, 27)


class Meter:
    def __init__(self):
        self.rows = []

    def add(self, frame):
        """One picture, uint8 RGB or RGBA (over black)."""
        import cv2
        f = np.asarray(frame)
        rgb = f[..., :3].astype(np.float32) / 255.0
        if f.shape[2] == 4:
            rgb *= f[..., 3:].astype(np.float32) / 255.0
        lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        self.rows.append(cv2.resize(lin.astype(np.float32), CELLS, interpolation=cv2.INTER_AREA).ravel())

    def result(self, fps, loops=True):
        """dict(area: share of the picture with more than three flashes in some second, most: flashes a second in the worst place, safe, whole: the largest jump of
        the whole picture's brightness from one picture to the next)."""
        if len(self.rows) < 2:
            return dict(area=0.0, most=0.0, safe=True, whole=0.0)
        x = np.array(self.rows)
        x = np.concatenate([x, x, x[:1]]) if loops else x
        turns = np.zeros(x.shape, np.int16)
        ref, way = x[0].copy(), np.zeros(x.shape[1], np.int8)
        for i in range(1, len(x)):                                       # the way from extreme to extreme
            v = x[i]
            up = (v - ref >= STEP) & (ref < DARK) & (way <= 0)
            down = (ref - v >= STEP) & (v < DARK) & (way >= 0)
            turns[i] = up | down
            way = np.where(up, 1, np.where(down, -1, way)).astype(np.int8)
            ref = np.where(up | down, v, np.where(way > 0, np.maximum(ref, v), np.where(way < 0, np.minimum(ref, v), ref)))
        c = np.concatenate([np.zeros((1, x.shape[1]), int), np.cumsum(turns, 0)])
        n = max(1, int(round(fps)))
        in_second = c[n:] - c[:-n] if len(c) > n else c[-1:]
        per = in_second / 2.0
        worst = per.max(0)
        together = (per > MOST).mean(1).max()
        whole = float(np.abs(np.diff(x.mean(1))).max())
        return dict(area=round(float(together), 4), most=round(float(worst.max()), 1), safe=bool(together < AREA), whole=round(whole, 4))
