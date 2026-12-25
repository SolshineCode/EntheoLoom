"""Patterns, and the only way the rig puts anything on the projector: soft fades, never more than two changes a second.

A large area that jumps between black and white is what a flash is. Here each change is a cross-fade of FADE_S, and the next
one cannot begin before MIN_PERIOD_S after the last began, whatever the caller asks for. So any spot goes up and down again
at most once in MIN_PERIOD_S * 2: about one slow swing a second at the fastest."""
import numpy as np

FADE_S = 0.5
MIN_FADE_S = 0.4
MIN_PERIOD_S = 0.55

COARSE = 16                    # projector px of the finest black-and-white stripe
PERIOD = 32                    # projector px of the smooth wave that places a pixel inside it


class Light:
    def __init__(self, display, clock):
        self.display, self.clock = display, clock
        self.last = -1e9
        self.changes = 0

    @property
    def size(self):
        return self.display.size

    def show(self, picture, fade=FADE_S):
        """Fade to a picture. Returns the clock when it stands still."""
        wait = self.last + MIN_PERIOD_S - self.clock.now()
        if wait > 0:
            self.display.hold(wait)
        start, end = self.display.fade(picture, max(float(fade), MIN_FADE_S))
        self.last, self.changes = start, self.changes + 1
        return end

    def black(self):
        return self.show(flat(self.size, 0))


def flat(size, level):
    return np.full((size[1], size[0]), int(level), np.uint8)


def _across(size, axis, line):
    line = np.asarray(line, np.uint8)
    return np.tile(line, (size[1], 1)) if axis == "x" else np.tile(line[:, None], (1, size[0]))


def bits(n, cell):
    return max(1, int(np.ceil(np.log2(np.ceil(n / cell)))))


def gray_code(size, cell=COARSE, top=255):
    """[(axis, bit, picture, inverse)], coarsest first."""
    return list(gray_each(size, cell, top))


def gray_each(size, cell=COARSE, top=255):
    """`gray_code`, one after the other: all of them together are 60 MB on a full HD projector."""
    for axis, n in (("x", size[0]), ("y", size[1])):
        k = np.arange(n) // cell
        g = k ^ (k >> 1)
        for b in range(bits(n, cell) - 1, -1, -1):
            on = (g >> b) & 1
            yield axis, b, _across(size, axis, on * top), _across(size, axis, (1 - on) * top)


def waves(size, period=PERIOD, response=None, top=255):
    """[(axis, step 0..3, picture)]: a smooth wave in four quarter turns, so each has its inverse among them. `response`
    (levels, light) undoes the projector's and camera's own curve, so the camera sees a true wave."""
    return list(waves_each(size, period, response, top))


def waves_each(size, period=PERIOD, response=None, top=255, steps=range(4)):
    """`waves`, one after the other; `steps` leaves some out."""
    for axis, n in (("x", size[0]), ("y", size[1])):
        x = np.arange(n) + 0.5
        for k in steps:
            s = 0.5 + 0.5 * np.cos(2 * np.pi * x / period - k * np.pi / 2)
            v = np.interp(s, response[1], response[0]) if response is not None else s
            yield axis, k, _across(size, axis, np.rint(v * top))


def stripes(size, width, top=255):
    """Upright black and white stripes `width` px wide, for judging focus."""
    return _across(size, "x", ((np.arange(size[0]) // width) % 2) * top)


# ---------------------------------------------------------------------------------------------- pictures for judging a warp

def dots(size, cols, rows, shift=0.5):
    """White dots on black: the picture and their places (cols * rows, 2) in 0..1 of the picture, row by row."""
    w, h = size
    s, t = np.meshgrid((np.arange(cols) + shift) / cols, (np.arange(rows) + shift) / rows)
    at = np.stack([s.ravel(), t.ravel()], axis=1)
    r = 0.16 * min(w / cols, h / rows)
    y, x = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w), np.float32)
    for u, v in at:
        cx, cy = u * w, v * h
        x0, x1, y0, y1 = int(cx - r - 2), int(cx + r + 3), int(cy - r - 2), int(cy + r + 3)
        x0, y0 = max(x0, 0), max(y0, 0)
        d = np.hypot(x[y0:y1, x0:x1] + 0.5 - cx, y[y0:y1, x0:x1] + 0.5 - cy)
        img[y0:y1, x0:x1] = np.maximum(img[y0:y1, x0:x1], np.clip(r + 0.5 - d, 0, 1))
    return np.rint(img * 255).astype(np.uint8), at
