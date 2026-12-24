"""A made-up room for the illusions: a wall, a wall on the left, a hanging cloth with folds, a pot, a leaf on a stem, a square card. Exact, so that every shadow can be worked out by hand."""
import numpy as np

from stage.mapping import forms as M

SIZE, FOCAL, CENTRE, STEP = (1920, 1080), 1380.0, (960.0, 900.0), 2
CARD = dict(x=(-0.22, -0.02), y=(-0.42, -0.22), z=0.80)               # a square sheet before the wall
WALL_Z = 1.0


def rays(step=STEP):
    cols, rows = SIZE[0] // step, SIZE[1] // step
    x, y = np.meshgrid((np.arange(cols) + 0.5) * step, (np.arange(rows) + 0.5) * step)
    return np.stack([(x - CENTRE[0]) / FOCAL, (y - CENTRE[1]) / FOCAL, np.ones_like(x)], -1)


def room(things=("side", "cloth", "pot", "leaf", "card"), step=STEP):
    """(Form, names of what is where as a dict of bool pictures)."""
    d = rays(step)
    z, what = np.full(d.shape[:2], WALL_Z), {}

    def put(name, depth, m):
        m = m & (depth < z) & (depth > 0.1)
        z[m] = depth[m]
        for k in what:
            what[k] &= ~m
        what[name] = m
    with np.errstate(divide="ignore", invalid="ignore"):
        if "side" in things:                                                     # x = -0.62
            t = np.where(d[..., 0] < -1e-6, -0.62 / d[..., 0], np.inf)
            put("side", t, np.isfinite(t))
        if "cloth" in things:                                                    # hangs 6 % before the wall, with folds
            t = np.full(z.shape, 0.94)
            for _ in range(6):
                t = 0.94 + 0.012 * np.sin(38 * d[..., 0] * t) + 0.006 * np.sin(17 * d[..., 0] * t + 1)
            x, y = d[..., 0] * t, d[..., 1] * t
            put("cloth", t, (x > 0.18) & (x < 0.60) & (y > -0.55) & (y < -0.04))
        if "pot" in things:                                                      # a standing cylinder, radius 0.07 at x -0.38, z 0.82
            cx, cz, r = -0.38, 0.82, 0.07
            a, b, c = d[..., 0] ** 2 + 1, -2 * (d[..., 0] * cx + cz), cx * cx + cz * cz - r * r
            q = b * b - 4 * a * c
            t = np.where(q > 0, (-b - np.sqrt(np.maximum(q, 0))) / (2 * a), np.inf)
            put("pot", t, (q > 0) & (d[..., 1] * t > -0.16) & (d[..., 1] * t < 0.05))
        if "leaf" in things:                                                     # a slanted ellipse on a thin stem out of the pot
            t = 0.80 / (1 - 0.35 * (d[..., 0]))
            x, y = d[..., 0] * t + 0.36, d[..., 1] * t + 0.40
            put("leaf", t, (x / 0.055) ** 2 + (y / 0.12) ** 2 < 1)
            t = np.full(z.shape, 0.80)
            put("stem", t, (np.abs(d[..., 0] * t + 0.37) < 0.005) & (d[..., 1] * t > -0.30) & (d[..., 1] * t < -0.15))
    if "card" in things:
        t = np.full(z.shape, CARD["z"])
        x, y = d[..., 0] * t, d[..., 1] * t
        put("card", t, (x > CARD["x"][0]) & (x < CARD["x"][1]) & (y > CARD["y"][0]) & (y < CARD["y"][1]))
    here = np.ones_like(z, np.float32)
    f = M._form(z.astype(np.float32), z.astype(np.float32), here, FOCAL, CENTRE, SIZE, step, True)
    return f, what
