"""A wisp: a small round light with two eyes and a tail. The smallest figure there is, and the example for the next one."""
import math

import numpy as np

from . import Figure, add


def ball(centre, radius, material, glow, rows=14, cols=20, stretch=(1, 1, 1)):
    """The triangles of a ball: (n, 8)."""
    v = np.linspace(0, math.pi, rows + 1)
    h = np.linspace(0, math.tau, cols + 1)
    n = np.stack([np.sin(v)[:, None] * np.sin(h), np.cos(v)[:, None] * np.ones_like(h), np.sin(v)[:, None] * np.cos(h)], -1)
    a, b, c, d = n[:-1, :-1], n[1:, :-1], n[1:, 1:], n[:-1, 1:]
    n = np.stack([a, b, c, a, c, d], 2).reshape(-1, 3)
    st = np.asarray(stretch, float)
    m = n / st
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    return np.concatenate([n * st * radius + np.asarray(centre), m, np.full((len(n), 1), float(material)), np.full((len(n), 1), float(glow))], 1).astype(np.float32)


def mesh():
    out = [ball((0, 0, 0), 0.62, 0, 0.35, 20, 28)]
    for k in range(7):                                                 # a tail that swings up behind it
        t = (k + 1) / 7
        out.append(ball((0.10 * math.sin(3 * t), 0.45 + 0.5 * t, -0.25 - 0.25 * t), 0.42 * (1 - t) ** 0.8 + 0.03, 0, 0.35 + 0.4 * t, 10, 14))
    for x in (-0.22, 0.22):
        out.append(ball((x, 0.10, 0.52), 0.15, 1, 0.0, 10, 14, (0.85, 1.25, 0.6)))
        out.append(ball((x + 0.045, 0.17, 0.615), 0.045, 2, 1.0, 6, 8))
    return np.concatenate(out)


add(Figure("wisp", "Wisp", "a small round light with two eyes; curious and quick", ("glow", "neon", "solid"), 0.12, 0.085, mesh))
