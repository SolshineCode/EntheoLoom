"""Limiter weights: what share of the projector frame each cell of the flash limiter's grid ends up covering once the
program picture is mapped. Pure numpy, no GL.

Why: the output flash limiter (stage.render.flashlimit) measures the PROGRAM picture on a 32 x 18 grid and engages when
flashing cells cover 25 % of it. Mapping can magnify: a surface whose source is a small rectangle of the program can
fill the whole projector, so flashing on 10 % of the program would light 100 % of the wall. With these weights the
limiter also asks "how much of the projector shows flashing cells" and engages when either share reaches its
threshold (see LimiterLogic.weights).

    w = cell_weights(sset, program_size)        # numpy (CELLS,), sum = covered share of the frame (overlaps add up)

The frame is sampled at SAMPLES points (pixel centres of a coarse grid over the output); each sample inside a surface's
outline that shows the program picture adds 1 / samples to the cell its source
point falls in (surfaces with content "main" only: "solid", "black" and "glow" never sample the program). Opacity,
feather and brightness are ignored: a surface that shows the picture at all counts fully (conservative). Cell index = row * GRID[0] + col with row 0 at the BOTTOM of the program picture (GL order, as the
limiter's measuring pass writes it).
"""
import numpy as np

from . import surfaces as S
from . import warp as _warp
from . import warp_layers as _more

GRID = (32, 18)
SAMPLES = (192, 120)


def _inside(px, py, poly):
    """Even-odd point-in-polygon for arrays of points."""
    inside = np.zeros(px.shape, bool)
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        if ay == by:
            continue
        cross = (ay > py) != (by > py)
        xint = (bx - ax) * (py - ay) / (by - ay) + ax
        inside ^= cross & (px < xint)
    return inside


def _curved(w, sset, s, grid):
    """Adds a curved surface's weights: each small quad of its mesh counts with the share of the frame it covers, in the
    cell its middle shows. Folded parts count every time they cover a place (never too little)."""
    W, H = sset.output
    st, q = _warp.mesh(s, 64)
    p = q[..., :2] / np.maximum(q[..., 2:], _warp.W_MIN)
    a, b, c, d = p[:-1, :-1], p[:-1, 1:], p[1:, 1:], p[1:, :-1]
    e, f = c - a, d - b
    area = 0.5 * np.abs(e[..., 0] * f[..., 1] - e[..., 1] * f[..., 0]).ravel()
    mid = ((a + b + c + d) / 4.0).reshape(-1, 2)
    ok = (mid[:, 0] >= 0) & (mid[:, 0] < W) & (mid[:, 1] >= 0) & (mid[:, 1] < H)
    if s["shape"] == "poly" and len(s["mask"]) >= 3:
        ok &= _inside(mid[:, 0], mid[:, 1], s["mask"])
    try:
        M = np.array(sset.source_matrix(s), float) @ np.array(_warp.to_px_matrix(s), float)
    except ValueError:
        return
    m = ((st[:-1, :-1] + st[1:, 1:]) / 2.0).reshape(-1, 2)
    if s["warp"].get("cut"):
        ok &= _inside(m[:, 0], m[:, 1], s["warp"]["cut"])
    m = m[ok]
    if s["warp"].get("input"):
        uv = np.clip(_more.input_points(s["warp"], m), 0.0, 1.0 - 1e-9)
    else:
        uvw = np.concatenate([m, np.ones((len(m), 1))], axis=1) @ M.T
        uv = uvw[:, :2] / uvw[:, 2:]
    show = ((uv >= 0.0) & (uv < 1.0)).all(axis=1)
    col = np.clip((uv[show, 0] * grid[0]).astype(int), 0, grid[0] - 1)
    row = np.clip(((1.0 - uv[show, 1]) * grid[1]).astype(int), 0, grid[1] - 1)
    np.add.at(w, row * grid[0] + col, area[ok][show] / (W * H))


def cell_weights(sset, program_size=None, grid=GRID, samples=SAMPLES):
    """Weights per limiter cell for this surface set (zeros when nothing shows the picture)."""
    gx, gy = grid
    w = np.zeros(gx * gy)
    W, H = sset.output
    nx, ny = samples
    xs = (np.arange(nx) + 0.5) * (W / nx)
    ys = (np.arange(ny) + 0.5) * (H / ny)
    px, py = np.meshgrid(xs, ys)
    px, py = px.ravel(), py.ravel()
    total = float(px.size)
    for s in sset.enabled():
        if s["content"] != "main":
            continue                                   # solid, black, glow only: the program picture is not shown
        if _warp.active(s):
            _curved(w, sset, s, grid)
            continue
        poly = sset.polygon(s)
        if len(poly) < 3:
            continue
        m = _inside(px, py, poly)
        if not m.any():
            continue
        try:
            M = np.array(sset.source_matrix(s), float)
        except ValueError:
            continue
        x, y = px[m], py[m]
        q = M @ np.vstack([x, y, np.ones_like(x)])
        with np.errstate(divide="ignore", invalid="ignore"):
            u, v = q[0] / q[2], q[1] / q[2]
        ok = np.isfinite(u) & np.isfinite(v) & (u >= 0.0) & (u < 1.0) & (v >= 0.0) & (v < 1.0)
        col = np.clip((u[ok] * gx).astype(int), 0, gx - 1)
        row = np.clip(((1.0 - v[ok]) * gy).astype(int), 0, gy - 1)       # v down -> GL rows, bottom first
        np.add.at(w, row * gx + col, 1.0 / total)
    return w


def output_weights(ssets, program_size=None):
    """Several outputs showing one program picture: one row of cell weights per output, shape (outputs, CELLS). The
    limiter takes the largest weighted share of any one row (each projector is a region of its own), so a flash that
    fills a quarter of one projector engages it even when it is a small part of the whole wall."""
    return np.stack([cell_weights(s, program_size) for s in ssets])


def weights_key(sset):
    """What the weights depend on (recompute only when this changes)."""
    return (sset.output, tuple((s["id"], s["enabled"], s["opacity"] > 0.0, s["content"], s["shape"],
                                tuple(map(tuple, s["corners"])), tuple(map(tuple, s["mask"])),
                                s["source"]["mode"], tuple(s["source"]["rect"]), _warp_key(s)) for s in sset.surfaces),
            sset.frame_aspect)


def _warp_key(s):
    w = s.get("warp")
    return _warp.look_key(w) if w and w["on"] else None
