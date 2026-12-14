"""Check a built .glb against its scene header: what EntheoLoom needs, and for fly segments, a seamless repeat.

All header values are in Sculta's coordinates (Z up); the file is glTF (Y up): Sculta (x, y, z) is glTF (x, z, -y).
"""
from dataclasses import dataclass, field

import numpy as np

from .glb import read_glb

# Sculta axis -> (glTF axis index, sign)
_TO_GLTF = {"x": (0, 1.0), "y": (2, -1.0), "z": (1, 1.0)}
SAMPLES = 9                         # rays per side of the corridor grid


@dataclass
class Report:
    triangles: int = 0
    problems: list = field(default_factory=list)

    @property
    def ok(self):
        return not self.problems

    def summary(self):
        return f"{self.triangles:,} triangles, " + ("ok" if self.ok else "PROBLEMS: " + "; ".join(self.problems))


def _gltf_range(axis, lo, hi):
    i, s = _TO_GLTF[axis]
    a, b = sorted((lo * s, hi * s))
    return i, a, b


def _segments_hit(p0, p1, tri):
    """Which of the segments p0->p1 (k, 3) cross any of the triangles (m, 3, 3). Möller-Trumbore, both faces."""
    hit = np.zeros(len(p0), dtype=bool)
    if len(tri) == 0:
        return hit
    v0, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    for k in range(len(p0)):
        d = p1[k] - p0[k]
        h = np.cross(d, e2)
        a = np.einsum("ij,ij->i", e1, h)
        ok = np.abs(a) > 1e-12
        f = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
        s = p0[k] - v0
        u = f * np.einsum("ij,ij->i", s, h)
        q = np.cross(s, e1)
        v = f * (q @ d)
        t = f * np.einsum("ij,ij->i", e2, q)
        hit[k] = np.any(ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1))
    return hit


def _fly_checks(m, h, r):
    ti, _ = _TO_GLTF[h.travel]
    p = m.positions
    lo, hi = p[:, ti].min(), p[:, ti].max()
    length = hi - lo
    eps = 1e-5 * max(h.period, 1.0)
    if abs(length - h.period) > 1e-4 * h.period:
        r.problems.append(f"the segment is {length:.4f} long along {h.travel}, not its period {h.period:g}: "
                          "repeats would overlap or leave gaps")
    cross = [a for a in ("x", "y", "z") if a != h.travel]
    ci = [_gltf_range(a, *h.corridor[a]) for a in cross]

    # the two ends must carry the same section, or each seam shows a step
    def section(at):
        on = np.abs(p[:, ti] - at) <= eps
        return {tuple(np.round(v, 4)) for v in p[on][:, [ci[0][0], ci[1][0]]]}
    a_end, b_end = section(lo), section(hi)
    if a_end != b_end:
        r.problems.append(f"the two ends do not match ({len(a_end ^ b_end)} points differ): each seam would show a step")

    # the corridor (shrunk a hair so touching walls are fine) must be empty: no vertex in it, no face across it
    box_lo = np.full(3, -np.inf)
    box_hi = np.full(3, np.inf)
    box_lo[ti], box_hi[ti] = lo, hi
    for i, a, b in ci:
        box_lo[i], box_hi[i] = a + eps, b - eps
    centre = (p.min(0) + p.max(0)) / 2.0
    if not all(a < centre[i] < b for i, a, b in ci):
        r.problems.append("the centre of the section, where EntheoLoom starts the camera, is outside the corridor: "
                          "widen the corridor or balance the model around it")
    inside = np.all((p > box_lo) & (p < box_hi), axis=1)
    tri = p[m.triangles]
    near = np.all(tri.max(1) >= box_lo, axis=1) & np.all(tri.min(1) <= box_hi, axis=1)
    tri = tri[near]
    (i0, a0, b0), (i1, a1, b1) = ci
    g0, g1 = np.linspace(a0 + eps, b0 - eps, SAMPLES), np.linspace(a1 + eps, b1 - eps, SAMPLES)
    starts, ends = [], []
    for u in g0:                                       # rays along the travel axis, through the whole segment
        for v in g1:
            s = np.zeros(3); s[i0], s[i1], s[ti] = u, v, lo
            e = s.copy(); e[ti] = hi
            starts.append(s); ends.append(e)
    for t in np.linspace(lo, hi, SAMPLES):             # rays across the corridor, both ways, along its length
        for v in g1:
            s = np.zeros(3); s[ti], s[i1], s[i0] = t, v, a0 + eps
            e = s.copy(); e[i0] = b0 - eps
            starts.append(s); ends.append(e)
        for u in g0:
            s = np.zeros(3); s[ti], s[i0], s[i1] = t, u, a1 + eps
            e = s.copy(); e[i1] = b1 - eps
            starts.append(s); ends.append(e)
    blocked = _segments_hit(np.array(starts), np.array(ends), tri).sum()
    if inside.any() or blocked:
        r.problems.append(f"the corridor is not clear ({int(inside.sum())} vertices inside, {int(blocked)} sight lines "
                          "blocked): the camera would fly through geometry")


def check_model(path, header):
    r = Report()
    try:
        m = read_glb(path)
    except Exception as ex:                            # noqa: BLE001 - any broken file is one problem
        r.problems.append(f"cannot read the file: {ex}")
        return r
    r.triangles = len(m.triangles)
    if r.triangles == 0:
        r.problems.append("no triangles")
        return r
    if not np.isfinite(m.positions).all():
        r.problems.append("vertices that are not numbers")
        return r
    if r.triangles > header.budget:
        r.problems.append(f"{r.triangles:,} triangles is over the budget of {header.budget:,}")
    if header.kind == "fly":
        _fly_checks(m, header, r)
    return r
