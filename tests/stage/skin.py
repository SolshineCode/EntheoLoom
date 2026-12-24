"""How well a hand's skin bends, in numbers, without a graphics card. `measure(rows, tri)` for stage.mapping.hands.skin(). As a script: a table of all fingers."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage.mapping import hands as H  # noqa: E402

ANGLES = (0, 30, 60, 90)
NAMES = ("thumb", "index", "middle", "ring", "little")


def quats(m):
    """Quaternions (w, x, y, z) of turns (n, 3, 3)."""
    t = np.stack([1 + m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2], 1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2], 1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2], 1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2]], 1)
    a, b, c = m[:, 2, 1], m[:, 0, 2], m[:, 1, 0]
    d, e, f = m[:, 1, 2], m[:, 2, 0], m[:, 0, 1]
    q = np.stack([np.stack([t[:, 0], a - d, b - e, c - f], 1), np.stack([a - d, t[:, 1], c + f, b + e], 1), np.stack([b - e, c + f, t[:, 2], a + d], 1), np.stack([c - f, b + e, a + d, t[:, 3]], 1)], 1)
    q = q[np.arange(len(m)), t.argmax(1)]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def times(a, b):
    w, v, x, u = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    return np.concatenate([w * x - (v * u).sum(-1, keepdims=True), w * u + x * v + np.cross(v, u)], -1)


def bent(rows, b, dual=True):
    """(places, directions) of the skin for the 17 matrices b, as the vertex shader does it. dual: by dual quaternions, which keep the volume; else by mixing the matrices."""
    p, n, who, much = rows[:, :3].astype(float), rows[:, 3:6].astype(float), rows[:, 8:12].astype(int), rows[:, 12:16].astype(float)
    if not dual:
        m = (b[who] * much[..., None, None]).sum(1)
        q = np.einsum("nij,nj->ni", m[:, :3, :3], n)
        return np.einsum("nij,nj->ni", m[:, :3, :3], p) + m[:, :3, 3], q / np.linalg.norm(q, axis=1, keepdims=True)
    r = quats(b[:, :3, :3])
    d = 0.5 * times(np.concatenate([np.zeros((len(b), 1)), b[:, :3, 3]], 1), r)
    first = r[who[:, :1]]
    s = much * np.where((r[who] * first).sum(-1) < 0, -1.0, 1.0)
    q, e = (r[who] * s[..., None]).sum(1), (d[who] * s[..., None]).sum(1)
    size = np.linalg.norm(q, axis=1, keepdims=True)
    q, e = q / size, e / size
    turn = lambda v: v + 2 * np.cross(q[:, 1:], np.cross(q[:, 1:], v) + q[:, :1] * v)
    return turn(p) + 2 * (q[:, :1] * e[:, 1:] - e[:, :1] * q[:, 1:] + np.cross(q[:, 1:], e[:, 1:])), turn(n)


def posed(digit, deg):
    """The goal's 15 joints with one digit bent: a finger by deg at knuckle and middle joint and two thirds of it at the last one, a thumb by half of it at both of its joints."""
    a = np.radians(deg)
    j = np.array(H.soft(np.zeros(5)), float).reshape(5, 3) * 0
    j[1:] = (np.zeros(3) - H._NIL) / H._PER                             # all straight
    j[0] = (np.zeros(3) - H._T_NIL) / H._T_PER
    if digit == 0:
        j[0] = (np.array([0.0, 0.5 * a, 0.6 * a]) - H._T_NIL) / H._T_PER
    else:
        j[digit] = (np.array([a, a, 0.66 * a]) - H._NIL) / H._PER
    x = np.zeros(19)
    x[:15], x[15] = j.ravel(), 0.3
    return x


def joints(digit):
    """[(name, place, way along, across towards the back)] of a digit's joints on the straight hand."""
    c, back, _ = H._chains()[digit]
    out = []
    for k in ((1, 2) if digit else (1, 2)):
        ahead = c[k + 1] - c[k - 1]
        ahead = ahead / np.linalg.norm(ahead)
        up = back - (back @ ahead) * ahead
        out.append((("middle joint", "last joint")[k - 1], c[k], ahead, up / np.linalg.norm(up)))
    return out


def thick(p0, p, place, ahead, up):
    """How thick the digit is at a joint, from back to front: between the skin that lies above and below it on the straight hand."""
    q = p0 - place
    u, z = q @ ahead, q @ up
    s = q - u[:, None] * ahead - z[:, None] * up
    near = (np.abs(u) < 0.30) & (np.linalg.norm(s, axis=1) < 0.30) & (np.abs(z) < 1.6)
    hi, lo = near & (z > 0), near & (z < 0)
    return float(np.linalg.norm(p[hi].mean(0) - p[lo].mean(0)))


def measure(rows, tri, dual=True, angles=ANGLES):
    """[(digit, degrees, triangles turned over, the largest stretch, the thinnest joint as a share of the straight one)]."""
    flat, _ = bent(rows, H.bones(posed(1, 0))[0], dual)
    E = lambda p: np.stack([p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]]], 2)
    e0 = E(rows[:, :3].astype(float))
    inv = np.linalg.pinv(e0)
    out = []
    for k, name in enumerate(NAMES):
        for deg in angles:
            p, n = bent(rows, H.bones(posed(k, deg))[0], dual)
            e = E(p)
            face = np.cross(e[..., 0], e[..., 1])
            over = int((np.einsum("ij,ij->i", face, n[tri].sum(1)) < 0).sum())
            wide = float(np.linalg.svd(e @ inv, compute_uv=False)[:, 0].max())
            thin = min(thick(rows[:, :3], p, *j[1:]) / thick(rows[:, :3], flat, *j[1:]) for j in joints(k))
            out.append((name, deg, over, round(wide, 2), round(thin, 2)))
    return out


if __name__ == "__main__":
    rows, tri = H.skin()
    for way in (False, True):
        print("dual quaternions" if way else "matrices mixed", len(rows), "points")
        for r in measure(rows, tri, way):
            print("  %-7s %3d degrees   turned over %4d   stretched %5.2f   thinnest joint %.2f" % r)
