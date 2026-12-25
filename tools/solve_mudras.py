"""Finds the joints of every mudra in stage/mapping/mudras.json: fingertips that should touch really touch, and nothing passes through anything else.

    python tools/solve_mudras.py [name ...]

What a mudra is (which fingers touch, which are straight, which way the palm looks) stands in SHAPES below, as its sources say (docs/MUDRAS.md). This program only
turns it into numbers for our skeleton: a search over the thumb and the fingers that take part. Needed only when a shape is added or the hand is sculpted anew."""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stage.mapping import hands as H, mudras as MU  # noqa: E402

T, I, M, R, L = range(5)
OUT = ROOT / "stage" / "mapping" / "mudras.json"
STRAIGHT = (0.06, 0.03, 0.03)
# touch: tips that meet. straight: digits that stay long. hold: the thumb lies on the outer side of these folded fingers. base: this finger's tip lies at the thumb's root
SHAPES = dict(
    gyan=dict(touch=[(T, I)], straight=[M, R, L], spread=0.35),
    prana=dict(touch=[(T, R), (T, L)], straight=[I, M], spread=0.30),
    apana=dict(touch=[(T, M), (T, R)], straight=[I, L], spread=0.35),
    surya=dict(base=R, hold=[R], folded=[R], straight=[I, M, L], spread=0.45, near=8.0, thumb_bend=0.85),
    karana=dict(hold=[M, R], folded=[M, R], straight=[I, L], spread=0.45),
    flat=dict(straight=[I, M, R, L], spread=0.0, thumb=(0.02, 0.10, 0.02), opposition=0.0),
    open=dict(straight=[I, M, R, L], spread=0.08, thumb=(0.10, 0.20, 0.10), opposition=0.05))


def segments(b):
    """(start, end) of the 15 bones that can touch, (n, 5, 3, 3) each; how thick; which way each tip's pad looks; the four bones of the palm."""
    put = lambda k, p: np.einsum("nij,j->ni", b[:, k], np.append(p, 1.0))[:, :3]
    way = lambda k, d: np.einsum("nij,j->ni", b[:, k, :3, :3], d)
    a, e, thick, pad = [], [], [], []
    t = H.THUMB
    back = H._BACK - (H._BACK @ H._unit(t["tip"] - t["joint"])) * H._unit(t["tip"] - t["joint"])
    end = t["tip"]
    a.append(np.stack([put(2, t["root"]), put(3, t["knuckle"]), put(4, t["joint"])], 1))
    e.append(np.stack([put(2, t["knuckle"]), put(3, t["joint"]), put(4, end)], 1))
    r = t["thick"]
    thick.append([(r[0] + r[1]) / 2.2, (r[1] + r[2]) / 2.1, (r[2] + r[3]) / 2.1])
    pad.append(-way(4, H._unit(back)))
    for k, d in enumerate(H.DIGITS):
        l = np.cumsum(d["bones"])
        p = [d["root"], d["root"] + d["ahead"] * l[0], d["root"] + d["ahead"] * l[1], d["root"] + d["ahead"] * (l[2] - d["thick"][3])]
        a.append(np.stack([put(5 + 3 * k + j, p[j]) for j in range(3)], 1))
        e.append(np.stack([put(5 + 3 * k + j, p[j + 1]) for j in range(3)], 1))
        r = d["thick"]
        thick.append([(r[0] + r[1]) / 2.1, (r[1] + r[2]) / 2.05, (r[2] + r[3]) / 2.05])
        pad.append(-way(7 + 3 * k, np.array([0, 0, 1.0])))
    palm = np.array([[(-1.35, 1.6, -0.2), H.DIGITS[0]["root"]], [(-0.45, 1.6, -0.2), H.DIGITS[1]["root"]], [(0.45, 1.6, -0.2), H.DIGITS[2]["root"]], [(1.3, 1.6, -0.2), H.DIGITS[3]["root"]]], float)
    palm = np.stack([np.stack([put(0, p) for p in q], 1) for q in palm], 1)
    return np.stack(a, 1), np.stack(e, 1), np.array(thick), np.stack(pad, 1), palm


TIP = np.array([H.THUMB["thick"][3], *(d["thick"][3] for d in H.DIGITS)])


def between(a0, a1, b0, b1, n=7):
    """How near two bones come, sampled along both."""
    s = np.linspace(0, 1, n)[None, :, None]
    p, q = a0[:, None] * (1 - s) + a1[:, None] * s, b0[:, None] * (1 - s) + b1[:, None] * s
    return np.linalg.norm(p[:, :, None] - q[:, None], axis=-1).min((1, 2))


def cost(q, shape):
    a, e, thick, pad, palm = segments(H.bones(q))
    n, c = len(q), np.zeros(len(q))
    tip = e[:, :, 2]
    for i, j in shape.get("touch", ()):
        v = tip[:, j] - tip[:, i]
        d = np.linalg.norm(v, axis=1)
        c += 60 * ((d - 0.96 * (TIP[i] + TIP[j])) / 0.5) ** 2
        v = v / d[:, None]
        c += 1.6 * (1 - np.einsum("ni,ni->n", pad[:, i], v)) + 1.6 * (1 + np.einsum("ni,ni->n", pad[:, j], v))
    for k in shape.get("hold", ()):                                      # the thumb's pad on the outer side of the finger's middle bone
        mid = 0.35 * a[:, k, 1] + 0.65 * e[:, k, 1]
        v = mid - tip[:, T]
        d = np.linalg.norm(v, axis=1)
        far = between(a[:, T, 2], e[:, T, 2], a[:, k, 1], e[:, k, 1])
        c += 40 * ((far - 0.97 * (TIP[T] + thick[k][1])) / 0.5) ** 2 + shape.get("near", 2.0) * np.maximum(d - 1.2, 0) ** 2 + 1.5 * (1 - np.einsum("ni,ni->n", pad[:, T], v / d[:, None]))
    if shape.get("base") is not None:
        k = shape["base"]
        ball = np.einsum("nij,j->ni", H.bones(q)[:, 0], np.array([-1.25, 4.3, -1.75, 1.0]))[:, :3]      # the ball of the thumb, on the palm
        d = np.linalg.norm(tip[:, k] - ball, axis=1)
        c += 0.5 * np.maximum(d - (TIP[k] + 0.35), 0) ** 2 + 2 * np.maximum(q[:, 18] - 0.7, 0) ** 2 * 10
    for k in shape.get("folded", ()):                                    # the tip lies against the palm
        d = np.min([between(a[:, k, 2], e[:, k, 2], palm[:, m, 0], palm[:, m, 1]) for m in range(4)], axis=0)
        c += 8 * (np.maximum(d - 1.75, 0) / 0.5) ** 2
    moves = [i == T or i not in shape["straight"] for i in range(5)]
    for i in range(5):
        for j in range(i + 1, 5):
            if not (moves[i] or moves[j]):
                continue
            for u in range(3):
                for w in range(3):
                    if i > 0 and u == w == 0:                            # neighbours join at the knuckles
                        continue
                    least = 0.93 * (thick[i][u] + thick[j][w])
                    if i > 0:
                        least *= 0.90                                    # fingers side by side give a little
                    d = between(a[:, i, u], e[:, i, u], a[:, j, w], e[:, j, w], 5)
                    c += 45 * (np.maximum(least - d, 0) / 0.3) ** 2
        for m in range(4) if moves[i] else ():                           # and nothing sinks into the palm
            for u in ((1, 2) if i else (2,)):
                d = between(a[:, i, u], e[:, i, u], palm[:, m, 0], palm[:, m, 1], 5)
                c += 45 * (np.maximum(thick[i][u] * 0.9 + 0.95 - d, 0) / 0.3) ** 2
    j = q[:, :15].reshape(n, 5, 3)
    c += 0.8 * ((j[:, 1:, 2] - 0.62 * j[:, 1:, 1] - 0.03) ** 2).sum(1) + 0.15 * (j[:, 1:, 0] ** 2).sum(1) + 0.3 * j[:, 0, 2] ** 2 + 12 * np.maximum(j[:, 0, 2] - shape.get("thumb_bend", 0.45), 0) ** 2 + 0.05 * q[:, 18] ** 2
    return c


def solve(shape, seed=1):
    rng = np.random.default_rng(seed)
    base = np.zeros(19)
    base[:15] = np.tile(STRAIGHT, 5)
    base[15] = shape["spread"]
    base[18] = shape.get("opposition", 0.6)
    if "thumb" in shape:
        base[:3] = shape["thumb"]
        return base, 0.0
    move = [k for d in range(5) if d == T or d not in shape["straight"] for k in range(3 * d, 3 * d + 3)] + [15, 18]
    most = np.where(np.isin(np.arange(15) // 3, [*shape.get("hold", ()), *shape.get("folded", ())]), 1.25, 1.0)      # a finger that is held down folds as far as it can
    best = (np.inf, None)
    for start in range(4):
        mean, width = base.copy(), np.zeros(19)
        mean[move] = rng.uniform(0.2, 0.8, len(move))
        mean[15], width[move] = shape["spread"], 0.35
        for turn in range(90):
            q = mean + rng.normal(size=(150, 19)) * width
            q[:, :15], q[:, 15], q[:, 18] = np.clip(q[:, :15], 0, most), np.clip(q[:, 15], 0, 1), np.clip(q[:, 18], 0, 1)
            c = cost(q, shape)
            o = np.argsort(c)[:16]
            mean = q[o].mean(0)
            width[move] = np.maximum(q[o].std(0)[move] * 1.08, 1e-4)
            if c[o[0]] < best[0]:
                best = (float(c[o[0]]), q[o[0]].copy())
    return best[1], best[0]


# ------------------------------------------------------------------ hands that touch each other
# Places are in cm in the frame of the gesture: x to the viewer's right, y up, z towards the viewer. The right hand stands at the viewer's left.

def skin(q, m):
    """The points of the skin of a posed hand in that frame, and how far along the hand each lies at rest."""
    p, _ = H.skin()
    p = p[p[:, 1] > -3.0]
    b = H.bones(q[None])[0]
    at = (np.einsum("nkij,nj->nki", b[p[:, 8:12].astype(int)], np.append(p[:, :3], np.ones((len(p), 1)), 1)) * p[:, 12:, None]).sum(1)
    return at @ m.T, p


def both(q, m):
    """The bones of posed hands (n, ...) in that frame: like `segments`."""
    a, e, thick, pad, palm = segments(H.bones(q))
    f = lambda v: np.einsum("nij,n...j->n...i", m[:, :3, :3], v) + m[:, :3, 3].reshape(len(m), *(1,) * (v.ndim - 2), 3)
    return f(a), f(e), thick, np.einsum("nij,nkj->nki", m[:, :3, :3], pad), f(palm)


def overlap(one, two):
    """How far bones of one hand sink into the other's."""
    c = 0.0
    parts = lambda h: [(h[0][:, i, u], h[1][:, i, u], h[2][i][u]) for i in range(5) for u in range(3)] + [(h[4][:, m, 0], h[4][:, m, 1], 1.05) for m in range(4)]
    for a0, a1, r0 in parts(one):
        for b0, b1, r1 in parts(two):
            c = c + (np.maximum(0.95 * (r0 + r1) - between(a0, a1, b0, b1, 5), 0) / 0.3) ** 2
    return c


def anjali():
    """Palm to palm: each hand leans in until the balls of the thumbs and the fingertips meet in the middle at once."""
    q = np.zeros(19)
    q[:15] = np.tile((0.04, 0.02, 0.02), 5)
    q[:3], q[15], q[18] = (0.0, 0.12, 0.05), 0.0, -0.55                    # the thumb lies along the hand, or only the thumbs would touch
    lo, hi = -0.10, 0.22
    for _ in range(30):
        lean = 0.5 * (lo + hi)
        m = MU._turned(MU._frame(MU.UP, (-1.0, 0.0, 0.0), False, (0, 0, 0)), roll=lean)
        p, rest = skin(q, m)
        heel, tip = p[rest[:, 1] < 8.0, 0].max(), p[rest[:, 1] > 15.5, 0].max()
        lo, hi = (lean, hi) if tip < heel else (lo, lean)
    m[0, 3] = -p[:, 0].max() + 0.05
    m[1, 3] = -9.0
    mirror = np.diag([-1.0, 1, 1, 1]) @ m
    print(f"anjali   lean {math.degrees(lean):.1f} degrees, wrists {2 * abs(m[0, 3]):.1f} cm apart")
    turn = lambda a: MU._turned(a, pitch=0.18, yaw=0.62)                  # a little to one side, so that it is not seen edge on
    return {"anjali": q}, (turn(m), turn(mirror))


def dhyana(seed=3):
    """The right hand lies in the left, palms up, and the tips of the thumbs touch over them."""
    rng = np.random.default_rng(seed)
    rest = np.tile((0.10, 0.12, 0.10), 5)
    best = (np.inf, None)
    # what is searched: each thumb's three joints and opposition; the wrists' distance from the middle; how high the upper hand lies, how far back, towards the body, and how far each hand turns forwards
    low, top = np.array(([0] * 3 + [-0.45]) * 2 + [8.0, 2.9, -1.0, -0.30, -0.30]), np.array([1.0, 1.0, 1.0, 1.2] * 2 + [14.0, 4.5, 4.0, 0.45, 0.45])
    for start in range(6):
        up = np.array(((0.05, 0.05, 0.10, 1.10), (0.02, 0.45, 0.15, 1.15), (0.60, 0.60, 0.15, 0.60))[start % 3])      # thumbs that rise straight from the palm; from anywhere else the search ends with thumbs that reach forwards
        mean = np.concatenate([up, up, [rng.uniform(9.5, 12.5), 3.2, rng.uniform(0.5, 2.5), 0.1, 0.1]])
        width = np.array([0.25] * 8 + [1.2, 0.3, 1.0, 0.15, 0.15])
        for turn in range(70):
            x = np.clip(mean + rng.normal(size=(110, 13)) * width, low, top)
            n = len(x)
            q = np.zeros((2, n, 19))
            q[:, :, :15], q[:, :, 15] = rest, 0.05
            for h in (0, 1):
                q[h, :, :3], q[h, :, 18] = x[:, 4 * h:4 * h + 3], x[:, 4 * h + 3]
            m = np.zeros((2, n, 4, 4))
            for i in range(n):
                m[0, i] = MU._frame((1.0, 0.0, x[i, 11]), (0.0, -1.0, 0.0), False, (-x[i, 8], x[i, 9], -x[i, 10]))
                m[1, i] = MU._frame((-1.0, 0.0, x[i, 12]), (0.0, -1.0, 0.0), True, (x[i, 8], 0.0, 0.0))
            one, two = both(q[0], m[0]), both(q[1], m[1])
            t0, t1 = one[1][:, T, 2], two[1][:, T, 2]
            d = np.linalg.norm(t0 - t1, axis=1)
            ends, rise = [], []                                              # where the skin of each thumb ends, and how steeply the thumb rises, as one sees it from the front
            for s in (one, two):
                tip, k = s[1][:, T, 2], s[1][:, T, 0]
                last = tip - s[1][:, T, 1]
                ends.append(tip + TIP[T] * last / np.linalg.norm(last, axis=1)[:, None])
                rise.append(np.degrees(np.arctan2(tip[:, 1] - k[:, 1], np.abs(tip[:, 0] - k[:, 0]))))
            c = 60 * (np.linalg.norm(ends[0] - ends[1], axis=1) / 0.4) ** 2 + 0.2 * np.maximum(np.abs(rise[0] - rise[1]) - 6, 0) ** 2 + 0.2 * np.maximum(16 - np.minimum(*rise), 0) ** 2      # tip to tip, both alike
            c += 60 * (np.maximum(np.maximum(0.90 - d, d - 1.15), 0) / 0.3) ** 2 + 40 * overlap(one, two) + 6 * np.maximum(4.6 - (0.5 * (t0 + t1)[:, 1] - x[:, 9]), 0) ** 2
            c += 0.15 * (x[:, 9] - 3.1) ** 2 + 0.3 * (np.abs(x[:, :3] - x[:, 4:7]).sum(1)) + 4 * np.maximum(x[:, [2, 6]] - 0.45, 0).sum(1) + 1.5 * np.abs(ends[0][:, 0] + ends[1][:, 0])
            for s in (one, two):                                             # the oval stands upright and is seen from the front: the thumbs rise over their roots, not towards the viewer
                c += 3.0 * np.maximum(s[1][:, T, 2, 2] - s[0][:, T, 0, 2] - 0.5, 0) ** 2
            for h, s in ((q[0], one), (q[1], two)):                          # nor do the thumbs sink into their own hands
                for u in (1, 2):
                    for k in range(1, 5):
                        for w in range(3):
                            c += 40 * (np.maximum(0.93 * (s[2][T][u] + s[2][k][w]) - between(s[0][:, T, u], s[1][:, T, u], s[0][:, k, w], s[1][:, k, w], 5), 0) / 0.3) ** 2
            o = np.argsort(c)[:14]
            mean, width = x[o].mean(0), np.maximum(x[o].std(0) * 1.08, 1e-4)
            if c[o[0]] < best[0]:
                best = (float(c[o[0]]), q[:, o[0]].copy(), m[:, o[0]].copy(), float(d[o[0]]), x[o[0]].copy())
    c, q, m, d, x = best
    print(f"dhyana   cost {c:.3f}, thumbs {d - 2 * TIP[T]:+.2f} cm", np.round(x, 2).tolist())
    middle = np.array([0.0, 1.5, 0.0])
    out = []
    for h in (0, 1):
        a = m[h].copy()
        a[:3, 3] -= middle
        out.append(MU._turned(a, pitch=0.42))                             # the palms lean towards the viewer, or only their edges would be seen
    return {"dhyana": q[0], "dhyana_left": q[1]}, tuple(out)


def dharmachakra(ring, seed=5):
    """Two rings of thumb and index finger touch: the right palm looks forward, the left one inward. The left hand's place is searched near its usual one."""
    rng = np.random.default_rng(seed)
    q = np.asarray(ring)[None]
    right = MU._turned(MU._frame(MU.UP, MU.AWAY, False, (0, 0, 0)), roll=-0.10)
    one = both(q, right[None])
    touch = 0.5 * (one[1][0, T, 2] + one[1][0, I, 2])
    best = (np.inf, None)
    mean, width = np.array([0.0, 0.0, 0.0, 6.0, -3.0, 2.0]), np.array([0.25, 0.25, 0.25, 3.0, 3.0, 3.0])
    for turn in range(120):
        x = mean + rng.normal(size=(140, 6)) * width
        x[:, :3] = np.clip(x[:, :3], -0.5, 0.5)
        m = np.stack([MU._turned(MU._frame((-0.90, 0.42, 0.0), MU.NEAR, True, (0, 0, 0)), *v[:3]) for v in x])
        n = len(x)
        m[:, :3, 3] = touch + x[:, 3:]
        two = both(np.repeat(q, n, 0), m)
        rings = 0.5 * (two[1][:, T, 2] + two[1][:, I, 2])
        d = np.linalg.norm(rings - touch, axis=1)
        near = np.minimum.reduce([np.linalg.norm(two[1][:, i, 2] - one[1][0, j, 2], axis=1) - TIP[i] - TIP[j] for i in (T, I) for j in (T, I)])
        c = 60 * (near / 0.4) ** 2 + 2 * np.maximum(d - 1.2, 0) ** 2 + 40 * overlap(tuple(np.repeat(v, n, 0) if k != 2 else v for k, v in enumerate(one)), two) + 6 * (x[:, :3] ** 2).sum(1)
        o = np.argsort(c)[:15]
        mean, width = x[o].mean(0), np.maximum(x[o].std(0) * 1.08, 1e-4)
        if c[o[0]] < best[0]:
            best = (float(c[o[0]]), m[o[0]].copy(), float(near[o[0]]))
    c, left, near = best
    print(f"dharmachakra cost {c:.3f}, rings {near:+.2f} cm")
    middle = np.array([*touch[:2], 0.0])
    out = []
    for a in (right, left):
        a = a.copy()
        a[:3, 3] -= middle
        out.append(MU._turned(a, pitch=0.40, yaw=-0.58))                  # to the side and leaning towards the viewer: from straight ahead both rings are seen edge on
    return {}, tuple(out)


def main():
    have = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    names = sys.argv[1:] or [*SHAPES, "anjali", "dhyana", "dharmachakra"]
    pairs = have.pop("_pairs", {})
    for name in [n for n in names if n in SHAPES]:
        q, c = solve(SHAPES[name])
        a, e, thick, pad, palm = segments(H.bones(q[None]))
        tip = e[0, :, 2]
        print(f"{name:8s} cost {c:7.3f}", " ".join(f"{'TIMRL'[i]}{'TIMRL'[j]} {np.linalg.norm(tip[i] - tip[j]) - TIP[i] - TIP[j]:+.2f} cm" for i, j in SHAPES[name].get("touch", ())),
              np.round(q, 2).tolist(), flush=True)
        have[name] = [round(float(x), 4) for x in q]
    for name in [n for n in names if n not in SHAPES]:
        found, rel = dict(anjali=anjali, dhyana=dhyana, dharmachakra=lambda: dharmachakra(have["gyan"]))[name]()
        have.update({k: [round(float(x), 4) for x in q] for k, q in found.items()})
        pairs[name] = [[round(float(x), 4) for x in m.ravel()] for m in rel]
    have["_pairs"] = pairs
    row = lambda v: json.dumps(v, separators=(", ", ": "))
    OUT.write_text("{\n" + ",\n".join(f'"{k}": {row(v)}' for k, v in have.items()) + "\n}\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
