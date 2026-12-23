"""A room of our own for the fairies' tests and stills: a wall, a table, a pot and a plant with curved leaves, all of it made up here."""
import math

import numpy as np

from stage.mapping import outputs as O, surfaces as S, things as T


def leaf(x, y, long_, wide, angle, bend=0.25, n=40):
    """The outline of a leaf that starts at x, y and grows `angle` degrees up from the right, bent downwards."""
    t = np.concatenate([np.linspace(0, 1, n), np.linspace(1, 0, n)[1:-1]])
    side = np.concatenate([np.ones(n), -np.ones(n - 2)])
    w = wide * 0.5 * np.sin(math.pi * t ** 0.8) ** 0.85 * side
    a = math.radians(angle)
    s = 1 if math.cos(a) >= 0 else -1
    along = np.stack([np.cos(a - s * bend * 2 * t), -np.sin(a - s * bend * 2 * t)], 1)
    mid = np.stack([np.cos(a - s * bend * t), -np.sin(a - s * bend * t)], 1) * (t * long_)[:, None] + (x, y)
    q = mid + np.stack([along[:, 1], -along[:, 0]], 1) * w[:, None]
    return [[round(float(a), 2), round(float(b), 2)] for a, b in q]


def box(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def ring_box(r):
    a = np.array(r)
    return box(*a.min(0).tolist(), *a.max(0).tolist())


# x, y of the foot, length, width, angle: for a picture 1920 wide
LEAVES = ((690, 610, 330, 130, 150), (700, 600, 380, 140, 112), (715, 600, 340, 125, 62), (720, 615, 330, 135, 22), (705, 590, 250, 110, 92), (700, 640, 250, 100, 178))
STEMS = ((680, 640, 730, 790),)
POT = [[610, 770], [800, 770], [775, 925], [635, 925]]
TABLE = [[420, 920], [1130, 920], [1130, 975], [1090, 975], [1090, 1075], [1050, 1075], [1050, 975], [500, 975], [500, 1075], [460, 1075], [460, 975], [420, 975]]
FRAME = [[1330, 300], [1580, 290], [1590, 590], [1335, 600]]


def surfaces(size=(1920, 1080), plant=True, extra=()):
    k = size[0] / 1920
    out = [dict(name="Wall", role="wall", corners=box(0, 0, 1920, 1080))]
    if plant:
        out += [dict(name="Table", role="object", corners=ring_box(TABLE), cut=dict(rings=[TABLE])), dict(name="Picture", role="object", corners=FRAME, cut=dict(rings=[FRAME])),
                dict(name="Stem", role="object", corners=box(*STEMS[0])), dict(name="Pot", role="object", corners=ring_box(POT), cut=dict(rings=[POT]))]
        for i, l in enumerate(LEAVES):
            r = leaf(*l)
            out.append(dict(name=f"Leaf {i + 1}", role="object", corners=ring_box(r), cut=dict(rings=[r])))
    out += list(extra)
    small = lambda pts: [[x * k, y * k] for x, y in pts]
    for s in out:
        s["corners"] = small(s["corners"])
        if "cut" in s:
            s["cut"] = dict(rings=[small(r) for r in s["cut"]["rings"]])
    return out


def store(size=(1920, 1080), **kw):
    st = O.MappingStore(None, program_size=size)
    st.attach_output(None, size)
    st.command(dict(cmd="surf", op="replace", surfaces=[dict(S.new_surface(i + 1, size), **s) for i, s in enumerate(surfaces(size, **kw))]))
    return st


def things(size=(1920, 1080), **kw):
    return T.find(store(size, **kw).output().set)


def room_picture(sset, things_, light=None):
    """uint8 (h, w, 3), rows from the top: what somebody in the room would see, made up. light: the projector's picture, float 0..1."""
    w, h = sset.output
    yy, xx = np.mgrid[0:h, 0:w]
    paint = np.zeros((h, w, 3)) + (0.80, 0.78, 0.74)
    for t in things_.items:
        m = (things_.label == t.n) & (things_.dist < 0)
        c = dict(leaf=(0.16, 0.34, 0.12), pot=(0.55, 0.30, 0.20), ledge=(0.42, 0.28, 0.18)).get(t.kind, (0.36, 0.33, 0.30))
        d = np.clip(-things_.dist[m] / 22.0, 0, 1)[:, None]
        paint[m] = np.array(c) * (0.72 + 0.35 * d) * (1.0 + 0.10 * np.sin((xx[m] * t.axis[0] + yy[m] * t.axis[1]) / 9.0))[:, None]
    lamp = 0.035
    out = paint * (lamp + (0 if light is None else 1.25 * np.asarray(light, float) ** 2.2))
    return (np.clip(out, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)
