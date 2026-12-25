"""A made-up room to build scenes in where nothing is mapped: two walls that meet in a corner, a cloth, a table, a pot, two plants. Drawn from numbers, no real place.

    surfaces(output)   the surfaces as `surf replace` takes them; the same shapes in any output size"""
import math

SIZE = (1280, 800)


def leaf(base, tip, wide, bend=0.0, n=14):
    """A pointed leaf from its stem's end to its tip. wide: its greatest width; bend: how far its middle line bows to the side, both in px."""
    dx, dy = tip[0] - base[0], tip[1] - base[1]
    length = math.hypot(dx, dy)
    nx, ny = -dy / length, dx / length
    left, right = [], []
    for i in range(n + 1):
        t = i / n
        half = 0.5 * wide * math.sin(math.pi * t ** 0.8) ** 0.85
        bow = bend * 4 * t * (1 - t)
        x, y = base[0] + dx * t + nx * bow, base[1] + dy * t + ny * bow
        left.append([x + nx * half, y + ny * half])
        if 0 < i < n:
            right.append([x - nx * half, y - ny * half])
    return left + right[::-1]


_WALLS = [("Left wall", [[0, 0], [830, 0], [830, 668], [0, 760]]), ("Right wall", [[830, 0], [1280, 0], [1280, 742], [830, 668]])]
_BIG = (322, 742)              # where the big plant's leaves start, and the small one's
_SMALL = (1012, 512)
# name, role, outline
THINGS = [
    ("Cloth", "cloth", [[92, 78], [150, 90], [214, 76], [280, 92], [346, 78], [352, 180], [344, 300], [350, 404], [300, 420], [250, 408], [196, 424], [140, 410], [96, 422], [88, 300], [96, 180]]),
    ("Table", "object", [[846, 628], [1196, 628], [1226, 664], [1226, 684], [1200, 684], [1200, 800], [1180, 800], [1180, 684], [884, 684], [884, 800], [864, 800], [864, 684], [826, 684], [826, 664]]),
    ("Pot", "object", [[956, 520], [1070, 520], [1066, 538], [1050, 640], [976, 640], [960, 538]]),
    ("Leaf 1", "object", leaf(_BIG, (196, 470), 86, 26)),
    ("Leaf 2", "object", leaf(_BIG, (478, 468), 92, -30)),
    ("Leaf 3", "object", leaf(_BIG, (352, 402), 104, 12)),
    ("Leaf 4", "object", leaf(_BIG, (560, 634), 84, -26)),
    ("Leaf 5", "object", leaf(_BIG, (104, 632), 80, 24)),
    ("Leaf 6", "object", leaf(_SMALL, (930, 356), 58, 14)),
    ("Leaf 7", "object", leaf(_SMALL, (1022, 300), 62, -8)),
    ("Leaf 8", "object", leaf(_SMALL, (1112, 372), 58, -16)),
    ("Leaf 9", "object", leaf(_SMALL, (1158, 470), 48, -12)),
]


def surfaces(output=SIZE):
    sx, sy = output[0] / SIZE[0], output[1] / SIZE[1]
    out = []
    for k, (name, role, pts) in enumerate([(n, "wall", p) for n, p in _WALLS] + THINGS):
        ring = [[round(x * sx, 2), round(y * sy, 2)] for x, y in pts]
        xs, ys = [p[0] for p in ring], [p[1] for p in ring]
        box = [[min(xs), min(ys)], [max(xs), min(ys)], [max(xs), max(ys)], [min(xs), max(ys)]]
        s = dict(id=k + 1, name=name, order=k, enabled=True, role=role, shape="quad", corners=ring if role == "wall" else box, source=dict(mode="place", rect=[0, 0, 1, 1]))
        if role != "wall":
            s["cut"] = dict(rings=[ring], off=False)
        out.append(s)
    return out


def sset(output=SIZE, only=()):
    """The same as stage.mapping takes it. only: some roles."""
    from ..mapping import surfaces as S
    return S.SurfaceSet.from_dict(dict(output=list(output), surfaces=[x for x in surfaces(output) if not only or x["role"] in only]))
