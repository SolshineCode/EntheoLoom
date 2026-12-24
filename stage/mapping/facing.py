"""Which way things face. ONE rule for everything solid that is drawn into the real room: models, faces, hands.

A thing looks at the people who watch: at the viewer's place (room_seen, room_vx, room_vy, room_vz; the projector's place until one is chosen), not at the projector's lens and not
straight off the wall. It may swing round that direction, but not further than its face can be read.

    record     what is known of a model, `<name>.json` beside `<name>.glb`, all of it optional:
                   {"facing": {"front": [0, 0, 1], "up": [0, 1, 0], "pose": "viewer" | "wall" | "along", "swing": 25}}
               front, up: axes of the file. pose: it looks at the viewer, straight out of the wall, or along the wall. swing: degrees to either side.
               Without one: glTF's own rule (front +z, up +y); a model that is flat like a relief is taken to face along its thinnest side.
    Space      the walls, the projector's lens and the viewer's place: where on the wall a thing is, how large the picture is there, and the matrices that draw it. What a thing
               hides, and what hides it, is told by one number: how far it stands out from the wall on the way to the viewer (0 the wall, 1 the viewer)."""
import itertools
import json
import math

import numpy as np

from .looptime import rate

SWING = 25.0                   # degrees to either side in which a face stays a face
POSES = ("viewer", "wall", "along")
_NUMBER = itertools.count(1)
DEFAULT = dict(front=(0.0, 0.0, 1.0), up=(0.0, 1.0, 0.0), pose="viewer", swing=SWING)


def _unit(v):
    v = np.asarray(v, float)
    return v / max(math.sqrt(float(v @ v)), 1e-12)


def cross(a, b):
    """numpy's own takes ten times as long for two short vectors, and this runs many times in a frame."""
    (x, y, z), (u, v, w) = a.tolist(), b.tolist()
    return np.array([y * w - z * v, z * u - x * w, x * v - y * u])


def _number(x):
    """Is it a number that can be reckoned with? (json may hold whole numbers that are too large for that)"""
    try:
        return not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x)
    except OverflowError:
        return False


def clean(raw):
    """A whole record from what a file or a command says. ValueError says what is wrong."""
    if not isinstance(raw, dict):
        raise ValueError("a model's facing is a set of front, up, pose and swing")
    out = dict(DEFAULT)
    for k in ("front", "up"):
        if k in raw:
            v = raw[k]
            if not isinstance(v, (list, tuple)) or len(v) != 3 or not all(_number(x) and abs(x) < 1e9 for x in v) or sum(x * x for x in v) < 1e-9:
                raise ValueError(f"{k} is a direction: three numbers, not all 0")
            out[k] = tuple(float(x) for x in _unit(v))
    if abs(float(np.dot(out["front"], out["up"]))) > 0.95:
        raise ValueError("front and up cannot be the same direction")
    if "pose" in raw:
        if raw["pose"] not in POSES:
            raise ValueError(f"pose is one of {', '.join(POSES)}")
        out["pose"] = raw["pose"]
    if "swing" in raw:
        s = raw["swing"]
        if not _number(s) or not 0 <= s <= 180:
            raise ValueError("swing is 0..180 degrees")
        out["swing"] = float(s)
    return out


def written(model_path):
    """The record beside a model file; None when there is none, or it cannot be read."""
    try:
        with open(model_path.with_suffix(".json"), encoding="utf-8") as f:
            return clean(json.load(f)["facing"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def marked(model_path):
    """Does the model carry points of a real object (stage.meshes.glb_landmarks)? They are measured in the file's own axes, so such a model is never turned when it is read."""
    from ..meshes import ModelError, glb_landmarks
    try:
        return bool(glb_landmarks(model_path))
    except (ModelError, OSError):
        return True


def upright(model_path, positions, normals):
    """(positions, normals) as the record says they stand: front +z, up +y. stage.meshes.load_glb asks this for every model, so a record counts wherever a model is drawn: in
    the room, in the block wall, as a clip. Without a record nothing is touched. (Morph anchors are places on the model as it is drawn: write the record first, then place them.)"""
    r = written(model_path)
    if r is None:
        return positions, normals
    m = own(r).T.astype(np.float32)
    return positions @ m, normals @ m


def record(model_path, positions=None):
    """How a model that `load_glb` has read stands and moves: its pose and swing. Without a record: a guess from its form."""
    r = written(model_path)
    if r is not None:
        return r if marked(model_path) else dict(r, front=DEFAULT["front"], up=DEFAULT["up"])      # it has been set upright already, unless it must stay as it is
    r = dict(DEFAULT)
    if positions is not None and len(positions):
        size = np.ptp(np.asarray(positions, float).reshape(-1, 3), axis=0)
        if size[2] > 2.5 * size[0] and size[1] > 2.5 * size[0]:           # a relief that lies across x
            r["front"] = (1.0, 0.0, 0.0)
        elif size[0] > 2.5 * size[1] and size[2] > 2.5 * size[1]:         # one that was modelled lying on its back
            r["front"], r["up"] = (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)
    return r


def own(rec):
    """3 x 3: from the file's axes to x right, y up, z front."""
    z = _unit(rec["front"])
    y = np.asarray(rec["up"], float)
    y = _unit(y - (y @ z) * z)
    return np.stack([np.cross(y, z), y, z])


def swing(t, turn, limit=SWING):
    """How far it is turned now, in radians. turn: the control room_turn: up to half it swings to and fro and its face stays readable; beyond that somebody wants it to go round."""
    if abs(turn) > 0.5:
        return t * rate(t, turn)
    return math.radians(limit) * math.sin(t * rate(t, turn * 0.9))


class Space:
    """g: blocks.Geometry (the measured room, or one flat wall). eye: where the viewer is, in its world."""

    def __init__(self, g, eye=(0.0, 0.0, 0.0)):
        self.g, self.eye, self.number = g, np.asarray(eye, float), next(_NUMBER)      # the number tells one from another, also when an old one is gone
        self.up = np.asarray(g.axes[1], float)
        self.ahead = _unit(g.middle - self.eye)
        self.far = float(np.linalg.norm(g.middle)) / max(float(np.linalg.norm(g.middle - self.eye)), 1e-6)      # to the walls: from the projector, in the viewer's distances
        self.normals = np.array([w[0] for w in g.walls], float)          # the walls as planes, once more: normals, and how far they lie off the world's middle and the viewer
        self.off = np.array([float(np.dot(w[0], w[1])) for w in g.walls])
        self.deep = self.off - self.normals @ self.eye
        self.right = _unit(cross(self.ahead, self.up))
        self.over = cross(self.right, self.ahead)

    def wall_at(self, x=0.0, y=0.0, only=None):
        """(place, wall number) where a viewer looks, x to the right and y up of the middle, in half widths of the projector's picture there. only: on that wall, drawn on past its edge."""
        k = 0.5 * self.g.size[0] / self.g.focal * self.far
        d = self.ahead + k * (x * self.right + y * self.over)
        if only is None:
            down = self.normals @ d
            t = np.where(down < -1e-6, self.deep / np.where(down < -1e-6, down, -1.0), np.inf)
            t = np.where(t > 0, t, np.inf)
            only = int(np.argmin(t))
            best = float(t[only])
        else:
            down = float(self.normals[only] @ d)
            best = float(self.deep[only]) / down if down < -1e-6 else np.inf
        return (self.eye + d * best, only) if 0 < best < np.inf else (np.asarray(self.g.middle, float), only)

    def half(self, at):
        """Half the width of the projector's picture at a place, in the world's lengths."""
        return 0.5 * self.g.size[0] / self.g.focal * max(float(at[2]), 0.05)

    def looks(self, at, pose="viewer", wall=0, across=0.0):
        """(right, up, front) of a thing at a place, as rows. across: 0 as its pose says .. 1 along the wall."""
        n = np.asarray(self.g.walls[wall][0], float)
        front = _unit(self.eye - at) if pose != "wall" else n
        side = _unit(cross(self.up, n)) if abs(self.up @ n) < 0.95 else self.right
        a = 1.0 if pose == "along" else min(max(across, 0.0), 1.0)
        front = _unit(front * math.cos(a * math.pi / 2) + side * math.sin(a * math.pi / 2)) if a > 0 else front
        up = self.up if abs(self.up @ front) < 0.95 else np.asarray(self.g.axes[2], float)
        up = _unit(up - (up @ front) * front)
        return np.stack([cross(up, front), up, front])

    def model(self, at, wall, size, rec, turned=0.0, front=0.0, across=0.0):
        """4 x 4: a model of radius 1 with its middle at a place. turned: its swing; front: a correction by hand, both in radians."""
        a = turned + front
        c, s = math.cos(a), math.sin(a)
        m = np.eye(4)
        m[:3, :3] = self.looks(at, rec["pose"], wall, across).T @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ own(rec) * size
        m[:3, 3] = at
        return m

    def matrix(self, wall, eye=None):
        """4 x 4 for one wall: from the world to the window (OpenGL's clip space), so that what the projector paints there is what somebody at `eye` would see. The depth is not in it."""
        n, p = (np.asarray(self.g.walls[wall][k], float) for k in (0, 1))
        e = self.eye if eye is None else np.asarray(eye, float)
        h, (w, tall), f, (cx, cy) = float((p - e) @ n), self.g.size, self.g.focal, self.g.centre
        Y = np.zeros((3, 4))                                               # the spot on the wall behind X, times how far X lies along n
        Y[:, :3] = -(np.outer(e, n) + h * np.eye(3))
        Y[:, 3] = -Y[:, :3] @ e
        z = Y[2]
        return np.stack([2 / w * (f * Y[0] + cx * z) - z, z - 2 / tall * (f * Y[1] + cy * z), 0 * z, z])

    def nearness(self, wall, eye=None):
        """(4,): dot this with a place (and 1): 0 at the viewer .. 1 on the wall; more than 1 is behind it."""
        n, p = (np.asarray(self.g.walls[wall][k], float) for k in (0, 1))
        e = self.eye if eye is None else np.asarray(eye, float)
        return np.append(n, -float(n @ e)) / float((p - e) @ n)

    def pixel(self, X, eye=None):
        """Where the projector paints a place, 0..1 of its picture, y down."""
        e = self.eye if eye is None else np.asarray(eye, float)
        d = np.asarray(X, float) - e
        best, at = np.inf, None
        for n, p, _, _ in self.g.walls:
            if d @ n < -1e-9:
                t = ((p - e) @ n) / (d @ n)
                if 0 < t < best:
                    best, at = t, e + d * t
        if at is None or at[2] <= 1e-6:
            return 0.5, 0.5
        return (self.g.focal * at[0] / at[2] + self.g.centre[0]) / self.g.size[0], (self.g.focal * at[1] / at[2] + self.g.centre[1]) / self.g.size[1]


def pixels(space, X):
    """The same for many places at once: (n, 2)."""
    d = X - space.eye
    down = d @ space.normals.T
    t = np.where(down < -1e-9, space.deep / np.where(down < -1e-9, down, -1.0), np.inf)
    t = np.where(t > 0, t, np.inf).min(1)
    at = space.eye + d * np.where(np.isfinite(t), t, 1.0)[:, None]
    return (space.g.focal * at[:, :2] / np.maximum(at[:, 2:], 1e-3) + space.g.centre) / space.g.size


def readable(front, at, eye):
    """How many degrees a front is turned away from the viewer."""
    return math.degrees(math.acos(min(max(float(_unit(front) @ _unit(np.asarray(eye, float) - at)), -1.0), 1.0)))


def words(room):
    """One line for whoever steers the show (assistant, MCP): where the viewer is and which way the solid things face. "" while nothing solid is shown."""
    v = room.values
    if not room.on:
        return ""
    model, hands = int(round(v["room_shape"])) == 2 and bool(room.model) and int(round(v["room_kind"])) in (2, 6), int(round(v["room_hands"])) if int(round(v["room_kind"])) == 6 else 0
    play = room.play.words()
    if not model and not hands:
        return play
    out = ["viewer's place: " + ("the projector's" if v["room_seen"] < 0.05 else "%.2f right, %.2f above, %.2f in front of the projector" % tuple(v["room_seen"] * v[k] for k in ("room_vx", "room_vy", "room_vz")))]
    if model:
        way = "along the wall" if v["room_across"] > 0.6 else "at the viewer" if v["room_across"] < 0.2 else "aside"
        turn = "goes round, so its face is lost at times" if abs(v["room_turn"]) > 0.5 else "swings a little"
        out.append(f"3D shape {room.model} looks {way}, {turn}")
    if hands:
        out.append(("two hands reach" if hands > 1 else "one hand reaches") + (" at the viewer" if v["room_hand_turn"] < 0.3 else " along the wall"))
    return "; ".join(out + ([play] if play else []))
