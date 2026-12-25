"""Would a person believe this hand? Hand play in five made-up rooms, watched frame by frame from outside: only the drawn bones and matrices are looked at, not what hand play thinks it does.

    python tests/stage/anatomy.py [minutes a room] [first letters of a room]       the share of frames beyond any limit, room by room"""
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
from stage.mapping import blocks as B, facing as F, hands as H, outputs as O, surfaces as S, things as T  # noqa: E402
from stage.play import testroom  # noqa: E402

SIZE = (960, 540)
BEND, SIDE = 50.0, 16.0                              # degrees: the wrist, up and down and sideways
TWIST = 25.0                                         # degrees: the forearm's back away from where it looks when it lies on the wall at rest
WRIST, TIP = 5.5, 9.5                                # hand lengths a second: a person's hand is 19 cm, so 1 and 1.8 metres
WRIST_A, TIP_A = 45.0, 160.0                         # hand lengths a second squared: 8.5 and 30 m/s2, a tapping finger
ROOT_MOVE = 0.4                                      # cm from frame to frame: where the arm comes out of the wall


def _walls(rows):
    """blocks.Geometry from (normal, place) in the projector's world; the first is the main wall."""
    out = []
    for n, at in rows:
        n = np.array(n, float) / np.linalg.norm(n)
        up = np.array([0.0, -1.0, 0.0]) if abs(n[1]) < 0.7 else np.array([0.0, 0.0, -1.0])
        up = up - (up @ n) * n
        up /= np.linalg.norm(up)
        out.append((n, np.array(at, float), -np.cross(n, up), up))
    w, h = SIZE
    g = B.Geometry(tuple(out), 0.80 * w, (w / 2, 0.75 * h), SIZE, np.diag([1.0, -1.0, -1.0]), np.zeros(3), True)
    x, y = np.meshgrid(np.linspace(0.04, 0.96, 13) * w, np.linspace(0.04, 0.96, 9) * h)
    X, _ = B.on_walls(g, np.stack([x.ravel(), y.ravel()], 1))
    return g._replace(middle=np.median(X[np.isfinite(X).all(1)], axis=0))


def _surfaces(rows):
    out = []
    for k, (name, role, ring) in enumerate(rows):
        ring = [[x * SIZE[0], y * SIZE[1]] for x, y in ring]
        xs, ys = [p[0] for p in ring], [p[1] for p in ring]
        s = dict(id=k + 1, name=name, order=k, role=role, corners=[[min(xs), min(ys)], [max(xs), min(ys)], [max(xs), max(ys)], [min(xs), max(ys)]])
        out.append(dict(s, cut=dict(rings=[ring])) if len(ring) != 4 or role not in ("wall", "ceiling") else s)
    return out


def _leaf(x, y, long_, wide, deg):
    a, k = math.radians(deg), SIZE[0] / SIZE[1]
    t = np.linspace(0, 1, 15)
    side = 0.5 * wide * np.sin(math.pi * t) ** 0.8
    p = np.concatenate([np.stack([t * long_, side], 1), np.stack([t[::-1] * long_, -side[::-1]], 1)[1:-1]])
    return [[x + u * math.cos(a) + v * math.sin(a), y - (u * math.sin(a) - v * math.cos(a)) * k] for u, v in p.tolist()]


_LOW = [_leaf(0.40, 0.98, 0.17, 0.05, d) for d in (150, 118, 90, 62, 30)]
ROOMS = dict(
    side=(_walls([((-0.30, 0.05, -0.95), (0.35, -0.55, 1.05)), ((0.95, 0.03, -0.30), (-0.42, -0.5, 0.85)), ((0.0, 1.0, 0.05), (0.1, -0.98, 1.0))]),      # a narrow wall at the left, a cloth at the right, plants low in the middle
          _surfaces([("Side wall", "wall", [[0, 0], [0.13, 0], [0.13, 1], [0, 1]]), ("Wall", "wall", [[0.13, 0.10], [1, 0.02], [1, 1], [0.13, 1]]),
                     ("Cloth", "cloth", [[0.68, 0.16], [0.80, 0.18], [0.97, 0.15], [0.98, 0.62], [0.96, 0.93], [0.82, 0.95], [0.69, 0.92]])] + [(f"Leaf {i + 1}", "object", r) for i, r in enumerate(_LOW)]), {}),
    corner=(_walls([((-0.45, 0.0, -0.89), (0.30, 0.0, 1.0)), ((0.70, 0.0, -0.71), (-0.35, 0.0, 1.0))]), testroom.surfaces(SIZE), {}),
    flat=(B.flat(SIZE), testroom.surfaces(SIZE), {}),
    aside=(B.flat(SIZE), testroom.surfaces(SIZE), dict(room_seen=1.0, room_vx=0.55, room_vy=0.2, room_vz=-0.3)),
    bare=(B.flat(SIZE), _surfaces([("Wall", "wall", [[0, 0], [1, 0], [1, 1], [0, 1]])]), dict(room_hand_big=0.8)))


class Play:
    """Hand play in one room, without a window."""

    def __init__(self, name, seed=5, fps=30, bpm=112.0, room=None, **v):
        g, rows, more = room or ROOMS[name]
        size = tuple(g.size)
        st = O.MappingStore(None, program_size=size)
        st.attach_output(None, size)
        st.command(dict(cmd="surf", op="replace", surfaces=[dict(S.new_surface(s["id"], size), **s) for s in rows]))
        self.st, self.r, self.size, self.fps, self.bpm, self.beat = st, st.room, size, fps, bpm, 0.0
        self.g, self.r.geometry = g, lambda size: g
        self.r.things = T.Finder(threaded=False)
        self.r.things.want(st.output().set)
        self.r.play.threaded, self.r.play.rng = False, np.random.default_rng(seed)
        self.v = dict(dict(room_on=1.0, room_kind=6.0, room_play=1.0, room_play_life=1.0, room_act=0.0), **more, **v)
        self.bodies, self.space = [], None

    def step(self):
        self.beat += self.bpm / 60 / self.fps
        self.r.frame(self.v, 1 / self.fps, sig=dict(beat=self.beat, bpm=self.bpm, beats_per_bar=4, phrase_beats=16, level=0.4))
        self.space = self.r.space(self.size)
        self.bodies = self.r.sweeps.hands.bodies(self.space)
        return self


class Watch:
    """Looks at the drawn hands of each frame and says what no person could do."""

    def __init__(self, dt):
        self.dt, self.was, self.found, self.frames, self.seen, self.worst = dt, {}, Counter(), 0, 0, {}

    def _most(self, name, value):
        self.worst[name] = max(self.worst.get(name, 0.0), float(value))

    def look(self, bodies, space, lit=None):
        bad, lines = set(), []
        for i, (b, m) in enumerate(bodies):
            k = float(np.linalg.norm(m[:3, 1]))
            P = ((b[H._KB] @ H._KP[:, :, None])[:, :, 0] @ m.T)[:, :3]
            over = (P @ space.normals.T - space.off).min(1) / k         # cm out of the wall
            if over.max() < 0.3:                                       # wholly inside: nobody sees it
                self.was.pop(i, None)
                continue
            d, wrist = m[:3, 1] / k, m[:3, 3]
            hand = b[0][:3, 1]
            bend, side = abs(math.degrees(math.atan2(hand[2], math.hypot(hand[0], hand[1])))), abs(math.degrees(math.atan2(hand[0], hand[1])))
            far, wall, _ = H._back(space, wrist, d)
            self._most("wrist", bend), self._most("sideways", side)
            bad |= {"wrist"} if bend > BEND + 0.01 else set()
            bad |= {"sideways"} if side > SIDE + 0.01 else set()
            at = None
            if wall >= 0:
                n, at = space.normals[wall], wrist - d * far
                rest = n - (n @ d) * d
                if np.linalg.norm(rest) > 0.2:
                    twist = math.degrees(math.acos(np.clip(float(m[:3, 2] / k @ rest / np.linalg.norm(rest)), -1, 1)))
                    self._most("twist", twist)
                    bad |= {"twist"} if twist > TWIST else set()
            out = over > 0.3
            px = F.pixels(space, P[out])
            r = (H._KR[out] * k * space.g.focal / np.maximum(P[out][:, 2], 0.05))[:, None] / np.array(space.g.size, float)
            gone = float(np.maximum(r - px, px + r - 1.0).max())
            self._most("cut off", gone)
            bad |= {"cut off"} if gone > 0.002 else set()
            if lit is not None:                                        # beside the mapped surfaces nothing is shown
                h, w = lit.shape
                q = np.clip((px * (w, h)).astype(int), 0, (w - 1, h - 1))
                bad |= {"beside the walls"} if not lit[q[:, 1], q[:, 0]].all() else set()
            tips = P[[0, 5, 9, 13, 17]] / (k * H.LONG)
            now = dict(wrist=wrist / (k * H.LONG), tips=tips, at=at, wall=wall)
            was = self.was.get(i)
            if was is not None:
                now["v"], now["w"] = (now["wrist"] - was["wrist"]) / self.dt, (tips - was["tips"]) / self.dt
                fast, quick = float(np.linalg.norm(now["v"])), float(np.linalg.norm(now["w"], axis=1).max())
                self._most("wrist speed", fast), self._most("finger speed", quick)
                bad |= {"too fast"} if fast > WRIST or quick > TIP else set()
                if "v" in was:
                    a, c = float(np.linalg.norm(now["v"] - was["v"])) / self.dt, float(np.linalg.norm(now["w"] - was["w"], axis=1).max()) / self.dt
                    self._most("wrist jerk", a), self._most("finger jerk", c)
                    bad |= {"jerk"} if a > WRIST_A or c > TIP_A else set()
                if at is not None and was["at"] is not None and far > 0:
                    moved = float(np.linalg.norm(at - was["at"])) / k
                    self._most("root", moved)
                    bad |= {"root"} if moved > ROOT_MOVE or wall != was["wall"] else set()
            self.was[i] = now
            mid = (m @ (b[0] @ np.array([0.0, 9.0, 0.0, 1.0])))[:3]
            lines.append(F.pixels(space, np.array([at if at is not None else wrist, wrist, mid, P[9]])) * (1.0, space.g.size[1] / space.g.size[0]))
        if len(lines) == 2:
            from stage.mapping.arm import apart
            bad |= {"crossed"} if apart(*lines) < 0.03 else set()
        self.frames += 1
        self.seen += bool(lines)
        self.found.update(bad)
        self.found["any"] += bool(bad)
        return bad


def run(name, seconds, seed=5, each=None, **v):
    p, w = Play(name, seed, **v), Watch(1 / 30)
    acts, before = Counter(), None
    for _ in range(int(seconds * 30)):
        p.step()
        bad = w.look(p.bodies, p.space, p.r.things.now.lit)
        new = p.r.play.log[-1] if p.r.play.log else None
        if new != before:
            acts[new[1]] += 1
            before = new
        if each is not None:
            each(p, bad)
    return p, w, acts


if __name__ == "__main__":
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    for name in ROOMS:
        if len(sys.argv) > 2 and not name.startswith(sys.argv[2]):
            continue
        p, w, acts = run(name, 60 * minutes)
        print(f"{name:7s} frames {w.frames}, with a hand {w.seen}, beyond a limit {w.found['any']}", {k: v for k, v in w.found.items() if k != "any" and v}, "| most", {k: round(v, 2) for k, v in w.worst.items()}, "| touches", dict(acts), p.r.play.error, flush=True)
