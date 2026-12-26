"""Hands that play, drawn picture by picture on a made-up room with everything at its brightest, and how much that flashes. For test_stage_calm_touches.py, and by hand:

    python tests/stage/flash_rig.py [seconds] [bpm ...]

swings: the rule of stage.bake.flashes: a quarter of the picture turns the same way by a tenth of full light within a fifth of a second; two are one flash. Also in every window a third of the picture wide and
high, where one bright patch cannot hide behind the rest."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage.bake.flashes import Meter  # noqa: E402
from stage.mapping import handplay as P, room as R, things as T, wall_looks as L  # noqa: E402

# every control that makes light or touches at its most, and the extra light for a dark cloth on every surface
BRIGHT = {**R.DEFAULTS, **L.values("mandala_hands"), "room_strength": 2.0, "room_lift": 1.0, "room_edge": 1.0, "room_width": 1.0, "room_music": 1.0, L.CLOTH: 4.0, L.REST: 4.0, "room_play": 1.0, "room_play_life": 1.0,
          **{f"room_play_{a}": 1.0 for a in P.ACTIONS}}


FULL, SMALL = (1920, 1080), (384, 216)      # the map is as large as a real one, for lines and rings are measured in its pixels; it is drawn small


def hall():
    """A large wall, a cloth beside it, a leaf and a pot."""
    from stage.mapping import outputs as O, surfaces as S
    st = O.MappingStore(None, program_size=FULL)
    st.attach_output(None, FULL)
    rows = [("Wall", "wall", 0, 0, 960, 1080), ("Cloth", "cloth", 984, 32, 1896, 1026), ("Pot", "object", 120, 810, 288, 1026), ("Leaf", "object", 360, 648, 600, 734)]
    st.command(dict(cmd="surf", op="replace", surfaces=[dict(S.new_surface(k + 1, FULL), name=n, role=r, corners=[[a, b], [c, b], [c, d], [a, d]]) for k, (n, r, a, b, c, d) in enumerate(rows)]))
    return st

WORST = {L.REST: 1.0, "room_width": 0.9, "room_music": 0.3}      # with the extra light on everything the picture is so full of light that nothing can swing any more: this shows more


class Rig:
    def __init__(self, ctx, st, size, seed=5, **more):
        from stage.mapping.output_pass import MappingOutput
        self.st, self.r, self.size, self.values = st, st.room, size, {**BRIGHT, **more}
        self.r.things = T.Finder(threaded=False)
        self.r.things.want(st.output().set)
        self.r.play.threaded, self.r.play.rng = False, np.random.default_rng(seed)
        self.out = MappingOutput(ctx, st, program_size=size)
        self.fbo, self.beat = ctx.simple_framebuffer(size), 0.0
        end = time.monotonic() + 60
        while time.monotonic() < end:                                     # the shapes are worked out beside the show
            self.step(120.0, 0.0)
            if self.picture().max() > 60:
                break
            time.sleep(0.02)

    def render(self, plan, target, dt=None):
        target.use()
        target.clear(0.0, 0.0, 0.0, 1.0)

    def step(self, bpm, dt=1 / 60):
        self.beat += bpm / 60 * dt
        b = self.beat % 1.0
        kick = max(1.0 - 4.0 * b, 0.0)
        self.r.frame(self.values, dt, sig=dict(beat=self.beat, bpm=bpm, beats_per_bar=4, phrase_beats=16, level=0.35 + 0.5 * kick, low=kick, bass=kick, mid=0.5, high=max(1.0 - 6.0 * ((b + 0.5) % 1.0), 0.0)), loud=0.35 + 0.5 * kick)
        self.out.render(self, dict(master=1.0), self.fbo, *self.size, 0.0)
        self.r.after()

    def picture(self):
        return np.frombuffer(self.fbo.read(components=3, alignment=1), np.uint8).reshape(self.size[1], self.size[0], 3)[::-1]


def windows(pictures, fps=60):
    """(most swings in a second in the whole picture, the same in the worst third, where that is)."""
    b = np.array(pictures)
    whole = Meter._swings(b, fps, False)[0]
    h, w = b.shape[1:]
    worst = max((Meter._swings(b[:, y:y + h // 3, x:x + w // 3], fps, False)[0], x, y) for y in range(0, h - h // 3 + 1, h // 6) for x in range(0, w - w // 3 + 1, w // 6))
    return whole, worst[0], worst[1:]


def measure(rig, seconds, bpm):
    """dict of what the pictures of so many seconds do; `log`: what was touched, each with its answer."""
    m, log, seen = Meter(), [], set()
    for k in range(int(seconds * 60)):
        rig.step(bpm)
        m.add(rig.picture())
        for key, a in rig.r.touches.each.items():
            if key not in seen:
                seen.add(key)
                log.append((round(k / 60, 2), a.touch.how, a.code, a.thing.kind if a.thing is not None else "", round(a.thing.area, 3) if a.thing is not None else 0.0))
    whole, third, where = windows(m.fine)
    strict = m.result(60, loops=False)
    return dict(whole=whole, third=third, where=where, strict=strict, light=float(np.mean(m.fine)), log=log, fine=np.array(m.fine))


if __name__ == "__main__":
    import moderngl
    from collections import Counter
    ctx = moderngl.create_standalone_context(require=330)
    for bpm in [float(b) for b in sys.argv[2:]] or [120.0, 174.0]:
        for name, more in (("the look alone", dict(room_play=0.0)), ("hands play", {})):
            r = measure(Rig(ctx, hall(), SMALL, **WORST, **more), float(sys.argv[1]) if len(sys.argv) > 1 else 60.0, bpm)
            print(f"{bpm:g} bpm, {name}: whole {r['whole']}, worst third {r['third']} at {r['where']}, mean light {r['light']:.2f}, stage.bake.flashes: {r['strict']}", flush=True)
            print("    ", Counter((h, c, k) for _, h, c, k, _ in r["log"]).most_common(9), flush=True)
