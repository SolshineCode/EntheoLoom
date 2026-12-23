"""Makes the small moving pictures of the Figures tab (stage/panel/figures/*.webp) with the program's own engine and drawing, in the made-up room.

    python tools/figure_previews.py [name ...]        figure_<kind>, act_<name>, ready_<name>; without a name: all

Run it after a figure, an act or a ready-made scene was added or changed. Needs a graphics card, Pillow and OpenCV."""
import copy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PIL import Image  # noqa: E402

from stage.mapping import blocks, facing  # noqa: E402
from stage.play.room import find  # noqa: E402
from stage.play import acts, figures, scene as Sc, testroom  # noqa: E402
from stage.play.draw import Drawer, Show  # noqa: E402
from stage.play.engine import Player  # noqa: E402

OUT = ROOT / "stage" / "panel" / "figures"
DIM = dict(leaf=(23, 53, 42), plant=(23, 53, 42), pot=(70, 41, 31), ledge=(51, 41, 31))
FPS, SIZE = 12, (1280, 800)


class Maker:
    def __init__(self):
        import moderngl
        self.ctx = moderngl.create_standalone_context()
        self.d = Drawer(self.ctx)
        self.things = find(testroom.sset())
        self.bare = find(testroom.sset(only=("none",)))
        self.space = facing.Space(blocks.flat(testroom.SIZE))
        self.back = np.full((800, 1280, 3), (24, 27, 33), float)
        for t in self.things.items:
            self.back[(self.things.label == t.n) & (self.things.dist < 0)] = DIM.get(t.kind, (40, 40, 40))

    def picture(self, f, room=True):
        tex = self.d.draw(Show(f.figures, f.marks, self.things if room else self.bare, self.space, f.troupes), SIZE)
        back = self.back if room else np.full_like(self.back, 9)
        if tex is None:
            return back
        a = np.frombuffer(tex.read(), np.uint8).reshape(800, 1280, 4)[::-1].astype(float)
        return np.clip(back + a[..., :3] * a[..., 3:] / 255, 0, 255)

    def film(self, name, scene, beats, size, box=None, room=True, skip=0.0):
        """box: how much of the picture's width is shown, round where the figure goes; None: all."""
        p, frames, at, every = Player(Sc.clean(scene)), [], [], 60 // FPS
        for i in range(int((beats + skip) * 30)):
            f = p.frame(i / 30, 1 / 60, {}, self.things if room else self.bare, space=self.space)
            if i / 30 >= skip and i % every == 0:
                frames.append(self.picture(f, room))
                at += [(0.3 if box > 0.8 else 0.0, 0.05) if figures.ALL[d.kind].can else (d.at.x, d.at.y) for d in f.figures if box and d.at.shown > 0.3 and i / 30 > 0.3 * beats]
        x0, y0, w, h = 0, 0, 1280, 800
        if box:
            w = int(1280 * box)
            h = int(w * size[1] / size[0])
            xy = np.array(at or [(0, 0)])
            mx, my = (xy.max(0) + xy.min(0)) / 2
            x0, y0 = int(np.clip((mx + 1) * 640 - w / 2, 0, 1280 - w)), int(np.clip(400 - my * 640 - h / 2, 0, max(800 - h, 0)))
        pics = [Image.fromarray(f[y0:y0 + h, x0:x0 + w].astype(np.uint8)).resize(size, Image.LANCZOS) for f in frames]
        empty = (self.back if room else np.full_like(self.back, 9))[y0:y0 + h, x0:x0 + w]
        seen = [float(np.abs(f[y0:y0 + h, x0:x0 + w] - empty).mean()) if 0.25 <= i / len(frames) <= 0.8 else 0.0 for i, f in enumerate(frames)]
        k = next((i for i, v in enumerate(seen) if v >= 0.9 * max(seen)), 0)        # where the figure is seen well
        pics = pics[k:] + pics[:k]                                     # the first picture is what one sees until it moves
        OUT.mkdir(exist_ok=True)
        path = OUT / f"{name}.webp"
        pics[0].save(path, save_all=True, append_images=pics[1:], duration=1000 // FPS, loop=0, quality=55, method=6)
        print(f"{name}: {len(pics)} pictures, {path.stat().st_size // 1024} KB")


def star():
    """Stands for "any 3D model" in the gallery."""
    from stage.play.figures.wisp import ball
    g = (1 + 5 ** 0.5) / 2
    out = [ball((0, 0, 0), 0.5, 0, 0.1, 4, 6)]
    for a, b, c in ((0, 1, g), (0, -1, g), (1, g, 0), (-1, g, 0), (g, 0, 1), (g, 0, -1)):
        for s in (1, -1):
            v = np.array([a, b, c]) * s / 1.9
            out.append(ball(v * 0.62, 0.2, 0, 0.1, 3, 5))
    return np.concatenate(out)


def main(names):
    m = Maker()
    figures.ALL["star"] = figures.ALL["wisp"]._replace(kind="star", mesh=star, looks=("solid",), hue=0.62)
    todo = dict(figure_model=(dict(figures=[dict(kind="star", size=2)], rules=[dict(act="look", when=dict(on="start"), beats=5)]), 6, (144, 108), 0.34, False))
    for k, f in figures.ALL.items():
        if (f.mesh is not None or f.painter is not None) and k != "star":
            hand = bool(f.can)
            todo["figure_" + k] = (dict(figures=[dict(kind=k, size=1 if hand else min(0.17 / f.big, 4))], rules=[dict(act="wave" if hand else "look", when=dict(on="beats", every=6) if hand else dict(on="start"), beats=5)]),
                                   6, (144, 108), dict(hand=0.62, hands=0.95).get(k, 0.34), False)
    for k, a in acts.ALL.items():
        kind = a.only[0] if a.only else "fairy"
        if a.target:
            like = next((x for x in a.likes if x in ("leaf", "plant", "ledge", "pot", "wall")), "leaf")
            to = dict(kind=like, name="Leaf 2") if like == "leaf" else dict(kind=like, pick="largest")
            hand = bool(figures.ALL[kind].can)
            todo["act_" + k] = (dict(figures=[dict(kind=kind, size=1 if hand else 1.3, **({} if hand else dict(home=dict(kind=like, name="Leaf 1"))))], rules=[dict(act=k, to=dict(to, name="Leaf 7") if hand and like == "leaf" else to, when=dict(on="start"),
                                                                                                                                                                       beats=min(a.beats, 6))]), min(a.beats, 6), (144, 108), 0.85 if hand else 0.46, True)
    for k, s in Sc.READY.items():
        todo["ready_" + k] = (copy.deepcopy(s), 8, (168, 105), None, True)
    for n, (scene, beats, size, box, room) in todo.items():
        if not names or n in names:
            m.film(n, scene, beats, size, box, room)


if __name__ == "__main__":
    main(sys.argv[1:])
