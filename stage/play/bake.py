"""A scene of figures as a loop: the same engine and the same drawing, off screen, for Lean Mode, for other programs and for a library clip.

    for rgba in frames(ctx, scene, (1920, 1080), fps=60, bpm=120, bars=8, room=None, models_dir=None): ...       uint8 (h, w, 4), straight alpha, rows from the top

room: a stage.play.room.Room, or None: the made-up test room. The scene is played through twice; the second time is what you get. For that, all chance and all counting begins anew with
every loop, so the figures do the same each time round. What still swings freely (a breath, falling dust, a wing) goes over within the last beat, so that the last picture is the one that came just before the first.
`music`: a function of the beat that gives the signals; without one a steady kick on every beat and a drop at the start of the loop."""
import math

import numpy as np

from .draw import Drawer, Show
from .engine import Player

MOST_BARS = 32


def steady(bars):
    """A plain song: a kick on each beat, the bass away in the last bar and back with the loop's first beat."""
    long_ = 4.0 * bars

    def at(beat):
        b, p = beat % long_, beat % 1.0
        kick, away = math.exp(-7.0 * p), bars > 1 and b >= long_ - 4.0
        return dict(kick=0.0 if away else kick, snare=math.exp(-9.0 * p) if int(b) % 2 else 0.0, low=0.05 if away else 0.45 + 0.5 * kick, level=0.35 if away else 0.6)
    return at


class _Loop(Player):
    """A Player whose chance and counting begin anew every `long` beats."""

    def __init__(self, scene, long_):
        super().__init__(scene)
        self.long, self.round = long_, 0

    def frame(self, beat, dt, *a, **k):
        r = int(math.floor(beat / self.long + 1e-6))
        if r != self.round:
            self.round = r
            self.turns = dict.fromkeys(self.turns, 0)
            self.clock.count = dict.fromkeys(self.clock.count, 0)
            for o in self.ones.values():
                o.last = None
        self.clock.over = self.long                                    # "now and then" is drawn by the bar's number within the loop
        return super().frame(beat, dt, *a, **k)


def frames(ctx, scene, size, fps=60, bpm=120.0, bars=8, room=None, models_dir=None, music=None, space=None, first=0, last=None, things=None):
    """first, last: only the pictures first .. last - 1; those before are played but not drawn, so a long loop can be made in pieces (against one go they differ by 2 of 255 at most).
    things: draw the room's things too, as quiet shapes, or nobody sees what a figure hides behind; None: yes in the made-up room, no in a given one."""
    from ..mapping import blocks, facing
    from . import testroom
    from .room import find
    if not 1 <= bars <= MOST_BARS or int(bars) != bars:
        raise ValueError(f"a loop has 1 to {MOST_BARS} bars")
    things = room is None if things is None else things
    room = room or find(testroom.sset())
    behind = backdrop(room, size) if things else None
    space = space or facing.Space(blocks.flat(room.output))
    long_, music = 4.0 * bars, music or steady(bars)
    n = int(round(long_ * 60.0 / bpm * fps))                           # a whole number of pictures; the beat is stretched by less than half a picture for it
    over = max(1, int(round(60.0 / bpm * fps)))
    p, d = _Loop(scene, long_), Drawer(ctx, models_dir)
    keep = ctx.simple_framebuffer((4, 4))
    keep.use()
    models = {f["model"] for f in scene["figures"] if f.get("model")}

    def picture(f):
        tex = d.draw(Show(f.figures, f.marks, room, space, f.troupes), size)
        a = np.zeros((size[1], size[0], 4), np.uint8) if tex is None else np.frombuffer(tex.read(), np.uint8).reshape(size[1], size[0], 4)[::-1]
        return a if behind is None else _over(a, behind)
    try:
        for m in models:                                               # a loop never begins without its models
            import time
            end = time.monotonic() + 60
            while d.meshes.get(d.body, "model", m) is None and m not in d.meshes.errors and time.monotonic() < end:
                time.sleep(0.02)
            if m in d.meshes.errors:
                raise ValueError(f"the model {m} cannot be read: {d.meshes.errors[m]}")
        lead = []                                                      # what came just before the loop began: its end goes over into that
        last = n if last is None else min(last, n)
        for i in range(n + last):
            beat = i * long_ / n
            f = p.frame(beat, 1.0 / fps, music(beat), room, space=space)
            if n - over <= i < n and last > n - over:
                lead.append(picture(f).copy())
                continue
            elif i >= n + first:
                k = i - (2 * n - over)
                yield picture(f).copy() if k < 0 else _mix(picture(f), lead[k], (k + 1) / over)
                continue
            for t in f.troupes.values():                               # some bodies ease from picture to picture: they must not notice that nobody looks
                if hasattr(t, "picture"):
                    t.picture(space)
    finally:
        d.release()
        keep.release()


TINT = dict(leaf=(38, 140, 84), plant=(38, 140, 84), pot=(170, 92, 60), ledge=(140, 104, 66), cloth=(110, 74, 134))


def backdrop(room, size):
    """The things of a room as quiet shapes: a dark body and a thin line of light round it. uint8 (h, w, 4), straight alpha."""
    W, H = room.output
    x, y = (np.arange(size[0]) + 0.5) * W / size[0], (np.arange(size[1]) + 0.5) * H / size[1]
    at = np.ix_(np.minimum(y.astype(int), H - 1), np.minimum(x.astype(int), W - 1))
    label, dist = room.label[at], room.dist[at]
    out = np.zeros((size[1], size[0], 4), np.float32)
    for t in room.all:
        on = (label == t.n) & (dist < 0)
        if t.hides and on.any():
            line = np.exp(-(((dist[on] + 1.5) / (1.3 * W / 1280)) ** 2))[:, None]
            out[on] = np.concatenate([np.array(TINT.get(t.kind, (110, 110, 120)), np.float32) * (0.22 + 0.78 * line), np.full((on.sum(), 1), 255.0, np.float32)], 1)
    return out.astype(np.uint8)


def _over(a, b):
    """a over b, straight alpha."""
    a, b = a.astype(np.float32), b.astype(np.float32)
    k, m = a[..., 3:] / 255, b[..., 3:] / 255
    alpha = k + m * (1 - k)
    return np.concatenate([(a[..., :3] * k + b[..., :3] * m * (1 - k)) / np.maximum(alpha, 1e-4), alpha * 255], -1).round().clip(0, 255).astype(np.uint8)


def _mix(a, b, k):
    """From picture a to b, in light: straight alpha in and out."""
    a, b = a.astype(np.float32), b.astype(np.float32)
    alpha = a[..., 3:] * (1 - k) + b[..., 3:] * k
    rgb = (a[..., :3] * a[..., 3:] * (1 - k) + b[..., :3] * b[..., 3:] * k) / np.maximum(alpha, 1e-3)
    return np.concatenate([rgb, alpha], -1).round().clip(0, 255).astype(np.uint8)
