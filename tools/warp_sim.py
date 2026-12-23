"""Curved mapping without a projector: pictures of every starting shape, a morph video, and a simulated pillar.

    python tools/warp_sim.py OUTDIR --clip LOOP.mov [--no-video | --tools]

The pictures go through Stage's own mapping store (the `surf` commands) and output pass. The simulation then acts as the
room: a pillar, a projector in front of it and a viewer standing somewhere else, all with known positions. It works out
where the grid points must go for the viewer to see a straight picture, sends them as `warp_points`, projects the result
onto the pillar and draws what the viewer sees. `errors` says how far off that is, in the viewer's pixels.

A simulated pillar is perfectly round, white and exactly where the numbers say. Nothing here has been seen on a real one.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from stage.mapping import outputs as O  # noqa: E402
from stage.mapping import warp as W  # noqa: E402

OUTPUT = (1280, 800)
PROGRAM = (1280, 720)
VIEW = (960, 720)


# ---------------------------------------------------------------------------------------------- the room

class Pinhole:
    """A projector or an eye: `f` pixels of focal length, picture size, position and the point it looks at (metres, y down)."""

    def __init__(self, f, size, at, look):
        self.f, self.size, self.at = float(f), size, np.array(at, float)
        z = np.array(look, float) - self.at
        z /= np.linalg.norm(z)
        x = np.cross((0.0, 1.0, 0.0), z)
        x /= np.linalg.norm(x)
        self.R = np.stack([x, np.cross(z, x), z])

    def project(self, p):
        q = (np.asarray(p, float) - self.at) @ self.R.T
        return q[..., :2] / q[..., 2:] * self.f + np.array(self.size) / 2.0

    def rays(self, px):
        d = np.concatenate([(np.asarray(px, float) - np.array(self.size) / 2.0) / self.f, np.ones(np.shape(px)[:-1] + (1,))], axis=-1) @ self.R
        return d / np.linalg.norm(d, axis=-1, keepdims=True)


class Pillar:
    """An upright cylinder round the y axis."""

    def __init__(self, radius=0.5):
        self.r = radius

    def hit(self, at, d):
        """Nearest hit of rays from `at` along `d`: points (nan where they miss)."""
        a = d[..., 0] ** 2 + d[..., 2] ** 2
        b = at[0] * d[..., 0] + at[2] * d[..., 2]
        disc = b * b - a * (at[0] ** 2 + at[2] ** 2 - self.r ** 2)
        with np.errstate(invalid="ignore"):
            t = (-b - np.sqrt(disc)) / a
        t = np.where(t > 0, t, np.nan)
        return at + t[..., None] * d

    def facing(self, p, at):
        """Cosine between the surface's normal and the way to `at`: the light it gets, and whether it is seen at all."""
        n = p * np.array([1.0, 0.0, 1.0]) / self.r
        v = at - p
        return (n * v).sum(-1) / np.linalg.norm(v, axis=-1)


class Room:
    """Projector low and to one side, viewer on the other side and higher; the picture is a rectangle as the viewer sees it."""

    def __init__(self):
        self.pillar = Pillar(0.5)
        self.proj = Pinhole(1.3 * OUTPUT[0], OUTPUT, (0.45, 0.55, -2.0), (0.0, 0.0, -0.4))
        self.eye = Pinhole(1.45 * VIEW[0], VIEW, (-0.5, -0.45, -2.7), (0.0, 0.0, 0.0))
        self.rect = (310.0, 220.0, 690.0, 500.0)                  # the wanted picture in the viewer's pixels: x0, y0, x1, y1

    def want(self, s, t):
        """Where the viewer should see picture place (s, t)."""
        x0, y0, x1, y1 = self.rect
        return np.stack([x0 + (x1 - x0) * np.asarray(s, float), y0 + (y1 - y0) * np.asarray(t, float)], axis=-1)

    def to_projector(self, eye_px):
        """Projector pixel that lights the spot a viewer's pixel looks at. ValueError where the projector sees none."""
        p = self.pillar.hit(self.eye.at, self.eye.rays(eye_px))
        if not (self.pillar.facing(p, self.proj.at) > 0.1).all():
            raise ValueError("the projector does not light that side of the pillar")
        return self.proj.project(p)

    def seen(self, proj_px):
        """Viewer's pixel of the spot a projector pixel lights."""
        return self.eye.project(self.pillar.hit(self.proj.at, self.proj.rays(proj_px)))

    def view(self, picture, ambient=0.10):
        """What the viewer sees when the projector shows `picture` (rows from the top, 0..1)."""
        x, y = np.meshgrid(np.arange(VIEW[0]) + 0.5, np.arange(VIEW[1]) + 0.5)
        p = self.pillar.hit(self.eye.at, self.eye.rays(np.stack([x, y], axis=-1)))
        on = np.isfinite(p[..., 0]) & (np.abs(p[..., 1]) < 0.75)
        out = np.full((VIEW[1], VIEW[0], 3), 0.03)
        q, light = self.proj.project(p[on]), self.pillar.facing(p[on], self.proj.at)
        eye = np.clip(self.pillar.facing(p[on], self.eye.at), 0, 1)
        lit = sample(picture, q) * (np.clip(light, 0, 1) / 0.98)[:, None]
        out[on] = np.clip(ambient * (0.4 + 0.6 * eye)[:, None] + 0.9 * lit, 0, 1)
        return out


def sample(img, p):
    """Bilinear, black outside. `p` in pixels, centres at .5."""
    h, w = img.shape[:2]
    x, y = np.nan_to_num(p[:, 0] - 0.5, nan=-9.0), np.nan_to_num(p[:, 1] - 0.5, nan=-9.0)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    ok = (x0 >= 0) & (y0 >= 0) & (x0 < w - 1) & (y0 < h - 1)
    x0, y0 = np.where(ok, x0, 0), np.where(ok, y0, 0)
    v = ((img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx) * (1 - fy) + (img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx) * fy)
    return np.where(ok[:, None], v, 0.0)


# ---------------------------------------------------------------------------------------------- mapping it

def store():
    st = O.MappingStore(None, program_size=PROGRAM)
    st.attach_output(None, OUTPUT)
    surf(st, "add")
    return st


def surf(st, op, **kw):
    return st.command(dict(kw, cmd="surf", op=op))


def fit(room, st, cols, rows, curve="smooth"):
    """Every grid point where it must be for the viewer to see the picture straight. One command, as an agent would."""
    surf(st, "warp", id=1, mode="grid", cols=cols, rows=rows, curve=curve)
    pts = []
    for j in range(rows + 1):
        for i in range(cols + 1):
            x, y = room.to_projector(room.want(i / cols, j / rows))
            pts.append([i, j, float(x), float(y)])
    surf(st, "warp_points", id=1, pts=pts)


def pin(room, st):
    surf(st, "corners", id=1, pts=[[float(v) for v in room.to_projector(room.want(*c))] for c in W.UNIT])


def errors(room, s, n=41):
    """How far from where it should be the viewer sees each place of the picture, in the viewer's pixels: (median, worst)."""
    t = np.linspace(0, 1, n)
    H = np.array(W.to_px_matrix(s))
    P = W.surface_at(s["warp"], t, t) if W.active(s) else np.stack(np.meshgrid(t, t), axis=-1)
    q = np.concatenate([P, np.ones((n, n, 1))], axis=-1) @ H.T
    off = np.linalg.norm(room.seen(q[..., :2] / q[..., 2:]) - room.want(*np.meshgrid(t, t)), axis=-1)
    return float(np.median(off)), float(off.max())


def best_shape(room, st, kind="column"):
    """What a person with the shape's one slider could reach: the amount with the smallest median error."""
    tried = []
    for a in np.linspace(-1, 1, 41):
        surf(st, "warp_shape", id=1, shape=kind, amount=float(a))
        tried.append((errors(room, st.output().set.get(1))[0], float(a)))
    e, a = min(tried)
    surf(st, "warp_shape", id=1, shape=kind, amount=a)
    return a, e


# ---------------------------------------------------------------------------------------------- pictures

def read_clip(path, size, count=None):
    """The clip's pictures at `size` (all of them, or the first `count`), and how many it has a second."""
    from loopkit.ingest_media import iter_frames, probe
    from stage.recorder import find_ffmpeg
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise SystemExit("ffmpeg was not found")
    info = probe(path, ffmpeg)
    return [f.copy() for f in iter_frames(path, ffmpeg, size, count=count, info=info)], float(info.fps)


class Output:
    """Stage's own output pass over a picture we hand it."""

    def __init__(self):
        import moderngl
        from stage.mapping.output_pass import OutputView
        self.ctx = moderngl.create_standalone_context(require=330)
        self.tex = self.ctx.texture(PROGRAM, 3, alignment=1)
        self.tex.repeat_x = self.tex.repeat_y = False
        self.win = self.ctx.framebuffer([self.ctx.texture(OUTPUT, 4)])
        self.view_of, self.views = OutputView, {}

    def draw(self, st, rgb, frames=1):
        self.tex.write(np.ascontiguousarray(rgb[::-1]).tobytes())
        v = self.views.get(id(st))
        if v is None:
            v = self.views[id(st)] = self.view_of(self.ctx, st, self.tex, PROGRAM)
        for _ in range(frames):
            assert v.draw(self.win, *OUTPUT, 1 / 60) == "mapped"
        a = np.frombuffer(self.win.read(components=3, alignment=1), np.uint8)
        return a.reshape(OUTPUT[1], OUTPUT[0], 3)[::-1]


def sheet(cells, columns, path, width=480):
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(18)
    cells = [(t, Image.fromarray(np.ascontiguousarray(a if a.dtype == np.uint8 else (a * 255).astype(np.uint8)))) for t, a in cells]
    cells = [(t, a.resize((width, round(a.height * width / a.width)), Image.LANCZOS)) for t, a in cells]
    hh = max(a.height for _, a in cells) + 34
    img = Image.new("RGB", (columns * (width + 8) + 8, -(-len(cells) // columns) * hh + 8), (20, 20, 24))
    d = ImageDraw.Draw(img)
    for k, (t, a) in enumerate(cells):
        x, y = 8 + (k % columns) * (width + 8), 8 + (k // columns) * hh
        d.text((x + 2, y + 2), t, fill=(235, 235, 235), font=font)
        img.paste(a, (x, y + 26))
    img.save(path, quality=92)


def test_card():
    """Straight lines, squares and a circle: what bends is easy to see."""
    from PIL import Image, ImageDraw
    w, h = PROGRAM
    img = Image.new("RGB", PROGRAM, (16, 24, 40))
    d = ImageDraw.Draw(img)
    for k in range(17):
        d.line((k * w / 16, 0, k * w / 16, h), fill=(210, 210, 210), width=4)
    for k in range(10):
        d.line((0, k * h / 9, w, k * h / 9), fill=(210, 210, 210), width=4)
    d.ellipse((w / 2 - 280, h / 2 - 280, w / 2 + 280, h / 2 + 280), outline=(40, 220, 255), width=7)
    d.rectangle((3, 3, w - 4, h - 4), outline=(255, 200, 30), width=9)
    return np.array(img)


SHOWN = [("flat", 0.0), ("column", 0.9), ("dome", 0.9), ("arch", 0.9), ("wave", 0.9)]
CORNERS = [[190, 210], [1090, 210], [1090, 690], [190, 690]]


def stills(out, gl, clip):
    cells, grids = [], []
    for kind, amount in SHOWN:
        for aid, row in ((False, cells), (True, grids)):
            st = store()
            surf(st, "corners", id=1, pts=CORNERS)
            surf(st, "warp_shape", id=1, shape=kind, amount=amount)
            if aid:
                surf(st, "grid", on=True)
            row.append((f"{kind}{', test grid' if aid else ''}", gl.draw(st, clip, 60 if aid else 1).copy()))
    sheet(cells + grids, len(SHOWN), out / "shapes.jpg")
    for name, img in cells + grids:
        sheet([(name, img)], 1, out / ("still_" + name.replace(", ", "_").replace(" ", "_") + ".jpg"), 1280)


def pillar(out, gl, clip):
    room = Room()
    card, cells, said = test_card(), [], []

    def add(label, st):
        e = errors(room, st.output().set.get(1))
        said.append(f"{label}: median {e[0]:.2f} px, worst {e[1]:.2f} px (viewer's picture {VIEW[0]} x {VIEW[1]}, the mapped part 380 x 280)")
        cells.append((f"{label}: off by {e[0]:.1f} px, worst {e[1]:.1f}", st))
    flat = store()
    pin(room, flat)
    add("four corners", flat)
    slider = store()
    pin(room, slider)
    a, _ = best_shape(room, slider)
    add(f"Column shape at {a:.2f}", slider)
    for n in (4, 8, 16):
        st = store()
        fit(room, st, n, n)
        add(f"{n} x {n} grid", st)
    big = [c for c in cells if not c[0].startswith("16")]
    rows = []
    for pic in (card, clip):
        projected = [(t, gl.draw(st, pic).copy()) for t, st in big]
        rows += [("viewer: " + t, room.view(p / 255.0)) for t, p in projected]
        if pic is card:
            rows += [("the projector's picture", p) for _, p in projected]
    sheet(rows, len(big), out / "pillar_simulation.jpg", 560)
    (out / "pillar_errors.txt").write_text("\n".join(said) + "\n", "utf-8")
    print("\n".join(said))


def writer(path):
    """A process that turns raw OUTPUT-sized frames into a 60 fps mp4."""
    from stage.recorder import find_ffmpeg
    ffmpeg = find_ffmpeg()
    ffmpeg = ffmpeg if isinstance(ffmpeg, (str, Path)) else ffmpeg[0] if isinstance(ffmpeg, tuple) else ffmpeg.path
    return subprocess.Popen([str(ffmpeg), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{OUTPUT[0]}x{OUTPUT[1]}", "-r", "60", "-i", "-",
                             "-c:v", "libx264", "-preset", "slow", "-b:v", "2600k", "-maxrate", "4000k", "-bufsize", "6000k", "-pix_fmt", "yuv420p",
                             "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)


def between(frames, c):
    """The clip's picture at frame number c, the two neighbours mixed."""
    a, b, m = frames[int(c) % len(frames)], frames[(int(c) + 1) % len(frames)], c % 1.0
    return a if m < 1e-6 else (a * (1 - m) + b * m).astype(np.uint8)


def tools(out, gl, frames, fps, each=3.4):
    """The Curve tools one after another on one surface: what each command does to the picture."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(26)
    turn = lambda x, n=1.0: float(np.sin(2 * np.pi * n * x))              # noqa: E731  there and back
    P = W.point_px

    def ready(*ops):
        st = store()
        surf(st, "corners", id=1, pts=CORNERS)
        surf(st, "warp", id=1, mode="grid", cols=4, rows=4)
        for op, kw in ops:
            surf(st, op, id=1, **kw)
        return st
    dome = ("warp_shape", dict(shape="dome", amount=0.7))
    star = [[640 + (330 if k % 2 else 170) * np.cos(k * np.pi / 5 - np.pi / 10), 450 + (250 if k % 2 else 130) * np.sin(k * np.pi / 5 - np.pi / 10)] for k in range(10)]
    pinned = [("warp_pin", dict(do="add", x=x, y=y)) for x, y in ((430, 330), (860, 380), (640, 590))]

    def handles(st, x):
        for j, way in ((0, 1), (4, -1)):
            at = P(st.output().set.get(1), 2, j)
            surf(st, "warp_handle", id=1, i=2, j=j, axis="h", side="out", x=at[0] + 150, y=at[1] + 130 * way * turn(x), g="h")

    def fine(st, x):
        surf(st, "warp_reset", id=1, layer="fine", g="f")
        surf(st, "warp_nudge", id=1, layer="fine", sel=[[4, 4], [8, 7]], dx=38 * turn(x), dy=-38 * turn(x), g="f")

    def soft(st, x):
        surf(st, "warp_reset", id=1, g="s")
        surf(st, "warp_nudge", id=1, sel=[[4, 4]], dx=90 * turn(x), dy=-60 * turn(x, 2), soft=360, g="s")

    def pins(st, x):
        for k, (a, b) in enumerate(((430, 330), (860, 380), (640, 590))):
            surf(st, "warp_pin", id=1, do="move", i=k, x=a + 55 * turn(x + k / 3), y=b + 45 * turn(x + k / 3 + 0.25) - 45 * turn(k / 3 + 0.25) * (1 - x), g="p")

    def picture(st, x):
        surf(st, "warp_points", id=1, layer="input", pts=[[i, j, 0.5 + (i - 1) * (0.5 - 0.22 * abs(turn(x / 2))) + 0.12 * (j - 1) * turn(x), 0.5 + (j - 1) * (0.5 - 0.22 * abs(turn(x / 2)))]
                                                            for j in range(3) for i in range(3)], g="i")
    parts = [("Bezier handles", ready(), handles), ("Soft pull", ready(("warp", dict(cols=8, rows=8))), soft), ("Fine grid on top of a dome", ready(dome, ("warp_fine", dict(cols=12, rows=12))), fine),
             ("Pins", ready(*pinned), pins), ("Free outline, bent by pins", ready(("warp_cut", dict(pts=star)), *pinned), pins),
             ("Which part of the picture", ready(dome, ("warp_input", dict(cols=2, rows=2))), picture)]
    before, after = ready(("warp_shape", dict(shape="column", amount=0.95))), ready(("warp_shape", dict(shape="column", amount=0.95)), ("warp_even", {}))
    for st in (before, after):
        surf(st, "heat", on=True)
        gl.draw(st, frames[0], 40)
    cells, n = [], int(each * 60)
    p = writer(out / "curve_tools.mp4")
    for k, (label, st, move) in enumerate(parts + [("Stretch map of a column", before, None), ("Stretch map after Even spacing", after, None)]):
        for f in range(n if move else n // 2):
            if move:
                move(st, f / n)
            img = Image.fromarray(np.ascontiguousarray(gl.draw(st, between(frames, (k * each + f / 60) * fps))))
            ImageDraw.Draw(img).text((24, 20), label, fill=(235, 235, 235), font=font)
            a = np.asarray(img)
            p.stdin.write(a.tobytes())
            if f == int(0.3 * n):
                cells.append((label, a.copy()))
    p.stdin.close()
    if p.wait():
        raise SystemExit("ffmpeg failed")
    sheet(cells, 4, out / "curve_tools.jpg", 560)


def morph(out, gl, frames, fps, seconds=24.0):
    """One surface whose grid runs from shape to shape, every step a `warp_points` command."""
    cols, rows = 8, 4
    st = store()
    surf(st, "corners", id=1, pts=CORNERS)
    surf(st, "warp", id=1, mode="grid", cols=cols, rows=rows)
    H = np.array(W.to_px_matrix(st.output().set.get(1)))
    kinds = SHOWN[1:] + [("dome", -0.8), ("column", -0.9), SHOWN[0]]

    def grid(kind, amount):
        return np.array([W.shape_at(kind, amount, i / cols, j / rows) for j in range(rows + 1) for i in range(cols + 1)])
    keys = [grid(*SHOWN[0])] + [grid(*k) for k in kinds]
    p = writer(out / "warp_morph.mp4")
    n, step = int(seconds * 60), seconds / len(kinds)
    for f in range(n):
        t = f / 60.0
        k, x = min(int(t / step), len(kinds) - 1), (t % step) / step
        x = float(np.clip(x / 0.7, 0, 1))                         # 70 % moving, 30 % held
        x = x * x * (3 - 2 * x)
        uv = keys[k] * (1 - x) + keys[k + 1] * x
        q = np.hstack([uv, np.ones((len(uv), 1))]) @ H.T
        q = q[:, :2] / q[:, 2:]
        surf(st, "warp_points", id=1, g="morph", pts=[[m % (cols + 1), m // (cols + 1), float(a), float(b)] for m, (a, b) in enumerate(q)])
        p.stdin.write(gl.draw(st, between(frames, t * fps)).tobytes())
    p.stdin.close()
    if p.wait():
        raise SystemExit("ffmpeg failed")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--clip", type=Path, required=True)
    ap.add_argument("--still", type=float, default=0.4, help="which part of the clip the stills show, 0..1")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--tools", action="store_true", help="only the Curve tools, one after another")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    frames, fps = read_clip(a.clip, PROGRAM)
    gl, clip = Output(), frames[int(a.still * (len(frames) - 1))]
    if not a.tools:
        stills(a.out, gl, clip)
        pillar(a.out, gl, clip)
        if not a.no_video:
            morph(a.out, gl, frames, fps)
    if a.tools or not a.no_video:
        tools(a.out, gl, frames, fps)


if __name__ == "__main__":
    main()
