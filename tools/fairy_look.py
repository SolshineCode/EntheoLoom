"""Fairies in a made-up room, for judging them by eye: stills, or a clip. Nothing of a real room is used, and no projector.

    python tools/fairy_look.py out.png --at 4 5 6            stills at these seconds, side by side below each other
    python tools/fairy_look.py out.mp4 --seconds 12          a clip (needs ffmpeg on the path)
        --act cross --thing "Leaf 3" --to pot    one act alone, instead of their own life
        --neon, --size 110, --count 3, --seed 1, --crop x0 y0 x1 y1, --light-only (the projector's picture, without the room), --film (a bright film behind them)"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests" / "stage")]


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("out")
    a.add_argument("--at", type=float, nargs="*")
    a.add_argument("--seconds", type=float, default=10.0)
    a.add_argument("--act")
    a.add_argument("--thing")
    a.add_argument("--to")
    a.add_argument("--neon", action="store_true")
    a.add_argument("--film", action="store_true")
    a.add_argument("--light-only", action="store_true")
    a.add_argument("--no-things", action="store_true")
    a.add_argument("--size", type=float, default=110)
    a.add_argument("--count", type=float, default=3)
    a.add_argument("--shy", type=float, default=0.4)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--fps", type=int, default=60)
    a.add_argument("--crop", type=int, nargs=4)
    a.add_argument("--follow", type=int, help="stills: this many pixels round the first fairy")
    o = a.parse_args(argv)
    import moderngl
    from PIL import Image
    import fairy_scene as FS
    from stage.mapping import fairies as F, fairy_draw as D, hiding as H
    size = (1920, 1080)
    st = FS.store(size, plant=not o.no_things)
    sset = st.output().set
    from stage.mapping import things as T
    th = T.find(sset)
    S = F.State(o.seed, threaded=False)
    v = dict(F.DEFAULTS, fairy_on=0.0 if o.act else 1.0, fairy_count=o.count, fairy_size=o.size, fairy_shy=o.shy, fairy_look=2.0 if o.neon else 1.0)
    if o.act:
        S.ask(o.act, o.thing, o.to)
    ctx = moderngl.create_standalone_context(require=330)
    veil = H.Veil(ctx)
    P = D.Painter(ctx, veil)
    t = ctx.texture(size, 4)
    f = ctx.framebuffer([t])
    x0, y0, x1, y1 = o.crop or (0, 0, *size)
    yy, xx = np.mgrid[0:size[1], 0:size[0]]
    film = np.zeros((*size[::-1], 4), np.uint8)
    film[..., 3] = 255
    if o.film:
        film[..., 0], film[..., 1], film[..., 2] = (110 + 90 * np.sin(xx / 130 + yy / 300), 90 + 80 * np.sin(xx / 170 - yy / 90), 140 + 90 * np.cos(yy / 140))
    back = ctx.texture(size, 4, film[::-1].tobytes())
    bf = ctx.framebuffer([back])

    def picture():
        ctx.copy_framebuffer(f, bf)
        f.use()
        veil.load(S.life.cover)
        fig, dots = S.picture(size)
        P.draw(size, size, fig, dots)
        a = np.frombuffer(f.read(components=3), np.uint8).reshape(*size[::-1], 3)[::-1]
        if not o.light_only:
            a = FS.room_picture(sset, th, a / 255.0) if o.at else fast(a)
        if o.follow and S.life.all:
            r = o.follow // 2
            x, y = (min(max(int(q), r), m - r) for q, m in zip(S.life.all[0].pos, size))
            return a[y - r:y + r, x - r:x + r]
        return a[y0:y1, x0:x1]
    base = FS.room_picture(sset, th, np.ones((*size[::-1], 3))).astype(np.float32) / 255
    dark = FS.room_picture(sset, th).astype(np.float32) / 255

    def fast(a):
        return (np.clip(np.maximum(dark, base * (a / 255.0)), 0, 1) * 255).astype(np.uint8)
    n = int((max(o.at) if o.at else o.seconds) * o.fps) + 1
    want = {int(round(x * o.fps)) for x in o.at or ()}
    got, ff = [], None
    if not o.at:
        w, h = (x1 - x0) // 2 * 2, (y1 - y0) // 2 * 2
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(o.fps), "-i", "-", "-pix_fmt", "yuv420p", "-crf", "18", o.out], stdin=subprocess.PIPE)
    for i in range(n):
        S.frame(v, 1 / o.fps, things=th, output=size, sig=dict(level=0.2))
        if ff is not None:
            ff.stdin.write(picture()[:h, :w].tobytes())
        elif i in want:
            got.append(picture())
            print(f"{i / o.fps:6.2f} s", S.words(), [round(float(q), 1) for g in S.life.all for q in g.pos])
    if ff is not None:
        ff.stdin.close()
        ff.wait()
    else:
        cols = max(1, min(len(got), 1900 // got[0].shape[1]))
        rows = [np.concatenate(got[k:k + cols] + [np.zeros_like(got[0])] * (cols - len(got[k:k + cols])), 1) for k in range(0, len(got), cols)]
        Image.fromarray(np.concatenate(rows)).save(o.out)


if __name__ == "__main__":
    main()
