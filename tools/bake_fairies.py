"""Fairies as a loop with transparency: for a flat screen, for Lean Mode, as a clip over any other. They live behind the borders of the picture; it begins and ends with nobody to be seen, so it closes.

    python tools/bake_fairies.py fairies.mov --beats 32 --bpm 120        Hap Alpha, for the library (needs ffmpeg with Hap on the path)
    python tools/bake_fairies.py folder/ --seconds 8                      numbered PNG files instead
        --size 1920 1080, --fps 30, --count 3, --tall 110, --shy 0.3, --neon, --colour 0..1, --seed 1"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
HOME = 6.5                     # seconds before the end at which they are sent home


def straight(a):
    """uint8 (h, w, 4), straight alpha, from light with how much it hides: light that hides nothing needs alpha too, or a film would lose it."""
    a = np.asarray(a, np.float32) / 255.0
    k = np.maximum(a[..., 3], a[..., :3].max(-1))
    rgb = np.where(k[..., None] > 0, a[..., :3] / np.maximum(k[..., None], 1e-6), 0)
    return (np.concatenate([rgb, k[..., None]], -1) * 255 + 0.5).clip(0, 255).astype(np.uint8)


def frames(ctx, size=(1920, 1080), seconds=16.0, fps=30, count=3, tall=110.0, shy=0.3, neon=False, colour=0.0, seed=1):
    """Every frame as uint8 (h, w, 4), rows from the top, straight alpha."""
    from stage.mapping import fairies as F, fairy_draw as D, hiding as H, surfaces as S, things as T
    if seconds < HOME + 2.5:
        raise ValueError(f"a loop needs at least {HOME + 2.5:g} seconds: they come out, and all go home again")
    wall = S.SurfaceSet(size, [S.new_surface(1, size, "Wall")])
    th, s = T.find(wall), F.State(seed, threaded=False)
    v = dict(F.DEFAULTS, fairy_on=1.0, fairy_count=count, fairy_size=tall, fairy_shy=shy, fairy_look=2.0 if neon else 1.0, fairy_colour=colour, fairy_music=0.0)
    veil = H.Veil(ctx)
    p = D.Painter(ctx, veil)
    t = ctx.texture(size, 4)
    f = ctx.framebuffer([t])
    n = int(round(seconds * fps))
    try:
        for i in range(n):
            if i == n - int(HOME * fps):
                v["fairy_on"] = 0.0
            for _ in range(2):                                         # half steps: the same motion at 30 as at 60 frames
                s.frame(v, 0.5 / fps, things=th, output=size)
            f.use()
            f.clear(0, 0, 0, 0)
            left = (n - 1 - i) / fps
            if i and left > 0 and s.on:
                veil.load(s.life.cover)
                got = s.picture(size)
                if got is not None:
                    p.draw(size, size, *got, level=min(left / 0.4, 1.0))      # whatever is still in the air then goes out softly
            yield straight(np.frombuffer(f.read(components=4), np.uint8).reshape(size[1], size[0], 4)[::-1])
    finally:
        for o in (p, veil, f, t):
            o.release()


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out")
    a.add_argument("--seconds", type=float)
    a.add_argument("--beats", type=float, default=32)
    a.add_argument("--bpm", type=float, default=120)
    a.add_argument("--size", type=int, nargs=2, default=(1920, 1080))
    a.add_argument("--fps", type=int, default=30)
    a.add_argument("--count", type=float, default=3)
    a.add_argument("--tall", type=float, default=110)
    a.add_argument("--shy", type=float, default=0.3)
    a.add_argument("--neon", action="store_true")
    a.add_argument("--colour", type=float, default=0.0)
    a.add_argument("--seed", type=int, default=1)
    o = a.parse_args(argv)
    import moderngl
    size = tuple(x // 4 * 4 for x in o.size)
    ctx = moderngl.create_standalone_context(require=330)
    got = frames(ctx, size, o.seconds or o.beats * 60 / o.bpm, o.fps, o.count, o.tall, o.shy, o.neon, o.colour, o.seed)
    out = Path(o.out)
    if out.suffix.lower() == ".mov":
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{size[0]}x{size[1]}", "-r", str(o.fps), "-i", "-", "-c:v", "hap", "-format", "hap_alpha", str(out)], stdin=subprocess.PIPE)
        for f in got:
            ff.stdin.write(f.tobytes())
        ff.stdin.close()
        return ff.wait()
    from PIL import Image
    out.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(got):
        Image.fromarray(f).save(out / f"{i:05d}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
