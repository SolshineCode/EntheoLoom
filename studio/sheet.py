"""Contact sheets of Loop Studio looks (a script for looking at looks, not part of export).

    .venv/Scripts/python.exe -m studio.sheet [LOOK ...] [--palette NAME] [--seed N] [--full] [--palettes]

For each look (default: all) writes test_frames/studio/<look>.png: 8 frames evenly across an 8-beat loop at
480x270 per cell, rendered with the look's own supersampling, labelled with the phase. --full also writes
<look>_full.png, one 1280x720 frame at phase 0.25 for checking line quality. --palettes writes palettes.png, one
look in every palette. Hidden standalone GL context, no window.
"""
import argparse
import sys
import time
from pathlib import Path

import moderngl
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from entheoloom import paths as _paths  # noqa: E402
from studio import looks as lk  # noqa: E402
from studio import palettes  # noqa: E402
from studio.render import Renderer  # noqa: E402

OUT = _paths.work() / "test_frames" / "studio"
CW, CH = 480, 270
COLS, CELLS = 4, 8


def sheet(ctx, look, palette=None, seed=1, frames=120):
    r = Renderer(ctx, (CW, CH), supersample=look.supersample)
    try:
        r.set_look(look, palette=palette, seed=seed, beats=8, frames=frames)
        picks = [k * frames // CELLS for k in range(CELLS)]
        if look.feedback:
            all_f = list(r.frames(frames))
            cells = [all_f[i] for i in picks]
            note = f"feedback warm-up {r.warmup.passes} passes, residual {r.warmup.residual:.3f}"
        else:
            cells = [r.render(i / frames) for i in picks]
            note = ""
    finally:
        r.release()
    rows = CELLS // COLS
    img = Image.new("RGB", (COLS * (CW + 4) + 4, 30 + rows * (CH + 20)), (24, 24, 28))
    d = ImageDraw.Draw(img)
    d.text((6, 6), f"{look.name} ({look.family}) palette {palette or look.palette} seed {seed} {note}",
           fill=(230, 230, 230))
    for k, (i, c) in enumerate(zip(picks, cells)):
        x, y = 4 + (k % COLS) * (CW + 4), 30 + (k // COLS) * (CH + 20)
        img.paste(Image.fromarray(c[..., :3]), (x, y))
        d.text((x + 2, y + CH + 3), f"frame {i} / phase {i / frames:.3f}", fill=(200, 200, 200))
    return img


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("looks", nargs="*")
    ap.add_argument("--palette")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--palettes", action="store_true")
    a = ap.parse_args(argv)
    ctx = moderngl.create_standalone_context(require=330)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in a.looks or lk.names():
        look = lk.load(name)
        t0 = time.time()
        path = OUT / f"{name}.png"
        sheet(ctx, look, a.palette, a.seed).save(path)
        if a.full:
            r = Renderer(ctx, (1280, 720), supersample=look.supersample)
            r.set_look(look, palette=a.palette, seed=a.seed, beats=8, frames=120)
            f = list(r.frames(120))[30] if look.feedback else r.render(0.25)
            Image.fromarray(f[..., :3]).save(OUT / f"{name}_full.png")
            r.release()
        print(f"{path} ({time.time() - t0:.1f} s)")
    if a.palettes:
        look = lk.load(a.looks[0] if a.looks else "flower_of_life")
        names = palettes.names()
        img = Image.new("RGB", (4 * (CW + 4) + 4, ((len(names) + 3) // 4) * (CH + 20) + 4), (24, 24, 28))
        d = ImageDraw.Draw(img)
        r = Renderer(ctx, (CW, CH), supersample=look.supersample)
        for k, pn in enumerate(names):
            r.set_look(look, palette=pn, seed=a.seed, beats=8, frames=120)
            x, y = 4 + (k % 4) * (CW + 4), 4 + (k // 4) * (CH + 20)
            img.paste(Image.fromarray(r.render(0.2)[..., :3]), (x, y))
            strip = (palettes.lut(pn, CW) * 255).astype(np.uint8)[None].repeat(6, 0)
            img.paste(Image.fromarray(strip), (x, y + CH))
            d.text((x + 2, y + CH + 7), pn, fill=(220, 220, 220))
        r.release()
        img.save(OUT / "palettes.png")
        print(OUT / "palettes.png")


if __name__ == "__main__":
    main()
