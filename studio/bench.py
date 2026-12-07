"""Per-look GPU cost (a script for the design notes, not part of export).

    .venv/Scripts/python.exe -m studio.bench [LOOK ...] [--repeats 30] [--rounds 3]

For each look prints the GPU time per frame (look pass plus output pass, no readback, measured with GL timer
queries) at 1280x720 and 1920x1080, at supersample 1 (what a live preview would run) and at the look's export
supersampling. Each cell is the min..median range over `rounds` rounds of `repeats` frames, because other programs
on the machine share the GPU. Hidden standalone context, no window.
"""
import argparse
import statistics
import sys
from pathlib import Path

import moderngl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from studio import looks as lk  # noqa: E402
from studio.render import Renderer  # noqa: E402

SIZES = ((1280, 720), (1920, 1080))


def measure(ctx, look, size, ss, repeats, rounds):
    r = Renderer(ctx, size, supersample=ss)
    try:
        r.set_look(look, seed=1, beats=8, frames=120)
        r.gpu_ms(repeats=5)                                   # warm up (compile, clocks)
        meds = [statistics.median(r.gpu_ms(repeats=repeats)) for _ in range(rounds)]
        allv = []
        for _ in range(1):
            allv += r.gpu_ms(repeats=repeats)
    finally:
        r.release()
    return min(meds + allv), statistics.median(meds)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("looks", nargs="*")
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args(argv)
    ctx = moderngl.create_standalone_context(require=330)
    print(f"renderer: {ctx.info['GL_RENDERER']}")
    print(f"{'look':16s} {'720p ss1':>14s} {'1080p ss1':>14s} {'720p export':>18s} {'1080p export':>18s}")
    for name in a.looks or lk.names():
        look = lk.load(name)
        cells = []
        for ss in (1, look.supersample):
            for size in SIZES:
                lo, med = measure(ctx, look, size, ss, a.repeats, a.rounds)
                cells.append(f"{lo:5.2f}..{med:5.2f} ms" + (f" x{ss}" if ss > 1 else ""))
        if look.supersample == 1:
            cells[2:] = ["(same)", "(same)"]
        print(f"{name:16s} {cells[0]:>14s} {cells[1]:>14s} {cells[2]:>18s} {cells[3]:>18s}", flush=True)


if __name__ == "__main__":
    main()
