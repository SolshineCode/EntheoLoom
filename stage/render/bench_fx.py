"""GPU cost of the compositor at 1080p: 8 layers with typical effects, and the cost of each expensive effect alone
(a script, not part of the show). Same approach as the render tests' motion benchmark: render, ctx.finish(), wall
time per frame, mean and 95th percentile after a warm-up.

Run from the repo root: `.venv/Scripts/python.exe -m stage.render.bench_fx [--library DIR] [--frames N]`. Uses the
real clip cache with clips from the library, a standalone GL context (no window) and the flash limiter on, as the
screen output has it.
"""
import argparse
import sys
import time
from pathlib import Path

import moderngl
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage.render import Compositor  # noqa: E402
from stage.render.sheet import clip_paths, draw, fxe, layer, open_cache  # noqa: E402

W, H = 1920, 1080


def plan(layers, beat):
    return dict(beat=beat, bpm=120.0, dt=1 / 60, master=1.0, layers=layers, preview=[])


def timed(ctx, comp, fbo, fn, frames):
    ts = []
    for i in range(frames + 15):
        p = fn(i)
        t0 = time.perf_counter()
        comp.render(p, fbo, dt=1 / 60)
        ctx.finish()
        if i >= 15:
            ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(ts)), float(np.percentile(ts, 95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", default=str(ROOT / "library"))
    ap.add_argument("--frames", type=int, default=120)
    args = ap.parse_args()
    ctx = moderngl.create_standalone_context(require=330)
    cache, loader, kind = open_cache(ctx)
    paths, names = clip_paths(args.library)
    clips = (names * 8)[:8]
    comp = Compositor(ctx, cache, size=(W, H), resolve_path=lambda cid: paths.get(cid))
    fbo = ctx.framebuffer([ctx.texture((W, H), 4)])
    for n in set(clips):
        cache.want(n, paths[n])
    t0 = time.time()
    while time.time() - t0 < 90:
        cache.service()
        if all(cache.get(n) is not None and cache.get(n).frames_ready >= cache.get(n).frames for n in set(clips)):
            break
        time.sleep(0.01)
    print(f"cache: {kind}; renderer: {ctx.info['GL_RENDERER']}; {W}x{H}, flash limiter on")

    def fr(i, n):
        return dict(draw(n, frame=i % 40), frames=48)

    typical = [[fxe("levels", contrast=1.2)], [fxe("hue", amount=0.1)], [fxe("glow", amount=0.6, radius=0.4)],
               [fxe("color", saturation=1.3)], [fxe("kaleidoscope", folds=6)], [fxe("rgb_split", amount=0.2)],
               [fxe("wave", amp_x=0.3)], [fxe("vignette", amount=0.5)]]
    blends = ["add", "screen", "alpha", "add", "overlay", "lighten", "soft_light", "add"]

    def eight(i, extra_comp=None):
        ls = [layer([fr(i, n)], ("L", k), blends[k], 0.6, effects=typical[k]) for k, n in enumerate(clips)]
        p = plan(ls, 0.05 * i)
        if extra_comp:
            p["comp_fx"] = extra_comp
        return p
    m, p95 = timed(ctx, comp, fbo, eight, args.frames)
    print(f"8 layers, typical effects (levels, hue, glow, colour, kaleidoscope, rgb split, wave, vignette): "
          f"mean {m:.2f} ms, p95 {p95:.2f} ms (60 fps needs 16.7)")
    m2, p952 = timed(ctx, comp, fbo, lambda i: eight(i, [fxe("blur", radius=0.15), fxe("palette", mix=0.5)]), args.frames)
    print(f"  + comp chain (blur 0.15, palette): mean {m2:.2f} ms, p95 {p952:.2f} ms")

    base_m, _ = timed(ctx, comp, fbo, lambda i: plan([layer([fr(i, clips[0])], "one")], 0.05 * i), args.frames)
    print(f"one 1080p layer, no effects: {base_m:.2f} ms")
    cases = [("blur r=0.05 (full res)", fxe("blur", radius=0.05)), ("blur r=0.3 (half res)", fxe("blur", radius=0.3)),
             ("blur r=1.0 (1/8 res)", fxe("blur", radius=1.0)), ("blur_dir 1.0", fxe("blur_dir", amount=1.0)),
             ("blur_radial 1.0", fxe("blur_radial", amount=1.0)), ("glow (existing)", fxe("glow", amount=0.8, radius=0.5)),
             ("infinite_zoom", fxe("infinite_zoom", amount=0.9, zoom=0.1)), ("kaleido_polar", fxe("kaleido_polar", rings=3, parts=4)),
             ("tile 4x3 mirror", fxe("tile", count_x=4, count_y=3)), ("wave", fxe("wave", amp_x=0.5, amp_y=0.5)),
             ("chroma_key", fxe("chroma_key")), ("palette", fxe("palette")), ("color", fxe("color", hue=0.2)),
             ("posterize", fxe("posterize")), ("threshold", fxe("threshold")), ("invert (cheap reference)", fxe("invert"))]
    print("per-effect cost on one 1080p layer (mean, minus the bare layer):")
    for label, e in cases:
        m, _ = timed(ctx, comp, fbo, lambda i, e=e: plan([layer([dict(fr(i, clips[0]), effects=[e])], "fx" + label)], 0.05 * i),
                     args.frames)
        print(f"  {label:28s} {m - base_m:6.2f} ms")
    gens = ["noise", "starfield", "tunnel_lines", "spectrum", "rings"]
    print("generators (one 1080p layer, mean, minus the bare clip layer):")
    for g in gens:
        m, _ = timed(ctx, comp, fbo, lambda i, g=g: plan([layer([draw("gen:" + g)], "g" + g)], 0.05 * i), args.frames)
        print(f"  {g:28s} {m - base_m:6.2f} ms")
    comp.release()
    cache.release()
    if loader is not None:
        loader.close()


if __name__ == "__main__":
    main()
