"""Performance gate for 3D morphs (DESIGN.md "3D morphs"; a script, not part of the show).

At 1280 x 720 in a standalone GL context (no window), with the real clip cache and the flash limiter on: a background of
4 library clip layers with typical effects, alone; then with one layer holding a model as triangles; then the same layer
as a morph between two models, for each mode at the middle of the change (the dearest moment), with the default look, with
everything up (lines, colour, waves, tremble, glow, copies), and seen close (the form fills the frame). Cases run
interleaved in rounds so clock and heat drift hit them alike. Per case: wall time (render + finish), GPU time
(GL_TIME_ELAPSED), CPU submit time, medians of the round means; p95 and worst frame of wall time.

Gate (exit status 1 when missed), GPU time added to the background alone:
  a morph, any mode, default look   <= GATE_GPU ms
  everything up                     <= GATE_GPU_FULL ms
  filling the frame                 <= GATE_GPU_CLOSE ms
  any morph case, wall p95          <= GATE_P95 ms
  a perception mode (hollow, flat, pivot, nest), default look / everything up   <= GATE_GPU_PERCEPT / _FULL ms

Run from the repo root: `.venv/Scripts/python.exe -m stage.render.bench_morph --models DIR [--library DIR] [--a NAME --b NAME]`.
"""
import argparse
import sys
import time
from pathlib import Path

import moderngl
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage import morph as _morph  # noqa: E402
from stage.render import Compositor  # noqa: E402
from stage.render.sheet import clip_paths, draw, fxe, layer, open_cache  # noqa: E402

W, H = 1280, 720
GATE_GPU = 2.0
GATE_GPU_FULL = 3.0
GATE_GPU_CLOSE = 3.0
GATE_P95 = 12.0
GATE_GPU_PERCEPT = 5.0        # a perception mode (4 and up) draws both models as triangles, then its own passes:
GATE_GPU_PERCEPT_FULL = 6.0   # measured 2.4 to 3.9 ms, 4.4 with everything up (DESIGN.md "Perception morphs")
LOOK = dict(own_colors=1, speed=0.25, tilt=0.3, size=0.85)
FULL = dict(morph_lines=1.0, morph_color=1.0, morph_flow=1.0, morph_wave=1.0, morph_shiver=1.0, glow=0.6, copies=4, spread=0.6,
            iridescence=0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--library", default=str(ROOT / "library"))
    ap.add_argument("--a", default=None)
    ap.add_argument("--b", default=None)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--per", type=int, default=60)
    args = ap.parse_args()
    from OpenGL import GL

    ctx = moderngl.create_standalone_context(require=330)
    cache, loader, kind = open_cache(ctx)
    paths, names = clip_paths(args.library)
    clips = names[:4]
    comp = Compositor(ctx, cache, size=(W, H), resolve_path=lambda cid: paths.get(cid), models_dir=Path(args.models))
    fbo = ctx.framebuffer([ctx.texture((W, H), 4)])
    for c in clips:
        cache.want(c, paths[c])
    t0 = time.time()
    while time.time() - t0 < 90:
        cache.service()
        if all(cache.get(c) is not None and cache.get(c).frames_ready >= cache.get(c).frames for c in clips):
            break
        time.sleep(0.01)
    every = sorted(p.stem for p in Path(args.models).glob("*.glb"))
    a, b = "model:" + (args.a or every[0]), "model:" + (args.b or every[-1])
    audio = dict(level=0.8, bands=[0.8] * 8)

    def P(ls, i):
        return dict(beat=0.05 * i, bpm=120.0, dt=1 / 60, master=1.0, layers=ls, preview=[], audio=audio)

    def mlayer(cid, mo=None, **g):
        d = draw(cid)
        d["gen"] = dict({k: 0.0 for k in _morph.CONTROLS}, **dict(LOOK, **g))
        if mo is not None:
            d["morph"] = mo
        d["morph_warm"] = [a, b]
        return layer([d], "M", "alpha", 1.0)

    mods = comp._models
    t0 = time.time()
    while time.time() - t0 < 240:                                    # the triangles and the two fields
        comp.render(P([mlayer(a), dict(mlayer(b), uid="M2")], 0), fbo)
        ctx.finish()
        if mods.stats()["loaded"] >= 2 and mods.morphs.stats()["fields"] >= 2:
            break
        time.sleep(0.05)
    print(f"renderer: {ctx.info['GL_RENDERER']}; {W}x{H}; cache {kind}; fields {mods.morphs.res} cubed, {mods.morphs.bytes() / 1e6:.1f} MB")
    print(f"morph: {a[6:]} ({mods._gpu[a]['n'] // 3000}k triangles) into {b[6:]} ({mods._gpu[b]['n'] // 3000}k), built in {time.time() - t0:.1f} s (or read from the cache)")

    typical = [[fxe("levels", contrast=1.2)], [fxe("glow", amount=0.6, radius=0.4)], [fxe("kaleidoscope", folds=6)],
               [fxe("rgb_split", amount=0.2)]]
    blends = ["add", "screen", "add", "overlay"]

    def bg(i):
        return [layer([dict(draw(c, frame=i % 40), frames=48)], ("L", k), blends[k], 0.6, effects=typical[k])
                for k, c in enumerate(clips)]

    def tr(mode, pos=0.5):
        return dict(models=[a, b], pos=pos, mode=mode, back=dict(clip_id=a))

    cases = {"background": lambda i: P(bg(i), i),
             "triangles": lambda i: P(bg(i) + [mlayer(b)], i)}
    for m, name in enumerate(_morph.MODES):
        cases["morph " + name] = (lambda m: lambda i: P(bg(i) + [mlayer(b, tr(m), morph_flow=0.5, morph_lines=0.6, morph_color=0.4,
                                                                           morph_dive=0.3)], i))(m)
    cases["everything up"] = lambda i: P(bg(i) + [mlayer(b, tr(3), **FULL)], i)
    for m in (4, 6, 7):                                              # the perception family (relief, pivot, nest) with all up
        cases["all up " + _morph.MODES[m]] = (lambda m: lambda i: P(bg(i) + [mlayer(b, tr(m), **FULL)], i))(m)
    cases["filling the frame"] = lambda i: P(bg(i) + [mlayer(b, tr(0), size=2.6, morph_flow=0.5, morph_lines=0.6, morph_color=0.4)], i)
    cases["morph alone"] = lambda i: P([mlayer(b, tr(0), morph_flow=0.5, morph_lines=0.6, morph_color=0.4, morph_dive=0.3)], i)
    # Lean fog profile case (venue11: 854x480 target, 1 pass, no bloom)
    lean_fbo = ctx.framebuffer([ctx.texture(_morph.LEAN_SIZE, 4)])
    cases["fog lean 854x480"] = lambda i: P([mlayer(b, tr(_morph.FOG_MODE), morph_flow=0.7, morph_fluid=0.75, morph_lines=0.7,
                                                    morph_color=0.35, glow=0.6)], i)
    q = GL.glGenQueries(1)[0]
    res = {k: dict(wall=[], gpu=[], cpu=[], p95=[], max=[]) for k in cases}
    for _ in range(args.rounds):
        for k, fn in cases.items():
            wall, gpu, cpu = [], [], []
            for i in range(args.per + 10):
                p = fn(i)
                tgt = lean_fbo if k == "fog lean 854x480" else fbo
                step_dt = 1 / 30 if k == "fog lean 854x480" else 1 / 60
                t0 = time.perf_counter()
                GL.glBeginQuery(GL.GL_TIME_ELAPSED, q)
                comp.render(p, tgt, dt=step_dt)
                GL.glEndQuery(GL.GL_TIME_ELAPSED)
                t1 = time.perf_counter()
                ctx.finish()
                t2 = time.perf_counter()
                ns = GL.glGetQueryObjectuiv(q, GL.GL_QUERY_RESULT)
                if i >= 10:
                    wall.append((t2 - t0) * 1e3)
                    cpu.append((t1 - t0) * 1e3)
                    gpu.append(float(ns) / 1e6)
            r = res[k]
            r["wall"].append(np.mean(wall))
            r["gpu"].append(np.mean(gpu))
            r["cpu"].append(np.mean(cpu))
            r["p95"].append(np.percentile(wall, 95))
            r["max"].append(np.max(wall))
    med = {k: {m: float(np.median(v[m])) for m in ("wall", "gpu", "cpu", "p95")} | {"max": float(np.max(v["max"]))}
           for k, v in res.items()}
    print(f"{'case':18s} {'wall':>7s} {'gpu':>7s} {'cpu':>7s} {'p95':>7s} {'worst':>7s}   ms, medians of {args.rounds} rounds x {args.per} frames")
    for k, v in med.items():
        print(f"{k:18s} {v['wall']:7.2f} {v['gpu']:7.2f} {v['cpu']:7.2f} {v['p95']:7.2f} {v['max']:7.2f}")
    base = med["background"]["gpu"]
    percept = {"morph " + n for n in _morph.MODES[_morph.PERCEPT:_morph.PERCEPT_END]}
    checks = [(k + " added GPU", med[k]["gpu"] - base, GATE_GPU_PERCEPT if k in percept else GATE_GPU)
              for k in cases if k.startswith("morph ") and k != "morph alone"]
    checks += [(k + " added GPU", med[k]["gpu"] - base, GATE_GPU_PERCEPT_FULL) for k in cases if k.startswith("all up ")]
    checks += [("everything up added GPU", med["everything up"]["gpu"] - base, GATE_GPU_FULL),
               ("filling the frame added GPU", med["filling the frame"]["gpu"] - base, GATE_GPU_CLOSE)]
    checks += [(k + " wall p95", med[k]["p95"], GATE_P95) for k in cases if k not in ("background", "triangles", "morph alone", "fog lean 854x480")]
    ok = True
    for name, got, lim in checks:
        good = got <= lim
        ok &= good
        print(f"GATE {'pass' if good else 'FAIL'}: {name} {got:.2f} ms (limit {lim})")
    lean_fbo.release()
    comp.release()
    cache.release()
    if loader is not None:
        loader.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
