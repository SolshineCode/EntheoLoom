"""Performance gate for 3D scenes (DESIGN.md "3D scenes"; a script, not part of the show).

At 1280 x 720 in a standalone GL context (no window), with the real clip cache and the flash limiter on: a background of
4 library clip layers with typical effects, alone, then with one layer holding a scene of the heaviest models in the
models folder (4 by default), plain and with `xray`, and for comparison the same models as separate layers. Cases run
interleaved in rounds so clock and heat drift hit them alike. Per case: wall time (render + finish), GPU time
(GL_TIME_ELAPSED), CPU submit time, medians of the round means; p95 and worst frame of wall time. Plus the CPU cost of a
transport tick of the scene simulation.

Gate (exit status 1 when missed), against the background alone:
  scene         added GPU <= GATE_GPU ms, added CPU submit <= GATE_CPU ms, wall p95 <= GATE_P95 ms
  scene + xray  added GPU <= GATE_GPU_XRAY ms
  scene + glow  added GPU <= GATE_GPU_GLOW ms (the crossing glow, `scene_glow`; off by default)
  scene + phase added GPU <= GATE_GPU_PHASE ms (members dissolving in turn, `scene_phase` 1; off by default)
  simulation    <= GATE_SIM ms a tick

Run from the repo root: `.venv/Scripts/python.exe -m stage.render.bench_scene --models DIR [--library DIR] [--n 4]`.
"""
import argparse
import math
import sys
import time
from pathlib import Path

import moderngl
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage import scene_physics as sp  # noqa: E402
from stage.render import Compositor  # noqa: E402
from stage.render.sheet import clip_paths, draw, fxe, layer, open_cache  # noqa: E402

W, H = 1280, 720
GATE_GPU = 2.0
GATE_CPU = 1.0
GATE_P95 = 10.0
GATE_GPU_XRAY = 3.5
GATE_SIM = 0.3
GATE_GPU_GLOW = 3.6
GATE_GPU_PHASE = 2.0             # as strict as the plain scene: the dissolve must cost next to nothing
LOOK = dict(own_colors=1, speed=0.25, tilt=0.3, size=0.85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--library", default=str(ROOT / "library"))
    ap.add_argument("--n", type=int, default=4)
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

    def P(ls, i):
        return dict(beat=0.05 * i, bpm=120.0, dt=1 / 60, master=1.0, layers=ls, preview=[])

    def mlayer(cid, key, x=0.0, y=0.0, s=1.0, scene=None, **g):
        d = draw(cid, x=x, y=y, scale=s)
        d["gen"] = dict(LOOK, **g)
        if scene is not None:
            d["scene"] = scene
        return layer([d], key, "alpha", 1.0)

    mods = comp._models
    every = ["model:" + p.stem for p in sorted(Path(args.models).glob("*.glb"))]
    t0 = time.time()
    while time.time() - t0 < 180:                                    # load them all
        comp.render(P([mlayer(c, ("load", i)) for i, c in enumerate(every)], 0), fbo)
        ctx.finish()
        if mods.stats()["loaded"] >= len(every) or mods.issues.keys() >= set(every):
            break
        time.sleep(0.05)
    tris = {c: mods._gpu[c]["n"] // 3 for c in every if mods._gpu.get(c, {}).get("vao") is not None}
    pick = sorted(tris, key=lambda c: -tris[c])[: args.n]
    print(f"renderer: {ctx.info['GL_RENDERER']}; {W}x{H}; cache {kind}")
    print("scene: " + ", ".join(f"{c[6:]} {tris[c] // 1000}k" for c in pick) + f" = {sum(tris[c] for c in pick) // 1000}k triangles")

    sim = sp.SceneSim(len(pick), 1)
    typical = [[fxe("levels", contrast=1.2)], [fxe("glow", amount=0.6, radius=0.4)], [fxe("kaleidoscope", folds=6)],
               [fxe("rgb_split", amount=0.2)]]
    blends = ["add", "screen", "add", "overlay"]

    def bg(i):
        return [layer([dict(draw(c, frame=i % 40), frames=48)], ("L", k), blends[k], 0.6, effects=typical[k])
                for k, c in enumerate(clips)]

    def scene_at(i, phase=0.0):
        at = sim.advance(i / 30.0, dict(LOOK, scene_drift=0.6, scene_bounce=0.6, scene_kick=0.6), float(i // 15))
        fade = sp.fades(i / 30.0, len(at), phase)
        return dict(models=list(pick), at=[list(p) + [f] for p, f in zip(at, fade)])

    cols = math.ceil(math.sqrt(len(pick) * 16 / 9))
    rows = math.ceil(len(pick) / cols)
    cases = {
        "background": lambda i: P(bg(i), i),
        "scene": lambda i: P(bg(i) + [mlayer(pick[0], "S", scene=scene_at(i))], i),
        "scene+xray": lambda i: P(bg(i) + [mlayer(pick[0], "S", scene=scene_at(i), xray=0.6)], i),
        "scene+glow": lambda i: P(bg(i) + [mlayer(pick[0], "S", scene=scene_at(i), scene_glow=0.8)], i),
        "scene+phase": lambda i: P(bg(i) + [mlayer(pick[0], "S", scene=scene_at(i, 1.0), scene_phase=1.0)], i),
        "same as layers": lambda i: P(bg(i) + [mlayer(c, ("M", k), -1 + (2 * (k % cols) + 1) / cols,
                                                      1 - (2 * (k // cols) + 1) / rows, 1.0 / max(cols, rows))
                                               for k, c in enumerate(pick)], i),
    }
    q = GL.glGenQueries(1)[0]
    res = {k: dict(wall=[], gpu=[], cpu=[], p95=[], max=[]) for k in cases}
    for _ in range(args.rounds):
        for k, fn in cases.items():
            wall, gpu, cpu = [], [], []
            for i in range(args.per + 10):
                p = fn(i)
                t0 = time.perf_counter()
                GL.glBeginQuery(GL.GL_TIME_ELAPSED, q)
                comp.render(p, fbo, dt=1 / 60)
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
    print(f"{'case':16s} {'wall':>7s} {'gpu':>7s} {'cpu':>7s} {'p95':>7s} {'worst':>7s}   ms, medians of {args.rounds} rounds x {args.per} frames")
    for k, v in med.items():
        print(f"{k:16s} {v['wall']:7.2f} {v['gpu']:7.2f} {v['cpu']:7.2f} {v['p95']:7.2f} {v['max']:7.2f}")

    s2 = sp.SceneSim(len(pick), 2)
    ts = []
    for i in range(2000):                                            # 120 bpm at 60 fps: 1/30 beat a tick
        t0 = time.perf_counter()
        s2.advance(i / 30.0, dict(LOOK, scene_drift=1.0, scene_bounce=1.0, scene_kick=1.0), float(i // 15))
        ts.append((time.perf_counter() - t0) * 1e3)
    sim_ms = float(np.percentile(ts, 95))
    print(f"simulation tick ({len(pick)} members): median {np.median(ts):.3f} ms, p95 {sim_ms:.3f} ms")

    b = med["background"]
    checks = [("scene added GPU", med["scene"]["gpu"] - b["gpu"], GATE_GPU),
              ("scene added CPU submit", med["scene"]["cpu"] - b["cpu"], GATE_CPU),
              ("scene wall p95", med["scene"]["p95"], GATE_P95),
              ("scene+xray added GPU", med["scene+xray"]["gpu"] - b["gpu"], GATE_GPU_XRAY),
              ("scene+glow added GPU", med["scene+glow"]["gpu"] - b["gpu"], GATE_GPU_GLOW),
              ("scene+phase added GPU", med["scene+phase"]["gpu"] - b["gpu"], GATE_GPU_PHASE),
              ("simulation tick p95", sim_ms, GATE_SIM)]
    ok = True
    for name, got, lim in checks:
        good = got <= lim
        ok &= good
        print(f"GATE {'pass' if good else 'FAIL'}: {name} {got:.2f} ms (limit {lim})")
    comp.release()
    cache.release()
    if loader is not None:
        loader.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
