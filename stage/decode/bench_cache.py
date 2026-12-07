"""Benchmark for the clip cache (a script, not a test): loads N copies of a real library clip into VRAM.

Reports time to first frame, time to complete, the cost of each `service()` call (mean and max) and the VRAM
bytes the cache holds. Run from the repo root: `.venv/Scripts/python.exe -m stage.decode.bench_cache -n 4`.
Uses a standalone GL context (no window). It is not part of the show and nothing imports it.
"""
import argparse
import sys
import time
from pathlib import Path

import moderngl
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage.decode.cache import ClipCache  # noqa: E402
from stage.decode.hap import open_hap  # noqa: E402
from stage.decode.loader import LoopLoader  # noqa: E402


def first_hap_clip():
    for p in sorted((ROOT / "library" / "clips").glob("*/*.mov")):
        try:
            open_hap(p)
            return p
        except ValueError:
            continue
    raise SystemExit("no Hap clip under library/clips")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=4)
    ap.add_argument("--clip", default=None)
    ap.add_argument("--uploads", type=int, default=None, help="optional cap on frames per service() call")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    clip = Path(a.clip) if a.clip else first_hap_clip()
    ctx = moderngl.create_standalone_context(require=330)
    r = open_hap(clip)
    print(f"renderer   {ctx.info['GL_RENDERER']}")
    print(f"clip       {clip.name}  {r.width}x{r.height}  {r.frames} frames  {r.texture_format}  x{a.n} copies")
    loader = LoopLoader(max_workers=a.workers)
    cache = ClipCache(ctx, loader, uploads_per_frame=a.uploads)
    ids = [f"c{i}" for i in range(a.n)]
    t0 = time.perf_counter()
    for i in ids:
        cache.want(i, clip)
    first = done = None
    costs = []
    while True:
        s0 = time.perf_counter()
        cache.service()
        costs.append((time.perf_counter() - s0) * 1000)
        now = time.perf_counter() - t0
        if first is None and any(cache.get(i) for i in ids):
            first = now
        sts = [cache.status(i) for i in ids]
        if all(s.state in ("ready", "failed") for s in sts):
            done = now
            break
        if now > 300:
            break
        time.sleep(0.004)          # about a render frame of other work (service is called once per frame)
    ctx.finish()
    done = done or (time.perf_counter() - t0)
    costs = np.array(costs)
    st = cache.stats()
    print(f"time to first frame   {first * 1000:.0f} ms")
    print(f"time to complete      {done * 1000:.0f} ms  ({sum(s.state == 'ready' for s in sts)}/{a.n} ready)")
    print(f"service() cost        mean {costs.mean():.3f} ms  max {costs.max():.3f} ms  ({len(costs)} calls)")
    print(f"VRAM held by cache    {st['bytes']} bytes ({st['bytes'] / 2**20:.1f} MiB)")
    cache.release()
    loader.close()


if __name__ == "__main__":
    main()
