"""The wording of the co-pilot's question to the local model: how often is the pick the idea closest in energy?
Sixteen cases (eight moments of a track, two draws of four ideas each). Arguments: the wordings to try."""
import sys, itertools
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage import localmodel as lm
m = lm.Ollama(lm.DEFAULT_MODEL)
pl = lm.plan(16, 16.0, False)
base = [("Column 2: Neon City, Strobe Grid", 0.9), ("Column 3: Slow Water, Mist", 0.15), ("Column 4: Fire Tunnel", 0.8), ("Column 5: Soft Clouds", 0.3), ("Column 6: Laser Burst", 1.0), ("Column 7: Forest Walk", 0.5)]
reqs = sys.argv[1:] or [lm.REQUEST]
import random
for req in reqs:
    right = n = 0; lat = []
    rnd = random.Random(3)
    for e, ph in [(0.1, "break"), (0.95, "drop"), (0.5, "groove"), (0.3, "build"), (0.85, "peak"), (0.2, "break"), (0.7, "groove"), (1.0, "drop")]:
        for _ in range(2):
            opts = rnd.sample(base, 4)
            lines, _i = lm.menu([dict(label=l, energy=x, kinds=["cue_column"]) for l, x in opts])
            import time; t0 = time.time()
            i = m.choose(lm.show_text(dict(energy=e, phase=ph)), lines, req, pl)
            lat.append(time.time() - t0)
            best = min(abs(x - e) for _, x in opts)
            n += 1
            right += i is not None and abs(opts[i][1] - e) <= best + 0.11
    print(f"{right}/{n} closest-energy picks, median {sorted(lat)[len(lat)//2]:.1f} s :: {req}")
