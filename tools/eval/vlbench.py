"""Can a small vision model judge a still of the output? Scored against labels made by eye. CPU only."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage import localmodel as lm

DARK, BRIGHT = {"black", "fadeblack", "dim"}, {"blown", "white"}
NO_SUBJECT = {"black", "fadeblack", "white"}
UNSURE_SUBJECT = {"dim", "t75", "t90"}
model, STILLS = sys.argv[1], Path(sys.argv[2])      # a folder of .jpg stills of the output, named as the sets below
plan = lm.plan(16, lm.ram_free_gb(), lm.on_battery())
m = lm.Ollama(model)
bright = subject = n_sub = answered = 0
times, wrong = [], []
files = sorted(STILLS.glob("*.jpg"))
for f in files:
    name = f.stem
    t = time.time()
    got = m.look(f.read_bytes(), plan)
    times.append(time.time() - t)
    if got is None:
        wrong.append(f"{name}: no answer ({m.last_error[:60]})")
        continue
    answered += 1
    want = "too_dark" if name in DARK else "too_bright" if name in BRIGHT else "good"
    bright += got["brightness"] == want
    if name not in UNSURE_SUBJECT:
        n_sub += 1
        subject += got["clear_subject"] == (name not in NO_SUBJECT)
    if got["brightness"] != want:
        wrong.append(f"{name}: said {got['brightness']}, is {want}")
times.sort()
print(f"{model.split('/')[-1]}: answered {answered}/{len(files)}  brightness {bright}/{len(files)}  subject {subject}/{n_sub}  median {times[len(times)//2]:.1f}s  threads {plan.threads}")
for w in wrong[:10]:
    print("   ", w)
