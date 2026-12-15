"""Every kind of control, one big menu (as Stage would offer it). Picks by LFM3-VL on the CPU under the safety limits."""
import json, random, sys, time, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage import localmodel as lm

STATE = """tempo 120, 4/4, energy rising. 4 layers.
layer 1 "kene": playing a loop, opacity full
layer 2 "statue": playing a 3D model, opacity full
layer 3 "wormhole": loop ready, not playing
layer 4: empty"""

# (what kind of control, the move, the plain request that should pick it)
CASES = [
 ("layers", "set the kene layer's opacity to half", "Make the kene layer half see-through."),
 ("layers", "turn the kene layer off", "Get rid of the kene layer."),
 ("layers", "set the statue layer to add blend", "Blend the statue layer additively."),
 ("layers", "set the statue layer to multiply blend", "Use multiply blending on the statue."),
 ("launch", "launch the wormhole loop", "Bring the wormhole in now."),
 ("launch", "cue the second column", "Get column two ready, don't show it yet."),
 ("launch", "press GO on what is cued", "OK, go with what we prepared."),
 ("launch", "stop the statue layer", "Stop the 3D model."),
 ("tempo", "set the tempo to 140", "Speed the tempo up to 140."),
 ("tempo", "resync the beat to now", "The beat drifted, line it up again."),
 ("effects", "add a kaleidoscope to the kene layer", "I want mirrored symmetry like a kaleidoscope on the kene."),
 ("effects", "add glow to the statue layer", "Give the statue a soft glow."),
 ("effects", "add trails to the whole output", "Leave motion trails behind everything."),
 ("effects", "remove the last effect from the kene layer", "Take that last effect off the kene."),
 ("sound", "make the statue's size pulse on the kick drum", "Have the statue bounce with the kick."),
 ("sound", "make the kene's brightness flash on the snare", "Flash the kene when the snare hits."),
 ("sound", "make the glow follow the bass level", "Let the glow breathe with the bass."),
 ("sweep", "sweep the kene hue once every 32 beats", "Slowly drift the colours of the kene."),
 ("3d flight", "fly the camera down close over the statue", "Take us in close to the statue's surface."),
 ("3d flight", "fly the camera to the statue's face", "Show me its face."),
 ("3d flight", "circle the camera round the statue", "Orbit around the figure."),
 ("3d flight", "fly back out to see the whole statue", "Pull back so we see all of it."),
 ("3d looks", "burst the statue's faces apart", "Explode the model into pieces."),
 ("3d looks", "show the statue as glowing edges only", "Just the outlines of the statue."),
 ("3d looks", "wrap the kene loop onto the statue as a skin", "Paint the statue with the kene pattern."),
 ("generators", "put a starfield in layer 4", "Add stars in the empty layer."),
 ("selections", "apply the effect only to the bright parts", "Only affect the highlights."),
 ("transitions", "use a long dissolve for the next change", "Make the next transition a slow fade."),
 ("pilot", "start the auto-pilot full show", "Take over and run the show yourself."),
 ("pilot", "stop the auto-pilot", "Hand control back to me."),
 ("restraint", "do nothing and let it ride", "That's perfect, don't touch anything."),
]
MOVES = [c[1] for c in CASES]

def pick(model, request, order, plan):
    return lm.Ollama(model).choose(STATE, [MOVES[i] for i in order], request, plan)

if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else "hf.co/LiquidAI/LFM3-VL-2B-GGUF:Q4_K_M"
    plan = lm.plan(16, lm.ram_free_gb(), lm.on_battery())
    print("plan:", plan, flush=True)
    score, times, wrong = {}, [], []
    for seed in (1, 2):
        order = list(range(len(MOVES))); random.Random(seed).shuffle(order)
        for i, (kind, move, request) in enumerate(CASES):
            t = time.time()
            got = pick(model, request, order, plan)
            times.append(time.time() - t)
            ok = got is not None and order[got] == i
            s = score.setdefault(kind, [0, 0]); s[0] += ok; s[1] += 1
            if not ok:
                wrong.append(f"{request!r} -> {MOVES[order[got]] if got is not None else 'no answer'}")
    times.sort()
    right = sum(v[0] for v in score.values()); total = sum(v[1] for v in score.values())
    print(f"right {right}/{total} of {len(MOVES)} moves, median {times[len(times)//2]:.1f}s, slowest {times[-1]:.1f}s")
    for k, v in score.items():
        print(f"   {k:12s} {v[0]}/{v[1]}")
    for w in wrong[:14]:
        print("  x", w)
