"""Held-out requests for the compact context (stage.assistant_context) against the full manual. Scored with Stage's own
parse_answer; a request counts when the answer parses, nothing in it is rejected, and the commands do what was asked."""
import json, sys, time, threading, tempfile, pathlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "tests" / "stage"))      # the shows are built with the test helpers
from stage import assistant as a, assistant_backends as be, assistant_context as ctx, localmodel as lm
import test_stage_assistant_context as t

M = "clip/0/1/0/gen/"
def sets(c, path, test): return any(x["cmd"] == "set" and x.get("path") == path and isinstance(x.get("value"), (int, float)) and test(x["value"]) for x in c)
def has(c, **w): return any(all(x.get(k) == v for k, v in w.items()) for x in c)
def drv(c, test): return any(x["cmd"] == "driver_add" and test(x.get("path", ""), x.get("spec", {})) for x in c)
TASKS = [
 ("Set the tempo to 100.", lambda c: has(c, cmd="bpm", value=100)),
 ("Start the wormhole loop.", lambda c: has(c, cmd="launch_cell", layer=2, column=0)),
 ("Bring the camera right up close to the statue.", lambda c: sets(c, M + "close", lambda v: v >= 0.6)),
 ("Make the statue pulse with the kick drum.", lambda c: drv(c, lambda p, s: p.startswith(M) and s.get("kind") == "trigger" and s.get("source") == "kick")),
 ("Swap the kene loop for tide pools.", lambda c: has(c, cmd="launch_cell", layer=0, column=1)),
 ("Put a mirror effect on the rings.", lambda c: has(c, cmd="fx_add", target="layer/3", type="mirror") or has(c, cmd="fx_add", target="clip/0/3/0", type="mirror")),
 ("Take the glow off the kene layer.", lambda c: has(c, cmd="fx_remove", target="layer/0", index=0) or sets(c, "layer/0/fx/0/mix", lambda v: v == 0)),
 ("Make the statue layer blend with screen.", lambda c: has(c, cmd="layer_set", layer=1, blend="screen")),
 ("Slow the kene loop to half speed.", lambda c: sets(c, "clip/0/0/0/speed", lambda v: 0.4 <= v <= 0.6)),
 ("Fade the rings out completely.", lambda c: sets(c, "layer/3/opacity", lambda v: v <= 0.05) or sets(c, "clip/0/3/0/opacity", lambda v: v <= 0.05) or has(c, cmd="stop_layer", layer=3)),
 ("Stop the statue.", lambda c: has(c, cmd="stop_layer", layer=1)),
 ("Have the camera circle the statue the other way.", lambda c: sets(c, M + "orbit", lambda v: v < 0)),
 ("Make the kene layer's opacity breathe slowly, one sweep every 16 beats.", lambda c: drv(c, lambda p, s: p == "layer/0/opacity" and s.get("kind") == "lfo" and s.get("rate_beats") == 16)),
 ("Get column 1 ready for the next change.", lambda c: has(c, cmd="cue_column", column=1)),
 ("That's perfect, don't touch anything.", lambda c: c == []),
 ("Nice. Keep it exactly like this for now.", lambda c: c == []),
 ("Make the statue twice as big.", lambda c: sets(c, M + "size", lambda v: 1.5 <= v <= 3)),
 ("Turn the glow on the kene layer down to a quarter.", lambda c: sets(c, "layer/0/fx/0/mix", lambda v: 0.2 <= v <= 0.3) or sets(c, "layer/0/fx/0/amount", lambda v: 0.2 <= v <= 0.3)),
]

# ---- a second show and a second set of requests, written after the first set had been used to adjust the wording
def fill_b(eng):
    S = lambda **c: eng.submit(c, source="panel")
    S(cmd="slot_set", deck=0, layer=0, column=0, clip=t.clip("buddha", model=True))
    S(cmd="slot_set", deck=0, layer=2, column=0, clip=t.clip("neon_grid", "neon grid"))
    S(cmd="slot_set", deck=0, layer=2, column=2, clip=t.clip("embers"))
    S(cmd="slot_set", deck=0, layer=3, column=0, clip=t.clip("lotus"))
    S(cmd="slot_set", deck=0, layer=1, column=2, clip=t.clip("starfall"))
    t.run(eng, 0.1)
    for l in (0, 2, 3):
        S(cmd="launch_cell", deck=0, layer=l, column=0, unit="now")
    S(cmd="fx_add", target="layer/2", type="mirror")
    S(cmd="fx_add", target="layer/3", type="trails")
    t.run(eng, 3.0)
    assert not eng.live()["errors"], eng.live()["errors"]

B = "clip/0/0/0/gen/"
TASKS_B = [
 ("Drop the tempo to 90.", lambda c: has(c, cmd="bpm", value=90)),
 ("Bring in the starfall loop.", lambda c: has(c, cmd="launch_cell", layer=1, column=2)),
 ("Change the neon grid over to embers.", lambda c: has(c, cmd="launch_cell", layer=2, column=2)),
 ("Pull the camera all the way back from the 3D model.", lambda c: sets(c, B + "close", lambda v: v <= 0.15)),
 ("Make the lotus layer half transparent.", lambda c: sets(c, "layer/3/opacity", lambda v: 0.4 <= v <= 0.6) or sets(c, "clip/0/3/0/opacity", lambda v: 0.4 <= v <= 0.6)),
 ("Remove the trails from the lotus.", lambda c: has(c, cmd="fx_remove", target="layer/3", index=0)),
 ("Add edges to the neon grid.", lambda c: has(c, cmd="fx_add", target="layer/2", type="edges")),
 ("Use multiply blending on the lotus layer.", lambda c: has(c, cmd="layer_set", layer=3, blend="multiply")),
 ("Shrink the 3D model to half its size.", lambda c: sets(c, B + "size", lambda v: 0.4 <= v <= 0.6)),
 ("Kill the neon grid layer.", lambda c: has(c, cmd="stop_layer", layer=2) or sets(c, "layer/2/opacity", lambda v: v <= 0.05)),
 ("Make the mirror effect on the neon grid weaker, about 30 percent.", lambda c: sets(c, "layer/2/fx/0/mix", lambda v: 0.25 <= v <= 0.35)),
 ("Let the 3D model's size jump on every snare hit.", lambda c: drv(c, lambda p, s: p == B + "size" and s.get("kind") == "trigger" and s.get("source") == "snare")),
 ("This looks great, hands off.", lambda c: c == []),
 ("Don't change a thing.", lambda c: c == []),
 ("Run the neon grid at double speed.", lambda c: sets(c, "clip/0/2/0/speed", lambda v: 1.8 <= v <= 2.2)),
 ("Line up column 2 for the next change.", lambda c: has(c, cmd="cue_column", column=2)),
]
# ---- requests the full manual covers and the compact context does not list (does the short text lose them?)
TASKS_C = [
 ("Halve the tempo.", lambda c: has(c, cmd="half") or has(c, cmd="bpm", value=60)),
 ("Add another layer on top.", lambda c: has(c, cmd="layer_add")),
 ("Rename layer 1 to Statue.", lambda c: has(c, cmd="layer_set", layer=1, name="Statue")),
 ("Undo that last change.", lambda c: has(c, cmd="undo")),
 ("Put a starfield generator in layer 2, column 3.", lambda c: has(c, cmd="slot_from_generator", layer=2, column=3, generator="starfield")),
 ("Make layer 0 fade over 4 beats when its clip changes.", lambda c: any(x["cmd"] == "layer_set" and x.get("layer") == 0 and isinstance(x.get("transition"), dict) and x["transition"].get("beats") == 4 for x in c)),
 ("Mute the rings layer without stopping it (bypass).", lambda c: has(c, cmd="layer_set", layer=3, bypass=True)),
 ("Give the kene loop a slow spin motion.", lambda c: has(c, cmd="slot_motion", layer=0, column=0) or sets(c, "clip/0/0/0/rotate", lambda v: v != 0) or drv(c, lambda p, s: p == "clip/0/0/0/rotate")),
]
SETS = dict(a=(t.fill, TASKS), b=(fill_b, TASKS_B), c=(t.fill, TASKS_C))
WHICH = "a"

class Lib:
    def search(self, **k): return []

HYBRID = False
TARGET = "live"          # "next": what the Assistant gives a local model since it was kept to NEXT (argument `next`)
def prompts(compact):
    e = t.make(pathlib.Path(tempfile.mkdtemp())); SETS[WHICH][0](e)
    asst = a.Assistant(e, Lib(), poll=False)
    asst.written_out = HYBRID
    out = [asst._prompt(dict(text=req, mode="do", target=TARGET), [], compact=compact) for req, _ in SETS[WHICH][1]]
    asst.close(); e.close()
    return out

def run(label, backend, compact, timeout=300):
    ok = parsed = clean = 0; lat = []; fails = []
    ps = prompts(compact)
    TASKS = SETS[WHICH][1]
    for (req, good), p in zip(TASKS, ps):
        t0 = time.time()
        try:
            raw = backend.run(p, timeout, threading.Event())
        except Exception as ex:
            fails.append(f"{req[:30]} :: {type(ex).__name__} {str(ex)[:60]}"); continue
        lat.append(time.time() - t0)
        r = a.parse_answer(raw)
        parsed += bool(r["ok"])
        cmds = r.get("commands", []) if r["ok"] else []
        clean += bool(r["ok"] and not r["rejected"])
        try:
            right = bool(r["ok"] and not r["rejected"] and good(cmds))
        except Exception:
            right = False
        ok += right
        if not right:
            fails.append(f"{req[:34]} :: {json.dumps(cmds)[:110]} rej={[x['reason'][:40] for x in r.get('rejected', [])][:2]} {'' if r['ok'] else r.get('error')}")
    lat.sort()
    print(f"\n{label}: right {ok}/{len(TASKS)}, parsed {parsed}, nothing rejected {clean}, median {lat[len(lat)//2] if lat else 0:.1f} s, prompt {len(ps[0])} chars", flush=True)
    for f in fails: print("   -", f, flush=True)

if __name__ == "__main__":
    which = sys.argv[1]
    if which in SETS:
        WHICH = which; sys.argv.pop(1); which = sys.argv[1]
    if "next" in sys.argv:
        TARGET = "next"; sys.argv.remove("next")
    print("set", WHICH, *(["target next"] if TARGET == "next" else []), flush=True)
    if which == "local":
        for model in sys.argv[2:]:
            run(f"{model.split('/')[-1]} compact", be.OllamaBackend(model=model), True)
    elif which == "haiku":
        b = be.ClaudeCodeBackend(pathlib.Path(tempfile.mkdtemp()), model="haiku")
        if "hybrid" in sys.argv:
            HYBRID = True
            run("haiku full manual + the show's lines", b, False)
        else:
            for compact in (True, False):
                run(f"haiku {'compact' if compact else 'full manual'}", b, compact)
