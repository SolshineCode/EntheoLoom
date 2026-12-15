"""Context engineering for writing commands: real paths from the show, one line per possible command, worked examples
that are not among the tests, no placeholders. Same ten requests and validator as djbench."""
import json, sys, time, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import djwide as w
import djbench as b
from stage import localmodel as lm

ENGINEERED = """You control a live visuals show. Answer with ONE JSON object: {"mode":"do","say":"...","commands":[...]}
If the request asks for no change, commands is [].

THE SHOW NOW (numbers are exactly what commands use)
- layer 0: playing loop "kene" (column 0)
- layer 1: playing 3D MODEL gwaneum (column 0)
- layer 2: loop "wormhole" ready in column 0, not playing
- layer 3: empty
- tempo 120

EVERY COMMAND YOU CAN USE, written for this show (copy a line, change only the numbers)
opacity of the kene layer:        {"cmd":"set","path":"layer/0/opacity","value":1.0}
opacity of the 3D model layer:    {"cmd":"set","path":"layer/1/opacity","value":1.0}
blend of the 3D model layer:      {"cmd":"layer_set","layer":1,"blend":"add"}        (alpha, add, screen or multiply)
tempo:                            {"cmd":"bpm","value":120}
launch the wormhole loop:         {"cmd":"launch_cell","deck":0,"layer":2,"column":0}
cue a column (0 is the first):    {"cmd":"cue_column","deck":0,"column":0}
effect on the kene layer:         {"cmd":"fx_add","target":"layer/0","type":"kaleidoscope"}   (kaleidoscope, mirror, glow, hue, edges, tile, trails)
camera close over the 3D model:   {"cmd":"set","path":"clip/0/1/0/gen/close","value":0.9}    (0 far, 1 touching)
camera circles the 3D model:      {"cmd":"set","path":"clip/0/1/0/gen/orbit","value":0.3}    (-1 to 1)
3D model size:                    {"cmd":"set","path":"clip/0/1/0/gen/size","value":1.0}
pulse on the kick drum:           {"cmd":"driver_add","path":"clip/0/1/0/gen/size","spec":{"kind":"trigger","source":"kick","amount":0.5}}
slow repeating sweep of a value:  {"cmd":"driver_add","path":"clip/0/0/0/hue","spec":{"kind":"lfo","mode":"range","lo":-1,"hi":1,"rate_beats":8,"shape":"sine"}}

EXAMPLES
request: Make the statue layer barely visible.
{"mode":"do","say":"Dimmed.","commands":[{"cmd":"set","path":"layer/1/opacity","value":0.15}]}
request: Lovely, leave it.
{"mode":"do","say":"Holding.","commands":[]}
request: Make the kene layer glow.
{"mode":"do","say":"Glow on.","commands":[{"cmd":"fx_add","target":"layer/0","type":"glow"}]}
"""

def ask(model, prompt):
    plan = lm.plan(16, lm.ram_free_gb(), lm.on_battery())
    body = dict(model=model, prompt=prompt, stream=False, format="json", think=False, keep_alive="2m",
                options=dict(num_gpu=0, num_thread=plan.threads, temperature=0.0, num_ctx=4096, num_predict=300))
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    lm.lower_runners()
    return d.get("response", ""), d.get("eval_count", 0), d.get("eval_duration", 1) / 1e9, 0

# restraint is part of the test now
b.TASKS = b.TASKS + [("That's perfect, don't touch anything.", lambda c: c == [])]
for model in sys.argv[1:]:
    b.run(f"{model.split('/')[-1][:22]}, engineered", lambda p, m=model: ask(m, p), ENGINEERED, n=len(b.TASKS))

    # the menu, with the same care about restraint
    MOVES = [c[1] for c in w.CASES]
    hint = "\nIf the request says the show is good or asks for no change, the answer is the 'do nothing' move."
    idx = [i for i, c in enumerate(w.CASES) if c[0] in ("restraint",)][0]
    import random
    ok = 0
    reqs = ["That's perfect, don't touch anything.", "Leave it exactly like this.", "Hold it there, this is lovely.", "No changes for now."]
    for seed, req in enumerate(reqs):
        order = list(range(len(MOVES))); random.Random(seed).shuffle(order)
        got = lm.Ollama(model).choose(w.STATE + hint, [MOVES[i] for i in order], req, lm.plan(16, lm.ram_free_gb(), lm.on_battery()))
        ok += got is not None and order[got] == idx
    print(f"      menu restraint with a one-line hint: {ok}/{len(reqs)}", flush=True)
