"""Which small model can DJ? Ten requests, scored with Stage's own validator (stage.assistant.parse). Models run on the CPU."""
import json, re, shutil, subprocess, sys, time, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage import assistant as a

parse = next(getattr(a, n) for n in dir(a) if (getattr(a, n).__doc__ or "").startswith("Extract and validate") )

STATE = """tempo 120. 4 layers, 3 columns.
layer 0: playing column 0 (loop "kene"), opacity 1
layer 1: playing column 0 (3D MODEL gwaneum, controls at clip/0/1/0/gen/<name>), opacity 1, blend alpha
layer 2: empty at column 0, loop "wormhole" ready; opacity 1
layer 3: empty"""

SHORT = """You are the VJ. Reply with ONE JSON object only: {"mode":"do","say":"<short>","commands":[...]}
Layers, columns and decks count from 0 (the person counts from 0 too). Commands:
{"cmd":"set","path":P,"value":number}
{"cmd":"bpm","value":number}
{"cmd":"launch_cell","deck":0,"layer":L,"column":C}
{"cmd":"cue_column","column":C}
{"cmd":"layer_set","layer":L,"blend":"alpha|add|screen|multiply"}
{"cmd":"fx_add","target":"layer/L","type":"kaleidoscope|mirror|glow|hue|edges|tile|trails"}
{"cmd":"driver_add","path":P,"spec":S}
 S is {"kind":"trigger","source":"kick","amount":0.5} (pulse on the drum) or {"kind":"lfo","mode":"range","lo":a,"hi":b,"rate_beats":n,"shape":"sine"} (slow sweep)
Paths: layer/L/opacity (0..1); clip/0/L/C/hue (-1..1); 3D model: clip/0/1/0/gen/NAME where NAME is size (0.1..3), glow (0..1),
close (0..1, camera flies down to the surface), aim_x and aim_y (-1..1, spot to fly to), orbit (-1..1, camera circles the spot),
glide (0..1, smooth movement)."""

M = "clip/0/1/0/gen/"
def has(cmds, **want):
    return any(all(c.get(k) == v for k, v in want.items()) for c in cmds)
def setv(cmds, path, test):
    return any(c["cmd"] == "set" and c.get("path") == path and test(c.get("value")) for c in cmds)
def drv(cmds, test):
    return any(c["cmd"] == "driver_add" and test(c.get("path", ""), c.get("spec", {})) for c in cmds)
TASKS = [
    ("Bring the 3D model's layer down to half opacity.", lambda c: setv(c, "layer/1/opacity", lambda v: 0.4 <= v <= 0.6)),
    ("Put a kaleidoscope effect on the layer playing the kene loop.", lambda c: has(c, cmd="fx_add", type="kaleidoscope") and any(str(x.get("target", "")).strip("/") == "layer/0" or x.get("layer") == 0 for x in c)),
    ("Fly the camera close over the 3D model, smoothly.", lambda c: setv(c, M + "close", lambda v: v > 0.5)),
    ("Make the 3D model pulse in size on the kick drum.", lambda c: drv(c, lambda p, s: p == M + "size" and s.get("kind") == "trigger")),
    ("Set the tempo to 100.", lambda c: has(c, cmd="bpm", value=100)),
    ("Cue the third column (column index 2) ready for the next change.", lambda c: has(c, cmd="cue_column", column=2)),
    ("Sweep the hue of the kene loop slowly, once every 32 beats.", lambda c: drv(c, lambda p, s: ("hue" in p or "/fx/" in p) and s.get("rate_beats") == 32)),
    ("Launch the wormhole loop.", lambda c: has(c, cmd="launch_cell", layer=2, column=0)),
    ("Make the 3D model's layer blend additively.", lambda c: has(c, cmd="layer_set", layer=1, blend="add")),
    ("Circle the camera around the model while staying close to it.", lambda c: (setv(c, M + "orbit", lambda v: v != 0) or drv(c, lambda p, s: p == M + "orbit"))),
]

def ollama(model, prompt, ctx):
    body = dict(model=model, prompt=prompt, stream=False, format="json", think=False, keep_alive="2m",
                options=dict(num_gpu=0, num_thread=4, temperature=0.2, num_ctx=ctx, num_predict=500))
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    from stage import localmodel as lm
    lm.lower_runners()
    return d.get("response", ""), d.get("eval_count", 0), d.get("eval_duration", 1) / 1e9, d.get("prompt_eval_count", 0)

def haiku(prompt):
    import tempfile
    work = Path(tempfile.gettempdir()) / "entheoloom_eval_haiku"; work.mkdir(exist_ok=True)      # an empty folder: no project files are read
    r = subprocess.run([shutil.which("claude"), "-p", "--model", "haiku", "--tools", "", "--strict-mcp-config"], input=prompt.encode("utf-8"),
                       capture_output=True, cwd=work, timeout=300)
    return r.stdout.decode("utf-8", "replace"), 0, 0, 0

def run(label, call, manual, n=len(TASKS)):
    ok = valid = parsed = 0; times = []; fails = []; rate = []
    for req, good in TASKS[:n]:
        prompt = f"{manual}\n\n=== CURRENT STATE ===\n{STATE}\n\n=== REQUEST (mode do, apply to live) ===\n{req}\n"
        t = time.time()
        try:
            text, toks, secs, _ = call(prompt)
        except Exception as e:
            fails.append(f"{req[:25]}: {type(e).__name__} {e}"[:90]); continue
        times.append(time.time() - t)
        if secs: rate.append(toks / secs)
        r = parse(text)
        parsed += r["ok"]
        cmds = r.get("commands", [])
        valid += bool(r["ok"] and cmds and not r["rejected"])
        try:
            done = bool(r["ok"] and good(cmds))
        except Exception:
            done = False
        ok += done
        if not done:
            fails.append(f"{req[:28]}: " + (r.get("error") or json.dumps(r.get("rejected") or cmds)[:110]))
    times.sort()
    print(f"{label:34s} done {ok}/{n}  all-valid {valid}/{n}  parsed {parsed}/{n}  median {times[len(times)//2] if times else 0:.1f}s"
          + (f"  {sum(rate)/len(rate):.0f} tok/s" if rate else ""), flush=True)
    for f in fails[:4]:
        print("     ", f, flush=True)

FULL = a.build_manual()
print("short manual", len(SHORT), "chars; full manual", len(FULL), "chars", flush=True)
for which in (sys.argv[1:] if __name__ == "__main__" else []):
    if which == "haiku":
        run("claude haiku, full manual", haiku, FULL)
    else:
        model, man = which.split("@")
        run(f"{model.split('/')[-1]}, {man}", lambda p, m=model, c=(4096 if man == "short" else 16384): ollama(m, p, c), SHORT if man == "short" else FULL)
