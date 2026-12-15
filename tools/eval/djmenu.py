"""The other design for a tiny model: Stage lists the valid moves, the model only picks a number. CPU only."""
import json, random, sys, time, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import djbench as b

MOVES = []          # (words the model reads, the request index it answers or None)
def move(words, task=None): MOVES.append((words, task))
move("set the 3D model layer's opacity to half", 0); move("set the 3D model layer's opacity to full"); move("set the kene loop layer's opacity to half")
move("add a kaleidoscope effect to the kene loop layer", 1); move("add a mirror effect to the kene loop layer"); move("add a kaleidoscope effect to the 3D model layer")
move("fly the camera down close over the 3D model", 2); move("fly the camera back out to see the whole model")
move("make the 3D model's size pulse on the kick drum", 3); move("make the 3D model glow on the kick drum")
move("set the tempo to 100", 4); move("set the tempo to 140")
move("cue the third column", 5); move("cue the second column")
move("sweep the kene loop's hue once every 32 beats", 6); move("sweep the kene loop's hue once every 4 beats")
move("launch the wormhole loop", 7); move("launch the kene loop")
move("set the 3D model layer to add blend", 8); move("set the 3D model layer to screen blend")
move("circle the camera round the 3D model", 9); move("spin the 3D model faster")
move("do nothing")

def pick(model, request, order):
    menu = "\n".join(f"{n}. {MOVES[i][0]}" for n, i in enumerate(order, 1))
    prompt = f"You are the VJ.\nCurrent show:\n{b.STATE}\n\nPossible moves:\n{menu}\n\nThe request: {request}\nAnswer with the number of the one move that does it, as JSON: {{\"move\": <number>}}"
    body = dict(model=model, prompt=prompt, stream=False, think=False, keep_alive="2m",
                format={"type": "object", "properties": {"move": {"type": "integer", "minimum": 1, "maximum": len(order)}}, "required": ["move"]},
                options=dict(num_gpu=0, num_thread=4, temperature=0.0, num_ctx=4096, num_predict=40))
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=400) as r:
        reply = json.loads(r.read())
    return json.loads(reply["response"])["move"]

for model in sys.argv[1:]:
    ok = n = 0; times = []
    for seed in (1, 2, 3):                      # three shuffles of the list: a model that favours a position cannot pass
        order = list(range(len(MOVES))); random.Random(seed).shuffle(order)
        for task, (request, _) in enumerate(b.TASKS):
            t = time.time()
            try:
                choice = pick(model, request, order)
                ok += MOVES[order[choice - 1]][1] == task
            except Exception as e:
                print("  error", type(e).__name__, str(e)[:60])
            n += 1; times.append(time.time() - t)
    times.sort()
    print(f"{model.split('/')[-1]:32s} picked right {ok}/{n} of {len(MOVES)} moves  median {times[len(times)//2]:.1f}s", flush=True)
