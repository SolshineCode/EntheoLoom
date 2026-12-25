"""Does the small local model cue the right ready-made wall look (stage/mapping/wall_looks.py), and leave the wall alone when asked to?

Stage's own way from end to end: the text of stage.assistant_context for a made-up show on a mapped wall, the real back end (Ollama, on the processor), and the answer read and held to NEXT as in the program. Every
request is asked with the looks listed in three orders. Two sets: TUNE is what the words were worked on with; FINAL was written down before that and is for the number that is reported, once.

    python tools/eval/lookbench.py tune|final [model]"""
import json
import random
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage import assistant as A, assistant_backends as B, assistant_context as C, engine as E  # noqa: E402
from stage.clock import Clock  # noqa: E402
from stage.mapping import wall_looks as W  # noqa: E402

LEAVE = "nothing"
TUNE = (("Something is watching us, make it trippy", "eye"), ("Show the big eye", "eye"), ("Neon patterns please", "mandala"), ("Sacred geometry in neon, no hands", "mandala"),
        ("I want hands reaching out at people", "mandala_hands"), ("Neon with the hands coming out", "mandala_hands"), ("Quiet, like a temple", "sanctuary"), ("A deep corridor of arches", "sanctuary"),
        ("Just soft coloured light and shadows", "two_lamps"), ("Two lights moving around", "two_lamps"), ("Switch the wall look off", "off"),
        ("This is perfect, leave it", LEAVE), ("Don't touch anything right now", LEAVE), ("Keep it as it is", LEAVE))
FINAL = (("Let an eye stare at the crowd", "eye"), ("Can the wall look back at people?", "eye"), ("Ornaments and glowing lines please", "mandala"), ("Bright geometric patterns, nothing else", "mandala"),
         ("Let hands come out of the wall", "mandala_hands"), ("Patterns plus a pair of hands", "mandala_hands"), ("Open the cloth into a great hall", "sanctuary"), ("Something solemn, like a cathedral", "sanctuary"),
         ("Let lamps wander past the plants", "two_lamps"), ("I want shadows sweeping over the wall", "two_lamps"), ("Take the wall look away, only the film", "off"), ("No more room look please", "off"),
         ("Stay exactly like this", LEAVE), ("I love it, don't change a thing", LEAVE), ("Nothing to do right now", LEAVE), ("Dim the bottom layer", "layer 0"), ("Put a kaleidoscope on the bottom layer", "layer 0"))


def show():
    """A small show: two loops playing, one ready, three surfaces mapped, a wall look on."""
    now = [1000.0]
    d = Path(tempfile.mkdtemp())
    (d / "lib").mkdir()
    e = E.Engine(d / "lib", d / "state", clock=Clock(bpm=120.0, now=lambda: now[0]), now=lambda: now[0])
    clip = lambda i: dict(id=i, name=i.replace("-", " "), beats=4, frames=48, fps=24)
    for c in (dict(cmd="slot_set", deck=0, layer=0, column=0, clip=clip("ocean-waves")), dict(cmd="slot_set", deck=0, layer=1, column=0, clip=clip("fern-spiral")),
              dict(cmd="slot_set", deck=0, layer=0, column=1, clip=clip("tide-pools")), *[dict(cmd="surf", op="add")] * 3, dict(cmd="launch_cell", deck=0, layer=0, column=0, unit="now"),
              dict(cmd="launch_cell", deck=0, layer=1, column=0, unit="now"), dict(cmd="wall_look", name="two_lamps", unit="now", transition=dict(kind="cut", beats=0))):
        e.submit(c)
    for _ in range(90):
        now[0] += 1 / 30
        e.frame(1 / 30)
    return e


def verdict(answer, want):
    """(right?, what it did). Right is the one look and nothing else, or nothing at all, or a command for that layer alone."""
    r = A.parse_answer(answer)
    if not r["ok"]:
        return False, "unreadable"
    cmds = [c for c in r["commands"] if not A.next_refusal(c)]
    did = [c["name"] if c["cmd"] == "cue_look" else "layer 0" if "layer/0" in (str(c.get("path", "")) + str(c.get("target", ""))) or c.get("layer") == 0 else c["cmd"] for c in cmds]
    return did == ([] if want == LEAVE else [want]), "+".join(map(str, did)) or LEAVE


def main(which="tune", model=None):
    e = show()
    back, asked = B.OllamaBackend(model=model), dict(tune=TUNE, final=FINAL)[which]
    looks, right, groups, wrong, took = dict(W.LOOKS), 0, {}, [], []
    for order in range(3):
        names = list(looks)
        random.Random(order).shuffle(names)
        C._looks.LOOKS = {n: looks[n] for n in names}
        text = C.build(e.structure()[1], e.live(), mode="do", target="next")
        for q, want in asked:
            t = time.monotonic()
            ok, did = verdict(back.run(text + f"\nrequest: {q}\n", 180, threading.Event()), want)
            took.append(time.monotonic() - t)
            right += ok
            g = groups.setdefault(want, [0, 0])
            g[0], g[1] = g[0] + ok, g[1] + 1
            if not ok:
                wrong.append((q, want, did))
    C._looks.LOOKS = looks
    print(f"{which}, {back.model.split('/')[-1]}: right {right} of {3 * len(asked)}; text {len(text)} characters; median {statistics.median(took):.1f} s, slowest {max(took):.1f} s")
    print("   " + ", ".join(f"{k} {a}/{b}" for k, (a, b) in groups.items()))
    for w in sorted(set(wrong)):
        print(f"   wrong x{wrong.count(w)}: {w[0]!r} wanted {w[1]}, did {w[2]}")
    e.close()


if __name__ == "__main__":
    main(*sys.argv[1:3])
