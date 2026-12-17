"""How well does a small local model plan a theme show? Three themes, one fixed made-up library, three ways:

  rules     the rule planner alone (stage.themeshow.plan_rules): no model
  picks     the model picks the theme's words from lists (stage.themeshow.plan_with), the way Stage uses it; when it
            picks nothing usable the rule planner's plan is what comes out, and that is counted as a fallback
  freeform  the model is asked to write a whole storyboard as JSON, unaided (Stage never does this; it is measured
            here to show why). The answer goes through the same check as any plan (clean_plan)

usage:  python tools/eval/themebench.py [--json OUT.json] <ollama model> [<model> ...]
        python tools/eval/themebench.py --rules-only

The model runs on the processor only, with the threads Stage would give it (stage.localmodel.plan), through the same
call Stage makes (stage.localmodel.Ollama.choose). Nothing but this computer is asked. The library below is made up
for the benchmark (no file exists for any entry) and holds no personal data. What counts as "on the theme" for each
theme was decided by hand before the first run and is written down here: change it and the numbers change.
"""
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stage import localmodel as lm  # noqa: E402
from stage import themeshow as ts  # noqa: E402

CLIPS = [  # (id, name, tags)
    ("c01", "bone field", ["bones", "fossil"]), ("c02", "cave wall", ["cave", "fire", "handprints"]), ("c03", "savanna dawn", ["grass", "dawn", "plain"]),
    ("c04", "footprints", ["ash", "tracks", "walking"]), ("c05", "campfire", ["fire", "sparks", "night"]), ("c06", "stone tools", ["flint", "tool", "stone"]),
    ("c07", "deep blue", ["ocean", "waves", "calm"]), ("c08", "reef", ["coral", "fish", "water"]), ("c09", "jellyfish drift", ["jellyfish", "glow", "slow"]),
    ("c10", "kelp", ["seaweed", "green", "sway"]), ("c11", "abyss", ["dark", "deep", "particles"]), ("c12", "surface light", ["caustics", "light", "blue"]),
    ("c13", "dunes", ["sand", "wind", "dunes"]), ("c14", "red sun", ["sunset", "haze", "orange"]), ("c15", "night market", ["lanterns", "crowd", "tents"]),
    ("c16", "oasis", ["palms", "water", "desert"]), ("c17", "star field", ["stars", "night", "sky"]), ("c18", "sandstorm", ["dust", "wind", "storm"]),
    ("c19", "neon street", ["city", "neon", "rain"]), ("c20", "circuit", ["circuit", "grid", "digital"]), ("c21", "factory", ["machines", "gears", "metal"]),
    ("c22", "kaleidoscope", ["kaleidoscope", "pattern", "fast"]), ("c23", "tunnel", ["tunnel", "speed", "lines"]), ("c24", "forest floor", ["fern", "moss", "forest"]),
    ("c25", "snowfall", ["snow", "white", "slow"]), ("c26", "lava", ["lava", "red", "flow"]), ("c27", "clouds", ["clouds", "sky", "soft"]),
    ("c28", "strobe bars", ["strobe", "bars", "hard"]), ("c29", "ink", ["ink", "liquid", "black"]), ("c30", "mandala", ["mandala", "geometry", "gold"]),
]
MODELS = [  # (name, title, tags)
    ("gibbon_skull", "Gibbon skull", ["skull", "ape"]), ("orangutan_skull", "Orangutan skull", ["skull", "ape"]),
    ("early_human_skull", "Early human skull cast", ["skull", "hominin"]), ("hand_axe", "Hand axe", ["flint", "tool"]),
    ("life_mask", "Life mask of a man", ["face", "mask", "human"]), ("marble_bust", "Marble bust", ["bust", "portrait", "human"]),
    ("whale", "Humpback whale", ["whale", "sea"]), ("diving_helmet", "Diving helmet", ["helmet", "brass", "diver"]), ("shell", "Nautilus shell", ["shell", "spiral"]),
    ("camel", "Camel", ["camel", "animal"]), ("clay_jar", "Clay water jar", ["jar", "clay", "pottery"]), ("tent", "Nomad tent", ["tent", "cloth"]),
    ("robot_arm", "Robot arm", ["robot", "machine"]), ("temple_gate", "Temple gate", ["temple", "gate", "stone"]), ("lattice", "Lattice", ["geometry"]),
]
# For each theme: what is on it (decided by hand, before the first run), and for a theme that tells a story the groups
# its 3D models come in, earliest first. "Human Evolution" is in stage/themes.json with a story order; "Deep Ocean" is
# in it without one; "Desert caravan at dusk" is not in it at all (only "desert" matches one tag).
THEMES = {
    "Human Evolution": dict(on={"c01", "c02", "c03", "c04", "c05", "c06", "model:gibbon_skull", "model:orangutan_skull", "model:early_human_skull",
                                "model:hand_axe", "model:life_mask", "model:marble_bust"},
                            order=[{"model:gibbon_skull", "model:orangutan_skull"}, {"model:early_human_skull", "model:hand_axe"},
                                   {"model:life_mask", "model:marble_bust"}]),
    "Deep Ocean": dict(on={"c07", "c08", "c09", "c10", "c11", "c12", "model:whale", "model:diving_helmet", "model:shell"}, order=None),
    "Desert caravan at dusk": dict(on={"c13", "c14", "c15", "c16", "c17", "c18", "model:camel", "model:clay_jar", "model:tent"}, order=None),
}
CHAPTERS = 5


def index():
    return ts.index([dict(id=i, name=n, tags=t) for i, n, t in CLIPS], [dict(name=n, title=t, tags=g, license="CC0") for n, t, g in MODELS])


def score(plan, truth):
    """What a plan shows against the hand-made truth: precision (the share of what it shows that is on the theme),
    how many different on-theme things it shows, and for a story theme whether its models come in the story's order."""
    shown = [i["id"] for ch in plan["chapters"] for i in ch["items"]]
    uniq = list(dict.fromkeys(shown))
    on = [i for i in uniq if i in truth["on"]]
    out = dict(chapters=len(plan["chapters"]), shown=len(uniq), on_theme=len(on), precision=round(len(on) / len(uniq), 2) if uniq else 0.0,
               fillers=plan.get("fillers", 0), order=None)
    if truth["order"]:
        rank = {m: k for k, group in enumerate(truth["order"]) for m in group}
        seq = [rank[i["id"]] for ch in plan["chapters"] for i in ch["items"] if i["kind"] == "model" and i["id"] in rank]
        pairs = list(zip(seq, seq[1:]))
        out["order"] = round(sum(1 for a, b in pairs if a <= b) / len(pairs), 2) if pairs else None
    return out


def freeform(model, theme, idx, pl):
    """Unaided: ask for a whole storyboard as JSON, then check it like any plan."""
    listing = "\n".join(f"{i['id']}: {i['title']} ({', '.join(i['words'][:6])})" for i in idx.values())
    prompt = (f"You plan a light show with the theme \"{theme}\".\nThese are the things you may show (id: name (words)):\n{listing}\n\n"
              f"Write a storyboard of {CHAPTERS} chapters that tells the theme's story in order. Each chapter shows 1 or 2 things: at most one id "
              "that starts with model: and at most one other id. Use only ids from the list. Answer as JSON: "
              '{"theme": "...", "chapters": [{"title": "...", "style": "calm" | "flow" | "peak", "items": ["id", "id"]}]}')
    body = dict(model=model, prompt=prompt, stream=False, think=False, keep_alive="2m", format="json",
                options=dict(num_gpu=pl.num_gpu, num_thread=pl.threads, temperature=0.0, num_ctx=4096, num_predict=500))
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=600) as r:
            text = json.loads(r.read())["response"]
        raw = json.loads(text)
    except Exception as ex:
        return None, f"no JSON: {type(ex).__name__}", time.time() - t, None
    try:
        return ts.clean_plan(dict(raw, theme=theme) if isinstance(raw, dict) else raw, idx), "", time.time() - t, raw
    except ValueError as ex:
        return None, str(ex), time.time() - t, raw


def run(models, rules_only=False):
    idx = index()
    pl = lm.plan(os.cpu_count(), lm.ram_free_gb(), False)
    out = dict(date=time.strftime("%Y-%m-%d"), chapters=CHAPTERS, library=dict(clips=len(CLIPS), models=len(MODELS)), threads=pl.threads,
               num_gpu=pl.num_gpu, themes={k: dict(on=len(v["on"]), story=bool(v["order"])) for k, v in THEMES.items()}, rules={}, models={})
    print(f"library: {len(CLIPS)} clips, {len(MODELS)} 3D models; {CHAPTERS} chapters; a plan can show at most {2 * CHAPTERS} things")
    for theme, truth in THEMES.items():
        plan = ts.plan_rules(dict(theme=theme, chapters=CHAPTERS), idx)
        out["rules"][theme] = dict(score(plan, truth), plan=[[i["id"] for i in ch["items"]] for ch in plan["chapters"]])
        s = out["rules"][theme]
        print(f"rules     {theme:24s} on theme {s['on_theme']}/{s['shown']} shown (precision {s['precision']}), fillers {s['fillers']}, story order {s['order']}")
    if rules_only:
        return out
    for model in models:
        client = lm.Ollama(model)
        res = out["models"][model] = dict(picks={}, freeform={})
        for theme, truth in THEMES.items():
            times = []

            def chooser(question, options):
                t = time.time()
                a = client.choose("(a show is being planned: nothing plays yet)", list(options), question, pl)
                times.append(time.time() - t)
                return a
            plan, asked = ts.plan_with(chooser, dict(theme=theme, chapters=CHAPTERS), idx)
            words = [a["options"][a["answer"]] for a in asked if a["used"] and "fits the theme" in a["question"] and a["options"][a["answer"]] != "none of these"]
            s = dict(score(plan, truth), planner=plan["planner"], fallback=plan["planner"] != "model", asked=len(asked), usable=sum(1 for a in asked if a["used"]),
                     words=words, seconds=round(sum(times), 1), median_s=round(sorted(times)[len(times) // 2], 1) if times else None,
                     plan=[[i["id"] for i in ch["items"]] for ch in plan["chapters"]])
            res["picks"][theme] = s
            print(f"picks     {theme:24s} on theme {s['on_theme']}/{s['shown']} shown (precision {s['precision']}), fillers {s['fillers']}, story order {s['order']}, "
                  f"{'FELL BACK to the rules' if s['fallback'] else 'words: ' + ', '.join(words)}; asked {s['asked']} ({s['usable']} usable), {s['seconds']} s", flush=True)
            plan, why, took, raw = freeform(model, theme, idx, pl)
            f = dict(valid=plan is not None, error=why[:160], seconds=round(took, 1), raw=raw if plan is None else None)
            if plan is not None:
                f.update(score(plan, truth), plan=[[i["id"] for i in ch["items"]] for ch in plan["chapters"]])
            res["freeform"][theme] = f
            print(f"freeform  {theme:24s} " + (f"VALID: on theme {f['on_theme']}/{f['shown']} shown (precision {f['precision']}), story order {f['order']}"
                                               if plan is not None else f"REFUSED by the plan check: {why[:110]}") + f"; {f['seconds']} s", flush=True)
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    dest = None
    if "--json" in args:
        k = args.index("--json")
        dest = args[k + 1]
        del args[k:k + 2]
    rules_only = "--rules-only" in args
    result = run([a for a in args if not a.startswith("--")], rules_only)
    if dest:
        Path(dest).write_text(json.dumps(result, indent=1), encoding="utf-8")
