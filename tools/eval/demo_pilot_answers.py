"""Demo pilot answers: the numbered plain-text menu against answers by name held to the menu by a JSON schema (and,
optionally, with clip descriptions). Local model only, through stage.demo_pilot.OllamaAsk (processor, few threads).

Two measures, the same fixed scenes and seeds for every arm:
  scenes  20 fixed scenes (seeded): one question each (with the pilot's one strict retry). Valid-answer rate on the
          first ask and after the retry, and how often the answer is a required clip not shown yet.
  runs    whole pilot runs against a fake Stage (every launch lands): required clips the model chose itself against
          those the pilot had to force.

  python tools/eval/demo_pilot_answers.py --out docs/research/demo_pilot_answers/result.json [--runs 5]
      [--vision-library DIR]   (a library whose clips have thumbnails: adds the "constrained+vision" arm)
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stage import demo_pilot as dp  # noqa: E402
from stage import localmodel as lm  # noqa: E402

REQUIRED = ["bead-eagles", "deer-woman-s-haunting-justice-scene-4b", "crystals-hypercube-tunnel-4b",
            "people-dancing-89e8f5a7-4b"]
EXTRAS = ["lotus-mandala-neon-s1-8b", "metatron-gold-s1-8b", "geometric-tunnel-4b", "kene-earth-s1-8b"]
LIBRARY = REQUIRED + EXTRAS
SCENES = 20


def scenes(n=SCENES):
    """[(scene, played, menu)] made from fixed seeds: what shows, which required clips have played, the menu."""
    out = []
    for i in range(n):
        rng = random.Random(1000 + i)
        played = rng.sample(REQUIRED, rng.randint(0, len(REQUIRED) - 1))
        shown = rng.randint(0, 2)
        scene = {}
        for layer in range(shown):
            pool = [c for c in played + EXTRAS if c not in scene.values()]
            scene[layer] = rng.choice(pool)
        todo = [c for c in REQUIRED if c not in played]
        menu = dp.build_menu(LIBRARY if scene else REQUIRED, scene, todo, rng, allow_nothing=bool(scene))
        out.append((scene, played, menu))
    return out


class FakeStage:
    def __init__(self):
        self.playing = {}

    def post(self, cmds):
        for c in cmds:
            if c.get("cmd") == "launch_cell":
                self.playing[str(c["layer"])] = {"cell": [0, c["column"]]}
        return True

    def live(self):
        return {"fps": 60.0, "transport": {"playing": self.playing}}


def one_scene(ask, constrained, descriptions, scene, played, menu):
    p = dp.Pilot(REQUIRED, EXTRAS, ask, lambda c: True, rng=random.Random(0), log=lambda s: None, sleep=lambda s: None,
                 constrained=constrained, descriptions=descriptions)
    p.scene, p.played = dict(scene), list(played)
    todo = [c for c in REQUIRED if c not in played]
    t0 = time.perf_counter()
    pick, raws, err, held = p._answer(menu)
    secs = time.perf_counter() - t0
    first = None
    if raws:                                          # was the first answer valid on its own?
        if constrained and held:
            first = _held_answer(raws[0]) in [o.label for o in menu]
        else:
            first = dp.parse_answer(raws[0], menu) is not None
    opt = menu[pick - 1] if pick else None
    return dict(scene=dp.scene_text(scene), todo=todo, menu=[o.label for o in menu], raws=raws, error=err,
                constrained_path=held, valid_first=bool(first), valid=pick is not None, pick=pick,
                choice=opt.label if opt else None, unseen_required=bool(opt and opt.kind == "play" and opt.clip in todo),
                unseen_offered=any(o.kind == "play" and o.clip in todo for o in menu), seconds=round(secs, 2))


def _held_answer(raw):
    try:
        a = json.loads(raw).get("answer")
        return a if isinstance(a, str) else None
    except (ValueError, AttributeError):
        return None


def one_run(ask, constrained, descriptions, seed):
    st, lines = FakeStage(), []
    p = dp.Pilot(REQUIRED, EXTRAS, ask, st.post, st.live, layers=2, rng=random.Random(seed), log=lines.append,
                 sleep=lambda s: None, settle=0.0, constrained=constrained, descriptions=descriptions)
    rep = p.run(len(p.library) + 3, 0.0)
    ticks = [json.loads(x) for x in lines if '"tick"' in x]
    return dict(seed=seed, played=rep.played, forced=rep.forced, by_model=[c for c in rep.played if c not in rep.forced],
                skipped=rep.skipped, missing=rep.missing, asked=sum(1 for t in ticks if not t["forced"]),
                ticks=ticks)


def summary(rows, runs):
    n = len(rows)
    offered = [r for r in rows if r["unseen_offered"]]
    by_model = sum(len(r["by_model"]) for r in runs)
    forced = sum(len(r["forced"]) for r in runs)
    return dict(scenes=n, valid_first=sum(r["valid_first"] for r in rows), valid=sum(r["valid"] for r in rows),
                unseen_required_picks=sum(r["unseen_required"] for r in offered), unseen_offered=len(offered),
                mean_seconds=round(sum(r["seconds"] for r in rows) / max(n, 1), 2),
                runs=len(runs), required_by_model=by_model, required_forced=forced,
                skipped_ticks=sum(r["skipped"] for r in runs), missing=sum(len(r["missing"]) for r in runs))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=lm.DEFAULT_MODEL)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--vision-library", default=None)
    o = ap.parse_args(argv)
    ask = dp.OllamaAsk(o.model)
    version = None
    try:
        version = lm._get(lm.OLLAMA_URL + "/api/version", 3.0).get("version")
    except Exception:
        pass
    ask("Answer with only the number 1.", strict=True)                       # load the model before timing
    arms = [("numbered", False, {}), ("constrained", True, {})]
    if o.vision_library:
        from stage import clipdesc
        vl = lm.Ollama(o.model)
        descs = clipdesc.descriptions(o.vision_library, LIBRARY, lambda j: vl.describe(j, ask.plan), o.model)
        arms.append(("constrained+vision", True, descs))
    fixed = scenes()
    result = dict(model=o.model, ollama=version, threads=ask.plan.threads, required=REQUIRED, extras=EXTRAS, arms={})
    for name, constrained, descs in arms:
        rows = [one_scene(ask, constrained, descs, *s) for s in fixed]
        runs = [one_run(ask, constrained, descs, 2000 + k) for k in range(o.runs)]
        result["arms"][name] = dict(summary=summary(rows, runs), descriptions=descs, scenes=rows, runs=runs)
        print(name, json.dumps(result["arms"][name]["summary"]), flush=True)
    out = Path(o.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), "utf-8")


if __name__ == "__main__":
    main()
