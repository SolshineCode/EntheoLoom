"""Which local model should pick the pilot's clips? `entheoloom model-bench` measures it instead of guessing.

Every model gets the same seeded scenes: a short shuffled list of clips (and "do nothing") with at least one required
clip that has not been seen yet, asked with the demo pilot's own prompt. For each model it reports:

  valid       share of answers that name an option on the list (first try, no retry)
  first       how often option 1 is picked, against chance (1 / options): a weak model says "1" whatever the list is
  required    how often a required, unseen clip is picked, against chance
  latency     median and 95th percentile seconds per pick (the model already loaded; the first load is not timed)
  memory      the model's size in memory while loaded, from Ollama's /api/ps

The model runs on the processor only, on few threads (default 2, like a small tablet), loopback only. `--constrained
on` asks for JSON whose one field must be one of the options' own text (Ollama's `format` with a JSON-schema enum), so
the answer cannot be off the list; `off` asks for plain text the pilot parses; `both` (the default) runs each.

Timings are only meaningful on the machine that will play: run it on the tablet itself."""
import argparse
import json
import os
import platform
import random
import sys
import time
import urllib.request

from . import demo_pilot as dp
from . import localmodel as lm

SEED = 2026
SCENES = 40
THREADS = 2                      # like a 2-core tablet processor
TIMEOUT_S = 180.0                # a slow tablet may need a while for the first token
REQUIRED = ["mandala_bloom", "ring_tunnel", "metatron", "ocean_glass", "fire_lotus", "star_field"]
EXTRAS = ["neon_grid", "soft_smoke", "crystal_cave", "aurora", "city_street", "spiral_drift"]

# What the bench runs with no --models: the installed default family, then small models for Lean Mode.
MODEL_NOTES = {
    lm.DEFAULT_MODEL: dict(size_gb=1.3, licence="LFM Open License v1.0", page="https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF"),
    "hf.co/LiquidAI/LFM3-1.7B-GGUF:Q4_K_M": dict(size_gb=1.1, licence="LFM Open License v1.0",
                                                 page="https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF"),
    "hf.co/LiquidAI/LFM2.5-2.6B-GGUF:Q4_K_M": dict(size_gb=1.7, licence="LFM Open License v1.0",
                                                   page="https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF"),
    "hf.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF:Q4_K_M": dict(size_gb=0.73, licence="LFM Open License v1.0",
                                                            page="https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF"),
    "hf.co/LiquidAI/LFM2-700M-GGUF:Q4_K_M": dict(size_gb=0.47, licence="LFM Open License v1.0",
                                                 page="https://huggingface.co/LiquidAI/LFM2-700M-GGUF"),
    "hf.co/LiquidAI/LFM2.5-350M-GGUF:Q4_K_M": dict(size_gb=0.23, licence="LFM Open License v1.0",
                                                   page="https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF"),
    "gemma3:270m": dict(size_gb=0.29, licence="Gemma Terms of Use", page="https://ollama.com/library/gemma3"),
    "qwen3.5:0.8b": dict(size_gb=1.0, licence="Apache 2.0", page="https://ollama.com/library/qwen3.5"),
}
CANDIDATES = list(MODEL_NOTES)
# Small enough for a 4 GB tablet, to be measured there before one becomes Lean Mode's default (see docs/research/model_bench).
# Best first, from the laptop run of 2026-12-18.
LEAN_CANDIDATES = ["hf.co/LiquidAI/LFM2-700M-GGUF:Q4_K_M", "hf.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF:Q4_K_M"]


# ------------------------------------------------------------------------------------------------ scenes
def _option(label):
    return dp.Option("nothing") if label == "do nothing" else dp.Option("play", label)


def constrained_prompt(scene, menu):
    lines = "\n".join(f"{i}. {o.label}" for i, o in enumerate(menu, 1))
    return (f"You choose the next clip for a live visuals show. {dp.scene_text(scene)}\nOptions:\n{lines}\n"
            'Answer as JSON with the text of the one option you choose: {"choice": "<option>"}')


def make_scenes(n, seed=SEED):
    """`n` scenes, the same for the same seed: {scene, menu, required, prompt, prompt_json}. `required`: the required
    clips on the menu that are not on screen."""
    rng = random.Random(seed)
    library = REQUIRED + EXTRAS
    out = []
    for _ in range(n):
        todo = rng.sample(REQUIRED, rng.randint(1, len(REQUIRED)))
        shown = rng.sample([c for c in library if c not in todo], rng.randint(0, 2))
        scene = {layer: clip for layer, clip in enumerate(shown)}
        menu = dp.build_menu(library if scene else REQUIRED, scene, todo, rng, allow_nothing=bool(scene))
        labels = [o.label for o in menu]
        out.append(dict(scene=scene, menu=labels, required=[c for c in labels if c in todo],
                        prompt=dp.prompt_for(scene, menu), prompt_json=constrained_prompt(scene, menu)))
    return out


# ------------------------------------------------------------------------------------------------ metrics
def percentile(values, p):
    """Linear between the sorted points (as numpy's default); None for no values."""
    v = sorted(values)
    if not v:
        return None
    k = (len(v) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def metrics(scenes, picks, latencies):
    """`picks`: the 1-based position picked in each scene, or None for an answer that is not on the list."""
    valid = [(s, p) for s, p in zip(scenes, picks) if p is not None]
    first_rate = _mean([1.0 if p == 1 else 0.0 for _, p in valid])
    first_chance = _mean([1.0 / len(s["menu"]) for s, _ in valid])
    return dict(
        n=len(scenes), valid=len(valid), valid_rate=len(valid) / len(scenes) if scenes else 0.0,
        first_rate=first_rate, first_chance=first_chance,
        first_bias=first_rate / first_chance if first_rate is not None and first_chance else None,
        required_rate=_mean([1.0 if s["menu"][p - 1] in s["required"] else 0.0 for s, p in valid]),
        required_chance=_mean([len(s["required"]) / len(s["menu"]) for s, _ in valid]),
        position_rates=[sum(1 for _, p in valid if p == k) / len(valid) for k in range(1, 6)] if valid else None,
        latency_p50=percentile(latencies, 50), latency_p95=percentile(latencies, 95))


# ------------------------------------------------------------------------------------------------ asking Ollama
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with _DIRECT.open(req, timeout=timeout) as r:
        return json.loads(r.read())


def _get(url, timeout):
    with _DIRECT.open(url, timeout=timeout) as r:
        return json.loads(r.read())


def _body(model, prompt, threads, num_predict, fmt=None):
    body = dict(model=model, prompt=prompt, stream=False, think=False, keep_alive="5m",
                options=dict(num_gpu=0, num_thread=int(threads), temperature=0.0, num_ctx=2048, num_predict=num_predict))
    if fmt is not None:
        body["format"] = fmt
    return body


def choice_schema(labels):
    return {"type": "object", "properties": {"choice": {"type": "string", "enum": list(labels)}}, "required": ["choice"]}


def read_choice(raw, labels):
    """The 1-based place of the option a constrained answer names, or None."""
    try:
        choice = json.loads(raw).get("choice")
    except (ValueError, AttributeError):
        return None
    return labels.index(choice) + 1 if isinstance(choice, str) and choice in labels else None


def ask_one(post, model, scene, constrained, threads=THREADS, url=lm.OLLAMA_URL):
    """(pick or None, raw answer) for one scene. Raises when Ollama cannot be asked."""
    labels = scene["menu"]
    if constrained:
        body = _body(model, scene.get("prompt_json") or scene["prompt"], threads, 40, choice_schema(labels))
    else:
        body = _body(model, scene["prompt"], threads, 16)
    raw = str(post(url + "/api/generate", body, TIMEOUT_S).get("response", ""))
    pick = read_choice(raw, labels) if constrained else dp.parse_answer(raw, [_option(x) for x in labels])
    return pick, raw


def loaded_gb(get, model, url=lm.OLLAMA_URL):
    """The model's size in memory (GB) while Ollama has it loaded, or None."""
    try:
        rows = get(url + "/api/ps", 5.0).get("models") or []
    except Exception:
        return None
    sizes = [r.get("size") for r in rows if isinstance(r, dict) and lm.has_model([str(r.get("name", ""))], model)]
    sizes = [s for s in sizes if isinstance(s, (int, float))]
    return round(max(sizes) / 1e9, 2) if sizes else None


def _empty(model, constrained, n, error):
    return dict(model=model, constrained=constrained, n=n, valid=0, valid_rate=None, first_rate=None, first_chance=None,
                first_bias=None, position_rates=None, required_rate=None, required_chance=None, latency_p50=None, latency_p95=None,
                peak_mem_gb=None, error=error, picks=[])


def run_model(model, scenes, constrained, post=_post, get=_get, clock=time.perf_counter, threads=THREADS,
              url=lm.OLLAMA_URL):
    """One model over every scene: the metrics, the peak memory and each pick. Ollama missing is an error row."""
    try:
        post(url + "/api/generate", _body(model, "Answer with only the number 1.", threads, 4), TIMEOUT_S)   # load, not timed
    except Exception as ex:
        return _empty(model, constrained, len(scenes), f"{type(ex).__name__}: {ex}"[:200])
    picks, lat, rows, peak = [], [], [], None
    for s in scenes:
        t0 = clock()
        try:
            pick, raw = ask_one(post, model, s, constrained, threads, url)
        except Exception as ex:
            pick, raw = None, f"error: {type(ex).__name__}: {ex}"[:200]
        lat.append(clock() - t0)
        picks.append(pick)
        rows.append(dict(menu=s["menu"], required=s["required"], raw=raw, pick=pick))
        mem = loaded_gb(get, model, url)
        if mem is not None:
            peak = mem if peak is None else max(peak, mem)
    try:
        post(url + "/api/generate", dict(model=model, keep_alive=0), 30.0)               # unload: the next one starts clean
    except Exception:
        pass
    return dict(model=model, constrained=constrained, **metrics(scenes, picks, lat), peak_mem_gb=peak, error="", picks=rows)


# ------------------------------------------------------------------------------------------------ output
def _pct(x):
    return "-" if x is None else f"{100 * x:.0f}%"


def _sec(x):
    return "-" if x is None else f"{x:.2f}"


def table(rows):
    """A Markdown table, one row per result."""
    head = ["model", "mode", "valid", "first option (chance)", "first bias", "required (chance)", "p50 s", "p95 s",
            "mem GB", "error"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [r["model"], "constrained" if r["constrained"] else "free text", _pct(r["valid_rate"]),
                 f"{_pct(r['first_rate'])} ({_pct(r['first_chance'])})",
                 "-" if r["first_bias"] is None else f"{r['first_bias']:.1f}x",
                 f"{_pct(r['required_rate'])} ({_pct(r['required_chance'])})", _sec(r["latency_p50"]), _sec(r["latency_p95"]),
                 "-" if r["peak_mem_gb"] is None else f"{r['peak_mem_gb']:.2f}", r["error"] or ""]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="entheoloom model-bench", description=__doc__.split("\n\n")[0])
    csv = lambda s: [x.strip() for x in s.split(",") if x.strip()]          # noqa: E731
    ap.add_argument("--models", type=csv, default=list(CANDIDATES), help="models to compare, comma separated "
                    "(default: the default model and the small candidates)")
    ap.add_argument("--model", action="append", default=[], metavar="NAME",
                    help="one model to measure (repeatable; with --models, added to that list); see: entheoloom model --list")
    ap.add_argument("--scenes", type=int, default=SCENES, help=f"scenes per model (default {SCENES})")
    ap.add_argument("--constrained", choices=("on", "off", "both"), default="both",
                    help="on: JSON limited to the options; off: plain text; both (default)")
    ap.add_argument("--threads", type=int, default=THREADS, help=f"processor threads for the model (default {THREADS})")
    ap.add_argument("--seed", type=int, default=SEED, help=f"seed for the scenes (default {SEED})")
    ap.add_argument("--out", default="model_bench.json", help="the JSON to write (default model_bench.json)")
    o = ap.parse_args(argv)
    if o.model:
        named = "--models" in argv or any(a.startswith("--models=") for a in argv)
        o.models = list(dict.fromkeys((o.models if named else []) + o.model))
    return o


def main(argv=None, post=_post, get=_get, clock=time.perf_counter, say=print):
    o = parse_args(list(sys.argv[1:] if argv is None else argv))
    scenes = make_scenes(o.scenes, o.seed)
    modes = dict(on=[True], off=[False], both=[True, False])[o.constrained]
    results = []
    for constrained in modes:
        for model in o.models:
            say(f"{model} ({'constrained' if constrained else 'free text'}, {o.scenes} scenes, {o.threads} threads) ...")
            results.append(run_model(model, scenes, constrained, post=post, get=get, clock=clock, threads=o.threads))
    say(table(results))
    data = dict(scenes=o.scenes, seed=o.seed, threads=o.threads, timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
                machine=dict(platform=platform.platform(), processor=platform.processor(), logical_cpus=os.cpu_count()),
                results=results)
    with open(o.out, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    say(f"Wrote {o.out}")
    return 0 if any(not r["error"] for r in results) else 1
