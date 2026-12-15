"""`entheoloom model`: fetch the small local model the co-pilot can use ("From: Local model"), through Ollama.

Optional: everything else works without it. This command installs nothing but the model: it checks that Ollama is there
and running (and says where to get it if not), checks free disk and memory for this computer (stage.localmodel.plan),
says what it is about to fetch, from where, how big, and under which licence, and then runs `ollama pull`. Run again, it
finds the model and fetches nothing. The repository itself ships no model weights."""
import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable, NamedTuple

from stage import localmodel as lm

OLLAMA_PAGE = "https://ollama.com/download"
DISK_SPARE_GB = 1.0                       # room left on the disk after the download
NAME = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._/:-]{0,199}\Z")


def _disk_free():
    home = Path.home()
    return shutil.disk_usage(home).free


def _run(argv):
    return subprocess.run(argv).returncode          # the download's own progress shows in the terminal


class Env(NamedTuple):
    which: Callable = shutil.which
    tags: Callable = lm.local_models
    run: Callable = _run
    disk_free: Callable = _disk_free
    ram_free: Callable = lm.ram_free_gb
    logical: Callable = lm.os.cpu_count
    on_battery: Callable = lm.on_battery
    say: Callable = print


def setup(env=None, model=lm.DEFAULT_MODEL, check=False, force=False):
    """0 when the model is on this computer at the end (or, with `check`, already is), else 1 with a plain message."""
    env = env or Env()
    say = env.say
    if not isinstance(model, str) or not NAME.match(model) or "//" in model:
        say("That does not look like a model name. Examples: " + lm.DEFAULT_MODEL + "  or  qwen3:1.7b")
        return 1
    default = model == lm.DEFAULT_MODEL
    info = lm.MODEL_INFO
    say("Local model for the co-pilot (optional: EntheoLoom works without it)")
    say(f"  Model:   {model}" + (f"  ({info['name']})" if default else ""))
    if default:
        say(f"  Source:  {info['source']}, {info['page']}")
        say(f"  Size:    about {info['size_gb']} GB, downloaded once by Ollama into its own folder")
        say(f"  Licence: {info['licence']} ({info['licence_url']})")
        say(f"           In short: {info['condition']}.")
        say("           That is a summary, not the licence. Read the licence before you rely on it.")
    else:
        say("  This is not the model EntheoLoom was tested with. It comes under its own licence: read it where the model is published.")
    exe = env.which("ollama")
    if not exe:
        say("")
        say("Ollama is not installed. It is the free program that runs the model on this computer.")
        say(f"Get it from {OLLAMA_PAGE}, install it, then run again:  entheoloom model")
        say("(EntheoLoom does not install it for you.)")
        return 1
    try:
        names = env.tags()
    except Exception:
        say("")
        say("Ollama is installed but not running. Start it (the Ollama app, or:  ollama serve), then run again:  entheoloom model")
        return 1
    if lm.has_model(names, model):
        say("")
        say("The model is already on this computer: nothing to download.")
        _how(say, model, default)
        return 0
    if check:
        say("")
        say("The model is not on this computer yet. To fetch it:  entheoloom model" + ("" if default else f" --model {model}"))
        return 1
    try:
        plan = lm.plan(env.logical(), env.ram_free(), env.on_battery())
    except Exception:
        plan = lm.plan(None, None, False)
    need = info["size_gb"] if default else 2.0
    try:
        free = env.disk_free() / 2 ** 30
    except Exception:
        free = None
    problems = []
    if free is not None and free < need + DISK_SPARE_GB:
        problems.append(f"Not enough free disk space: {free:.1f} GB free, about {need + DISK_SPARE_GB:.1f} GB needed.")
    if not plan.allowed:
        problems.append(f"This computer has too little free memory to run it next to the show right now ({plan.reason}).")
    elif default and plan.max_model_gb < need:
        problems.append(f"Too little free memory to run it next to the show right now (room for a model of {plan.max_model_gb} GB).")
    if problems and not force:
        say("")
        for p in problems:
            say(p)
        say("Nothing was downloaded. To download it anyway:  entheoloom model --force")
        return 1
    say("")
    say(f"On this computer it will run on the processor only, on {plan.threads} thread{'s' if plan.threads != 1 else ''}, below normal priority.")
    say(f"Downloading with:  ollama pull {model}")
    try:
        code = env.run([exe, "pull", model])
    except Exception as ex:
        say(f"The download could not be started ({type(ex).__name__}: {ex}).")
        return 1
    ok = False
    if code == 0:
        try:
            ok = lm.has_model(env.tags(), model)
        except Exception:
            ok = False
    if not ok:
        say("")
        say("The download did not finish. Check the internet connection and run again:  entheoloom model"
            + ("" if default else f" --model {model}") + "  (it carries on where it stopped).")
        return 1
    say("")
    say("Ready.")
    _how(say, model, default)
    return 0


def _how(say, model, default):
    say("To use it: start EntheoLoom" + ("" if default else f" with  --local-model {model}") + ", open CO-PILOT and choose  From: Local model.")
    say("It only picks among the co-pilot's own ideas, which go to PREVIEW. It cannot press GO.")
    say("To remove it later:  ollama rm " + model)
