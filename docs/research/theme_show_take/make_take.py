"""A themed video, made the way a person would in the Theme show sheet: plan "Human Evolution", start it once so
every chapter has been shown, then Record a video. Silent: Stage hears the track from a file and records it.
usage: make.py WORKTREE [seconds]"""
import json, re, subprocess, sys, time, urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent
S = HERE.parent
WT, LIB = Path(sys.argv[1]), HERE / "lib"
SECONDS = float(sys.argv[2]) if len(sys.argv) > 2 else 68.0
BPM = 116.65
GO = HERE / "go.flag"
GO.unlink(missing_ok=True)
state = HERE / "state"
state.mkdir(exist_ok=True)
for f in state.glob("autosave*"):
    f.unlink()
logf = HERE / "stage.log"
log = open(logf, "w", encoding="utf-8")
p = subprocess.Popen([sys.executable, "-u", str(S / "clip" / "silent_stage.py"), str(WT), str(S / "demo2" / "track.npy"), str(GO), "--library", str(LIB),
                      "--state", str(state), "--port", "0", "--hidden", "--program-size", "1280x720", "--no-browser", "--no-midi",
                      "--session-log", "on", "--anchor-agent", "off"],
                     cwd=str(WT), stdout=log, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
m = None
for _ in range(240):
    m = re.search(r"(http://127\.0\.0\.1:\d+)/\?k=([\w-]+)", logf.read_text(encoding="utf-8", errors="replace"))
    if m:
        break
    time.sleep(0.5)
base, tok = m.groups()


def call(path, body=None):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"X-Token": tok, "Content-Type": "application/json", "X-Stage-Client": "panel"}, method="GET" if body is None else "POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


cmds = lambda *c: call("/api/cmd", list(c))
theme = lambda: call("/api/live").get("theme") or {}
loop_id = lambda v: json.loads((LIB / "clips" / v / f"{v}.loop.json").read_text(encoding="utf-8"))["id"]
seen, problems = set(), []


def errors():
    for e in call("/api/live").get("errors") or []:
        k = json.dumps(e)
        if k not in seen:
            seen.add(k); problems.append(k[:240])


def wait(fn, s, what):
    t = time.time()
    while time.time() - t < s:
        if fn():
            return True
        time.sleep(0.25)
    print("TIMED OUT waiting for", what, flush=True)
    return False


sys.path.insert(0, str(WT))
from stage.awake import keep_awake
release = keep_awake()
try:
    time.sleep(4)
    cmds(dict(cmd="bpm", value=BPM))
    # tags are data: two clips of this library get a word of the story (a person does this in the library's tag box)
    for clip, tags in (("wormhole-deep-sea-s1-8b", ["origin"]), ("kene-earth-s1-8b", ["ancestors"]), ("kene-moonlight-s1-8b", ["ancestors"])):
        call("/api/library/user", dict(clip_id=loop_id(clip), add_tags=tags))
    cmds(dict(cmd="set", path="layer/0/opacity", value=0.35))
    cmds(dict(cmd="theme", op="plan", theme="Human Evolution", chapters=4, chapter_bars=8))
    wait(lambda: theme().get("plan") and not theme().get("busy"), 30, "the plan")
    th = theme()
    print("plan:", th["plan"]["planner"], "matched", th["plan"]["matched"], "fillers", th["plan"]["fillers"], th["plan"]["notes"])
    for ch in th["plan"]["chapters"]:
        print("  ", ch["title"], "|", ch["style"], ch["bars"], "|", [i["title"] for i in ch["items"]], flush=True)
    # once through, so every model and every kind of change has been made before the recording (as a person would: Start, Next, Next)
    cmds(dict(cmd="theme", op="start"))
    wait(lambda: theme().get("run"), 20, "the run")
    time.sleep(10)
    for _ in range(len(th["plan"]["chapters"]) - 1):
        cmds(dict(cmd="theme", op="skip"))
        time.sleep(9)
    errors()
    print("warm-up done; fps", call("/api/live").get("fps"), "showpilot:", call("/api/live")["showpilot"]["reason"], flush=True)
    cmds(dict(cmd="rec", op="set", fps=30, res="native", audio="input", quality="high"))
    time.sleep(2.0)
    GO.touch()                      # the music starts; a hand on the beat (resync) pauses the Full show, and Record a video takes it up again
    cmds(dict(cmd="resync"))
    cmds(dict(cmd="theme", op="record", seconds=SECONDS, music='"Devoid Of Gravity" by Cybernetika, CC BY-NC-SA 3.0'))
    t0 = time.time()
    last = None
    while time.time() - t0 < SECONDS + 30:
        live = call("/api/live")
        r, run = live.get("rec") or {}, (live.get("theme") or {}).get("run") or {}
        key = (run.get("chapter"), run.get("done"))
        if key != last:
            last = key
            print(f"{time.time() - t0:6.1f}s fps {live.get('fps')} chapter {run.get('chapter')} of {run.get('of')} {run.get('title')!r} bars {run.get('bars')} | {live['showpilot']['reason'][:90]}", flush=True)
        if time.time() - t0 > 5 and not (r.get("active") or r.get("saving") or r.get("starting")):
            print(f"{time.time() - t0:6.1f}s saved:", (r.get("notice") or {}).get("msg"), "dropped", r.get("dropped"), flush=True)
            break
        time.sleep(0.5)
    errors()
    cmds(dict(cmd="theme", op="stop"), dict(cmd="showpilot", on=False))
    time.sleep(1)
    print("problems:", len(problems), *problems[:12], sep="\n")
finally:
    p.terminate()
    try:
        p.wait(20)
    except Exception:
        p.kill()
    if release:
        release()
