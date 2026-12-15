"""Read a Stage session log (stage/obs.py): a summary, training examples, an event's place in the recorded video.

    python tools/showlog.py list     [folder]                     the sessions in a folder (default stage_state/sessions)
    python tools/showlog.py summary  <file or folder> [--json]    who did what, how often, how fast
    python tools/showlog.py export   <file or folder> -o train.jsonl [--actors human,assistant] [--refused] [--grid]
    python tools/showlog.py at       <file or folder> --seq N | --t SECONDS     where that moment is in the video
    python tools/showlog.py bench                                 what the log costs on this computer

A folder means its newest session. A session that was rotated into parts (_p002, ...) is read as one.

An exported example is one command with what its sender could see just before it:

    {"session", "seq", "t", "bpm", "bar", "beat", "actor": {"kind": ...}, "action": {"cmd": ...}, "ok": true,
     "state": {...}, "state_age_s": 0.4, "context": {...}, "vt": 12.3, "video": "stage_....mp4"}

`state` is the newest state line written BEFORE the command (never after: that would show the answer). `context` holds
what else explains the action: the request the Assistant was answering, the co-pilot's open idea, the Full show's
reason and energy. `vt` and `video` are there when a recording was running.

Everything here reads local files and writes where you say. Nothing is sent anywhere. Standard library only.
"""
import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FOLDER = ROOT / "stage_state" / "sessions"
_PART = re.compile(r"^(session_.+?)(?:_p\d{3})?\.jsonl$")
NEGATIVE_REFUSALS = ("invalid", "permission")      # refusals that say something about the command itself
ACTORS = ("human", "assistant", "mcp", "copilot", "showpilot", "autopilot", "system", "unknown")


# ---------------------------------------------------------------- reading
def sessions(folder):
    """{session name: [its files, in order]} for a folder, oldest session first."""
    out = {}
    for p in sorted(Path(folder).glob("session_*.jsonl")):
        m = _PART.match(p.name)
        if m:
            out.setdefault(m.group(1), []).append(p)
    return dict(sorted(out.items(), key=lambda kv: min(f.stat().st_mtime for f in kv[1])))


def files_of(path):
    """The files of one session: all parts of the session `path` belongs to, or of a folder's newest session."""
    path = Path(path)
    if path.is_dir():
        all_ = sessions(path)
        if not all_:
            raise FileNotFoundError(f"no session log in {path}")
        return list(all_.values())[-1]
    if not path.is_file():
        raise FileNotFoundError(f"no such file: {path}")
    m = _PART.match(path.name)
    if not m:
        return [path]
    return sessions(path.parent).get(m.group(1)) or [path]


def load(path):
    """The lines of one session as dicts, in order. A line that is not whole JSON (the program was killed while
    writing it) is skipped."""
    rows = []
    for f in files_of(path):
        with open(f, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if isinstance(r, dict) and isinstance(r.get("seq"), int) and isinstance(r.get("kind"), str):
                    rows.append(r)
    rows.sort(key=lambda r: r["seq"])
    return rows


def _kind(row):
    a = row.get("actor")
    k = a.get("kind") if isinstance(a, dict) else None
    return k if isinstance(k, str) and k else "unknown"


# ---------------------------------------------------------------- summary
def summarise(rows):
    head = next((r for r in rows if r["kind"] == "session"), {})
    ts = [r["t"] for r in rows if isinstance(r.get("t"), (int, float))]
    s = dict(session=head.get("session"), started=head.get("started"), schema=head.get("v"), lines=len(rows),
             seconds=round(max(ts) - min(ts), 3) if ts else 0.0, states=sum(1 for r in rows if r["kind"] == "state"),
             dropped=max([int(r.get("dropped") or 0) for r in rows] or [0]), commands={}, by_command={})
    for r in rows:
        if r["kind"] == "cmd":
            c = s["commands"].setdefault(_kind(r), dict(applied=0, refused=0))
            c["applied" if r.get("ok") else "refused"] += 1
            name = (r["cmd"].get("cmd") if isinstance(r.get("cmd"), dict) else None) or "?"
            name = name if isinstance(name, str) else "?"
            s["by_command"][name] = s["by_command"].get(name, 0) + 1
    a = [r for r in rows if r["kind"] == "assistant"]
    replies = [r for r in a if r.get("what") == "reply"]
    lat = [r["latency_s"] for r in replies if isinstance(r.get("latency_s"), (int, float))]
    s["assistant"] = dict(requests=sum(1 for r in a if r.get("what") == "request"), replies=len(replies),
                          failed=sum(1 for r in replies if r.get("status") != "ready"),
                          applied=sum(int(r.get("applied") or 0) for r in a if r.get("what") in ("reply", "apply")),
                          refused=sum(int(r.get("refused") or 0) for r in a if r.get("what") in ("reply", "apply")),
                          mean_latency_s=round(sum(lat) / len(lat), 3) if lat else None,
                          backends=sorted({r["backend"] for r in a if r.get("backend")}))
    clients = set()
    for r in rows:
        if _kind(r) == "mcp":
            c = r["actor"].get("client")
            clients.add(c.get("name") if isinstance(c, dict) and c.get("name") else "(no name given)")
    cats = {}
    for r in rows:
        if r["kind"] == "refused":
            c = r.get("category") if isinstance(r.get("category"), str) else "other"
            cats[c] = cats.get(c, 0) + 1
    s["mcp"] = dict(clients=sorted(clients), refused_by_server=sum(cats.values()), refused_by_category=cats)
    cp = [r.get("what") for r in rows if r["kind"] == "copilot"]
    s["copilot"] = {k: cp.count(k) for k in ("offered", "taken", "skipped", "let_go", "edited")}
    s["showpilot"] = dict(decisions=sum(1 for r in rows if r["kind"] == "showpilot" and r.get("on") and r.get("reason")))
    s["autopilot"] = dict(launches=sum(1 for r in rows if r["kind"] == "autopilot"))
    moves = [r.get("move") for r in rows if r["kind"] == "flight" and r.get("what") == "move"]
    s["flight"] = dict(moves=len(moves), hands_off=sum(1 for r in rows if r["kind"] == "flight" and r.get("what") == "hands_off"),
                       by_move={m: moves.count(m) for m in sorted({x for x in moves if isinstance(x, str)})})
    loc = [r for r in rows if r["kind"] == "local"]
    good = [r for r in loc if r.get("what") == "pick" and r.get("ok")]
    lat = [r["latency_s"] for r in good if isinstance(r.get("latency_s"), (int, float))]
    s["local"] = dict(picks=len(good), no_pick=sum(1 for r in loc if r.get("what") == "pick" and not r.get("ok")),
                      stood_aside=sum(1 for r in loc if r.get("what") == "aside"), looks=sum(1 for r in loc if r.get("what") == "look"),
                      mean_latency_s=round(sum(lat) / len(lat), 3) if lat else None,
                      models=sorted({r["model"] for r in loc if isinstance(r.get("model"), str)}))
    th = [r for r in rows if r["kind"] == "theme"]
    planned = [r for r in th if r.get("what") == "planned"]
    s["theme"] = dict(planned=len(planned), started=sum(1 for r in th if r.get("what") == "started"),
                      chapters=sum(1 for r in th if r.get("what") == "chapter"), recorded=sum(1 for r in th if r.get("what") == "record"),
                      failed=sum(1 for r in th if r.get("what") == "failed"),
                      by_planner={k: sum(1 for r in planned if r.get("planner") == k) for k in sorted({r.get("planner") for r in planned if isinstance(r.get("planner"), str)})},
                      model_asked=sum(int(r.get("asked") or 0) for r in planned), model_used=sum(int(r.get("used") or 0) for r in planned),
                      fillers=sum(int(r.get("fillers") or 0) for r in planned))
    recs = []
    for r in rows:
        if r["kind"] == "rec" and r.get("what") == "start":
            recs.append(dict(file=r.get("file"), seconds=None))
        elif r["kind"] == "rec" and r.get("what") == "stop":
            if recs and recs[-1]["file"] == r.get("file") and recs[-1]["seconds"] is None:
                recs[-1]["seconds"] = r.get("seconds")
            else:
                recs.append(dict(file=r.get("file"), seconds=r.get("seconds")))
    s["recordings"] = recs
    s["logging_switched"] = sum(1 for r in rows if r["kind"] == "logging")
    s["errors"] = sum(1 for r in rows if r["kind"] == "error")
    return s


def format_summary(s):
    out = [f"session {s['session']}  started {s['started']}  {s['seconds']:.0f} s  {s['lines']} lines  "
           f"{s['states']} state pictures  schema {s['schema']}"]
    if s["dropped"]:
        out.append(f"  {s['dropped']} lines were dropped (the computer was busy or the disk was full)")
    out.append("commands by who sent them (applied / refused by the engine):")
    for k in ACTORS:
        if k in s["commands"]:
            out.append(f"  {k:<10} {s['commands'][k]['applied']:>6} / {s['commands'][k]['refused']}")
    top = sorted(s["by_command"].items(), key=lambda kv: -kv[1])[:8]
    if top:
        out.append("  most used: " + ", ".join(f"{n} x{c}" for n, c in top))
    a = s["assistant"]
    if a["requests"] or a["replies"]:
        lat = f"{a['mean_latency_s']} s" if a["mean_latency_s"] is not None else "?"
        out.append(f"assistant: {a['requests']} requests, {a['replies']} replies ({a['failed']} failed), {a['applied']} commands applied, "
                   f"{a['refused']} refused, mean reply time {lat}, back ends: {', '.join(a['backends']) or '?'}")
    m = s["mcp"]
    if m["clients"] or m["refused_by_server"]:
        out.append(f"mcp agents: {', '.join(m['clients']) or '(none sent a command)'}; {m['refused_by_server']} refused by the MCP server itself")
    c = s["copilot"]
    if any(c.values()):
        out.append(f"copilot: {c['offered']} ideas offered, {c['taken']} taken, {c['skipped']} skipped, {c['let_go']} let go, {c['edited']} edited")
    if s["showpilot"]["decisions"] or s["autopilot"]["launches"]:
        out.append(f"full show: {s['showpilot']['decisions']} decisions; clip autopilot: {s['autopilot']['launches']} launches")
    f = s.get("flight") or {}
    if f.get("moves") or f.get("hands_off"):
        out.append(f"camera moves on 3D models: {f['moves']} (" + ", ".join(f"{k} x{v}" for k, v in f["by_move"].items())
                   + f"); a hand took the camera {f['hands_off']} times")
    lo = s.get("local") or {}
    if lo.get("picks") or lo.get("no_pick") or lo.get("stood_aside"):
        lat = f"mean {lo['mean_latency_s']} s" if lo["mean_latency_s"] is not None else "no latency"
        out.append(f"local model: {lo['picks']} picks ({lat}), {lo['no_pick']} without a pick, stood aside {lo['stood_aside']}, "
                   f"looked {lo['looks']}; {', '.join(lo['models']) or '?'}")
    t = s.get("theme") or {}
    if t.get("planned") or t.get("started") or t.get("failed"):
        out.append(f"theme show: {t['planned']} storyboards (" + (", ".join(f"{k} x{v}" for k, v in t["by_planner"].items()) or "none")
                   + f"; {t['fillers']} fillers; the local model was asked {t['model_asked']} times and {t['model_used']} answers were usable), "
                   f"started {t['started']} times, {t['chapters']} chapters played, {t['recorded']} recorded, {t['failed']} plans failed")
    for r in s["recordings"]:
        out.append(f"recording: {r['file']}" + (f" ({r['seconds']} s)" if r["seconds"] is not None else " (no stop line)"))
    return "\n".join(out)


# ---------------------------------------------------------------- training examples
def examples(rows, actors=None, refused=False, grid=False):
    """Yield one example per command, with the state its sender could see. `actors`: keep only these kinds.
    `refused`: also the commands that were refused (ok false, with the reason), as negatives: those the engine refused,
    and those an MCP server refused because the command is not allowed (`refused_category` "invalid") or this stage does
    not let agents do it ("permission"). A rate limit or a missing safety grant says nothing about the command, so
    those refusals are never examples. `grid`: add which clip sits in which cell (the newest grid before the command).
    The clip autopilot's launches are examples too: its `autopilot` line becomes a `launch_cell` (marked `derived`)."""
    actors = set(actors) if actors else None
    session = next((r.get("session") for r in rows if r["kind"] == "session"), None)
    state = state_t = last_grid = video = None
    requests, idea, pilot = {}, None, None
    for r in rows:
        k = r["kind"]
        if k == "state":
            state, state_t = r.get("state"), r.get("t")
        elif k == "grid":
            last_grid = dict(rev=r.get("rev"), layers=r.get("layers") or [],
                             decks=[dict(columns=d.get("columns"), cells=dict(d.get("cells") or {})) for d in r.get("decks") or [] if isinstance(d, dict)])
        elif k == "grid_more":                               # the rest of a big grid
            d = r.get("deck")
            if last_grid is not None and last_grid["rev"] == r.get("rev") and isinstance(d, int) and 0 <= d < len(last_grid["decks"]):
                last_grid["decks"][d]["cells"].update(r.get("cells") or {})
        elif k == "rec":
            video = r.get("file") if r.get("what") == "start" else None
        elif k == "assistant" and r.get("what") == "request":
            requests[r.get("request")] = {x: r.get(x) for x in ("text", "mode", "target", "backend", "model")}
        elif k == "copilot":
            if r.get("what") == "offered":
                idea = {x: r.get(x) for x in ("idea", "label", "why", "made_by", "energy", "phase", "cells") if x in r}
            elif r.get("what") in ("taken", "skipped", "let_go"):
                idea = None
        elif k == "showpilot":
            pilot = {x: r.get(x) for x in ("reason", "energy", "phase", "style", "vocal", "quiet", "direction") if r.get(x) is not None}
        auto = None
        if k == "cmd":
            todo = [(r.get("cmd"), bool(r.get("ok")), r.get("error"))]
        elif k == "refused":
            if r.get("category") not in NEGATIVE_REFUSALS:
                continue
            todo = [(c, False, r.get("reason")) for c in r.get("commands") or [] if isinstance(c, dict) and isinstance(c.get("cmd"), str)]
        elif k == "autopilot" and isinstance(r.get("to"), int) and isinstance(r.get("layer"), int):
            auto = {x: r.get(x) for x in ("rule", "from", "at_beat") if x in r}
            todo = [(dict(cmd="launch_cell", deck=r.get("deck") or 0, layer=r["layer"], column=r["to"], unit=r.get("unit") or "bar"), True, None)]
        else:
            continue
        who = r.get("actor") if isinstance(r.get("actor"), dict) else dict(kind="unknown")
        if actors is not None and _kind(r) not in actors:
            continue
        for action, ok, error in todo:
            if not isinstance(action, dict) or (not ok and not refused):
                continue
            ex = dict(session=session, seq=r["seq"], t=r.get("t"), bpm=r.get("bpm"), bar=r.get("bar"), beat=r.get("beat"),
                      actor=who, action=action, ok=ok)
            if not ok:
                ex["error"] = error
                if k == "refused":
                    ex["refused_by"], ex["refused_category"] = r.get("by"), r.get("category")
            if auto is not None:
                ex["derived"] = True
            ex["state"] = state
            ex["state_age_s"] = round(r["t"] - state_t, 3) if state is not None and isinstance(r.get("t"), (int, float)) else None
            ctx = {}
            if who.get("kind") == "assistant" and who.get("request") in requests:
                ctx["request"] = requests[who["request"]]
            if idea is not None:
                ctx["copilot"] = idea
            if who.get("kind") == "showpilot" and pilot:
                ctx["showpilot"] = pilot
            if auto is not None:
                ctx["autopilot"] = auto
            if ctx:
                ex["context"] = ctx
            if grid and last_grid is not None:
                ex["grid"] = last_grid
            if video and isinstance(r.get("vt"), (int, float)):
                ex["vt"], ex["video"] = r["vt"], video
            yield ex


# ---------------------------------------------------------------- the place in the video
def video_time(rows, seq=None, t=None):
    """(file, seconds into the video) for the line with this `seq`, or for the session time `t`; None when no
    recording was running then. Frame = seconds x the recording's fps (on its `rec` start line)."""
    rec = None
    for r in rows:
        if r["kind"] == "rec":
            if r.get("what") == "start" and isinstance(r.get("t0"), (int, float)):
                rec = r
            elif r.get("what") == "stop":
                if t is not None and rec is not None and rec["t0"] <= t <= r.get("t", t):
                    return rec.get("file"), round(t - rec["t0"], 3)
                rec = None
        if seq is not None and r["seq"] == seq:
            if rec is None or not isinstance(r.get("vt"), (int, float)) or r["vt"] < 0:
                return None
            return rec.get("file"), r["vt"]
    if t is not None and rec is not None and t >= rec["t0"]:          # still recording when the log ended
        return rec.get("file"), round(t - rec["t0"], 3)
    return None


def clock_text(seconds):
    h, rem = divmod(max(0.0, float(seconds)), 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"


# ---------------------------------------------------------------- what it costs
def bench(n=20000):
    """Time `emit` (the only part that runs on the show's threads) with the log on and off, on this computer.
    Returns {emit_us, emit_off_us, written, dropped, n}: microseconds per call, and how many lines reached the file."""
    sys.path.insert(0, str(ROOT))
    from stage import obs
    who = obs.actor("panel")
    cmd = dict(cmd="launch_cell", deck=0, layer=1, column=3, unit="bar")
    with tempfile.TemporaryDirectory() as d:
        lg = obs.SessionLog(Path(d) / "sessions", queue_max=max(obs.QUEUE_MAX, n))
        t0 = time.perf_counter()
        for i in range(n):
            lg.emit("cmd", who, id=i, ok=True, cmd=cmd)
        on = (time.perf_counter() - t0) / n
        lg.flush()
        st = lg.status()
        lg.close()
        written = sum(1 for r in load(Path(d) / "sessions") if r["kind"] == "cmd")
        off = obs.SessionLog(Path(d) / "off", enabled=False)
        t0 = time.perf_counter()
        for i in range(n):
            off.emit("cmd", who, id=i, ok=True, cmd=cmd)
        offt = (time.perf_counter() - t0) / n
        off.close()
    return dict(n=n, emit_us=round(on * 1e6, 3), emit_off_us=round(offt * 1e6, 3), written=written, dropped=int(st.get("dropped") or 0))


def bench_engine(frames=3000, per_frame=1):
    """Time the engine's own frame step (no picture is drawn, no sound is opened) with and without the log, sending
    `per_frame` control changes every frame, which is far more than a show does. Returns {frame_us_without,
    frame_us_with, added_us, share_of_60fps_frame}: microseconds per frame, as the median of three runs each."""
    sys.path.insert(0, str(ROOT))
    from stage import engine as se
    from stage import obs
    from stage.clock import Clock
    names = ["level", "low", "mid", "high", "flux", "silence", "stale", "kick", "snare", "hat", "onset", "kick_n", "snare_n",
             "hat_n", "onset_n"] + [f"band{i}" for i in range(8)]

    class Quiet:
        def features(self):
            return {k: 0.0 for k in names}

    def once(with_log):
        with tempfile.TemporaryDirectory() as d:
            now = [100.0]
            lib = Path(d) / "lib"
            lib.mkdir()
            eng = se.Engine(lib, Path(d) / "state", analyzer=Quiet(), clock=Clock(bpm=120.0, now=lambda: now[0]), now=lambda: now[0])
            if with_log:
                eng.attach_obs(obs.SessionLog(Path(d) / "state" / "sessions"))
            try:
                for i in range(200):                                    # warm up
                    now[0] += 1 / 60
                    eng.frame(1 / 60)
                t0 = time.perf_counter()
                for i in range(frames):
                    now[0] += 1 / 60
                    for k in range(per_frame):
                        eng.submit(dict(cmd="set", path="comp/master", value=(i % 100) / 100.0), source="panel")
                    eng.frame(1 / 60)
                return (time.perf_counter() - t0) / frames * 1e6
            finally:
                eng.close()
    a = sorted(once(False) for _ in range(3))[1]
    b = sorted(once(True) for _ in range(3))[1]
    return dict(frames=frames, per_frame=per_frame, frame_us_without=round(a, 1), frame_us_with=round(b, 1), added_us=round(b - a, 1),
                share_of_60fps_frame=round((b - a) / 16667.0, 5))


# ---------------------------------------------------------------- command line
def main(argv=None):
    ap = argparse.ArgumentParser(prog="showlog", description="Read a Stage session log.")
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("list", help="the sessions in a folder")
    p.add_argument("folder", nargs="?", default=str(DEFAULT_FOLDER))
    p = sub.add_parser("summary", help="who did what")
    p.add_argument("path")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("export", help="training examples (state, actor, action), one JSON object per line")
    p.add_argument("path")
    p.add_argument("-o", "--out", default=None, help="the file to write (default: print)")
    p.add_argument("--actors", default=None, help="keep only these, comma separated: " + ", ".join(ACTORS))
    p.add_argument("--refused", action="store_true", help="also the refused commands, marked ok: false")
    p.add_argument("--grid", action="store_true", help="add which clip sits in which cell to every example")
    p = sub.add_parser("at", help="where a line is in the recorded video")
    p.add_argument("path")
    p.add_argument("--seq", type=int, default=None)
    p.add_argument("--t", type=float, default=None, help="session time in seconds (a line's t)")
    p = sub.add_parser("bench", help="what the log costs on this computer")
    p.add_argument("-n", type=int, default=20000)
    p.add_argument("--engine", action="store_true", help="also time the engine's frame step with and without the log")
    a = ap.parse_args(argv)
    try:
        if a.what == "bench":
            r = bench(a.n)
            print(f"emit, log on:  {r['emit_us']} microseconds per event\nemit, log off: {r['emit_off_us']} microseconds per event\n"
                  f"{r['written']} of {r['n']} lines written, {r['dropped']} dropped")
            if a.engine:
                e = bench_engine()
                print(f"engine frame step with {e['per_frame']} control change(s) every frame: {e['frame_us_without']} microseconds without the log, "
                      f"{e['frame_us_with']} with it: {e['added_us']} added, {e['share_of_60fps_frame'] * 100:.3f}% of a 60 fps frame")
            return 0
        if a.what == "list":
            for name, files in sessions(a.folder).items():
                print(f"{name}  {len(files)} file(s)  {sum(f.stat().st_size for f in files) / 1024:.0f} KB")
            return 0
        rows = load(a.path)
        if a.what == "summary":
            s = summarise(rows)
            print(json.dumps(s, indent=1) if a.json else format_summary(s))
            return 0
        if a.what == "export":
            actors = [x.strip() for x in a.actors.split(",") if x.strip()] if a.actors else None
            out = open(a.out, "w", encoding="utf-8", newline="\n") if a.out else sys.stdout
            n = 0
            try:
                for ex in examples(rows, actors=actors, refused=a.refused, grid=a.grid):
                    out.write(json.dumps(ex, separators=(",", ":")) + "\n")
                    n += 1
            finally:
                if a.out:
                    out.close()
            if a.out:
                print(f"{n} examples written to {a.out}", file=sys.stderr)
            return 0
        if a.what == "at":
            if (a.seq is None) == (a.t is None):
                print("give --seq or --t", file=sys.stderr)
                return 2
            got = video_time(rows, seq=a.seq, t=a.t)
            if got is None:
                print("no recording was running at that moment")
                return 1
            print(f"{got[0]}  {clock_text(got[1])}  ({got[1]:.3f} s into the video)")
            return 0
    except FileNotFoundError as ex:
        print(str(ex), file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    sys.exit(main())
