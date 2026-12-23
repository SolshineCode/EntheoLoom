"""One rig session's folder. Nothing in it is ever overwritten.

    SESSION/
      session.json            when, which devices, which code
      log.txt                 what happened, with times
      check-01/               check.json, check.jpg            (one folder per check)
      todo/0003.json          experiments waiting: {"kind", "params", "why"}
      runs/0003-flatten/      experiment.json, metrics.json, photos, warp.json ...   (complete once metrics.json is there)
      runs/0003-flatten.crashed-1/    what a crash left behind
      runs/0003-flatten/review-01.json     what a person or agent saw in the photos: {"verdict": "keep" | "reject", "seen", "next", "by"}
      state.json              what the runner is doing now
      STOP                    put any file of this name here to stop the runner

THE BEST SO FAR is worked out from the runs each time, never stored: the smallest `placed` (how far the test dots lie from
where they belong), among runs that are complete, unfolded, not spilling and not rejected. A finer grid must be clearly
better, by more than the measuring noise, to beat a coarser one. Numbers alone never make a success: the best is called
unseen until a review says keep, and a rejected one gives way to the next."""
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLEARLY = 0.05                 # camera px: a smaller gain is noise
SPILL_MAX = 0.02
FOUND_MIN = 0.95


def write_json(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def code_version(root=ROOT):
    """The commit, plus a mark of any uncommitted change to the code."""
    def git(*a):
        return subprocess.run(["git", *a], cwd=root, capture_output=True, timeout=20).stdout
    try:
        head = git("rev-parse", "--short=10", "HEAD").decode().strip() or "unknown"
        diff = git("diff", "HEAD", "--", "*.py")
        return head + (f"+{hashlib.sha1(diff).hexdigest()[:6]}" if diff.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def outside_any_repo(folder):
    """ValueError when a folder is inside a git checkout: photos of a room do not belong in one."""
    folder = Path(folder).resolve()
    for p in (folder, *folder.parents):
        if (p / ".git").exists():
            raise ValueError(f"{folder} is inside the code repository {p}: photos of a room must stay out of it. Choose another --session folder")
    return folder


def default_home():
    return Path.home() / "EntheoLoom_rig"


def newest(home):
    """The latest session folder, or None."""
    found = sorted((p for p in Path(home).glob("20*") if (p / "session.json").is_file()), key=lambda p: p.name)
    return found[-1] if found else None


class Session:
    def __init__(self, folder, now=time.time):
        self.folder, self._now = Path(folder), now
        for d in ("todo", "runs"):
            (self.folder / d).mkdir(parents=True, exist_ok=True)
        if not (self.folder / "session.json").exists():
            write_json(self.folder / "session.json", dict(started=self.stamp(), code=code_version()))

    @classmethod
    def new(cls, home):
        home = outside_any_repo(home)
        name = time.strftime("%Y%m%d-%H%M%S")
        for n in range(100):
            f = home / (name + (f"-{n}" if n else ""))
            if not f.exists():
                return cls(f)
        raise ValueError("could not make a session folder")

    def stamp(self):
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self._now()))

    def log(self, words):
        with open(self.folder / "log.txt", "a", encoding="utf-8") as f:
            f.write(f"{self.stamp()}  {words}\n")

    def state(self, **kw):
        write_json(self.folder / "state.json", dict(kw, at=self.stamp(), beat=self._now()))

    def numbered(self, name):
        """A new folder NAME-01, NAME-02 ..."""
        for n in range(1, 1000):
            f = self.folder / f"{name}-{n:02d}"
            try:
                f.mkdir()
                return f
            except FileExistsError:
                continue
        raise ValueError("too many")

    # ---- experiments
    def add(self, kind, params=None, why=""):
        """Queue an experiment; its number is fixed now and never used again."""
        used = [int(p.name[:4]) for d in ("todo", "runs") for p in (self.folder / d).iterdir() if p.name[:4].isdigit()]
        n = max(used, default=0) + 1
        while True:
            path = self.folder / "todo" / f"{n:04d}.json"
            try:
                with open(path, "x", encoding="utf-8") as f:
                    json.dump(dict(kind=kind, params=params or {}, why=why, added=self.stamp()), f, indent=1)
                return n
            except FileExistsError:
                n += 1

    def waiting(self):
        """[(number, experiment)] still to do: queued and without a complete run."""
        out = []
        for p in sorted((self.folder / "todo").glob("[0-9]*.json")):
            e = read_json(p)
            if isinstance(e, dict) and e.get("kind") and not self.finished(int(p.stem)):
                out.append((int(p.stem), e))
        return out

    def _runs(self, n):
        return [p for p in (self.folder / "runs").glob(f"{n:04d}-*") if p.is_dir()]

    def finished(self, n):
        return any((p / "metrics.json").is_file() for p in self._runs(n))

    def crashes(self, n):
        return sum(".crashed-" in p.name for p in self._runs(n))

    def begin(self, n, e, version):
        """The run's folder. What an interrupted try left is set aside, not overwritten."""
        folder = self.folder / "runs" / f"{n:04d}-{e['kind']}"
        if folder.exists():
            folder.rename(folder.with_name(f"{folder.name}.crashed-{self.crashes(n) + 1}"))
        folder.mkdir()
        write_json(folder / "experiment.json", dict(e, number=n, code=version, begun=self.stamp()))
        return folder

    def finish(self, folder, metrics):
        """metrics.json is written last and whole: its presence is what makes a run complete."""
        write_json(folder / "metrics.json", dict(metrics, finished=self.stamp()))

    def runs(self):
        """Every complete run, oldest first: dict(number, kind, params, why, metrics, review, folder)."""
        out = []
        for p in sorted((self.folder / "runs").iterdir()):
            m, e = read_json(p / "metrics.json"), read_json(p / "experiment.json")
            if m is None or e is None or ".crashed-" in p.name:
                continue
            reviews = [read_json(r, {}) for r in sorted(p.glob("review-*.json"))]
            out.append(dict(number=e["number"], kind=e["kind"], params=e.get("params", {}), why=e.get("why", ""), metrics=m,
                            review=reviews[-1] if reviews else None, folder=p))
        return out

    def last(self, kind):
        """The latest complete, successful run of a kind, or None."""
        good = [r for r in self.runs() if r["kind"] == kind and "failed" not in r["metrics"]]
        return good[-1] if good else None

    def best(self):
        return best(self.runs())

    def review(self, n, verdict, seen, then="", by=""):
        """Add what was seen in a run's photos. Earlier reviews stay; the last one counts."""
        if verdict not in ("keep", "reject"):
            raise ValueError("the verdict is keep or reject")
        if len(seen.strip()) < 10:
            raise ValueError("say what you saw in the photos")
        run = next((r for r in self.runs() if r["number"] == n), None)
        if run is None:
            raise ValueError(f"no complete run {n}")
        k = len(list(run["folder"].glob("review-*.json"))) + 1
        with open(run["folder"] / f"review-{k:02d}.json", "x", encoding="utf-8") as f:
            json.dump(dict(verdict=verdict, seen=seen, next=then, by=by, at=self.stamp()), f, indent=1)


def cells(run):
    return run["params"].get("cols", 8) * run["params"].get("rows", 8)


def allowed(run):
    m = run["metrics"]
    return (run["kind"] == "flatten" and m.get("placed") is not None and m.get("found", 0) >= FOUND_MIN * m.get("of", 1) and not m.get("folded")
            and m.get("spill", 0) <= SPILL_MAX and (run["review"] or {}).get("verdict") != "reject")


def best(runs):
    """The best run by the keep-best rule, or None."""
    top = None
    for r in sorted((r for r in runs if allowed(r)), key=lambda r: (cells(r), r["metrics"]["placed"])):
        noise = max(CLEARLY, 0.05 * top["metrics"]["placed"]) if top and cells(r) > cells(top) else 0.0
        if top is None or r["metrics"]["placed"] < top["metrics"]["placed"] - noise:
            top = r
    return top


def seen(run):
    """Has somebody looked at it and said keep?"""
    return bool(run and (run["review"] or {}).get("verdict") == "keep")
