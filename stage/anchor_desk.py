"""The engine's side of morph anchors (stage.anchors): the `anchors` command, placing them in the background, and the
pictures the panel's placing tool clicks in. Nothing here touches the render thread's time: files are written by the
engine's file worker (`post`), and finding anchors (from the shape, or with the vision agent) runs on this desk's own
thread, one model at a time.

    anchors {model, op: "set", points: {eye_l: [x, y, z], eye_r: [...], mouth: [...]}}     # or a, b, c
    anchors {model, op: "clear"}
    anchors {model, op: "find"}           # from the shape alone (stage.anchor_find.auto_find)
    anchors {model, op: "place"}          # with the vision agent (stage.anchor_agent) when allowed, else as "find"
    anchors {op: "more", confirm: true}   # the operator allows LIMIT more agent placings this run

The vision agent is OPT-IN (`auto`, off unless Stage is started with `--anchor-agent on`): it spends credits and calls
an outside program, so nothing may start it unasked during a show. With `auto` off, only a person's click in the
panel ("Place anchors with an agent", source "panel") uses it, for that one model; a "place" from anyone else finds
from the shape alone and the file's notes say so. With `auto` on, an AI's "place" uses it too, and `want(models)` is
the automatic way: models that join a morph chain without anchors are placed in the background, each once per run.

EVERY placing with the agent counts towards LIMIT per run, whoever asked: the operator's clicks, an AI's, the
automatic way's. The source of a command ("panel") is what the sender says it is (a header any holder of the Stage's
token can send), so it is not what bounds the spending: the count is. Past it nothing more is placed with the agent
until the operator allows LIMIT more (`op: "more"` with `confirm: true`: a button and a second, confirming button
in the Anchors sheet; refused from an AI's sources, and neither the MCP server nor the assistant has it).

An AI (AGENT_SOURCES) may not change anchors that were placed by hand: set, clear, find and place are refused over
such a file. What an AI sets is marked `method: agent` with its source, never `hand`. stage.anchors.save keeps the
file that was there as .bak in any case.

Anchors that are set are looked at once more with the model's shape: when eye_l and eye_r are the wrong way round
(stage.anchor_find.eyes_swapped) they are saved as given, with a warning in the file's notes and in the result.
"""
import io
import queue
import threading
from collections import OrderedDict, deque

from . import anchor_agent as _ag
from . import anchor_find as _af
from . import anchors as _an
from . import meshes as _mesh

OPS = ("set", "clear", "find", "place", "more")
AGENT_SOURCES = ("assistant", "agent", "mcp")       # (stage.engine.AGENT_SOURCES) who is an AI when it sends a command
PERSON = "panel"                # the source of a person's click: the one asking that uses the agent while `auto` is off
NOT_ON = "found from the shape alone: the vision agent is used only when Stage is started with --anchor-agent on, " \
         "or from the panel's Place anchors with an agent"
LIMIT = _ag.LIMIT               # placings with the vision agent per run, until the operator allows as many again
SIDES = {s[0]: s for s in _ag.SIDES}
VIEW = 384


class AnchorDesk:
    def __init__(self, models_dir, post=None, emit=None, agent=None, auto=False, work=None):
        """`models_dir`: a callable giving the models folder (or None). `post(fn)`: run fn on the engine's file worker.
        `emit(kind, **fields)`: the session log. `agent`: stage.anchor_agent's kind of callable, or None (then
        "place" uses the shape alone). `auto`: the opt-in (see the module's text). `work`: where the agent's pictures go (default: .anchor-work in the folder)."""
        self._dir, self._post, self._emit = models_dir, post or (lambda fn: fn()), emit
        self.agent, self.auto, self._work = agent, bool(auto), work
        self._lock = threading.Lock()
        self._q = queue.Queue()
        self._thread = None
        self._closed = False
        self._busy = None
        self._queued = []
        self._recent = deque(maxlen=8)
        self._tried = set()              # models the automatic way has taken up this run
        self._used, self._extra = 0, 0   # placings with the agent this run; what the operator allowed past LIMIT
        self._tris = OrderedDict()       # model name -> (mtime, triangles): for the placing tool's pictures
        self._drawn = OrderedDict()      # (model name, side) -> (depth, picture without marks): drawn once, not per request

    # ------------------------------------------------------------------ the command
    def _name(self, model):
        mid = model if isinstance(model, str) and model.startswith(_mesh.PREFIX) else \
            (_mesh.PREFIX + model if isinstance(model, str) else None)
        if _mesh.model_name(mid) is None:                  # (the name is checked: no path gets through)
            mid = None
        folder = self._dir()
        if mid is None or folder is None or _mesh.path_of(folder, mid) is None or not _mesh.path_of(folder, mid).is_file():
            raise ValueError("anchors: model must be a 3D model in the models folder")
        return _mesh.model_name(mid)

    def limit(self):
        return LIMIT + self._extra

    def _spend(self, name=None):
        """Count one placing with the agent, or raise when the run's allowance is used up."""
        with self._lock:
            if self._used >= self.limit():
                raise ValueError(f"anchors: {self.limit()} placings with the vision agent were made this run already; "
                                 f"the operator can allow {LIMIT} more in the Anchors sheet, or use op find")
            self._used += 1
            if name is not None:
                self._tried.add(name)

    def command(self, c, who=None):
        """Apply an `anchors` command (see the module's text). Raises ValueError with the reason when refused."""
        op = c.get("op")
        if op not in OPS:
            raise ValueError("anchors: op must be one of " + ", ".join(OPS))
        ai = who in AGENT_SOURCES
        if op == "more":
            if who != PERSON:
                raise ValueError("anchors: allowing more agent placings is the operator's, in the Anchors sheet")
            if c.get("confirm") is not True:
                raise ValueError("anchors: op more needs confirm: true")
            with self._lock:
                self._extra += LIMIT
            self._note(None, "allowed", note=f"{self.limit()} placings with the vision agent are allowed this run now")
            return
        name = self._name(c.get("model"))
        folder = self._dir()
        if ai:
            got = _an.load(folder, name)
            if got is not None and got["provenance"].get("method") == "hand":
                raise ValueError(f"anchors: the anchors of {name} were placed by hand: an agent may not change them "
                                 "(the operator can, in the model's Anchors sheet)")
        if op == "set":
            try:
                names, pts = _an.clean(c.get("points"))
            except _an.AnchorError as ex:
                raise ValueError(f"anchors: {ex}") from None
            points = {n: [float(v) for v in pts[i]] for i, n in enumerate(names)}
            method = "agent" if ai else "hand"
            self._enqueue(name, lambda: self._set(folder, name, points, method, who))
        elif op == "clear":
            self._post(lambda: self._save(folder, name, None, None))
        else:
            use = op == "place" and self.agent is not None and (who == PERSON or self.auto)
            with self._lock:
                waiting = name == self._busy or name in self._queued
            if use and not waiting:                      # (a model that is being placed already is not paid for twice)
                self._spend(name)
            why = NOT_ON if op == "place" and not use and self.agent is not None else None
            self._enqueue(name, lambda: self._place(name, use, False, why))

    def want(self, models):
        """Models that have just joined a morph chain: those without anchors are placed in the background (when `auto`
        is on and there is an agent; never from the shape alone, which is too often wrong to use unasked), each once
        per run, and no more once the run's allowance of agent placings is used. Returns the names taken up now."""
        folder = self._dir()
        if not self.auto or self.agent is None or folder is None:
            return []
        took = []
        for m in models:
            name = _mesh.model_name(m) if isinstance(m, str) else None
            if name is None:
                continue
            with self._lock:
                if name in self._tried:
                    continue
            if _an.path_of(folder, name).is_file():
                continue
            try:
                self._spend(name)
            except ValueError:
                break
            self._enqueue(name, lambda name=name: self._place(name, True, True))
            took.append(name)
        return took

    def _set(self, folder, name, points, method, who):
        """Save points somebody gave (on the desk's thread: the model's shape is read for the swapped-eyes check)."""
        notes = []
        try:
            if _af.eyes_swapped(self._triangles(folder, name), points) is True:
                notes.append(_af.SWAPPED)
        except (_mesh.ModelError, OSError):
            pass
        self._save(folder, name, points, _an.provenance(method, agent=who, notes=notes))

    def _save(self, folder, name, points, prov):
        try:
            _an.save(folder, name, points, prov)
        except (OSError, _an.AnchorError) as ex:
            self._note(name, "failed", note=f"could not be saved: {ex}")
            return
        if points is None:
            self._note(name, "cleared")
        else:
            self._note(name, "placed", method=prov.get("method"), confidence=prov.get("confidence"),
                       note="; ".join(prov.get("notes") or []) or None)

    def _note(self, name, status, **f):
        row = dict(status=status, **{k: v for k, v in f.items() if v is not None})
        if name is not None:
            row = dict(model=name, **row)
        with self._lock:
            self._recent.append(row)
        if self._emit:
            try:
                self._emit("anchors", **row)
            except Exception:
                pass

    # ------------------------------------------------------------------ the background
    def _enqueue(self, name, job):
        """Run `job()` for this model on the desk's thread, one model at a time; not twice for a model that waits."""
        with self._lock:
            if self._closed:
                return
            if name == self._busy or name in self._queued:
                return
            self._queued.append(name)
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="stage-anchors", daemon=True)
                self._thread.start()
        self._q.put((name, job))

    def _run(self):
        while True:
            got = self._q.get()
            if got is None:
                return
            name, job = got
            with self._lock:
                if name in self._queued:
                    self._queued.remove(name)
                self._busy = name
            try:
                job()
            except Exception as ex:                  # nothing a model or an agent does may end this thread
                self._note(name, "failed", note=f"{type(ex).__name__}: {str(ex)[:160]}")
            finally:
                with self._lock:
                    self._busy = None

    def _place(self, name, use_agent, auto, why=None):
        folder = self._dir()
        if folder is None:
            return
        if auto and _an.path_of(folder, name).is_file():
            return
        tris = self._triangles(folder, name)
        agent = self.agent if use_agent else None
        if agent is not None:
            from pathlib import Path
            work = Path(self._work) if self._work else Path(folder) / ".anchor-work"
            r = _ag.place(name, tris, agent, work)
            points, prov = r["points"], r["provenance"]
            calls = r["calls"]
        else:
            calls = 0
            try:
                g = _af.auto_find(tris)
                points = g["points"]
                wrong = _ag.checks(points)
                if wrong:
                    raise _an.AnchorError("; ".join(wrong))
                prov = _an.provenance("geometry", min(g["confidence"], 0.4), None,
                                      ([why] if why else []) + ["found from the shape alone: check them by eye"]
                                      + g["notes"])
            except _an.AnchorError as ex:
                points, prov = None, dict(method="none", notes=[str(ex)])
        if points is None:
            self._note(name, "failed", method=prov.get("method"), calls=calls or None,
                       note="; ".join(prov.get("notes") or [])[:240] or "no anchors were found")
            return
        _an.save(folder, name, points, prov)
        self._note(name, "placed", method=prov.get("method"), confidence=prov.get("confidence"), calls=calls or None,
                   note="check them by eye" if prov.get("confidence", 0.0) < 0.6 else None)

    def _triangles(self, folder, name):
        path = _mesh.path_of(folder, _mesh.PREFIX + name)
        mt = path.stat().st_mtime_ns
        with self._lock:
            got = self._tris.get(name)
            if got is not None and got[0] == mt:
                self._tris.move_to_end(name)
                return got[1]
        tris = _af.tris_of(_mesh.load_glb(path))
        with self._lock:
            self._tris[name] = (mt, tris)
            for k in [k for k in self._drawn if k[0] == name]:        # the file changed: its pictures are stale
                del self._drawn[k]
            while len(self._tris) > 2:
                old, _ = self._tris.popitem(last=False)
                for k in [k for k in self._drawn if k[0] == old]:
                    del self._drawn[k]
        return tris

    # ------------------------------------------------------------------ what the panel and agents read (any thread but the render thread)
    def status(self):
        """For the live packet: small, no file is read."""
        with self._lock:
            return dict(agent=str(getattr(self.agent, "name", "agent")) if self.agent is not None else None,
                        auto=self.auto, busy=self._busy, queued=len(self._queued), recent=list(self._recent),
                        auto_used=self._used, auto_limit=self.limit())

    def listing(self):
        """[{model, anchored, names?, method?, confidence?, date?}] for every model in the folder."""
        folder = self._dir()
        out = []
        for m in (_mesh.list_models(folder) if folder is not None else []):
            got = _an.load(folder, m["name"])
            row = dict(model=m["name"], anchored=got is not None)
            if got is not None:
                p = got["provenance"]
                row.update(names=list(got["names"]), **{k: p[k] for k in ("method", "agent", "confidence", "date") if k in p})
            out.append(row)
        return out

    def info(self, model):
        """{model, anchored, points?, provenance?, views: [A..F]} of one model."""
        name = self._name(model)
        got = _an.load(self._dir(), name)
        out = dict(model=name, anchored=got is not None, views=list(SIDES), size=VIEW)
        if got is not None:
            out.update(points={n: [round(float(v), 5) for v in got["points"][i]] for i, n in enumerate(got["names"])},
                       provenance=got["provenance"])
        return out

    def _view(self, side):
        if side not in SIDES:
            raise ValueError("anchors: side must be one of " + ", ".join(SIDES))
        _, front, up = SIDES[side]
        return _an.views(front, up, VIEW)["front"]

    def _look(self, name, side):
        """(depth, the picture without marks, the view) of a model from a side: drawn once and kept (two models' six
        sides at most, about a megabyte each), so marks and clicks cost no new drawing."""
        vw = self._view(side)
        tris = self._triangles(self._dir(), name)
        key = (name, side)
        with self._lock:
            got = self._drawn.get(key)
            if got is not None:
                self._drawn.move_to_end(key)
        if got is None:
            drawn = _af.raster(tris, vw)
            got = (drawn[0], _af.picture(tris, vw, grid=False, drawn=drawn))
            with self._lock:
                self._drawn[key] = got
                while len(self._drawn) > 12:
                    self._drawn.popitem(last=False)
        return got[0], got[1], vw, tris

    def view_png(self, model, side, marks=()):
        """A PNG of the model from `side` (A front +Z, B +X, C back, D -X, E top, F bottom) with numbered `marks`
        ([(label, [x, y, z])]), for the placing tool."""
        name = self._name(model)
        _, base, vw, _ = self._look(name, side)
        img = _af.draw_marks(base.copy(), vw, marks) if marks else base
        buf = io.BytesIO()
        img.save(buf, "PNG")
        return buf.getvalue()

    def pick(self, model, side, x, y):
        """The point of the model's surface under pixel (x, y) of that picture ([x, y, z]), or None off the model."""
        name = self._name(model)
        depth, _, vw, tris = self._look(name, side)
        hit = _af.pick_near(tris, vw, float(x), float(y), depth)
        return None if hit is None else [round(float(v), 5) for v in hit]

    def close(self):
        with self._lock:
            self._closed = True
            t = self._thread
        if t is not None:
            self._q.put(None)

    def idle(self):
        """True when nothing is being placed or waiting (tests)."""
        with self._lock:
            return self._busy is None and not self._queued
