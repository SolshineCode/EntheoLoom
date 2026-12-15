"""The engine's side of morph anchors (stage.anchors): the `anchors` command, placing them in the background, and the
pictures the panel's placing tool clicks in. Nothing here touches the render thread's time: files are written by the
engine's file worker (`post`), and finding anchors (from the shape, or with the vision agent) runs on this desk's own
thread, one model at a time.

    anchors {model, op: "set", points: {eye_l: [x, y, z], eye_r: [...], mouth: [...]}}     # or a, b, c
    anchors {model, op: "clear"}
    anchors {model, op: "find"}           # from the shape alone (stage.anchor_find.auto_find)
    anchors {model, op: "place"}          # with the vision agent (stage.anchor_agent) when allowed, else as "find"

The vision agent is OPT-IN (`auto`, off unless Stage is started with `--anchor-agent on`): it spends credits and calls
an outside program, so nothing may start it unasked during a show. With `auto` off, only a person's click in the
panel ("Place anchors with an agent", source "panel") uses it, for that one model; a "place" from anyone else finds
from the shape alone and the file's notes say so. With `auto` on, an AI's "place" uses it too, and `want(models)` is
the automatic way: models that join a morph chain without anchors are placed in the background, each once per run.
AI and automatic placings together are at most LIMIT models per run.
"""
import io
import queue
import threading
from collections import OrderedDict, deque

from . import anchor_agent as _ag
from . import anchor_find as _af
from . import anchors as _an
from . import meshes as _mesh

OPS = ("set", "clear", "find", "place")
AGENT_SOURCES = ("assistant", "agent", "mcp")       # (stage.engine.AGENT_SOURCES) who is an AI when it sends a command
PERSON = "panel"                # the source of a person's click: the one asking that uses the agent while `auto` is off
NOT_ON = "found from the shape alone: the vision agent is used only when Stage is started with --anchor-agent on, " \
         "or from the panel's Place anchors with an agent"
LIMIT = _ag.LIMIT               # models placed without being asked, per run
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
        self._tris = OrderedDict()       # model name -> (mtime, triangles): for the placing tool's pictures
        self._depth = OrderedDict()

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

    def command(self, c, who=None):
        """Apply an `anchors` command (see the module's text). Raises ValueError with the reason when refused."""
        op = c.get("op")
        if op not in OPS:
            raise ValueError("anchors: op must be one of " + ", ".join(OPS))
        name = self._name(c.get("model"))
        folder = self._dir()
        if op == "set":
            try:
                names, pts = _an.clean(c.get("points"))
            except _an.AnchorError as ex:
                raise ValueError(f"anchors: {ex}") from None
            points = {n: [float(v) for v in pts[i]] for i, n in enumerate(names)}
            prov = _an.provenance("hand", agent=who)
            self._post(lambda: self._save(folder, name, points, prov))
        elif op == "clear":
            self._post(lambda: self._save(folder, name, None, None))
        else:
            use = op == "place" and self.agent is not None and (who == PERSON or self.auto)
            if use and who != PERSON:
                with self._lock:                         # an AI's asking spends the same allowance as the automatic way
                    if name not in self._tried and len(self._tried) >= LIMIT:
                        raise ValueError(f"anchors: {LIMIT} models were placed with the vision agent this run already; "
                                         "the operator can place more from the Anchors sheet, or use op find")
                    self._tried.add(name)
            self._enqueue(name, use_agent=use, auto=False,
                          why=NOT_ON if op == "place" and not use and self.agent is not None else None)

    def want(self, models):
        """Models that have just joined a morph chain: those without anchors are placed in the background (when `auto`
        is on and there is an agent; never from the shape alone, which is too often wrong to use unasked), each once
        per run, LIMIT per run at most. Returns the names taken up now."""
        folder = self._dir()
        if not self.auto or self.agent is None or folder is None:
            return []
        took = []
        for m in models:
            name = _mesh.model_name(m) if isinstance(m, str) else None
            if name is None:
                continue
            with self._lock:
                if name in self._tried or len(self._tried) >= LIMIT:
                    continue
            if _an.path_of(folder, name).is_file():
                continue
            with self._lock:
                self._tried.add(name)
            self._enqueue(name, use_agent=True, auto=True)
            took.append(name)
        return took

    def _save(self, folder, name, points, prov):
        try:
            _an.save(folder, name, points, prov)
        except (OSError, _an.AnchorError) as ex:
            self._note(name, "failed", note=f"could not be saved: {ex}")
            return
        if points is None:
            self._note(name, "cleared")
        else:
            self._note(name, "placed", method=prov.get("method"), confidence=prov.get("confidence"))

    def _note(self, name, status, **f):
        row = dict(model=name, status=status, **{k: v for k, v in f.items() if v is not None})
        with self._lock:
            self._recent.append(row)
        if self._emit:
            try:
                self._emit("anchors", **row)
            except Exception:
                pass

    # ------------------------------------------------------------------ the background
    def _enqueue(self, name, use_agent, auto, why=None):
        with self._lock:
            if self._closed:
                return
            if name == self._busy or name in self._queued:
                return
            self._queued.append(name)
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="stage-anchors", daemon=True)
                self._thread.start()
        self._q.put((name, use_agent, auto, why))

    def _run(self):
        while True:
            job = self._q.get()
            if job is None:
                return
            name, use_agent, auto, why = job
            with self._lock:
                if name in self._queued:
                    self._queued.remove(name)
                self._busy = name
            try:
                self._place(name, use_agent, auto, why)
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
            while len(self._tris) > 2:
                old, _ = self._tris.popitem(last=False)
                for k in [k for k in self._depth if k[0] == old]:
                    del self._depth[k]
        return tris

    # ------------------------------------------------------------------ what the panel and agents read (any thread but the render thread)
    def status(self):
        """For the live packet: small, no file is read."""
        with self._lock:
            return dict(agent=str(getattr(self.agent, "name", "agent")) if self.agent is not None else None,
                        auto=self.auto, busy=self._busy, queued=len(self._queued), recent=list(self._recent),
                        auto_used=len(self._tried), auto_limit=LIMIT)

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

    def view_png(self, model, side, marks=()):
        """A PNG of the model from `side` (A front +Z, B +X, C back, D -X, E top, F bottom) with numbered `marks`
        ([(label, [x, y, z])]), for the placing tool."""
        name = self._name(model)
        tris = self._triangles(self._dir(), name)
        img = _af.picture(tris, self._view(side), marks=marks, grid=False)
        buf = io.BytesIO()
        img.save(buf, "PNG")
        return buf.getvalue()

    def pick(self, model, side, x, y):
        """The point of the model's surface under pixel (x, y) of that picture ([x, y, z]), or None off the model."""
        name = self._name(model)
        tris = self._triangles(self._dir(), name)
        vw = self._view(side)
        key = (name, side)
        with self._lock:
            depth = self._depth.get(key)
        if depth is None:
            depth = _af.raster(tris, vw)[0]
            with self._lock:
                self._depth[key] = depth
                while len(self._depth) > 6:
                    self._depth.popitem(last=False)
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
