"""Calibrating a real object: where the projector stands relative to a 3D model, so the model's picture lands on the
object itself (see stage.mapping.pose for the maths and stage.render.models.pose_view for the camera). Pure Python.

It belongs to the venue, so it is saved per output in mapping.json next to the surfaces:

    "objects": {"<model id>": {"points": [[x, y, z, px, py], ...],   model space (normalised) and output pixels
                               "p": [12 numbers],                    the 3 x 4 matrix by rows: model -> pixels of `size`
                               "lens": {"f", "cx", "cy"} | null, "fit": "free" | "lens" | "pose",
                               "edges": [[ax, ay, az, bx, by, bz, x1, y1, x2, y2], ...],   only when there are any
                               "loo": {"median", "max"}, "rms": px, "size": [w, h], "when": "2026-12-14 21:30",
                               "stamp": int | null}},                the model's shape then (meshes.points_stamp)
    "lens": {"f", "cx", "cy", "size": [w, h], "when"} | null         this projector's lens, reused for later objects
    "wraps": {"<model id>": {"<face>": {...}}}                       what each face shows (stage.faces), only when there are any

One pose per model per output, at most MAX_OBJECTS. Both live in the output's `SurfaceSet.extra`, so they share the
Mapping view's undo: `accept`, `remove` and `lens_clear` are one undo step each.

The engine command is `objcal` (ObjectCal.command, reached through MappingStore.object_command):

    begin        model, output?            start a session for that model (its saved points come back, to be redone)
    point_add    p [x, y, z] | vertex, x?, y?    a point of the model; its crosshair starts where the current fit
                                           puts it, else in the middle of the frame. At most MAX_POINTS
    point_move   i, x, y                   put crosshair i there (output pixels, half a frame of overscan)
    point_nudge  i, dx, dy, g?             move it by that much
    point_select i        point_del  i
    solve        mode? auto | free | lens | pose     solve now with that mode (kept for the rest of the session)
    accept       keep_lens? (true)         save the pose (and the lens a lens fit found): one undo step; ends the session
    cancel                                 end the session, nothing saved
    remove       model, output?            forget a saved pose (one undo step)
    lens_clear   output?                   forget the saved lens (one undo step)
    edge_add     a, b, x1?, y1?, x2?, y2?  a line of the model (its two ends, model space) lies along a line on the projector: at
                                           first where the fit puts it. How far along the line does not count. At most MAX_EDGES
    edge_move    i, x1, y1, x2, y2         edge_nudge  i, dx, dy, g?         edge_del  i
    auto                                   find the object in the last wall scan (stage.mapping.objmatch, on the worker): the answer
                                           comes as ordinary points to look at and correct; nothing is saved until `accept`
    face         model, faces? [numbers], output?, and what they show (stage.faces.clean_face), or reset true: one undo step (a
                                           gesture `g` joins several). Without `faces`: every face
    make         kind, dims?               write a ready-made shape (stage.shapes) into the models folder

A session is runtime state, never saved. It solves by itself SOLVE_QUIET_S after the last edit, and at once for
`solve` and for an `accept` whose points have no fit yet: always on the store's worker when it has one (a solve with
its leave-one-out takes a tenth of a second at 7 points and most of a second at 32, too long for the render thread).
So with a worker `solve` only asks, and `accept` finishes when the answer arrives (the session shows `pending` until
then; an edit in between takes the accept back, and points that cannot be solved leave the session open with the
reason in its `note`). Without a worker (tests, tools) both solve in place and a refusal raises. What cannot be
solved yet is not an error of an edit: the session's `note` says what to add. A refused command raises ValueError
with the reason.

A lens is kept for later objects only when the fit says it is sure of it (pose.solve's `lens_sure`): nearly flat
points give a pose that fits them and a focal length that is a guess.
"""
import copy
import math
import queue
import time
import zlib

from .. import faces as _faces
from .. import meshes as _mesh
from .. import shapes as _shapes
from . import pose as _pose
from . import surfaces as S
from . import warp as _warp

OPS = ("begin", "point_add", "point_move", "point_nudge", "point_select", "point_del", "solve", "accept", "cancel",
       "remove", "lens_clear", "edge_add", "edge_move", "edge_nudge", "edge_del", "auto", "face", "make")
MAX_EDGES = _pose.MAX_EDGES
MAX_WRAPS = 32                # models with faces of their own, an output
LINES_MAX = 80                # of the model's lines, drawn while calibrating
MAX_POINTS = _pose.MAX_POINTS
MAX_OBJECTS = 8
MODEL_REACH = 4.0             # a model point's coordinates are kept within this (the model itself has radius 1)
SOLVE_QUIET_S = 0.25          # a session solves this long after its last edit
ASPECT_TOL = 0.005            # the window may differ this much in shape from the calibration's size
FITS = ("free", "lens", "pose")
NOTE_MAX = 160


# ---------------------------------------------------------------------------------------------- validation

def _model(v):
    if _mesh.model_name(v) is None:
        raise ValueError("'model' must be a 3D model's id, like model:box")
    return v


def _gesture(c, out):
    g = c.get("g")
    if g is not None:
        if isinstance(g, bool) or not isinstance(g, (int, str)) or len(str(g)) > 24:
            raise ValueError("'g' must be a short gesture id")
        out["g"] = g


def validate_cmd(c):
    """Normalized copy of one {"cmd": "objcal", "op": ...} command; ValueError if malformed. Unknown fields are
    dropped; numbers are bounded here and clamped to the output's overscan when applied (as `surf` does)."""
    if not isinstance(c, dict) or c.get("op") not in OPS:
        raise ValueError("'op' must be one of " + ", ".join(OPS))
    op = c["op"]
    out = {"cmd": "objcal", "op": op}
    if op in ("begin", "remove", "lens_clear", "face") and "output" in c:
        out["output"] = S._int(c["output"], 0, S.MAX_OUTPUTS - 1, "output")
    if op in ("begin", "remove", "face"):
        out["model"] = _model(c.get("model"))
    if op == "make":
        out["kind"], out["dims"] = c.get("kind"), _shapes.clean(c.get("kind"), c.get("dims"))
    elif op == "face":
        if c.get("faces") is not None:
            v = c["faces"]
            if not isinstance(v, (list, tuple)) or not 1 <= len(v) <= _faces.MAX_FACES:
                raise ValueError("'faces' must be a list of face numbers")
            out["faces"] = sorted({S._int(k, 0, _faces.MAX_FACES - 1, "faces") for k in v})
        out["reset"] = S._flag(c.get("reset", False), "reset")
        out["show"] = _faces.clean_face({k: c.get(k) for k in _faces.DEFAULT})
        if not out["show"] and not out["reset"]:
            raise ValueError("'face' needs something to change: " + ", ".join(_faces.DEFAULT))
        _gesture(c, out)
    elif op in ("edge_add", "edge_move", "edge_nudge", "edge_del"):
        if op == "edge_add":
            for k in ("a", "b"):
                p = c.get(k)
                if not isinstance(p, (list, tuple)) or len(p) != 3:
                    raise ValueError(f"'{k}' must be [x, y, z], one end of the edge on the model")
                out[k] = [S._num(v, -MODEL_REACH, MODEL_REACH, k) for v in p]
            if math.dist(out["a"], out["b"]) < 1.0e-3:
                raise ValueError("an edge needs two different ends")
        else:
            out["i"] = S._int(c.get("i"), 0, MAX_EDGES - 1, "i")
        at = ("x1", "y1", "x2", "y2")
        if op == "edge_move" or (op == "edge_add" and any(k in c for k in at)):
            out.update({k: S._num(c.get(k), -S.BIG, S.BIG, k) for k in at})
            if math.dist((out["x1"], out["y1"]), (out["x2"], out["y2"])) < 2.0:
                raise ValueError("an edge must have a length: pull its two ends apart")
        elif op == "edge_nudge":
            out["dx"], out["dy"] = S._num(c.get("dx"), -S.BIG, S.BIG, "dx"), S._num(c.get("dy"), -S.BIG, S.BIG, "dy")
            _gesture(c, out)
    elif op == "point_add":
        if ("p" in c) == ("vertex" in c):
            raise ValueError("'point_add' needs p [x, y, z] or vertex, one of them")
        if "p" in c:
            p = c["p"]
            if not isinstance(p, (list, tuple)) or len(p) != 3:
                raise ValueError("'p' must be [x, y, z]")
            out["p"] = [S._num(v, -MODEL_REACH, MODEL_REACH, "p") for v in p]
        else:
            out["vertex"] = S._int(c["vertex"], 0, 10 ** 7, "vertex")
        if ("x" in c) != ("y" in c):
            raise ValueError("'x' and 'y' go together")
        if "x" in c:
            out["x"], out["y"] = S._num(c["x"], -S.BIG, S.BIG, "x"), S._num(c["y"], -S.BIG, S.BIG, "y")
    elif op in ("point_move", "point_nudge", "point_select", "point_del"):
        out["i"] = S._int(c.get("i"), 0, MAX_POINTS - 1, "i")
        if op == "point_move":
            out["x"], out["y"] = S._num(c.get("x"), -S.BIG, S.BIG, "x"), S._num(c.get("y"), -S.BIG, S.BIG, "y")
        elif op == "point_nudge":
            out["dx"], out["dy"] = S._num(c.get("dx"), -S.BIG, S.BIG, "dx"), S._num(c.get("dy"), -S.BIG, S.BIG, "dy")
            _gesture(c, out)
    elif op == "solve":
        out["mode"] = S._choice(c.get("mode", "auto"), _pose.MODES, "mode")
    elif op == "accept":
        out["keep_lens"] = S._flag(c.get("keep_lens", True), "keep_lens")
    return out


# ---------------------------------------------------------------------------------------------- the saved data

def _finite(v):
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)


def _size(v):
    if (not isinstance(v, (list, tuple)) or len(v) != 2
            or any(isinstance(x, bool) or not isinstance(x, int) or not 16 <= x <= 16384 for x in v)):
        raise ValueError("bad size")
    return [int(v[0]), int(v[1])]


def _when(v):
    return "".join(ch for ch in v if ch.isprintable())[:40] if isinstance(v, str) else ""


def _stamp(v):
    return v if isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 2 ** 32 else None


def clean_lens(raw, sized=True):
    """A lens from untrusted JSON: {f, cx, cy} (and size, when), or ValueError."""
    if not isinstance(raw, dict) or not all(_finite(raw.get(k)) for k in ("f", "cx", "cy")) or raw["f"] <= 0:
        raise ValueError("bad lens")
    out = dict(f=float(raw["f"]), cx=float(raw["cx"]), cy=float(raw["cy"]))
    if sized:
        out.update(size=_size(raw.get("size")), when=_when(raw.get("when")))
    return out


def clean_object(raw):
    """One saved object from untrusted JSON, or ValueError with what is wrong with it."""
    if not isinstance(raw, dict):
        raise ValueError("not an object")
    pts = raw.get("points")
    if not isinstance(pts, list) or len(pts) > MAX_POINTS:
        raise ValueError("bad points")
    points = []
    for q in pts:
        if not isinstance(q, (list, tuple)) or len(q) != 5 or not all(_finite(v) for v in q):
            raise ValueError("bad point")
        points.append([float(v) for v in q])
    p = raw.get("p")
    if not isinstance(p, (list, tuple)) or len(p) != 12 or not all(_finite(v) for v in p):
        raise ValueError("bad matrix")
    if raw.get("fit") not in FITS:
        raise ValueError("bad fit")
    loo = raw.get("loo") if isinstance(raw.get("loo"), dict) else {}
    more = {}
    if raw.get("edges"):
        e = raw["edges"]
        if (not isinstance(e, list) or len(e) > MAX_EDGES
                or any(not isinstance(q, (list, tuple)) or len(q) != 10 or not all(_finite(v) for v in q) for q in e)):
            raise ValueError("bad edges")
        more["edges"] = [[float(v) for v in q] for q in e]
    return dict(points=points, p=[float(v) for v in p],
                lens=None if raw.get("lens") is None else clean_lens(raw["lens"], sized=False), fit=raw["fit"],
                loo={k: (float(loo[k]) if _finite(loo.get(k)) else None) for k in ("median", "max")},
                rms=float(raw["rms"]) if _finite(raw.get("rms")) else None, size=_size(raw.get("size")),
                when=_when(raw.get("when")), stamp=_stamp(raw.get("stamp")), **more)


def clean_extra(raw):
    """An output's {objects, lens} from its mapping.json entry, and notes on what had to be dropped. Never raises:
    one broken object does not take the others, or the surfaces, down."""
    notes, objects, lens = [], {}, None
    src = raw.get("objects") if isinstance(raw, dict) else None
    if src is not None and not isinstance(src, dict):
        notes.append("the calibrated objects were not readable and were dropped")
        src = None
    for name, item in (src or {}).items():
        if _mesh.model_name(name) is None:
            notes.append(f"calibrated object {str(name)[:60]!r} dropped: not a model id")
            continue
        if len(objects) >= MAX_OBJECTS:
            notes.append(f"calibrated object {name!r} dropped: at most {MAX_OBJECTS} an output")
            continue
        try:
            objects[name] = clean_object(item)
        except (ValueError, TypeError, KeyError) as ex:
            notes.append(f"calibrated object {name!r} dropped: {ex}")
    src = raw.get("lens") if isinstance(raw, dict) else None
    if src is not None:
        try:
            lens = clean_lens(src)
        except (ValueError, TypeError, KeyError):
            notes.append("the saved lens was not readable and was dropped")
    out, wraps = dict(objects=objects, lens=lens), {}
    src = raw.get("wraps") if isinstance(raw, dict) else None
    for name, item in (src.items() if isinstance(src, dict) else ()):
        try:
            if _mesh.model_name(name) is None or len(wraps) >= MAX_WRAPS:
                raise ValueError("not a model id" if len(wraps) < MAX_WRAPS else f"at most {MAX_WRAPS}")
            wraps[name] = _faces.clean_wrap(item)
        except ValueError as ex:
            notes.append(f"the faces of {str(name)[:60]!r} were dropped: {ex}")
    if wraps:
        out["wraps"] = wraps
    return out, notes


def lens_for(extra, size):
    """The output's saved lens in pixels of `size`: {f, cx, cy} or None. A lens saved at another size of the same
    shape is scaled; at another shape it cannot be used."""
    lens = (extra or {}).get("lens")
    if not lens:
        return None
    w, h = lens["size"]
    if abs((size[0] / size[1]) / (w / h) - 1.0) > ASPECT_TOL:
        return None
    k = size[0] / w
    return dict(f=lens["f"] * k, cx=lens["cx"] * k, cy=lens["cy"] * size[1] / h)


def exactness(store, index, size):
    """(exact, why): whether a model drawn with a pose calibrated at `size` on output `index` reaches the projector's
    pixels unmoved. Not when the output has surfaces other than one full-frame surface showing the whole picture,
    when the window's shape differs from the calibration's, or with more than one output window."""
    if len(getattr(store, "windows", None) or {}) > 1:
        return False, "several output windows: a calibrated object is exact with one window only"
    if index != store.active:
        return False, "this output is not the one the window shows"
    o = store.outputs[index]
    surfs = o.set.surfaces
    if surfs:
        ref = S.new_surface(1, o.size)
        s = surfs[0]
        full = (len(surfs) == 1 and s.get("enabled", True) and s.get("shape") == "quad" and not s.get("mask")
                and not _warp.active(s)
                and s.get("content") == "main" and (s.get("source") or {}).get("mode") == "full"
                and all(abs(a - b) <= 1.0e-6 for p, q in zip(s["corners"], ref["corners"]) for a, b in zip(p, q)))
        if not full:
            return False, ("the output has mapping surfaces that move the picture: a calibrated object is exact with "
                           "none, or with one full-frame surface showing the whole picture")
    win = store.window
    if win and abs((win[0] / win[1]) / (size[0] / size[1]) - 1.0) > ASPECT_TOL:
        return False, (f"the window's shape ({win[0]} x {win[1]}) differs from the calibration's "
                       f"({size[0]} x {size[1]})")
    return True, ""


# ---------------------------------------------------------------------------------------------- a session

class Session:
    def __init__(self, model, output, points=()):
        self.model, self.output = model, output
        self.points = [list(p) for p in points]            # [x, y, z, px, py]
        self.edges = []                                    # [ax, ay, az, bx, by, bz, x1, y1, x2, y2]
        self.start = None                                  # a P to correct when the points give none: the saved one, or a match
        self.look = ""                                     # what the automatic match says
        self.looking = None                                # the token of the match that is out on the worker
        self.selected = len(self.points) - 1 if self.points else None
        self.mode = "auto"
        self.fit = None                                    # pose.solve's answer for the points as they are, or None
        self.note = ""                                     # why there is no fit (what to add), or ""
        self.gen = 0                                       # bumps on every edit of the points
        self.solved = -1                                   # the gen `fit` / `note` belong to
        self.due = None
        self.accepting = None                              # the `accept` command waiting for the solve, or None


class ObjectCal:
    """The store's object calibration: the session, the commands, what the panel and a draw are told."""

    def __init__(self, store, wall=time.time):
        self.store = store
        self.wall = wall
        self.points_of = None           # callable(model id) -> {"points": [[x, y, z], ...], "landmarks": n} | None
        self.mesh_of = None             # callable(model id) -> its triangles' corners (n x 3), from the file: worker only
        self.scan_of = None             # callable() -> (scan dict, stage.rig.lens.Lens | None), ValueError why not: worker only
        self.models_dir = None          # where `make` writes
        self.busy = lambda: ""          # what is performing right now, or "": a match keeps the processor busy
        self.made = None                # {n, model | None, note}: the last shape that was asked for
        self.session = None
        self._running = None            # the token of the solve that is out on the worker, or None
        self._done = queue.SimpleQueue()    # (token, session, gen, fit | None, note): put by the job, taken in tick

    # ---- commands
    def command(self, c):
        """One `objcal` command (render thread). Raises ValueError when malformed or refused; True when it did
        something."""
        v = validate_cmd(c)
        op = v["op"]
        st = self.store
        if op == "begin":
            return self._begin(v)
        if op == "remove":
            o = st.output(v.get("output"))
            if v["model"] not in o.set.extra.get("objects", {}):
                raise ValueError(f"no saved calibration of {v['model']} on this output")
            extra = self._extra(o)
            del extra["objects"][v["model"]]
            o.set.edit_extra(extra)
            return st._edited()
        if op == "make":
            return self._make(v)
        if op == "face":
            return self._face(v)
        if op == "lens_clear":
            o = st.output(v.get("output"))
            if not o.set.extra.get("lens"):
                raise ValueError("no lens is saved for this output")
            extra = self._extra(o)
            extra["lens"] = None
            o.set.edit_extra(extra)
            if self.session is not None:
                self._touch()
            return st._edited()
        s = self.session
        if s is None:
            raise ValueError("no calibration is running: begin one first")
        if op == "cancel":
            self.session = None
            st._bump()
            return True
        o = self._output(s)
        if o is None:
            raise ValueError("the output this calibration was for is gone: begin again")
        if op == "auto":
            return self._look(s, o)
        if op.startswith("edge_"):
            return self._edge(s, o, op, v)
        if op == "solve":
            s.mode = v["mode"]
            s.gen += 1                                      # a new question, whatever the points
            s.accepting = None
            return self._ask(s)
        if op == "accept":
            if s.solved == s.gen and s.fit is not None:
                return self._save(s, s.fit, v)
            s.accepting = v
            return self._ask(s)
        if op == "point_add":
            if len(s.points) >= MAX_POINTS:
                raise ValueError(f"at most {MAX_POINTS} points")
            p = v["p"] if "p" in v else self._vertex(s.model, v["vertex"])
            if "x" in v:
                at = [v["x"], v["y"]]
            else:
                at = self._predict(s, p) or [o.size[0] / 2.0, o.size[1] / 2.0]
            s.points.append([*p, *o.set._clamp(at)])
            s.selected = len(s.points) - 1
            return self._touch()
        i = v["i"]
        if i >= len(s.points):
            raise ValueError(f"no point {i + 1}")
        if op == "point_select":
            if s.selected == i:
                return False
            s.selected = i
            st._bump()
            return True
        if op == "point_del":
            del s.points[i]
            s.selected = min(i, len(s.points) - 1) if s.points else None
            return self._touch()
        q = s.points[i]
        new = [v["x"], v["y"]] if op == "point_move" else [q[3] + v["dx"], q[4] + v["dy"]]
        new = o.set._clamp(new)
        if new == q[3:]:
            return False
        q[3:] = new
        s.selected = i
        return self._touch()

    def _begin(self, v):
        st = self.store
        idx = st.active if v.get("output") is None else v["output"]
        o = st.output(idx)
        saved = o.set.extra.get("objects", {})
        if v["model"] not in saved and len(saved) >= MAX_OBJECTS:
            raise ValueError(f"at most {MAX_OBJECTS} calibrated objects an output: forget one first")
        old = saved.get(v["model"])
        pts = old["points"] if old and old["size"] == list(o.size) else ()
        self.session = Session(v["model"], idx, pts)
        if old and old["size"] == list(o.size):
            self.session.edges, self.session.start = [list(e) for e in old.get("edges", ())], list(old["p"])
        self._running = None            # a solve still out belongs to the old session: its answer is dropped, and
        self._touch()                   # one that never comes back must not keep this session from solving
        return True

    # ---- edges
    def _edge(self, s, o, op, v):
        if op == "edge_add":
            if len(s.edges) >= MAX_EDGES:
                raise ValueError(f"at most {MAX_EDGES} edges")
            if "x1" in v:
                at = [v["x1"], v["y1"], v["x2"], v["y2"]]
            else:
                q = self._place(s, [v["a"], v["b"]])
                if q is None:
                    raise ValueError("where this edge lies is not known yet: place points first, or say x1, y1, x2, y2")
                at = [c for p in q for c in p]
            s.edges.append([*v["a"], *v["b"], *at])
            return self._touch()
        if v["i"] >= len(s.edges):
            raise ValueError(f"no edge {v['i'] + 1}")
        if op == "edge_del":
            del s.edges[v["i"]]
            return self._touch()
        e = s.edges[v["i"]]
        new = ([v["x1"], v["y1"], v["x2"], v["y2"]] if op == "edge_move"
               else [e[6] + v["dx"], e[7] + v["dy"], e[8] + v["dx"], e[9] + v["dy"]])
        if any(abs(c) > S.BIG for c in new):
            raise ValueError("an edge cannot lie that far out")
        if new == e[6:]:
            return False
        e[6:] = new
        return self._touch()

    def _place(self, s, pts):
        """Projector pixels of model points with the fit, or the pose the session began with; None without either, or behind."""
        p = s.fit["p"] if s.fit is not None else s.start
        if p is None:
            return None
        try:
            if (_pose.depths(p, pts) <= 0).any():
                return None
            q = _pose.project(p, pts)
        except Exception:
            return None
        return q.tolist() if abs(q).max() < S.BIG and (q == q).all() else None

    def _lines(self, s):
        """The model's lines where the fit puts them: [[number, x1, y1, x2, y2, seen from the projector 0 | 1]]."""
        src = (self.points_of(s.model) if self.points_of is not None else None) or {}
        lines, sides = src.get("edges") or [], src.get("edge_sides") or []
        p = s.fit["p"] if s.fit is not None else s.start
        if p is None or not lines:
            return []
        import numpy as np
        ends = np.array(lines[:400], float).reshape(-1, 3)
        try:
            m = np.array(p, float).reshape(3, 4)
            eye = -np.linalg.solve(m[:, :3], m[:, 3])
            if (_pose.depths(p, ends) <= 0).any():
                return []
            q = _pose.project(p, ends).reshape(-1, 4)
        except Exception:
            return []
        if not np.isfinite(q).all() or np.abs(q).max() >= S.BIG:
            return []
        out = []
        for k, row in enumerate(np.round(q, 1).tolist()):
            n = np.array(sides[k]) if k < len(sides) else np.zeros((0, 3))
            out.append([k, *row, int(not len(n) or bool((n @ (eye - ends[2 * k]) > 0).any()))])
        out.sort(key=lambda r: (-r[5], r[0]))
        return out[:LINES_MAX]

    # ---- finding the object in a scan
    def _look(self, s, o):
        if self.scan_of is None or self.mesh_of is None:
            raise ValueError("there is no wall scan here")
        if s.looking is not None:
            raise ValueError("it is still looking")
        why = self.busy()
        if why:
            raise ValueError(f"not now: {why}. Looking takes the processor for up to a minute")
        token = s.looking = object()
        s.look = "Looking for it in the scan. This takes up to a minute."
        model, size, lens = s.model, tuple(o.size), lens_for(o.set.extra, o.size)
        src = (self.points_of(model) if self.points_of is not None else None) or {}
        marks = [list(p[:3]) for p in (src.get("points") or [])[:max(int(src.get("landmarks") or 0), 0)][:64]]

        def job():
            got, words = None, "the object could not be looked for"
            try:
                got, words = self._find(model, size, lens, marks)
            except ValueError as ex:
                words = str(ex)
            except Exception as ex:                          # OpenCV missing, a file that vanished: said, never a crash
                words = f"the object could not be looked for ({type(ex).__name__}: {ex})"
            finally:
                self._done.put(("look", token, s, got, words))
        self.store._bump()
        if self.store._post is None:
            job()
            self._drain()
        else:
            self.store._post(job)
        return True

    def _find(self, model, size, lens, marks):
        """Worker: (dict(p, points), words)."""
        import numpy as np

        from . import objmatch
        scan, bend = self.scan_of()
        if tuple(scan["size"]) != size:
            if abs(scan["size"][0] / scan["size"][1] / (size[0] / size[1]) - 1.0) > ASPECT_TOL:
                raise ValueError("the scan was made with another picture shape: scan again")
            k = size[0] / scan["size"][0]
            scan = dict(scan, px=scan["px"] * k, py=scan["py"] * k, size=size)
        pos = np.asarray(self.mesh_of(model), float).reshape(-1, 3)
        m = objmatch.match(scan, pos, lens, bend)
        p = np.array(m["p"]).reshape(3, 4)
        ends = np.array(marks if len(marks) >= 6 else pos[:: max(1, len(pos) // 200)])
        q = _pose.project(p, ends)
        eye = -np.linalg.solve(p[:, :3], p[:, 3])
        near = np.linalg.norm(ends - eye, axis=1)
        inside = (q[:, 0] > 0) & (q[:, 0] < size[0]) & (q[:, 1] > 0) & (q[:, 1] < size[1])
        kept = []
        for k in np.argsort(near):                           # spread out, nearest first: the ones the projector can see
            if inside[k] and len(kept) < 10 and all(np.linalg.norm(q[k] - q[j]) > 6.0 for j in kept):
                kept.append(int(k))
        words = (f"Found it: the model agrees with the scan to {m['off']:.1f} px at {m['share']:.0%} of the places looked at. "
                 "Check it on the real object.")
        if m["other"] is not None:
            words += " Another way of standing fits nearly as well, so look closely."
        if m["doubt"]:
            words += " It does not fit well, though: are the measurements right?"
        return dict(p=m["p"], points=[[*np.round(ends[k], 5).tolist(), *np.round(q[k], 2).tolist()] for k in kept]), words

    def _looked(self, token, s, got, words):
        if s is not self.session or s.looking is not token:
            return
        s.looking, s.look = None, words[:2 * NOTE_MAX]
        if got is not None:
            s.points, s.edges, s.start = [list(p) for p in got["points"]], [], list(got["p"])
            s.selected = 0 if s.points else None
            self._touch()
        else:
            self.store._bump()

    # ---- faces and ready-made shapes
    def _face(self, v):
        o = self.store.output(v.get("output"))
        extra = self._extra(o)
        wraps = extra.setdefault("wraps", {})
        wrap = wraps.setdefault(v["model"], {})
        if len(wraps) > MAX_WRAPS:
            raise ValueError(f"at most {MAX_WRAPS} models have faces of their own")
        which = v.get("faces")
        if which is None and v["reset"]:
            which = [int(k) for k in wrap]
        elif which is None:
            src = (self.points_of(v["model"]) if self.points_of is not None else None) or {}
            which = range(min(len(src.get("faces") or ()), _faces.MAX_FACES))
            if not len(which):
                raise ValueError("this model's faces are not read yet: try again in a moment")
        for k in map(str, which):
            f = {} if v["reset"] else {**wrap.get(k, {}), **v["show"]}
            wrap.pop(k, None)
            f = {a: b for a, b in f.items() if b != _faces.DEFAULT[a]}
            if f:
                wrap[k] = f
        if not wrap:
            del wraps[v["model"]]
        if not wraps:
            del extra["wraps"]
        if extra == {**dict(objects={}, lens=None), **o.set.extra}:
            return False
        o.set.edit_extra(extra, ("face", v["model"], v["g"]) if "g" in v else None)
        return self.store._edited()

    def wrap_for(self, model, output=None):
        """{face number: what it shows} for a draw of `model` on the output the window shows."""
        try:
            return self.store.output(output).set.extra.get("wraps", {}).get(model, {})
        except ValueError:
            return {}

    def _make(self, v):
        if self.models_dir is None:
            raise ValueError("this Stage has no models folder")
        n = (self.made or {}).get("n", 0) + 1
        name = _shapes.name_of(v["kind"], v["dims"])
        folder, kind, dims = self.models_dir, v["kind"], v["dims"]
        if _mesh.model_name(_mesh.PREFIX + name) is None:
            raise ValueError("these measurements make too long a name: round them")
        self.made = dict(n=n, model=None, note="Making it...")

        def job():
            import os
            from pathlib import Path
            note, model = "", None
            try:
                at = Path(folder)
                at.mkdir(parents=True, exist_ok=True)
                part = at / f".{name}.{os.getpid()}.part"
                part.write_bytes(_shapes.glb(kind, dims))
                os.replace(part, at / (name + _mesh.EXT))
                model = _mesh.PREFIX + name
            except Exception as ex:
                note = f"the shape could not be saved ({type(ex).__name__})"
            self._done.put(("made", n, model, note))
        self.store._bump()
        if self.store._post is None:
            job()
            self._drain()
        else:
            self.store._post(job)
        return True

    def _was_made(self, n, model, note):
        if self.made is not None and self.made["n"] == n:
            self.made = dict(n=n, model=model, note=note)
            self.store._bump()

    def _drain(self):
        """Take every answer the worker has put down: solves, matches, new shapes."""
        while True:
            try:
                item = self._done.get_nowait()
            except queue.Empty:
                return
            if item[0] == "look":
                self._looked(*item[1:])
            elif item[0] == "made":
                self._was_made(*item[1:])
            else:
                token, sess, gen, fit, note = item
                if token is self._running:
                    self._running = None
                if sess is self.session and gen == sess.gen:       # else: the points moved on, or it is another session
                    self._apply(sess, gen, fit, note)

    @staticmethod
    def _extra(o):
        extra = copy.deepcopy(o.set.extra)
        extra.setdefault("objects", {})
        extra.setdefault("lens", None)
        return extra

    def _vertex(self, model, n):
        src = self.points_of(model) if self.points_of is not None else None
        pts = (src or {}).get("points") or []
        if n >= len(pts):
            raise ValueError("'vertex' is not one of this model's points" if pts
                             else "'vertex' needs the model's points, which are not loaded: send p [x, y, z]")
        return [min(max(float(x), -MODEL_REACH), MODEL_REACH) for x in pts[n][:3]]

    @staticmethod
    def _predict(s, p):
        if s.fit is None:
            return None
        try:
            x, y = _pose.project(s.fit["p"], [p])[0]
        except Exception:
            return None
        return [float(x), float(y)] if math.isfinite(x) and math.isfinite(y) else None

    def _output(self, s):
        """The session's output, or None when it is gone (the session then ends: nothing of it can be shown)."""
        outs = self.store.outputs
        if isinstance(s.output, int) and 0 <= s.output < len(outs):
            return outs[s.output]
        if self.session is s:
            self.session = None
            self.store._bump()
        return None

    def output_removed(self, i):
        """Output i was removed and the ones after it moved down (MappingStore.remove_output): a session on it ends,
        one on a later output follows its output."""
        s = self.session
        if s is None:
            return
        if s.output == i:
            self.session = None
        elif s.output > i:
            s.output -= 1

    def _touch(self):
        s = self.session
        s.gen += 1
        s.accepting = None              # an edit takes a waiting accept back
        s.due = self.store._now() + SOLVE_QUIET_S
        self.store._bump()
        return True

    # ---- solving
    def _inputs(self, s, o):
        return [list(p) for p in s.points], tuple(o.size), lens_for(o.set.extra, o.size), s.mode, [list(e) for e in s.edges], s.start

    @staticmethod
    def _run(points, size, lens, mode, edges=(), start=None):
        try:
            return _pose.solve_edges(points, list(edges), size, lens=lens, mode=mode, start=start), ""
        except ValueError as ex:
            return None, str(ex)[:NOTE_MAX]
        except Exception as ex:                             # numpy giving up on strange points: no fit, never a crash
            return None, f"these points could not be solved ({type(ex).__name__})"

    def _apply(self, s, gen, fit, note):
        """A solve's answer for the session's points as they are: it is shown, and a waiting accept finishes."""
        s.fit, s.note, s.solved, s.due = fit, note, gen, None
        v, s.accepting = s.accepting, None
        self.store._bump()
        if v is not None and fit is not None:
            self._save(s, fit, v)

    def _ask(self, s):
        """`solve`, and an `accept` without a fit: solve now. With a worker, tick hands it over this frame and the
        answer comes back through tick; without one it is solved here and a refusal raises."""
        if self.store._post is not None:
            s.due = self.store._now()
            self.store._bump()
            return True
        gen = s.gen
        fit, note = self._run(*self._inputs(s, self._output(s)))
        if fit is None:
            s.accepting = None
            self._apply(s, gen, fit, note)
            raise ValueError(note)
        self._apply(s, gen, fit, note)
        return True

    def tick(self, now):
        """Render thread, every frame: take the finished solves, start one when the edits have been quiet."""
        self._drain()
        s = self.session
        if s is None or s.due is None or now < s.due or self._running is not None or s.solved == s.gen:
            return
        o = self._output(s)
        if o is None:
            return
        gen, args = s.gen, self._inputs(s, o)
        post = self.store._post
        if post is None:
            self._apply(s, gen, *self._run(*args))
            return
        token = self._running = object()
        done = self._done

        def job():
            fit, note = None, "these points could not be solved"
            try:
                fit, note = self._run(*args)
            finally:
                done.put((token, s, gen, fit, note))            # always an answer, so `_running` is always cleared
        post(job)

    def _stamp_of(self, model):
        src = self.points_of(model) if self.points_of is not None else None
        return _stamp((src or {}).get("stamp"))

    def _save(self, s, fit, v):
        """`accept` with its fit: the pose is saved (and the lens, when the fit is sure of it) as one undo step and
        the session ends."""
        st = self.store
        o = self._output(s)
        if o is None:
            return False
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(self.wall()))
        extra = self._extra(o)
        extra["objects"][s.model] = dict(
            points=[list(p) for p in s.points], p=list(fit["p"]), lens=fit["lens"], fit=fit["fit"],
            loo=dict(median=fit["loo"]["median"], max=fit["loo"]["max"]), rms=fit["rms"], size=list(o.size), when=when,
            stamp=self._stamp_of(s.model), **(dict(edges=[list(e) for e in s.edges]) if s.edges else {}))
        if v["keep_lens"] and fit["fit"] == "lens" and fit.get("lens_sure"):
            extra["lens"] = dict(fit["lens"], size=list(o.size), when=when)
        o.set.edit_extra(extra)
        self.session = None
        return st._edited()

    # ---- what others read
    def pose_for(self, model, output=None):
        """What rides on a draw of `model`: {p, size, rev} from the accepted calibration on the output the window
        shows (or `output`), or None. `rev` changes when the pose does."""
        st = self.store
        try:
            o = st.output(output)
        except ValueError:
            return None
        obj = o.set.extra.get("objects", {}).get(model)
        if obj is None:
            return None
        return dict(p=list(obj["p"]), size=list(obj["size"]), rev=zlib.crc32(repr(obj["p"]).encode()))

    def aid(self):
        """What the crosshair aid draws, in the session's output pixels: {output, size, points: [[x, y]], selected,
        ghosts: [[x, y]] (where the fit puts the model's landmarks that are not used yet)}; None without a session."""
        s = self.session
        o = self._output(s) if s is not None else None
        if o is None:
            return None
        ghosts = []
        if s.fit is not None and self.points_of is not None:
            src = self.points_of(s.model) or {}
            marks = (src.get("points") or [])[:max(int(src.get("landmarks") or 0), 0)][:64]
            used = [p[:3] for p in s.points]
            free = [m[:3] for m in marks if all(max(abs(a - b) for a, b in zip(m, u)) > 1.0e-4 for u in used)]
            if free:
                try:
                    w, h = o.size
                    ghosts = [[float(x), float(y)] for x, y in _pose.project(s.fit["p"], free)
                              if math.isfinite(x) and math.isfinite(y) and -w < x < 2 * w and -h < y < 2 * h]
                except Exception:
                    ghosts = []
        lines = [r[1:5] for r in self._lines(s) if r[5]]
        return dict(output=s.output, size=list(o.size), points=[[p[3], p[4]] for p in s.points], selected=s.selected,
                    ghosts=ghosts, lines=lines, placed=[e[6:10] for e in s.edges])

    def _session_dict(self, full):
        s = self.session
        o = self._output(s) if s is not None else None
        if o is None:
            return None
        fit = s.fit if s.solved == s.gen else None
        note = s.note if s.solved == s.gen else ""
        if s.solved != s.gen:                               # not solved yet: say at once what is missing
            need = (4 if lens_for(o.set.extra, o.size) else 6) - len(s.points)
            if need > 0 and not s.edges:
                note = f"add {need} more point{'s' if need != 1 else ''}"
        d = dict(model=s.model, output=s.output, selected=s.selected, mode=s.mode,
                 pending=s.solved != s.gen and not note, accepting=s.accepting is not None, fit=fit["fit"] if fit else None,
                 rms=round(fit["rms"], 3) if fit else None,
                 loo=({k: (round(fit["loo"][k], 2) if fit["loo"][k] is not None else None) for k in ("median", "max")}
                      if fit else None), note=note, edges=[[round(v, 1) for v in e[6:]] for e in s.edges], look=s.look,
                 looking=s.looking is not None)
        if full:
            d.update(edge_ends=[list(e[:6]) for e in s.edges], edge_off=fit.get("edge_off") if fit else None, lines=self._lines(s))
            d.update(points=[list(p) for p in s.points], warnings=list(fit["warnings"]) if fit else [],
                     lens=fit["lens"] if fit else None, residuals=fit["residuals"] if fit else None,
                     t=fit["t"] if fit else None, fits=fit["fits"] if fit else None)
            if fit:
                d["loo"] = dict(fit["loo"])
        else:
            d.update(points=[[round(p[3], 1), round(p[4], 1)] for p in s.points],
                     warnings=[w[:90] for w in fit["warnings"][:2]] if fit else [])
        return d

    def packet(self):
        """The live packet's `mapping.objects`: {session, poses: [{model, fit, loo, when, exact, changed}], why?}
        (`changed`: the model file is another shape than the one that was calibrated). Small: the
        points' model coordinates and the per-point numbers are in api_session()."""
        st = self.store
        o = st.output()
        poses, why = [], ""
        for name, obj in o.set.extra.get("objects", {}).items():
            ok, reason = exactness(st, st.active, obj["size"])
            now = self._stamp_of(name) if obj.get("stamp") is not None else None
            changed = now is not None and now != obj["stamp"]      # unknown (not read yet) claims nothing
            if changed and "changed" not in why:
                why = (f"{name} changed since it was calibrated: its picture may no longer fit the object, "
                       "calibrate it again")
            why = why or reason
            med = obj["loo"].get("median")
            poses.append(dict(model=name, fit=obj["fit"], loo=None if med is None else round(med, 2), when=obj["when"],
                              exact=ok, changed=changed))
        out = dict(session=self._session_dict(False), poses=poses)
        if self.made is not None:
            out["made"] = dict(self.made)
        if why:
            out["why"] = why[:NOTE_MAX]
        return out

    def api_session(self):
        """The session in full for GET /api/mapping (`objcal`): every point's five numbers, the leave-one-out error of
        each, the residuals, the solved lens and translation, every fit that was run; None without a session."""
        return self._session_dict(True)
