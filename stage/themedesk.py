"""The theme desk: what the engine's `theme` command works on (DESIGN.md "Theme show").

It holds the plan (the storyboard, stage.themeshow) and the run (the chapter clock while the Full show plays it).
Planning reads the library and the models folder and may ask the local model, so it never happens on the render
thread: `post(fn)` runs the reading on the engine's file worker, `spawn(fn)` runs a model's planning on a thread of
its own. Everything else is small and happens where it is called (the render thread).

The desk sends no command itself. `command` returns what the engine should do ({place, pilot_on, rec, clear}), and
`frame` returns the chapter's direction for the Full show when it changes.
"""
import threading
import time

from . import anchors as _an
from . import themeshow as ts

OPS = ("plan", "set", "start", "stop", "skip", "hold", "reorder", "record")
LIVE_OPS = frozenset(OPS) - {"plan", "set"}   # these change what is shown, now or at the next line: an agent needs the live grant
PLANNERS = ("rules", "model")
AI = ("assistant", "agent", "mcp")
HANDS = ("panel", "keyboard", "midi")       # senders that are a person at the controls; anything else is "unknown"
FACE_OFFSETS = (0.0, 0.14, -0.14)           # the heading a chapter's model is placed at, from face-on (half turns): 0, then 25 degrees either way
MODEL_BUDGET_S = 90.0             # a local model's planning may take this long in all; then the rules finish the plan
RECORD_S = (10, 1800)             # a themed recording's length
MUSIC_MAX = 200


def clean_field(key, v):
    """One field of a `theme` command, checked on its own (for the assistant, which checks a command before it is sent;
    the desk checks the whole command again). Raises ValueError."""
    if key == "op":
        if v not in OPS:
            raise ValueError("theme: op must be one of " + ", ".join(OPS))
    elif key == "theme":
        ts.clean_brief(dict(theme=v))
        if len(v) > ts.THEME_MAX:
            raise ValueError(f"theme: at most {ts.THEME_MAX} characters")
    elif key in ("chapters", "chapter_bars", "advance", "seed"):
        ts.clean_brief({"theme": "x", key: v})
    elif key == "planner":
        if v not in PLANNERS:
            raise ValueError("theme: planner must be rules or model")
    elif key == "by":
        if isinstance(v, bool) or v not in (1, -1):
            raise ValueError("theme: skip by 1 or -1")
    elif key in ("on", "loop"):
        if not isinstance(v, bool):
            raise ValueError(f"theme: {key} must be true or false")
    elif key == "order":
        if not isinstance(v, list) or not v or len(v) > ts.CHAPTERS[1] or any(isinstance(k, bool) or not isinstance(k, int) for k in v):
            raise ValueError("theme: order is a list of chapter numbers")
    elif key == "seconds":
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not RECORD_S[0] <= v <= RECORD_S[1]:
            raise ValueError(f"theme: seconds must be {RECORD_S[0]} to {RECORD_S[1]}")
    elif key == "music":
        if not isinstance(v, str) or len(v) > MUSIC_MAX:
            raise ValueError("theme: music is a short credit line")
    else:
        raise ValueError(f"theme: unknown field {key}")
    return v


def _by(who):
    return who if isinstance(who, str) and who else "unknown"


def _facings(models):
    """{model id: its anchors (3 x 3)} for the model rows that carry usable ones (`anchors`: three points in the name
    set's order, as stage.anchors.load gives them)."""
    out = {}
    for m in models or ():
        if isinstance(m, dict) and isinstance(m.get("name"), str) and _an.facing(m.get("anchors")) is not None:
            out["model:" + m["name"]] = m["anchors"]
    return out


class ThemeDesk:
    def __init__(self, sources, post, spawn=None, chooser=None, emit=None, clock=time.monotonic):
        """`sources() -> (library rows, model rows)` (called on the worker; see themeshow.index). `chooser(question,
        options) -> index | None` asks the local model (blocking), or None when there is none."""
        self._sources, self._post, self._emit, self._clock = sources, post, emit, clock
        self._spawn = spawn or (lambda fn: threading.Thread(target=fn, name="stage-theme-plan", daemon=True).start())
        self.chooser = chooser
        self._lock = threading.Lock()
        self.busy, self.error = False, None
        self._facings = {}                 # model id -> its anchors, read with the last plan (under _lock)
        self.plan, self.idx, self.rev = None, {}, 0
        self.run, self._run_plan, self.notes, self.recording = None, None, [], False

    # ---------------------------------------------------------------- the session log
    def _say(self, **f):
        if self._emit is not None:
            try:
                self._emit("theme", **f)
            except Exception:
                pass

    # ---------------------------------------------------------------- commands
    def command(self, c, who=None, ctx=None):
        """One `theme` command. Raises ValueError (nothing changed). Returns None, or what the engine should do:
        {place: [placing commands], pilot_on: True | None, rec: a `rec` command | None, clear: True when the Full show's
        theme direction should be taken away}. `ctx() -> {grid, bpm, bar_beats}` is asked only by start and record."""
        if not isinstance(c, dict) or c.get("op") not in OPS:
            raise ValueError("theme: op must be one of " + ", ".join(OPS))
        op = c["op"]
        if op == "plan":
            return self._plan(c, who)
        if op == "set":
            return self._set(c, who)
        if op in ("start", "record"):
            return self._start(c, who, ctx, record=op == "record")
        run = self.run
        if run is None:
            raise ValueError("theme: no theme show is running")
        if op == "stop":
            self.run, self._run_plan, self.notes, self.recording = None, None, [], False
            self._say(what="stopped", by=_by(who))
            return dict(place=[], pilot_on=None, rec=None, clear=True)
        if op == "skip":
            by = c.get("by", 1)
            if isinstance(by, bool) or by not in (1, -1):
                raise ValueError("theme: skip by 1 (the next chapter) or -1 (the one before)")
            run.skip(by)
            self._say(what="skip", by_n=by, by=_by(who))
        elif op == "hold":
            if not isinstance(c.get("on"), bool):
                raise ValueError("theme: hold needs on: true or false")
            run.set_hold(c["on"])
            self._say(what="hold", on=c["on"], by=_by(who))
        elif op == "reorder":
            if not isinstance(c.get("order"), list):
                raise ValueError("theme: reorder needs order: the chapters' numbers in the new order")
            run.reorder(c["order"])
            self._say(what="reorder", order=list(run.order), by=_by(who))
        return None

    def _plan(self, c, who):
        brief = ts.clean_brief({k: c[k] for k in ("theme", "chapters", "chapter_bars", "advance", "seed") if k in c})
        planner = c.get("planner", "rules")
        if planner not in PLANNERS:
            raise ValueError("theme: planner must be rules or model")
        self._begin()
        by = _by(who)

        def finish(plan, idx, asked=None):
            extra = dict(asked=len(asked), used=sum(1 for a in asked if a["used"])) if asked is not None else {}
            self._done(plan, idx)
            self._say(what="planned", theme=plan["theme"], planner=plan["planner"], chapters=len(plan["chapters"]),
                      matched=plan["matched"], fillers=plan["fillers"], by=by, **extra)

        def read():
            try:
                idx = self._read()
                if planner == "rules":
                    return finish(ts.plan_rules(brief, idx), idx)
                chooser = self.chooser
                if chooser is None:
                    plan = ts.plan_rules(brief, idx)
                    plan["notes"] = ["no local model is attached: this is the rule planner's storyboard"] + plan["notes"]
                    return finish(plan, idx)
            except Exception as ex:
                return self._fail(ex)

            def think():
                try:
                    until = self._clock() + MODEL_BUDGET_S
                    plan, asked = ts.plan_with(lambda q, o: chooser(q, o) if self._clock() < until else None, brief, idx)
                    finish(plan, idx, asked)
                except Exception as ex:
                    self._fail(ex)
            self._spawn(think)
        self._post(read)
        return None

    def _set(self, c, who):
        plan = c.get("plan")
        if not isinstance(plan, dict):
            raise ValueError("theme: set needs plan: {theme, chapters: [{items: [ids], style?, bars?, title?, tags?}]}")
        self._begin()
        label = "agent" if who in AI else "hand" if who in HANDS else "unknown"
        by = _by(who)

        def read():
            try:
                idx = self._read()
                clean = ts.clean_plan(dict(plan, planner=label), idx)
                self._done(clean, idx)
                self._say(what="planned", theme=clean["theme"], planner=label, chapters=len(clean["chapters"]),
                          matched=clean["matched"], fillers=clean["fillers"], by=by)
            except Exception as ex:
                self._fail(ex)
        self._post(read)
        return None

    def _read(self):
        """Worker: the index of what a storyboard may use, and which way the models with anchors look."""
        lib, models = self._sources()
        facings = _facings(models)
        with self._lock:
            self._facings = facings
        return ts.index(lib, models)

    def _begin(self):
        with self._lock:
            if self.busy:
                raise ValueError("theme: still planning: wait for the plan")
            self.busy, self.error = True, None

    def _done(self, plan, idx):
        with self._lock:
            self.plan, self.idx, self.rev, self.busy, self.error = plan, idx, self.rev + 1, False, None

    def _fail(self, ex):
        text = str(ex) if isinstance(ex, ValueError) else f"theme: {type(ex).__name__}: {ex}"
        with self._lock:
            self.busy, self.error = False, text[:240]
        self._say(what="failed", error=text[:240])

    def _start(self, c, who, ctx, record):
        with self._lock:
            plan, idx = self.plan, self.idx
        if plan is None:
            raise ValueError("theme: plan a theme first")
        loop = c.get("loop", False)
        if not isinstance(loop, bool):
            raise ValueError("theme: loop must be true or false")
        rec = None
        if record:
            secs, music = c.get("seconds"), c.get("music")
            if isinstance(secs, bool) or not isinstance(secs, (int, float)) or not RECORD_S[0] <= secs <= RECORD_S[1]:
                raise ValueError(f"theme: record needs seconds, {RECORD_S[0]} to {RECORD_S[1]}")
            if music is not None and not isinstance(music, str):
                raise ValueError("theme: music is the credit line of the sound, as text")
        at = ctx() if callable(ctx) else (ctx or {})
        if record:
            plan, bars, took = ts.fit_length(plan, secs, at.get("bpm") or 120.0, at.get("bar_beats") or 4)
            loop = False
        place, cols, notes = ts.build(plan, at.get("grid") or {})
        if all(x is None for x in cols):
            raise ValueError("theme: no room in the grid: " + (notes[-1] if notes else "empty some columns on the show's layers"))
        if record:
            lines = [f'Theme: "{plan["theme"]}"'] + ts.credits(plan, idx, music=music[:MUSIC_MAX] if music else None)
            rec = dict(cmd="rec", op="start", seconds=secs, credits=lines)
        face, blind = [], 0
        with self._lock:
            facings = dict(self._facings)
        for x in place:                                  # the models this start places: still, and turned to the camera
            if x.get("cmd") != "slot_from_model":
                continue
            pts = facings.get("model:" + x["model"])
            if pts is None:
                blind += 1                               # no anchors: its front is not known, it keeps its own spin
                continue
            ch = cols.index(x["column"]) if x["column"] in cols else 0
            f = _an.facing(pts, offset=FACE_OFFSETS[ch % len(FACE_OFFSETS)])
            prefix = f"clip/{x['deck']}/{x['layer']}/{x['column']}/gen/"
            face += [dict(cmd="set", path=prefix + k, value=v) for k, v in
                     (("speed", 0.0), ("turn", round(f["turn"], 4)), ("tilt", round(f["tilt"], 4)), ("roll", round(f["roll"], 4)))]
        if blind:
            notes = list(notes) + [f"{blind} of the 3D models have no anchors: Stage does not know which way they face, so they turn as "
                                   "usual (place anchors in the model's Anchors sheet to have them face the camera)"]
        self.run, self._run_plan, self.notes, self.recording = ts.ThemeRun(plan, cols, loop=loop), plan, notes, record
        if record:
            self._say(what="record", theme=plan["theme"], seconds=secs, bars=bars, story_s=round(took, 1), chapters=len(plan["chapters"]),
                      by=_by(who))
        else:
            self._say(what="started", theme=plan["theme"], chapters=len(plan["chapters"]), placed=len(place), columns=list(cols),
                      loop=loop, by=_by(who))
        return dict(place=place, face=face, pilot_on=True, rec=rec, clear=False)

    def reset_run(self):
        """A show was loaded: the grid the run was built into is gone. The plan stays."""
        self.run, self._run_plan, self.notes, self.recording = None, None, [], False

    # ---------------------------------------------------------------- every frame
    def frame(self, bar, drop, playing):
        """The chapter's direction for the Full show when it changed, else None. `playing`: the Full show is on and not
        paused (the story waits otherwise)."""
        run = self.run
        if run is None:
            return None
        if not playing:
            run.idle(bar)
            return None
        d = run.tick(bar, drop)
        if d is not None:
            self._say(what="chapter", chapter=d["chapter"], of=d["of"], title=d["title"], column=d["columns"][0])
        return d

    def direction(self):
        """The direction of the chapter that is on (for a Full show that was switched off and on again)."""
        return self.run.direction() if self.run is not None else None

    # ---------------------------------------------------------------- live packet
    def status(self):
        with self._lock:
            plan, idx, busy, error, rev = self.plan, self.idx, self.busy, self.error, self.rev
        shown = None
        if plan is not None:
            shown = dict(plan, chapters=[dict(ch, items=[dict(i, title=(idx.get(i["id"]) or {}).get("title") or i["id"]) for i in ch["items"]])
                                         for ch in plan["chapters"]])
        run, rp = self.run, self._run_plan
        live = None
        if run is not None and rp is not None:
            live = dict(run.packet(), theme=rp["theme"], columns=list(run.columns), bars=[ch["bars"] for ch in rp["chapters"]],
                        titles=[ch["title"] for ch in rp["chapters"]], loop=run.loop, recording=self.recording)
        return dict(busy=busy, error=error, plan=shown, run=live, notes=list(self.notes), model=self.chooser is not None, rev=rev)
