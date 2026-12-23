"""Automatic mapping: a webcam scan of the wall, run from the Mapping view, whose results are proposals until a person accepts.

Optional from end to end. Mapping by hand never needs it, and nothing of it is loaded (no OpenCV, no camera, no pattern) until a
scan, a check or a drift check is asked for with `agree: true`: the panel sets it only after its warning about changing patterns
and the camera was confirmed. The command is `automap`:

    cameras                              list the webcams (opens none)
    check   agree, camera?               is the room ready? (stage.rig.check)
    scan    agree, camera?               scan, find the things in the picture, fit a surface to each
    drift   agree, camera?               has anything moved since the scan?
    cancel                               stop what is running; the show comes back
    set     i, use? name? fill? cols? rows? outline? choice?      change one proposal (it is fitted again)
    preview on                           draw the chosen proposals on the wall, in their colours
    apply                                put the chosen ones into the mapping: one undo step
    discard                              forget the proposals
    allow on, agree                      Lean Mode only: the camera may be used for mapping (stage.lean.cammap)
    put_back                             after a drift check: move every surface back onto the wall: one undo step

Phases: idle, working, review, checked, drift, failed. The render thread owns the store and runs `command` and `tick`; one
worker thread at a time talks to the camera and computes; what it finds is handed over under a lock. The pictures go through
Stage's own window (stage.mapping.wallscreen). A failed or cancelled scan changes nothing. It never starts while a show is
performing (`busy`), and BLACKOUT stops it."""
import copy
import json
import shutil
import threading
import time
from pathlib import Path

from . import measured as MS
from . import surfaces as S
from . import warp as W

OPS = ("cameras", "check", "scan", "drift", "cancel", "set", "preview", "apply", "discard", "put_back", "allow")
NEED_AGREE = ("check", "scan", "drift")
FILLS = ("straight", "face", "shape")
SAME = 0.4                     # overlap over union: a new proposal is the thing an older surface was made for
STEPS = dict(scan=46, check=36, drift=4)     # pictures each shows, for the progress bar


def validate_cmd(c):
    """Normalised copy of one {"cmd": "automap", "op": ...}; ValueError if malformed."""
    if not isinstance(c, dict) or c.get("op") not in OPS:
        raise ValueError("'op' must be one of " + ", ".join(OPS))
    op = c["op"]
    out = dict(cmd="automap", op=op)
    if op in NEED_AGREE:
        if c.get("agree") is not True:
            raise ValueError("this shows changing patterns on the projector and takes pictures with the webcam: it needs 'agree': true from the person in charge")
        if c.get("camera") is not None:
            if isinstance(c["camera"], bool) or not isinstance(c["camera"], (int, str)) or len(str(c["camera"])) > 120:
                raise ValueError("'camera' must be a number or part of a name")
            out["camera"] = c["camera"]
    elif op == "allow":
        out["on"] = S._flag(c.get("on"), "on")
        if out["on"] and c.get("agree") is not True:
            raise ValueError("this lets Stage use the camera for mapping: it needs 'agree': true from the person in charge")
    elif op == "preview":
        out["on"] = S._flag(c.get("on"), "on")
    elif op == "set":
        out["i"] = S._int(c.get("i"), 0, 63, "i")
        n = 0
        for k, fn in (("use", lambda v: S._flag(v, "use")), ("name", S._name), ("fill", lambda v: S._choice(v, FILLS, "fill")),
                      ("cols", lambda v: None if v is None else S._int(v, 1, W.MAX_CELLS, "cols")), ("rows", lambda v: None if v is None else S._int(v, 1, W.MAX_CELLS, "rows")),
                      ("choice", lambda v: S._choice(v, MS.CHOICES, "choice")), ("outline", _outline)):
            if k in c:
                out[k] = fn(c[k])
                n += 1
        if not n:
            raise ValueError("'set' needs something to change")
        if ("cols" in out) != ("rows" in out):
            raise ValueError("'cols' and 'rows' go together")
    return out


def _outline(v):
    if not isinstance(v, (list, tuple)) or not 3 <= len(v) <= S.MAX_MASK:
        raise ValueError(f"'outline' must be 3..{S.MAX_MASK} points of the photo")
    pts = []
    for p in v:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ValueError("a point must be [x, y]")
        pts.append([S._num(p[0], -50.0, 9000.0, "x"), S._num(p[1], -50.0, 9000.0, "y")])
    if not S.is_simple(pts):
        raise ValueError("the outline must not cross itself")
    return pts


def real_devices(wall, size, stopped, camera):
    """(display, camera, clock) for this room. Opens the webcam."""
    from ..rig import devices as D
    from ..rig.room import Clock, Stop
    from ..awake import screen_trouble
    from .wallscreen import StageDisplay
    why = screen_trouble()
    if why:                                                    # before the webcam is opened: it would photograph the lock screen
        raise Stop("display", why)
    clock = Clock()
    index, name = (int(camera), f"camera {camera}") if str(camera).isdigit() else D.choose_camera(D.camera_names(), camera)
    cam = D.WebCamera(index, name, clock=clock)
    try:
        return StageDisplay(wall, size, stopped), cam, clock
    except BaseException:
        cam.close()
        raise


def _names():
    from ..rig import devices as D
    return D.camera_names()


class AutoMap:
    average = None                 # frames per photo; None: the shooter's own
    def __init__(self, store, folder, devices=real_devices, names=_names, busy=lambda: "", log=lambda m: None):
        self.store, self.folder = store, Path(folder)
        self.devices, self.names, self.busy, self.log = devices, names, busy, log
        self.lock = threading.RLock()
        self.rev = 0
        self.phase, self.words, self.progress = "idle", "", 0.0
        self.running, self.stop = None, threading.Event()
        self.cameras, self.findings, self.proposals, self.drift, self.said = None, [], [], None, []
        self.scan = self.lens = None
        self.lens_words, self.scan_id = "", ""
        self.preview, self._shown = False, None
        self._pub = (-1, "{}")
        self._light = None
        self._photo = None
        self.have_scan = (self.folder / "scan" / "decode.npz").is_file()

    # ---------------------------------------------------------------- the render thread
    def command(self, c):
        """ValueError with the reason when it is refused."""
        v = validate_cmd(c)
        with self.lock:
            getattr(self, "_do_" + v["op"])(v)
            self._changed()
        return True

    def tick(self, now=None):
        """Every frame: BLACKOUT ends what is on the wall."""
        if getattr(self.store, "dark", False) and (self.running in NEED_AGREE or self.preview):
            with self.lock:
                if self.running in NEED_AGREE and not self.stop.is_set():
                    self.words = "BLACKOUT stopped it."
                    self.stop.set()
                self._preview_off()
                self._changed()

    def close(self):
        self.stop.set()
        self.store.wall.lower()

    def _changed(self):
        self.rev += 1

    def _idle(self):
        if self.running:
            raise ValueError("it is still busy: cancel it first")

    def _do_cameras(self, v):
        self._idle()
        self._start("cameras", self._job_cameras, "Looking for webcams", keep=True)

    def _begin(self, v):
        self._idle()
        why = self.busy()
        if why:
            raise ValueError(f"not now: {why}. Stop that first, because the scan replaces the picture on the projector")
        if getattr(self.store, "dark", False):
            raise ValueError("BLACKOUT is on: switch it off first")
        o = self.store.output()
        size = self.store.window or o.size
        if tuple(size) != tuple(o.size) and o.set.surfaces:
            raise ValueError(f"the mapping was made for {o.size[0]} x {o.size[1]}, the output window has {size[0]} x {size[1]}: make them the same first")
        self._preview_off()
        return tuple(int(n) for n in size)

    def _do_check(self, v):
        size = self._begin(v)
        self.findings = []
        self._start("check", lambda: self._job_check(size, v.get("camera")), "Checking the room")

    def _do_scan(self, v):
        size = self._begin(v)
        self._start("scan", lambda: self._job_scan(size, v.get("camera")), "Scanning")

    def _do_drift(self, v):
        if not self.have_scan:
            raise ValueError("there is no scan yet to compare with")
        size = self._begin(v)
        self._start("drift", lambda: self._job_drift(size, v.get("camera")), "Looking whether anything moved")

    def _do_cancel(self, v):
        if self.running:
            self.words = "Stopping"
            self.stop.set()
        else:
            self._preview_off()

    def _do_discard(self, v):
        self._idle()
        self._preview_off()
        self.phase, self.words, self.proposals, self.drift, self.findings, self.said = "idle", "", [], None, [], []

    def _do_set(self, v):
        self._idle()
        if self.phase != "review" or v["i"] >= len(self.proposals):
            raise ValueError("there is no such proposal")
        p = self.proposals[v["i"]]
        for k in ("use", "name"):
            if k in v:
                p[k] = v[k]
        if "name" in v:
            p["surface"]["name"] = v["name"]
        if "choice" in v:
            if p.get("match") is None:
                raise ValueError("this one is new: there is nothing to keep")
            p["choice"] = v["choice"]
        if any(k in v for k in ("fill", "cols", "outline")):
            q = copy.deepcopy(p)
            for k in ("fill", "cols", "rows", "outline"):
                if k in v:
                    q[k] = v[k]
            if "outline" in v and "fill" not in v and q["fill"] == "face" and len(q["outline"]) != 4:
                q["fill"] = "shape"
            if q["fill"] == "face" and len(q["outline"]) != 4:
                raise ValueError("only an outline with four corners can be filled corner to corner")
            if "cols" not in v:
                q["cols"] = q["rows"] = None
            self._start("set", lambda: self._job_fit(v["i"], q), "Fitting it again", keep=True)
        elif self.preview:
            self._preview_on()

    def _do_preview(self, v):
        self._idle()
        if v["on"]:
            if self.phase != "review":
                raise ValueError("there is nothing to preview")
            self._begin(v)
            self._preview_on()
        else:
            self._preview_off()

    # ---- into the mapping
    def _do_apply(self, v):
        self._idle()
        chosen = [p for p in self.proposals if p["use"]] if self.phase == "review" else []
        if not chosen:
            raise ValueError("nothing is chosen")
        o = self.store.output()
        now = [copy.deepcopy(s) for s in o.set.surfaces]
        at = {s["id"]: k for k, s in enumerate(now)}
        nid, new_ids, below = max(at, default=0), [], []
        for p in chosen:
            fresh = MS.shape_of(p["surface"])
            k = at.get(p.get("match"))
            if k is not None:
                if p["choice"] == "keep":
                    continue
                shape = MS.merged(now[k], fresh, o.size) if p["choice"] == "both" else fresh
                s = MS.put(now[k], shape)
                now[k] = s
            else:
                nid += 1
                s = MS.put(dict(S.new_surface(nid, o.size, p["name"]), name=p["name"]), fresh)
                (below if p["kind"] == "wall" else now).append(s)
            s["auto"] = dict(scan=self.scan_id, found=fresh)
            new_ids.append(s["id"])
        now = below + now                                      # a wall goes under everything: it must not cover what is there
        if len(now) > S.MAX_SURFACES or sum(W.active(s) for s in now) > W.MAX_WARPED:
            raise ValueError(f"that would be more than {S.MAX_SURFACES} surfaces, or more than {W.MAX_WARPED} curved ones: choose fewer")
        if new_ids:
            self._replace(o, now, new_ids[0])
        self._preview_off()
        self.phase, self.proposals = "idle", []
        self.words = f"{len(new_ids)} surface{'s' if len(new_ids) != 1 else ''} put into the mapping. Undo mapping takes that back." if new_ids else "Everything was kept as it was."

    def _replace(self, o, surfaces, select=None):
        c = S.validate_cmd(dict(cmd="surf", op="replace", surfaces=surfaces))
        if not o.set.apply(c):
            raise ValueError("the mapping did not change")
        if select is not None:
            o.set.apply(S.validate_cmd(dict(cmd="surf", op="select", id=select)))
        self.store._edited()

    def _do_put_back(self, v):
        self._idle()
        if self.phase != "drift" or not self.drift or not self.drift.get("turn"):
            raise ValueError("there is no correction to make")
        from ..rig.drift import turned
        o = self.store.output()
        out = []
        for s in o.set.surfaces:
            t = turned({k: x for k, x in s.items() if k != "auto"}, self.drift["turn"], o.size)
            if t is None:
                raise ValueError(f"'{s['name']}' would leave the projector's picture: put the projector back by hand, or scan again")
            if s.get("auto"):
                f = turned(dict(s["auto"]["found"], id=1), self.drift["turn"], o.size)
                if f is not None:
                    t["auto"] = dict(s["auto"], found=MS.shape_of(f))
            out.append(t)
        if not out:
            raise ValueError("there are no surfaces to move")
        self._replace(o, out, o.set.sel)
        turn, self.phase, self.drift = self.drift["turn"], "idle", None
        words = "Every surface was moved back onto the wall. Undo mapping takes that back. Look at the wall, or ask again whether anything moved."
        self._start("refresh", lambda: self._job_refresh(turn, words), words, keep=True)

    # ---------------------------------------------------------------- the worker
    def _start(self, name, job, words, keep=False):
        self.stop.clear()
        self.running, self.words, self.progress = name, words, 0.0
        back = self.phase
        if not keep:
            self.phase = "working"

        def go():
            from ..rig.room import Stop
            try:
                job()
            except ImportError as ex:
                self._over("failed", f"This needs the package opencv-python, which is not installed ({ex.name or ex}). Mapping by hand works without it.")
            except Stop as ex:
                asked = ex.kind == "asked"
                self._over(back if asked or keep else "failed", (self.words if "BLACKOUT" in self.words else "Stopped. Nothing was changed.") if asked
                           else f"{str(ex)[:1].upper()}{str(ex)[1:]}. Nothing was changed; you can map by hand as before.")
            except Exception as ex:                             # noqa: BLE001  whatever a camera driver does, the show goes on
                self.log(f"automap {name}: {type(ex).__name__}: {ex}")
                self._over(back if keep else "failed", f"That did not work: {ex}. Nothing was changed." if isinstance(ex, ValueError)
                           else f"Something went wrong ({type(ex).__name__}). Nothing was changed; you can map by hand as before.")
        threading.Thread(target=go, name="stage-automap", daemon=True).start()

    def _over(self, phase, words=""):
        with self.lock:
            self.running, self.phase, self.words, self.progress = None, phase, words, 1.0
            self.stop.clear()
            self._changed()

    def _stopped(self):
        if self.stop.is_set():
            from ..rig.room import Stop
            raise Stop("asked", "stopped")

    def _session(self, size, camera, what, use):
        """Open the devices, run `use(shooter)`, and give the wall back whatever happens."""
        from ..rig.capture import Shooter
        from ..rig.light import Light
        display, cam, clock = self._devices(self.store.wall, size, self._stopped, camera)
        light = Light(display, clock)
        if self._light is not None and type(self._light.display) is type(display):
            light.last = self._light.last                       # the rule of two changes a second goes on across jobs
        self._light = light

        def guard():
            self._stopped()
            with self.lock:
                self.progress = min(0.97, light.changes / STEPS[what])
                self._changed()
        shooter = Shooter(light, cam, clock, guard=guard, log=self._say, **(dict(average=self.average) if self.average else {}))
        try:
            return use(shooter)
        finally:
            try:
                display.close()
            finally:
                cam.close()

    def _devices(self, *a):
        return self.devices(*a)

    def _scan(self, cam):
        from ..rig import scan as SC
        return SC.scan(cam)

    def _do_allow(self, v):
        raise ValueError("this is only needed in Lean Mode")

    def _say(self, words):
        with self.lock:
            self.said = (self.said + [words])[-6:]
            self._changed()

    def _job_cameras(self):
        got = self.names()
        with self.lock:
            self.cameras = list(got)
        self._over(self.phase if self.phase != "working" else "idle", "")

    def _job_check(self, size, camera):
        from ..rig import check as C
        rep = C.Report(lambda line: None)

        class Live(C.Report):
            def add(me, *a, **k):
                super().add(*a, **k)
                with self.lock:
                    self.findings = [dict(name=i["name"], state=i["state"], seen=i["seen"], fix=i["fix"]) for i in me.items]
                    self._changed()
        rep = Live()
        self._session(size, camera, "check", lambda cam: C.run(cam, rep))
        worst = rep.worst()
        self._over("checked", dict(ok="The room is ready.", warn="Good enough, but see the notes.", fail="Not ready yet: fix what is marked, then check again.")[worst])

    def _job_scan(self, size, camera):
        from ..rig import find, lens as LN

        def use(cam):
            cam.camera.lock()
            cam.measure_delay()
            _, trouble = cam.expose()
            if trouble:
                self._say(trouble)
            return self._scan(cam)
        with self.lock:
            self.said = []
        r = self._session(size, camera, "scan", use)
        self._tell("Working out the shapes")
        lens = LN.estimate(r)
        found = find.propose(r, lens["lens"])
        name = time.strftime("%Y%m%d-%H%M%S")
        self._keep(r, lens, name)
        with self.lock:
            self.scan, self.lens, self.scan_id, self.have_scan = r, lens["lens"], name, True
            self.lens_words, self.drift = lens["words"], None
            lost = self._match(found)
            self.proposals = [self._plain(p) for p in found]
        notes = list(r["why"])
        if not found:
            why = "; ".join(notes) or "too little of the picture could be measured"
            self._over("failed", f"Nothing could be made out: {why}. Nothing was changed; you can map by hand as before.")
            return
        words = f"Found {len(found)} thing{'s' if len(found) != 1 else ''} to map. Nothing is applied until you say so."
        if notes:
            words += " The scan is not a good one: " + "; ".join(notes) + ". What it did find can still be a start."
        if lost:
            words += f" Not found again, and kept as they are: {', '.join(lost)}."
        self._over("review", words)

    def _tell(self, words):
        self._stopped()
        with self.lock:
            self.words = words
            self._changed()

    @staticmethod
    def _plain(p):
        return {k: v for k, v in p.items() if k != "mask"}

    def _match(self, found):
        """Tie new proposals to surfaces an earlier scan made (by what the scan found then). Returns names of those not found."""
        o = self.store.output()
        old = [s for s in o.set.surfaces if s.get("auto")]
        size = o.size
        pairs = sorted(((_overlap(p["surface"], dict(s["auto"]["found"]), size), i, s["id"]) for i, p in enumerate(found) for s in old), reverse=True)
        taken = set()
        for v, i, sid in pairs:
            if v < SAME or found[i].get("match") is not None or sid in taken:
                continue
            s = o.set.get(sid)
            taken.add(sid)
            touched = MS.edited(s)
            found[i].update(match=sid, edited=touched, choice="keep" if touched else "new", name=s["name"])
            found[i]["surface"]["name"] = s["name"]
        return [s["name"] for s in old if s["id"] not in taken]

    def _keep(self, r, lens, name):
        """Save the scan in place of the last one, whole or not at all."""
        from ..rig import scan as SC
        new, at = self.folder / f"scan.{name}.part", self.folder / "scan"
        new.mkdir(parents=True, exist_ok=True)
        SC.save(r, new)
        (new / "lens.json").write_text(json.dumps(dict(id=name, bend=lens["lens"].bend, size=list(lens["lens"].size), sure=lens["sure"], words=lens["words"])), "utf-8")
        gone = self.folder / "scan.old"
        shutil.rmtree(gone, ignore_errors=True)
        if at.exists():
            at.rename(gone)
        new.rename(at)
        shutil.rmtree(gone, ignore_errors=True)
        self._photo = None

    def _job_fit(self, i, q):
        from ..rig import find
        find.build(self.scan, self.lens, q)
        with self.lock:
            q["edited_here"] = True
            self.proposals[i] = self._plain(q)
            again = self.preview
        self._over("review", "")
        if again:
            with self.lock:
                self._preview_on()

    def _job_drift(self, size, camera):
        from ..rig import drift, scan as SC
        old = SC.load(self.folder / "scan")

        def use(cam):
            cam.camera.lock()
            cam.measure_delay()
            cam.expose()
            return drift.check(cam, old)
        d = self._session(size, camera, "drift", use)
        with self.lock:
            self.drift = {k: v for k, v in d.items() if k != "dots"}
        self._over("drift", d["words"])

    def _job_refresh(self, turn, words):
        """The saved scan follows the projector to its new place. Otherwise the next check would find the same movement again,
        and putting it back a second time would push everything off."""
        import cv2
        import numpy as np

        from ..rig import scan as SC
        at = self.folder / "scan"
        r = SC.load(at)
        q = cv2.perspectiveTransform(np.stack([r["px"].ravel(), r["py"].ravel()], 1).astype(np.float64)[:, None], np.array(turn, float))[:, 0].astype(np.float32)
        r["px"], r["py"] = (q[:, k].reshape(r["px"].shape) for k in (0, 1))
        part = at / "decode.part.npz"
        np.savez_compressed(part, px=r["px"], py=r["py"], ok=r["ok"], size=np.array(r["size"], np.int32))
        part.replace(at / "decode.npz")
        with self.lock:
            self.scan = None
        self._over("idle", words)

    # ---------------------------------------------------------------- the preview on the wall
    def _preview_on(self):
        """Draw the chosen proposals through Stage's window, softly."""
        from .wallscreen import StageDisplay
        self.preview = True
        size = tuple(int(n) for n in (self.store.window or self.store.output().size))
        shown = [copy.deepcopy(p) for p in self.proposals if p["use"]]
        token = self._shown = object()

        def go():
            try:
                from ..rig.light import Light
                img = picture(shown, self.store.output().size, size)
                if self._shown is not token:
                    return
                if not self.store.wall.up:
                    light = Light(StageDisplay(self.store.wall, size), _Clock())
                    light.last = self._light.last if self._light is not None and isinstance(self._light.display, StageDisplay) else light.last
                    self._light = light
                self._light.show(img)
            except Exception as ex:                             # noqa: BLE001
                self.log(f"automap preview: {type(ex).__name__}: {ex}")
                with self.lock:
                    self._preview_off()
                    self.words = "The preview could not be shown: is the output window open?"
                    self._changed()
        threading.Thread(target=go, name="stage-automap-preview", daemon=True).start()

    def _preview_off(self):
        if self.preview:
            self.preview, self._shown = False, None
            self.store.wall.lower()

    # ---------------------------------------------------------------- what the panel reads
    def packet(self):
        return dict(phase=self.phase, running=self.running, rev=self.rev, progress=round(self.progress, 2), preview=self.preview)

    def api(self):
        """Any thread: (revision, json text)."""
        with self.lock:
            if self._pub[0] != self.rev:
                photo = [int(self.scan["ok"].shape[1]), int(self.scan["ok"].shape[0])] if self.scan is not None else None
                d = dict(self.packet(), words=self.words, cameras=self.cameras, findings=self.findings, said=self.said, proposals=self.proposals,
                         drift=self.drift, photo=photo, scan=self.scan_id, lens=self.lens_words, have_scan=self.have_scan, fills=list(FILLS), choices=list(MS.CHOICES))
                self._pub = (self.rev, json.dumps(d, default=lambda v: v.item() if hasattr(v, "item") else list(v)))
            return self._pub

    def photo(self):
        """Any thread: the last scan's photo (JPEG), or None."""
        try:
            return (self.folder / "scan" / "photo.jpg").read_bytes()
        except OSError:
            return None


class _Clock:
    now = staticmethod(time.perf_counter)
    sleep = staticmethod(time.sleep)


def _lines(s, n=8):
    """A surface's picture as lines on the projector: [points], the border first."""
    import numpy as np

    from ..rig.fit import places
    t = np.linspace(0, 1, 49)
    one, zero = np.ones_like(t), np.zeros_like(t)
    ring = np.concatenate([np.stack([t, zero], 1), np.stack([one, t], 1), np.stack([t[::-1], one], 1), np.stack([zero, t[::-1]], 1)])
    out = [places(s, ring)]
    for k in range(1, n):
        out += [places(s, np.stack([t, one * k / n], 1)), places(s, np.stack([one * k / n, t], 1))]
    return out


def picture(proposals, output, size):
    """The preview: each proposal in its colour, dim, with its grid and outline. RGB of the window's size."""
    import cv2
    import numpy as np
    img = np.zeros((size[1], size[0], 3), np.uint8)
    k = np.array([size[0] / output[0], size[1] / output[1]])

    def px(p):
        return [np.rint(np.asarray(p) * k * 16 - 8).astype(np.int32)]
    for p in proposals:
        s, colour = p["surface"], np.array(S.COLORS[(p["key"] - 1) % len(S.COLORS)]) * 255
        one, inside = np.zeros_like(img), np.zeros(img.shape[:2], np.uint8)
        border, *rest = _lines(s)
        edge = np.array(s["mask"]) if s["shape"] == "poly" else border
        cv2.fillPoly(one, px(border), (colour * 0.35).tolist(), cv2.LINE_AA, 4)
        for q in rest:
            cv2.polylines(one, px(q), False, (colour * 0.8).tolist(), 1, cv2.LINE_AA, 4)
        cv2.polylines(one, px(edge), True, (255, 255, 255), 3, cv2.LINE_AA, 4)
        cv2.fillPoly(inside, px(edge), 1, cv2.LINE_8, 4)
        img[inside > 0] = one[inside > 0]
    return img


def _overlap(a, b, size):
    """Overlap over union of two shapes on the projector."""
    import cv2
    import numpy as np
    m = []
    for s in (a, b):
        s = dict(s)
        pts = np.array(s["mask"], float) if s["shape"] == "poly" and len(s["mask"]) >= 3 else _lines(s, 1)[0]
        g = np.zeros((size[1] // 4 + 1, size[0] // 4 + 1), np.uint8)
        cv2.fillPoly(g, [np.rint(pts / 4 * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
        m.append(g > 0)
    return float((m[0] & m[1]).sum() / max((m[0] | m[1]).sum(), 1))
