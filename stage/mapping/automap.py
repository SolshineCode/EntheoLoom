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
    still   on, kind? large|small        show the still marker pattern (stage.rig.markers) for a photo from another place, or take it down
    forget  i                            leave out photo i again (and what was found only in it)
    settle  agree, camera?               the webcam is back near its first place: did the projector stand still all the while? (stage.rig.places)
    unseen  on                           show on the wall, in still red, what no scan has seen yet
    room                                 put the scans from several webcam positions together: one map of the whole room (stage.rig.silhouettes)

`scan` with `more: true` keeps the scans before it: move only the webcam and scan again. The newest decides where things are.

A photo comes in through `add_photo` (POST /api/automap/view), not as a command. It is an extra view: it adds what the webcam could
not see, is checked against the scan, and changes nothing when the two do not fit. Without a scan it can be the only view.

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

OPS = ("cameras", "check", "scan", "drift", "cancel", "set", "preview", "apply", "discard", "put_back", "still", "forget", "room", "settle", "unseen", "allow")
MAX_PHOTOS, MAX_SCANS = 8, 6
UNSEEN = -2                    # the same picture with what no scan has seen yet, in red
ROOM = -1                      # the view number of what `room` found: drawn on the projector's own picture
STILLS = ("large", "small")
NEED_AGREE = ("check", "scan", "drift", "settle")
ON_THE_WALL = (*NEED_AGREE, "picture", "aim", "rescan")      # the last two: stage.picturecheck
FILLS = ("straight", "face", "shape")
SURE, PERHAPS = 0.45, 0.2       # the same after the picture has moved: surely, when nothing else fits half as well; between the two the person is asked
SAME = 0.4                     # overlap over union: a new proposal is the thing an older surface was made for
STEPS = dict(scan=46, check=36, drift=8, picture=12, aim=3, rescan=46, settle=8)     # pictures each shows, for the progress bar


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
        if op == "scan" and "more" in c:
            out["more"] = S._flag(c["more"], "more")
    elif op == "allow":
        out["on"] = S._flag(c.get("on"), "on")
        if out["on"] and c.get("agree") is not True:
            raise ValueError("this lets Stage use the camera for mapping: it needs 'agree': true from the person in charge")
    elif op in ("preview", "unseen"):
        out["on"] = S._flag(c.get("on"), "on")
    elif op == "still":
        out["on"] = S._flag(c.get("on"), "on")
        out["kind"] = S._choice(c.get("kind", "large"), STILLS, "kind")
    elif op == "forget":
        out["i"] = S._int(c.get("i"), 1, MAX_PHOTOS, "i")
    elif op == "set":
        out["i"] = S._int(c.get("i"), 0, 63, "i")
        n = 0
        for k, fn in (("use", lambda v: S._flag(v, "use")), ("name", S._name), ("fill", lambda v: S._choice(v, FILLS, "fill")),
                      ("cols", lambda v: None if v is None else S._int(v, 1, W.MAX_CELLS, "cols")), ("rows", lambda v: None if v is None else S._int(v, 1, W.MAX_CELLS, "rows")),
                      ("choice", lambda v: S._choice(v, MS.CHOICES, "choice")), ("outline", _outline), ("same", lambda v: S._flag(v, "same"))):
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
        self.preview, self._shown, self.red = False, None, False      # red: what is on the wall is what no scan has seen
        self.still = None                                          # which still pattern is on the wall, or None
        self.photos = []                                           # further views: dict(view, lens, name, markers, share, check, photo size)
        self.photo_words, self.seen_words = "", ""
        self.scans = self._stored()                                 # names of the kept scans, newest first
        self.places = None                                          # stage.rig.places.report of the kept scans, with `unsure`: scans that may not belong to the newest
        self._moves = {}                                            # scan id: how the picture has moved since that scan, 3 x 3 in projector px
        self._gone = None                                           # (cells no scan has seen, JPEG of that)
        self._together = None                                       # stage.rig.places.Together: made anew when Stage was started again (then nothing is known for certain)
        self.room_info = None                                       # dict(size, unseen: share, near: [x, y], scans, left_out)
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
        if getattr(self.store, "dark", False) and (self.running in ON_THE_WALL or self.preview or self.still):
            with self.lock:
                if self.running in ON_THE_WALL and not self.stop.is_set():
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
        self._start("scan", lambda: self._job_scan(size, v.get("camera"), v.get("more", False)), "Scanning")

    def _do_drift(self, v):
        if not self.have_scan:
            raise ValueError("there is no scan yet to compare with")
        size = self._begin(v)
        self._start("drift", lambda: self._job_drift(size, v.get("camera")), "Looking whether anything moved")

    # ---- a photo from another place
    def _do_still(self, v):
        self._idle()
        if not v["on"]:
            self._preview_off()
            return
        self._begin(v)
        self.preview, self.still = True, v["kind"]
        size = tuple(int(n) for n in (self.store.window or self.store.output().size))

        def make():
            from ..rig import markers
            return markers.pattern(size, v["kind"])
        self._on_the_wall(size, make)

    def add_photo(self, data):
        """Any thread: the bytes of a photo of the still pattern. ValueError says at once what is wrong with the file; reading the
        pattern in it goes on in the background."""
        from ..rig import photos
        with self.lock:
            self._idle()
            if len(self.photos) >= MAX_PHOTOS:
                raise ValueError(f"at most {MAX_PHOTOS} photos: leave one out first")
        img = photos.load(data)
        with self.lock:
            self._idle()
            size = tuple(int(n) for n in (self.store.window or self.store.output().size))
            self.photo_words = ""
            self._start("photo", lambda: self._job_photo(img, size), "Reading the photo", keep=True)
            self._changed()

    def _do_forget(self, v):
        self._idle()
        if v["i"] > len(self.photos):
            raise ValueError("there is no such photo")
        gone = self.photos.pop(v["i"] - 1)
        self.proposals = [dict(p, view=p["view"] - (p["view"] > v["i"])) for p in self.proposals if p.get("view", 0) != v["i"]]
        self._file(gone["name"]).unlink(missing_ok=True)
        self.photo_words = ""
        self._cover()
        if self.phase == "review" and not self.proposals:
            self.phase, self.words = "idle", ""

    # ---- several webcam positions
    def _stored(self):
        try:
            return sorted((p.name for p in (self.folder / "scans").iterdir() if (p / "decode.npz").is_file()), reverse=True)[:MAX_SCANS]
        except OSError:
            return []

    def _belong(self):
        """{name of an older kept scan: "still" | "moved" | "unknown"}, against the newest."""
        t = self._group()
        return {k: r for k, r in t.of(self.scans[0]).items() if k in self.scans} if self.scans else {}

    def _group(self):
        from ..rig import places as PL
        if self._together is None:
            self._together = PL.Together()
            for n in reversed(self.scans):
                self._together.add(n, {})
        return self._together

    def _job_places(self, r):
        """What the newest of the kept scans adds to the others, and whether they belong together."""
        import cv2

        from ..rig import places as PL, scan as SC
        t, new = self._group(), self.scans[0]
        older = {n: SC.load(self.folder / "scans" / n) for n in self.scans[1:]}
        older = {n: s for n, s in older.items() if tuple(s["size"]) == tuple(r["size"])}
        if new not in t.names:
            self._tell("Looking whether the projector stood still in between")
            found = {}
            for n, s in older.items():
                found[n] = PL.relation(s, r)[0]
                self._stopped()
            t.add(new, found)
        t.forget(self.scans)
        self._tell("Working out what this place added")
        with_ = [older[n] for n in self.scans[1:] if n in older and self._belong().get(n) != "moved"]
        miss = PL.unseen([r, *with_])
        ok, jpg = cv2.imencode(".jpg", PL.unseen_picture(r, miss["mask"], tuple(r["size"]))[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 82])
        got = PL.report([r, *with_], self.places if with_ and self.places and self.places["places"] == len(with_) else None)
        self._stopped()
        with self.lock:
            self._gone = (miss["mask"], jpg.tobytes() if ok else None)
            self.places = dict(self._settled(got), missing=miss["share"], hint=miss["hint"], id=new)

    def _settled(self, got):
        """The report with what is known of the projector, in words."""
        rel = self._belong()
        out = dict(got, moved=sum(v == "moved" for v in rel.values()), unsure=sum(v == "unknown" for v in rel.values()))
        out["still"] = ("The projector was moved since " + ("an earlier scan: it is" if out["moved"] == 1 else f"{out['moved']} earlier scans: they are") + " left out. Scan again from those places. " if out["moved"] else "") + (
            "Whether the projector stood still all the while cannot be seen from places so far apart. At the end put the laptop back to about where it stood first and press \"Did the projector stand still?\"." if out["unsure"] else
            "The projector stood still between all of them." if len(rel) > out["moved"] else "")
        return out

    def _do_unseen(self, v):
        self._idle()
        if not v["on"]:
            self._preview_off()
            return
        if self._gone is None:
            raise ValueError("scan first: then it is known what is missing")
        size, gone = self._begin(v), self._gone[0]

        def make():
            import cv2
            import numpy as np
            m = cv2.resize(gone.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
            img = np.full((size[1], size[0], 3), 40, np.uint8)            # a little light everywhere, so that the red can be found
            img[m] = (200, 0, 0)
            return img
        self.preview, self.still, self.red = True, None, True
        self._on_the_wall(size, make)

    def _do_settle(self, v):
        if len(self.scans) < 2:
            raise ValueError("this is for two scans or more, from different places")
        size = self._begin(v)
        self._start("settle", lambda: self._job_settle(size, v.get("camera")), "Looking whether the projector stood still", keep=True)

    def _job_settle(self, size, camera):
        from ..rig import picture, places as PL, scan as SC

        def use(cam):
            cam.camera.lock()
            cam.measure_delay()
            cam.expose()
            return picture.check(cam, None)
        now = self._session(size, camera, "settle", use)
        if now["view"] is None:
            self._photo_over(now["words"])
            return
        found = {}
        for n in self.scans:
            s = SC.load(self.folder / "scans" / n)
            found[n] = PL.relation(s, now["view"], True)[0] if tuple(s["size"]) == tuple(size) else "unknown"
            self._stopped()
        t = self._group()
        first = min(self.scans)
        if found[first] == "moved":
            if found[self.scans[0]] == "still" and t.group[first] != t.group[self.scans[0]]:
                t.apart.add(frozenset((t.group[first], t.group[self.scans[0]])))
                words = "The projector was moved between the first scan and the last. They do not all belong together: scan again from the first places."
            else:
                words = "The projector is not where it was at the first scan. When it was moved cannot be told, perhaps only just now: put these scans together only if you know. Otherwise begin again."
        elif t.closed(found) and "unknown" not in self._belong().values():
            words = "The projector stood still: all these scans belong together."
        else:
            words = "It cannot be told from here: too little was found again. Put the laptop closer to where it stood at the first scan and try again."
        with self.lock:
            if self.places:
                self.places = self._settled(self.places)
        self._photo_over(words)

    def _do_room(self, v):
        self._idle()
        if not self.scans:
            raise ValueError("there is no scan yet: scan the wall first")
        self._start("room", self._job_room, "Putting the room together", keep=True)

    def _job_room(self):
        import cv2
        import numpy as np

        from ..rig import scan as SC, silhouettes as SL, views as V
        size = tuple(int(n) for n in (self.store.window or self.store.output().size))
        views, out, rel = [], [], self._belong()
        for name in self.scans:
            at = self.folder / "scans" / name
            r = SC.with_photo(SC.completed(SC.load(at)), at)
            if tuple(r["size"]) != size:
                out.append(f"one was made at {r['size'][0]} x {r['size'][1]}")
            elif rel.get(name) == "moved":
                out.append("one was made before the projector was moved")
            elif views and V.compare(views[0], r)["verdict"] == "other":
                out.append("one does not fit the newest: the projector or the things had moved")
            else:
                views.append(r)
            self._stopped()
        if not views:
            self._photo_over("None of the kept scans fits this projector's resolution. Scan again.")
            return
        self._tell(f"Finding the walls and what stands before them in {len(views)} scan{'s' if len(views) != 1 else ''}. This takes a minute or two")
        surf, more = SL.scene(views)
        self._stopped()
        if not surf:
            self._photo_over("Nothing flat was found in these scans. Nothing was changed.")
            return
        gone = more["unseen"]
        pic = SL.picture_of(views[0], size)
        pic = np.zeros((size[1], size[0], 3), np.uint8) if pic is None else pic.copy()
        y, x = np.indices(gone.shape)
        pic[gone & (((x + y) // 5) % 2 == 0)] = (255, 60, 40)
        cv2.imwrite(str(self.folder / "room.jpg"), pic[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        ys, xs = np.nonzero(gone)
        info = dict(size=list(size), unseen=round(float(gone.mean()), 4), near=[int(np.median(xs)), int(np.median(ys))] if len(xs) else None, scans=len(views), left_out=out)
        found = []
        for k, s in enumerate(surf, 1):
            ring = max(s["cut"]["rings"], key=len)
            step = max(1, len(ring) // 60)
            role = s.get("role", "wall")
            found.append(dict(key=k, name=s["name"], kind="wall" if role != "object" else "thing", role=role, fill="shape", outline=ring[::step], cols=1, rows=1, use=True,
                              view=ROOM, surface=s, report={}, trust="good", words="Its edge is taken from its shadow." if role == "object" else "", match=None))
        with self.lock:
            self._match(found)
            self.proposals, self.room_info, self.photo_words = found, info, ""
        n = sum(p["kind"] == "thing" for p in found)
        words = f"The room from {len(views)} scan{'s' if len(views) != 1 else ''}: {len(found) - n} walls and {n} thing{'s' if n != 1 else ''} before them."
        if info["unseen"] > 0.002:
            words += f" {info['unseen']:.1%} of the picture was hidden from every scan (red). It is treated as wall; another scan from the other side would settle it."
        if "unknown" in rel.values():
            words += " Whether the projector stood still between the scans was not proven: look at the edges on the wall before you trust it."
        if out:
            words += " Left out: " + "; ".join(out) + "."
        self._over("review", words)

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
        self.photo_words = ""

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
        if "same" in v:
            maybe = p.pop("maybe", None)
            if maybe is None:
                raise ValueError("there is nothing to say yes or no to")
            s = self.store.output().set.get(maybe["id"])
            if v["same"] and s is not None and not any(q.get("match") == maybe["id"] for q in self.proposals):
                p.update(match=maybe["id"], edited=MS.edited(s), choice=self._choice(s, p, True, self.store.output().size), name=s["name"])
                p["surface"]["name"] = s["name"]
        if "choice" in v:
            if p.get("match") is None:
                raise ValueError("this one is new: there is nothing to keep")
            p["choice"] = v["choice"]
        if any(k in v for k in ("fill", "cols", "outline")) and p.get("view") == ROOM:
            raise ValueError("this one was found from several scans: take it over as it is, then change its points in the mapping")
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
            for q in ("role", "look"):                             # what the scan says it is; what a person said stays
                if p["surface"].get(q) and not s.get(q):
                    s[q] = p["surface"][q]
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
        if self.drift.get("doubt") is not None:
            from .putback import unsure
            vague = unsure(o.set.surfaces, self.drift["doubt"], o.size)
            if vague:
                raise ValueError(f"how to move {', '.join(vague[:4])} is not sure enough from this look: use \"Scan and put back\" of the picture check, or scan again")
        out = []
        for s in o.set.surfaces:
            t = turned(s, self.drift["turn"], o.size)
            if t is None:
                raise ValueError(f"'{s['name']}' would leave the projector's picture: put the projector back by hand, or scan again")
            out.append(t)
        if not out:
            raise ValueError("there are no surfaces to move")
        self._replace(o, out, o.set.sel)
        turn, self.phase, self.drift = self.drift["turn"], "idle", None
        self._moves = {}                                               # everything was carried along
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

    def _job_scan(self, size, camera, more=False):
        from ..rig import find, lens as LN, scan as SC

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
        self._follow(r)
        self._keep(r, lens, name)
        shelf = self.folder / "scans"
        if not more:
            shutil.rmtree(shelf, ignore_errors=True)
        (shelf / name).mkdir(parents=True, exist_ok=True)
        SC.save(r, shelf / name)
        for old in sorted((p.name for p in shelf.iterdir()), reverse=True)[MAX_SCANS:]:
            shutil.rmtree(shelf / old, ignore_errors=True)
        with self.lock:
            self.scans, self.room_info = self._stored(), None
            self.scan, self.lens, self.scan_id, self.have_scan = r, lens["lens"], name, True
            self.photos, self.photo_words = [], ""                   # they belong to the room as it was then
            self._cover()
            self.lens_words, self.drift = lens["words"], None
            lost = self._match(found)
            self.proposals = [self._plain(p) for p in found]
        notes = list(r["why"])
        if not more:
            self._together, self.places, self._gone = None, None, None
        try:
            self._job_places(r)
        except (OSError, ValueError, KeyError) as ex:                 # the scan itself is good: this is only advice
            self.log(f"automap places: {ex}")
            self.places = None
        if not found:
            why = "; ".join(notes) or "too little of the picture could be measured"
            self._over("failed", f"Nothing could be made out: {why}. Nothing was changed; you can map by hand as before.")
            return
        words = f"Found {len(found)} thing{'s' if len(found) != 1 else ''} to map. Nothing is applied until you say so."
        if notes:
            words += " The scan is not a good one: " + "; ".join(notes) + ". What it did find can still be a start."
        if lost:
            ask = [p["maybe"]["name"] for p in found if p.get("maybe")]
            gone = [n for n in lost if n not in ask]
            if ask:
                words += f" Please say whether these are the same: {', '.join(ask)}."
            if gone:
                words += f" Not found again, and kept as they are: {', '.join(gone)}." + (" The picture has moved since, so they may lie beside their things." if self._moves else "")
        self._over("review", words)

    def _tell(self, words):
        self._stopped()
        with self.lock:
            self.words = words
            self._changed()

    @staticmethod
    def _plain(p):
        return {k: v for k, v in p.items() if k != "mask"}

    def _follow(self, r):
        """How the projector's picture moved between the stored scan and this new one, so that the cloth and the plant are known again at a new spot, with their names and looks."""
        if not any(s.get("auto") for s in self.store.output().set.surfaces):
            return
        from ..rig import picture as P
        try:
            old, _ = self._webcam()
            if old is None or tuple(old["size"]) != tuple(r["size"]):
                return
            self._tell("Looking whether these are things it knows")
            f = P.compare(old, r)
        except (OSError, ValueError, KeyError) as ex:                    # without it things are only known again at their old places
            self.log(f"automap follow: {ex}")
            return
        if f.turn is not None and not f.still:
            self._moves = {k: f.turn @ m for k, m in self._moves.items()} | {self.scan_id: f.turn}

    @staticmethod
    def _choice(s, p, moved, size):
        """What becomes of a known surface: "new" shape; "keep" what a hand changed; "both" when its old place is wrong now, where the changes fit on the new measurement."""
        if not MS.edited(s):
            return "new"
        if not moved:
            return "keep"
        try:
            MS.merged(s, MS.shape_of(p["surface"]), size)
            return "both"
        except ValueError:
            return "new"

    def _match(self, found):
        """Tie new proposals to surfaces an earlier scan made (by what the scan found then). Returns names of those not found."""
        o = self.store.output()
        old = [s for s in o.set.surfaces if s.get("auto")]
        size = o.size
        table, moved, taken = {}, {}, set()
        for s in old:
            T = self._moves.get(s["auto"].get("scan"))
            shape, moved[s["id"]] = dict(s["auto"]["found"]), T is not None
            for i, p in enumerate(found):
                table[i, s["id"]] = _overlap(p["surface"], shape, size) if T is None else 0.0
            if T is not None:                                            # the picture has moved since its scan: compared where it would lie now
                table.update({(i, s["id"]): v for i, v in enumerate(_overlaps_moved(shape, [p["surface"] for p in found], T, size))})

        def tie(i, sid):
            s = o.set.get(sid)
            taken.add(sid)
            touched = MS.edited(s)
            found[i].update(match=sid, edited=touched, choice=self._choice(s, found[i], moved[sid], size), name=s["name"])
            found[i]["surface"]["name"] = s["name"]
        for v, i, sid in sorted(((v, i, sid) for (i, sid), v in table.items()), reverse=True):
            if found[i].get("match") is not None or sid in taken:
                continue
            rest = max([w for (a, b), w in table.items() if (a == i) != (b == sid)], default=0.0)      # how well either goes with another one
            if v >= (SURE if moved[sid] else SAME) and (not moved[sid] or rest < 0.5 * v):
                tie(i, sid)
            elif moved[sid] and v >= PERHAPS and rest < v and not any((p.get("maybe") or {}).get("id") == sid for p in found) and not found[i].get("maybe"):
                found[i]["maybe"] = dict(id=sid, name=o.set.get(sid)["name"])                        # a wrong name is worse than none: the person says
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

    # ---- further views
    def _file(self, name):
        return self.folder / "photos" / f"{name}.jpg"

    def _webcam(self):
        """The last scan and its webcam's lens, from disk when Stage was started again since; (None, None) without one."""
        if self.scan is None and self.have_scan:
            from ..rig import lens as LN, scan as SC
            r = SC.load(self.folder / "scan")
            try:
                raw = json.loads((self.folder / "scan" / "lens.json").read_text("utf-8"))
                lens = LN.Lens(float(raw["bend"]), (int(raw["size"][0]), int(raw["size"][1])))
                self.scan_id, self.lens_words = str(raw["id"]), str(raw["words"])
            except (OSError, ValueError, KeyError, TypeError, IndexError):
                lens = LN.straight(r["ok"].shape[::-1])
            self.scan, self.lens = r, lens
        return self.scan, self.lens

    def _cover(self):
        """In words, what all views together see of the projector's picture."""
        views = ([self.scan] if self.scan is not None else []) + [p["view"] for p in self.photos]
        if not views:
            self.seen_words = ""
            return
        from ..rig import views as V
        self.seen_words = V.coverage(views)["words"]

    def _job_photo(self, img, size):
        from ..rig import find, lens as LN, markers as MK, photos as PH, views as V
        try:
            got = MK.read(img, size)
        except MK.NoMatch as ex:
            self._photo_over(f"{ex} Nothing was changed.")
            return
        self._tell("Working out what the photo adds")
        view = MK.view(got, img)
        scan, lens = self._webcam()
        if scan is not None and tuple(scan["size"]) != tuple(size):
            scan = None                                              # a scan at another resolution has nothing to say here
        # against everything there is: one other view that clearly disagrees is enough to doubt this photo
        others = ([(scan, lens, "the webcam's scan")] if scan is not None else []) + [(p["view"], None, p["title"]) for p in self.photos]
        checks = [(V.compare(o, view, ln), title) for o, ln, title in others]
        bad = next(((c, title) for c, title in checks if c["verdict"] == "other"), None)
        if bad:
            self._photo_over(f"The pattern was read ({len(got.ids)} squares), but the photo does not fit {bad[1]}: {bad[0]['share']:.0%} of {bad[0]['both']} places agree. "
                             "Was the projector or something in the picture moved in between? Then scan again first. Nothing was changed.")
            return
        first = next((c for c, _ in checks), None)
        plens = LN.estimate(view)["lens"] if view["ok"].sum() > 5000 else LN.straight(view["ok"].shape[::-1])
        n = len(self.photos) + 1
        title = f"Photo {n}"
        found = []
        before = sum((V.seen(o).astype(int) for o, _, _ in others), 0) if others else None
        for p in find.propose(view, plens):
            mask = find.inside(p["outline"], view["ok"].shape) & view["ok"]
            own = V.seen(dict(view, ok=mask))
            new = own & (before == 0) if before is not None else own
            if before is None or new.sum() > 0.5 * max(own.sum(), 1):      # the webcam has the rest, and measures it better
                p.update(view=n, name=f"{title}: {p['name']}" if others else p["name"])
                p["surface"]["name"] = p["name"]
                found.append(self._plain(p))
        name = time.strftime("%Y%m%d-%H%M%S") + f"-{n}"
        self._file(name).parent.mkdir(parents=True, exist_ok=True)
        PH.keep(view["photo"], self._file(name))
        with self.lock:
            self.photos.append(dict(view=view, lens=plens, name=name, title=title, markers=len(got.ids), of=got.layout.count, dropped=got.dropped,
                                    share=float(V.seen(view).mean()), check=first and dict(first), size=[int(view["ok"].shape[1]), int(view["ok"].shape[0])]))
            key = max((p["key"] for p in self.proposals), default=0)
            for p in found:
                key += 1
                p["key"] = key
            self.proposals = self.proposals + found
            for p in found:
                p.setdefault("match", None)
            self._cover()
            words = f"{title}: {len(got.ids)} of {got.layout.count} squares read. "
            if first:
                words += first["words"] + " "
            words += (f"It adds {len(found)} thing{'s' if len(found) != 1 else ''} the webcam could not see." if scan is not None else f"Found {len(found)} thing{'s' if len(found) != 1 else ''} in it.") if found else (
                "It shows nothing new of a size worth mapping.")
            if len(got.ids) < 0.4 * got.layout.count and got.layout.kind == "large":
                words += " Much of the pattern is missing in it: another photo from the other side may help."
        self._photo_over(words, review=bool(found))

    def _photo_over(self, words, review=False):
        with self.lock:
            self.photo_words = words
            phase = "review" if self.proposals and (review or self.phase == "review") else self.phase
        self._over(phase, self.words if self.words != "Working out what the photo adds" and self.words != "Reading the photo" else "")

    def _view(self, i):
        """(view, lens) of a proposal's view: 0 the webcam, else photo i."""
        if not i:
            return self._webcam()
        return self.photos[i - 1]["view"], self.photos[i - 1]["lens"]

    def _job_fit(self, i, q):
        from ..rig import find
        find.build(*self._view(q.get("view", 0)), q)
        with self.lock:
            q["edited_here"] = True
            self.proposals[i] = self._plain(q)
            again = self.preview
        self._over("review", "")
        if again:
            with self.lock:
                self._preview_on()

    def _job_drift(self, size, camera):
        from ..rig import drift, picture, scan as SC
        old = SC.load(self.folder / "scan")

        def use(cam):
            cam.camera.lock()
            cam.measure_delay()
            cam.expose()
            d = picture.check(cam, old)                          # by the room's own marks: right whoever was moved
            return d if d["moved"] is not None else drift.check(cam, old)      # a bare wall: by the dots alone
        d = self._session(size, camera, "drift", use)
        with self.lock:
            self.drift = {k: v for k, v in d.items() if k not in ("dots", "view", "read")}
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
        self.preview, self.still, self.red = True, None, False
        size = tuple(int(n) for n in (self.store.window or self.store.output().size))
        shown = [copy.deepcopy(p) for p in self.proposals if p["use"]]
        self._on_the_wall(size, lambda: picture(shown, self.store.output().size, size))

    def _on_the_wall(self, size, make):
        """Fade to the picture `make()` gives, made off the render thread."""
        from .wallscreen import StageDisplay
        token = self._shown = object()

        def go():
            try:
                from ..rig.light import Light
                img = make()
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
            self.preview, self._shown, self.still, self.red = False, None, None, False
            self.store.wall.lower()

    # ---------------------------------------------------------------- what the panel reads
    def packet(self):
        return dict(phase=self.phase, running=self.running, rev=self.rev, progress=round(self.progress, 2), preview=self.preview and not self.still and not self.red, still=self.still, red=self.red)

    def api(self):
        """Any thread: (revision, json text)."""
        with self.lock:
            if self._pub[0] != self.rev:
                photo = [int(self.scan["ok"].shape[1]), int(self.scan["ok"].shape[0])] if self.scan is not None else None
                d = dict(self.packet(), words=self.words, cameras=self.cameras, findings=self.findings, said=self.said, proposals=self.proposals,
                         drift=self.drift, photo=photo, scan=self.scan_id, lens=self.lens_words, have_scan=self.have_scan, fills=list(FILLS), choices=list(MS.CHOICES),
                         photos=[{k: v for k, v in p.items() if k not in ("view", "lens")} for p in self.photos], photo_words=self.photo_words, seen=self.seen_words,
                         max_photos=MAX_PHOTOS, scans=len(self.scans), places=self.places, room=self.room_info, max_scans=MAX_SCANS)
                self._pub = (self.rev, json.dumps(d, default=lambda v: v.item() if hasattr(v, "item") else list(v)))
            return self._pub

    def photo(self, i=0):
        """Any thread: the last scan's photo (JPEG), or that of the i-th further view (from 1); None without one."""
        try:
            if i == UNSEEN:
                return self._gone[1] if self._gone is not None else None
            if i == ROOM:
                return (self.folder / "room.jpg").read_bytes()
            if i:
                with self.lock:
                    name = self.photos[i - 1]["name"] if 0 < i <= len(self.photos) else None
                return self._file(name).read_bytes() if name else None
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


def _raster(s, size):
    import cv2
    import numpy as np
    s = dict(s)
    if s.get("cut") and not s["cut"].get("off"):
        from . import cutout
        return cutout.raster(s["cut"], size, (size[0] // 4 + 1, size[1] // 4 + 1))[::-1] > 127
    pts = np.array(s["mask"], float) if s["shape"] == "poly" and len(s["mask"]) >= 3 else _lines(s, 1)[0]
    g = np.zeros((size[1] // 4 + 1, size[0] // 4 + 1), np.uint8)
    cv2.fillPoly(g, [np.rint(pts / 4 * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
    return g > 0


def _overlaps_moved(old, new, T, size):
    """Overlap over union of an old shape, moved by T, with each new one; only where the old picture and the new one both reach, for the frame cuts things off elsewhere now."""
    import cv2
    import numpy as np
    k = np.diag([0.25, 0.25, 1.0])
    W, shape = k @ np.asarray(T, float) @ np.linalg.inv(k), (size[0] // 4 + 1, size[1] // 4 + 1)
    go = lambda g: cv2.warpPerspective(g.astype(np.uint8), W, shape, flags=cv2.INTER_NEAREST) > 0
    both, was = go(np.ones(shape[::-1], np.uint8)), go(_raster(old, size))
    if was.sum() < 12:                                                 # it has left the picture
        return [0.0] * len(new)
    out = []
    for n in new:
        m = _raster(n, size) & both
        out.append(float((m & was).sum() / max((m | was).sum(), 1)))
    return out


def _overlap(a, b, size):
    """Overlap over union of two shapes on the projector."""
    m = [_raster(a, size), _raster(b, size)]
    return float((m[0] & m[1]).sum() / max((m[0] | m[1]).sum(), 1))
