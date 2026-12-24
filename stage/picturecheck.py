"""Picture check: does the projector show what it should, where it should? A webcam looks at three still pictures, and seven lights say it in plain words.

    PictureCheck(automap, state_dir)     one per engine; it works through the automatic mapping's one worker, so a scan and a check never have the webcam at once
        command(c, who)                  the `check_picture` command (render thread). ValueError with the reason when it is refused
        tick(performing, output)         once a frame: the check at the start, an undo that must take the files along
        packet()                         for /api/live, the assistant and agents: words and numbers, never a picture
        image(what)                      "map": the room as the projector sees it, with the map's outlines; "webcam": the live view while aiming. For a browser on this computer only
        holds()                          why the pilots must not start a mapping scene now, or ""

WHO MAY DO WHAT. Only a person switches the webcam on: they press Check now, or have allowed the check at the start, or have allowed the AI helpers to check in this session.
An AI helper may ask, may check when it was allowed to, and may read the result. Only a person puts the picture back.

PICTURES stay in memory, are never saved or sent, and are gone at the next check. No network, no model, no account: the measuring is stage.rig.indicators."""
import json
import threading
import time
from pathlib import Path

import numpy as np

PERSON = ("panel", "keyboard")
WORK = ("picture", "aim", "rescan")
DO = ("run", "rescan", "aim", "stop", "fix", "undo", "ask", "allow", "auto", "anyway", "later")
AI_DO = ("run", "stop", "ask")
KEYS = ("do", "on", "camera", "during_show", "agree")
SECONDS = 15                   # what one check takes, the webcam's settings included
AIM_S, AIM_GOOD = 180.0, 4     # the help with aiming ends by itself; after so many good looks in a row
ASK_S, NO_S = 60.0, 600.0
START_S = 3.0                  # after an output opened
OLD_S = 4 * 3600.0             # after that a result is no longer worth much, and says so
DEFAULTS = dict(auto=False, camera=None)


def clean(c):
    """{do, on?, camera?, during_show?}. ValueError on anything else."""
    bad = set(c) - set(KEYS) - {"cmd", "g", "id"}
    if bad:
        raise ValueError(f"check_picture: unknown field '{sorted(bad)[0]}'")
    v = dict(do=c.get("do", "run"))
    if v["do"] not in DO:
        raise ValueError(f"check_picture: do must be one of {', '.join(DO)}")
    for k in ("on", "during_show", "agree"):
        if k in c:
            if not isinstance(c[k], bool):
                raise ValueError(f"check_picture: {k} must be true or false")
            v[k] = c[k]
    if c.get("camera") is not None:
        if isinstance(c["camera"], bool) or not isinstance(c["camera"], (int, str)) or len(str(c["camera"])) > 120:
            raise ValueError("check_picture: camera must be a number or a name")
        v["camera"] = c["camera"]
    if v["do"] == "rescan" and v.get("agree") is not True:
        raise ValueError("check_picture: rescan shows changing stripes for about 70 seconds: it needs agree: true from the person in charge")
    if v["do"] in ("allow", "auto", "anyway") and "on" not in v:
        raise ValueError(f"check_picture: {v['do']} needs on: true or false")
    return v


def clean_kept(raw):
    raw = raw if isinstance(raw, dict) else {}
    cam = raw.get("camera")
    return dict(auto=raw.get("auto") is True, camera=cam if isinstance(cam, (int, str)) and not isinstance(cam, bool) and len(str(cam)) <= 120 else None)


def _watcher(*a, **k):
    """A shooter that never waits for things to keep still, and remembers whether they did."""
    from .rig.capture import MOVED_SHARE, blocks, moved
    from .rig.quick import Steady
    from .rig.room import grey

    class Watcher(Steady):
        stirred = False

        def photo(self, picture, average=None, colour=False, fade=0.4):
            read, seen = self.camera.read, []
            end = [None]

            def look():
                f = read()
                if end[0] is not None and f.t >= end[0] + self.delay + 1.5 * self.frame_s:
                    seen.append(blocks(grey(f.img)))
                return f
            show = self.light.show

            def shown(p, s):
                end[0] = show(p, s)
                return end[0]
            self.camera.read, self.light.show = look, shown
            try:
                got = super().photo(picture, average, colour, fade)
            finally:
                del self.camera.read, self.light.show
            if len(seen) > 1 and moved(seen[-1], seen[0]) > 2 * MOVED_SHARE:
                self.stirred = True
            return got
    return Watcher(*a, **k)


def photos(cam, size):
    """([dark, even, coded], did something move meanwhile). When no light arrives, three black pictures: that is an answer too."""
    from .rig import light as L, markers as MK
    from .rig.room import Stop
    w = _watcher(cam.light, cam.camera, cam.clock, average=4, guard=cam.guard)
    try:
        w.ready()
    except Stop as ex:
        if ex.kind != "unusable":
            raise
        return [np.zeros((90, 160), np.float32)] * 3, False
    level = min(MK.LEVEL, w.top)
    a = [w.photo(p) for p in (L.flat(size, 0), L.flat(size, level), MK.pattern(size, "large", level))]
    cam.light.black()
    return a, w.stirred


class PictureCheck:
    def __init__(self, automap, state_dir, kept=None, keep=lambda d: None, now=time.monotonic):
        self.am, self.state_dir, self._keep, self._now = automap, Path(state_dir), keep, now
        self.lock = threading.RLock()
        self.kept = clean_kept(kept)
        self.lights, self.arrows, self.at, self.words = [], [], None, ""
        self.allowed, self.asked, self._no = False, None, -1e9
        self.anyway = False                                          # a person wants to play whatever the lights say
        self._scan_now, self._then_fix = None, False                 # a scan made just now to put the picture back by, and that it shall be done
        self._turn, self._fixed = None, None                         # the correction that was found; (surfaces before, after, files) once it was made
        self._vague = []                                             # surfaces that lie where the correction is not sure
        self._images = {}
        self._off = False
        self.offer, self._seen_output, self._since = False, None, None
        self.aiming = False

    # ---------------------------------------------------------------- commands
    def command(self, c, who=None):
        v = clean(c)
        person, do = who in PERSON, v["do"]
        with self.lock:
            if not person:
                if do not in AI_DO:
                    raise ValueError(f"check_picture: '{do}' is for a person, in the Mapping tab")
                if do == "ask":
                    if self._now() - self._no < NO_S:
                        raise ValueError("the person said no to the check: do not ask again now, they can start it themselves")
                    self.asked = (str(who or "somebody"), self._now())
                    return
                if do == "run" and not self.allowed:
                    raise ValueError('the webcam is switched on by a person. You can ask for it: {"cmd": "check_picture", "do": "ask"}')
            if do == "allow":
                self.allowed, self.asked = v["on"], None
                if not v["on"]:
                    self._no = self._now()
            elif do == "auto":
                self._remember(auto=v["on"])
            elif do == "anyway":
                self.anyway = v["on"]
            elif do == "later":
                self.offer = False
            elif do == "stop":
                self.stop()
            elif do == "fix":
                self._fix()
            elif do == "undo":
                self._undo()
            elif do in ("run", "aim", "rescan"):
                self._start(do, v.get("camera", self.kept["camera"]), v.get("during_show", False) and person)
                if "camera" in v:
                    self._remember(camera=v["camera"])

    def _remember(self, **kw):
        self.kept = dict(self.kept, **kw)
        self._keep(dict(self.kept))

    def stop(self):
        if self.am.running in WORK:
            self.am.stop.set()

    def _start(self, do, camera, during_show):
        am = self.am
        busy = am.busy()
        if busy and not (during_show and "camera" not in busy and "FREEZE" not in busy):
            raise ValueError(f"not now: {busy}. " + ("The check would need that camera: switch it off there first." if "camera" in busy else
                             f"The check takes the show off the wall for about {SECONDS} seconds."))
        keep, am.busy = am.busy, lambda: ""
        try:
            size = am._begin({})
        finally:
            am.busy = keep
        self.asked, self.offer, self.anyway = None, False, False
        if do == "rescan" and not am.have_scan:
            raise ValueError("there is no scan of this room yet: make the first one with Automatic... in the Mapping tab")
        if do == "rescan":
            am._start("rescan", lambda: self._rescan(size, camera), "Scanning, to put the picture back", keep=True)
        elif do == "run":
            self._images = {}
            am._start("picture", lambda: self._job(size, camera), "Checking the picture", keep=True)
        else:
            self.aiming, self.arrows = True, []
            am._start("aim", lambda: self._aim(size, camera), "Helping to aim the webcam", keep=True)
        am._changed()

    # ---------------------------------------------------------------- the worker
    def _scan(self, size):
        from .rig import scan as SC
        try:
            s = SC.load(self.am.folder / "scan")
        except (OSError, ValueError, KeyError):
            return None
        return s if tuple(s["size"]) == tuple(size) else None

    def _job(self, size, camera):
        from .rig import indicators as I
        from .rig.room import Stop

        def use(cam):
            a, stirred = photos(cam, size)
            return I.read(*a, size, self._scan(size) if a[1].any() else None, stirred)
        try:
            out = self.am._session(size, camera, "picture", use)
        except Stop as ex:
            with self.lock:
                self.words = "Stopped. The lights are as they were." if ex.kind == "asked" else f"The check could not be made: {ex}."
            raise
        except Exception as ex:                                      # noqa: BLE001  whatever a camera driver does
            with self.lock:
                self.words = f"The check could not be made: {ex}"
            raise
        fit = out["fit"]
        images = {}
        if fit is not None and fit["view"] is not None:
            images["map"] = map_picture(fit["view"], self.am.store.output())
        with self.lock:
            self.lights, self.arrows, self.at, self._images = out["lights"], out["arrows"], self._now(), images
            self._turn, self._scan_now = fit["turn"] if fit is not None else None, None
            self._vague = []
            if self._turn is not None and self._unsure(fit, size):        # three stills do not show it well enough where the map is: no guess, a scan
                self._turn = None
                self.lights = [dict(x, words=x["words"].replace('"Fix it" puts it back.', 'How exactly to put it back only a scan can tell: press "Scan and put back".')) if x["name"] == "fits" else x for x in self.lights]
            self._off = bool(fit is not None and fit["moved"] is not False and self.am.have_scan)      # moved, or not to be told: then a scan can settle it
            self._fixed = None
            self.words = summary(self.lights)
        self.am._over(self.am.phase, "")

    def _rescan(self, size, camera):
        """A whole scan, laid beside the stored one: exact, whatever was moved. When it shows how to put the picture back, that is done at once (`tick`): it is what was asked for."""
        from .rig import indicators as I, picture as P, scan as SC
        old = self._scan(size)
        if old is None:
            raise ValueError("the stored scan was made at another resolution: scan anew with Automatic... in the Mapping tab")

        def use(cam):
            cam.camera.lock()
            cam.measure_delay()
            cam.expose()
            return SC.scan(cam)
        try:
            new = self.am._session(size, camera, "rescan", use)
            fit = P.told(P.compare(old, new), size, new["ok"].shape[1], rough=False)
        except Exception as ex:                                      # noqa: BLE001  whatever a camera driver does
            with self.lock:
                self.words = f"The scan could not be made: {ex}"
            raise
        with self.lock:
            self.at, self._images = self._now(), dict(map=map_picture(new, self.am.store.output()))
            if fit["moved"] is None:
                x = I.light("fits", "stop", "Even a scan does not show how the picture must be put back: the room or the projector's place has changed too much. Map the room anew with Automatic...")
                self._turn = None
            elif not fit["moved"]:
                x, self._turn = I.light("fits", "good", fit["words"], typical=fit["typical"], agree=fit["agree"], of=fit["of"]), None
            else:
                x = I.light("fits", "look", fit["words"], typical=fit["typical"], worst=fit["worst"], way=fit["way"])
                self._vague = self._unsure(fit, size)
                self._turn, self._scan_now, self._then_fix = fit["turn"], new, not self._vague
                if self._vague:                                       # a guess is not made by itself: the person sees which ones and decides
                    x["words"] += f" Not sure for: {', '.join(self._vague[:4])}{' and more' if len(self._vague) > 4 else ''}. Nothing was changed yet. \"Put back all the same\" does it, then look at those on the wall."
            if self.lights:
                self.lights = [x if q["name"] == "fits" else q for q in self.lights]
            else:
                self.lights = [x if n == "fits" else I.light(n, "none", "Not checked.") for n in I.NAMES]
            self.words = x["words"]
        self.am._over(self.am.phase, "")

    def _aim(self, size, camera):
        """The coded squares stand still on the wall; every look says which way to turn the webcam."""
        import cv2

        from .rig import indicators as I, markers as MK
        from .rig.room import grey

        def use(cam):
            cam.camera.lock()
            cam.light.show(MK.pattern(size, "large", 170))
            t0, good = cam.clock.now(), 0
            while cam.clock.now() - t0 < AIM_S and good < AIM_GOOD:
                cam.guard()
                img = cam.camera.read().img
                g = np.clip(grey(img), 0, 255).astype(np.uint8)
                try:
                    whole, arrows = I._whole(MK.read(g, size))
                except MK.NoMatch:
                    whole, arrows = I.light("whole", "stop", "The squares on the wall cannot be read yet. Point the webcam at the picture and hold it still for a moment."), []
                good = good + 1 if whole["state"] == "good" else 0
                small = cv2.resize(img[..., ::-1] if img.ndim == 3 else img, (480, int(480 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
                ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
                with self.lock:
                    self.arrows = arrows
                    self.words = "Good: the webcam sees the whole picture. Leave it so." if good else whole["words"]
                    if ok:
                        self._images["webcam"] = jpg.tobytes()
                self.am._changed()
                cam.light.display.hold(0.25)
            cam.light.black()
            return good >= AIM_GOOD
        try:
            done = self.am._session(size, camera, "aim", use)
        finally:
            with self.lock:
                self.aiming = False
                self._images.pop("webcam", None)                      # nothing of the room is kept
        with self.lock:
            self.arrows = []
            if done:
                self.words = "The webcam sees the whole picture now. Press Check now."
        self.am._over(self.am.phase, "")

    # ---------------------------------------------------------------- putting it back
    def _unsure(self, fit, size):
        """Names of the surfaces with a corner or an edge where the correction may be off by more than picture.EXACT. What ends in a corner of the picture ends there afterwards too."""
        from .mapping.putback import unsure
        return [] if fit.get("doubt") is None else unsure(self.am.store.output().set.surfaces, fit["doubt"], size)

    def _fix(self):
        from .mapping import putback as PB
        am = self.am
        am._idle()
        if self._turn is None:
            raise ValueError("there is nothing to put back: check first")
        o = am.store.output()
        before = json.loads(json.dumps(o.set.surfaces))
        moved, gone = PB.surfaces(o.set.surfaces, self._turn, o.size)
        new, self._then_fix = self._scan_now, False
        try:                                                           # the files first: when one cannot be written, nothing has moved yet
            files, say = PB.files(self.state_dir, am.folder / "scan", self._turn, None if new is None else lambda folder: _saved(new, folder))
        except (OSError, ValueError, KeyError) as ex:
            raise ValueError(f"the picture was not put back, nothing was changed: {ex}") from None
        if before:
            try:
                am._replace(o, moved, o.set.sel)
            except ValueError:
                PB.undo(files)
                raise
        self._scan_now = None
        if gone:
            say = [f"{', '.join(gone[:4])}{' and more' if len(gone) > 4 else ''} would lie outside the picture now and {'is' if len(gone) == 1 else 'are'} switched off.", *say]
        am.scan = None
        self._fixed = (before, json.loads(json.dumps(o.set.surfaces)), files)
        self._turn, vague, self._vague = None, self._vague, []
        if vague:
            say = [f"Look at {', '.join(vague[:4])} on the wall: there it was not sure.", *say]
        self.lights = [dict(x, state="none", words="Put back just now. Check again to be sure.", numbers={}) if x["name"] == "fits" else x for x in self.lights]
        self.words = " ".join(["The picture was put back: the mapping and what was measured of the room went together. Undo takes it all back. Check again to be sure.", *say])
        self._images.pop("map", None)

    def _undo(self):
        if self._fixed is None:
            raise ValueError("there is nothing to undo here")
        o = self.am.store.output()
        before, after, _ = self._fixed
        if before and json.loads(json.dumps(o.set.surfaces)) != after:
            raise ValueError("the mapping was changed since: use Undo mapping until it is as it was")
        if before:
            self.am._replace(o, before, o.set.sel)
        self._files_back()

    def _files_back(self):
        from .mapping import putback as PB
        PB.undo(self._fixed[2])
        self._fixed, self.am.scan = None, None
        self.words = "Everything is as it was before."

    # ---------------------------------------------------------------- the render thread, every frame
    def tick(self, output=None, performing="", dark=False):
        """output: anything that changes when another output is open, None while none is; performing: what is playing."""
        now = self._now()
        if self._then_fix and not self.am.running:
            with self.lock:
                self._then_fix = False
                try:
                    self._fix()
                except ValueError as ex:
                    self.words = f"The picture could not be put back: {ex}"
        if self.asked is not None and now - self.asked[1] > ASK_S:
            self.asked = None
        if self._fixed is not None and self._fixed[0] and self.am.store.output().set.surfaces is not self._fixed[1]:
            rev = self.am.store.output().set.rev
            if rev != getattr(self, "_rev", None):                    # Undo mapping took the surfaces back: the files must follow, or the two would disagree
                self._rev = rev
                if json.loads(json.dumps(self.am.store.output().set.surfaces)) == self._fixed[0]:
                    with self.lock:
                        self._files_back()
        if output != self._seen_output:
            self._seen_output, self._since = output, now if output is not None else None
        if self._since is not None and now - self._since > START_S and not self.am.running and not dark:
            self._since = None
            if self.am.have_scan and self.am.store.output().set.surfaces:
                if self.kept["auto"] and not performing:
                    try:
                        self._start("run", self.kept["camera"], False)
                    except ValueError:
                        self.offer = True
                else:
                    self.offer = True

    # ---------------------------------------------------------------- what others read
    def state(self):
        from .rig.indicators import worst
        return worst(self.lights)

    def holds(self):
        """Why the pilots start no new mapping scene; "" when they may."""
        if self.anyway:
            return ""
        bad = next((x for x in self.lights if x["state"] == "stop" and x["name"] in ("light", "fits")), None)
        return f"the picture check is red: {bad['words']}" if bad else ""

    def packet(self):
        with self.lock:
            ago = None if self.at is None else round(self._now() - self.at)
            return dict(state=self.state(), ago=ago, old=ago is not None and ago > OLD_S, running=self.am.running if self.am.running in WORK else None, seconds=SECONDS,
                        lights=[dict(x) for x in self.lights], arrows=list(self.arrows), words=self.words, can_fix=self._turn is not None, can_rescan=self._off and self._turn is None, can_undo=self._fixed is not None, vague=list(self._vague), offer=self.offer,
                        auto=self.kept["auto"], allowed=self.allowed, asked=dict(by=self.asked[0]) if self.asked else None, anyway=self.anyway, holds=self.holds(), images=sorted(self._images),
                        camera_on=self.am.running in WORK, busy=self.am.busy())

    def image(self, what):
        with self.lock:
            return self._images.get(what)


def _saved(r, folder):
    from .rig import scan as SC
    SC.save(r, folder)


def summary(lights):
    bad = [x for x in lights if x["state"] in ("look", "stop") and x["name"] != "webcam"]
    fits = next((x for x in lights if x["name"] == "fits"), None)
    if not bad and fits is not None and fits["state"] == "none":
        return "What could be checked is fine, but not whether the map fits. " + fits["words"]
    if not bad:
        return "All is well." if any(x["state"] == "good" for x in lights) else "Nothing could be checked."
    first = max(bad, key=lambda x: x["state"] == "stop")
    return first["words"] + (f" And {len(bad) - 1} more." if len(bad) > 1 else "")


def map_picture(view, output, wide=960):
    """JPEG: the room as the projector sees it, and the outlines of the mapping over it. Where a line lies beside its edge, the map does not fit."""
    import cv2

    from .mapping import nearfield as N
    from .rig import picture as P
    light, known = P.projector_view(view, wide)
    k = wide / float(output.size[0])
    img = np.repeat((np.where(known, 40 + 175 * light, 0)).astype(np.uint8)[..., None], 3, 2)
    colours = ((0, 255, 0), (255, 60, 255), (0, 220, 255), (255, 160, 0), (90, 90, 255))
    for n, s in enumerate(output.set.enabled()):
        for ring in N.outline(output.set, s):
            cv2.polylines(img, [np.rint(np.asarray(ring, float) * k * 16).astype(np.int32)], True, colours[n % len(colours)], 2, cv2.LINE_AA, 4)
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return jpg.tobytes() if ok else b""
