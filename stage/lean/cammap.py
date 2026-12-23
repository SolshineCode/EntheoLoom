"""Lean Mode and the camera: never, unless a person allows it for mapping. And the small scan a tablet can afford.

`Permit`  the switch. Off at every start and never saved. On only by a person's explicit yes; it goes off by itself when a scan
          has finished, ten minutes after the last use, and when the mapping page is closed. Nothing opens a camera without it.
`LeanAutoMap`  stage.mapping.automap with that switch in front of it, a small camera picture, fewer patterns, and what was already
          photographed kept (in memory only) when a scan is interrupted, so the next one goes on where it stopped.
`scan`    the scan itself. It is one function with the same result as stage.rig.scan.scan, so another can take its place.
"""
import time

from ..mapping import automap as AM

HOLD_S = 600.0                    # the permission ends this long after its last use
KEEP_S = 900.0                    # half a scan is worth going on with for this long
REFUSED = "Lean Mode never opens a camera unless you allow it for mapping. Allow the camera for mapping first (it is switched off again by itself)."
NO_CAMERA = ("No camera was found. Mapping by hand works without one. To look for it: Windows Settings, Privacy, Camera, and let desktop apps use it. "
             "Then Device Manager: is there a camera or an imaging device, perhaps with a yellow mark? On a Dell tablet the chipset driver and the camera "
             "driver from Dell's support page for exactly that model have brought it back for some people. A USB webcam works as well.")


class Permit:
    def __init__(self, now=time.monotonic):
        self.now, self.on, self.until = now, False, 0.0

    def allow(self):
        self.on, self.until = True, self.now() + HOLD_S

    def forbid(self):
        self.on = False

    def used(self):
        if self.on:
            self.until = self.now() + HOLD_S

    def check(self):
        if not self.on:
            raise ValueError(REFUSED)

    def packet(self):
        return dict(on=self.on, left_s=max(0, round(self.until - self.now())) if self.on else 0)


def opener(index, size, fps):
    """The camera through DirectShow, else through Media Foundation: some tablets' built-in cameras only answer there."""
    from ..sources.camera import cv2_opener
    try:
        return cv2_opener(index, size, fps)
    except Exception as first:                                   # noqa: BLE001  drivers raise all sorts of things
        import cv2
        cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
        if not cap.isOpened():
            cap.release()
            raise first
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        cap.set(cv2.CAP_PROP_FPS, fps)
        return cap


def lean_devices(wall, size, stopped, camera):
    """(display, camera, clock): Stage's own window, and a camera picture of about 640 x 360."""
    from ..awake import screen_trouble
    from ..mapping.wallscreen import StageDisplay
    from ..rig import devices as D
    from ..rig.room import Clock, Stop
    from .camtest import SCAN_SIZE, Half, choose
    why = screen_trouble()
    if why:
        raise Stop("display", why)
    if camera is None:
        names = D.camera_names()
        if not names:
            raise Stop("camera", NO_CAMERA)
        camera = choose(names)
    index, name = (int(camera), f"camera {camera}") if str(camera).isdigit() else D.choose_camera(D.camera_names(), camera)
    clock = Clock()
    cam = Half(D.WebCamera(index, name, SCAN_SIZE, clock=clock, opener=opener))
    try:
        return StageDisplay(wall, size, stopped), cam, clock
    except BaseException:
        cam.close()
        raise


# ---------------------------------------------------------------------------------------------- the scan

def _even(new, old, lit):
    """`new` as bright as `old` over the lit part: a lamp or a camera that drifts changes everything alike."""
    import numpy as np
    a, b = float(np.median(new[lit])), float(np.median(old[lit]))
    c, d = float(np.median(new[~lit])) if (~lit).any() else 0.0, float(np.median(old[~lit])) if (~lit).any() else 0.0
    k = min(max((b - d) / max(a - c, 1.0), 0.6), 1.6)
    return (new - c) * k + d


def _same_place(new, old, lit, noise):
    """Is this the same view as before, whatever the brightness? The share of the lit part that differs."""
    import numpy as np
    return float((np.abs(_even(new, old, lit) - old) > max(9.0, 8 * noise))[lit].mean()) < 0.03


def scan(cam, half=None, tries=2, average=2):
    """A scan in few pictures (about 35 on a full HD projector). `half` is a dict that keeps what was measured, to go on after an
    interruption. The result is what stage.rig.scan.scan gives."""
    from ..rig.room import Stop
    half = {} if half is None else half
    for _ in range(tries):
        try:
            r = _scan(cam, half, average)
        except Stop as ex:
            if ex.kind != "relit":
                raise                                            # what is in `half` stays for the next try
            r = None
        if r is not None:
            half.clear()
            return r
        half.clear()
        cam.log("the room is not as it was: scanning again")
    raise Stop("moving", "the camera, the projector, the light or something in the picture changed during every scan")


def _scan(cam, half, average):
    import numpy as np

    from ..rig import light as L
    from ..rig import scan as SC
    from ..rig.room import Stop
    clock, size = cam.clock, cam.light.size
    cell = 32 if size[0] > 1000 else 16
    period = 2 * cell
    t0, thrown = clock.now(), cam.discarded
    cam.ring = None
    photo = cam.photo(L.flat(size, 255), average, colour=True)
    white = photo if photo.ndim == 2 else photo @ np.array([0.299, 0.587, 0.114], np.float32)
    black = cam.photo(L.flat(size, 0), average)
    lit = (white - black) >= SC.MIN_CONTRAST
    if lit.mean() < 0.01:
        raise Stop("unusable", "the camera sees almost nothing of the projector's light: is it pointing at the picture, and is the room dark?")
    noise = cam.noise / np.sqrt(average)
    old = half.get("start")
    if old is not None and (old[0].shape != white.shape or half.get("size") != size or not _same_place(white, old[0], old[2], noise)):
        half.clear()
        cam.log("the camera or the projector has moved since: starting from the beginning")
        old = None
    if old is None:
        half.update(start=(white, black, lit), size=size, done={}, at=clock.now())
    else:
        cam.log(f"going on after {len(half['done'])} of the measured stripes")
        white, black, lit = old
    cam.set_ring(white, black, lit)
    if cam.ring is not None:
        cam.ring = (cam.ring[0], cam.ring[1] - 8.0, cam.ring[2] + 8.0)      # a lamp that drifts a little is no reason to start again
    done = half["done"]
    for axis, b, img, inv in L.gray_code(size, cell):
        if (axis, b) not in done:                                # a stripe and its inverse directly after one another: drift cancels
            done[(axis, b)] = cam.photo(img, average) - cam.photo(inv, average)
    waves = {(axis, k): img for axis, k, img in L.waves(size, period)}
    for axis in "xy":
        for k in (0, 1):
            if ("wave", axis, k) not in done:
                done[("wave", axis, k)] = cam.photo(waves[(axis, k)], average) - cam.photo(waves[(axis, k + 2)], average)
    again = cam.photo(L.flat(size, 255), average)
    cam.light.black()
    noise = cam.noise / np.sqrt(average)
    if not _same_place(again, white, lit, noise):
        return None
    codes = {k: v for k, v in done.items() if len(k) == 2}
    turns = {(axis, k): done[("wave", axis, k)] if k < 2 else np.float32(0) for axis in "xy" for k in range(4)}
    px, py, raw, sigma = SC.decode(black, white, codes, turns, size, noise, cell, period)
    ok = SC.without_outliers(px, py, raw & ~SC.glow(white, black))
    return dict(px=px, py=py, ok=ok, sigma=sigma.astype(np.float32), white=white, black=black, photo=photo, size=tuple(size), seconds=clock.now() - t0,
                discarded=cam.discarded - thrown, noise=float(noise), outliers=int((raw & ~ok).sum()), lit=float(lit.mean()),
                trusted=float(ok.sum() / max(lit.sum(), 1)), why=SC.words(ok, lit, white, black, sigma))


# ---------------------------------------------------------------------------------------------- behind the switch

class LeanAutoMap(AM.AutoMap):
    """Automatic mapping in Lean Mode. While it runs the show is stopped and its clips leave the graphics memory (`working()` is what
    stage.app asks for that)."""

    average = 2

    def __init__(self, store, folder, devices=lean_devices, permit=None, **kw):
        super().__init__(store, folder, devices=devices, **kw)
        self.permit = permit or Permit()
        self._half = {}

    def working(self):
        return self.running in AM.NEED_AGREE

    def _do_allow(self, v):
        if v["on"]:
            self.permit.allow()
            if self.cameras is None and not self.running:
                self._start("cameras", self._job_cameras, "Looking for cameras", keep=True)
        else:
            if self.working():
                self.stop.set()
            self._forbid()

    def _forbid(self):
        self.permit.forbid()
        self._half = {}

    def command(self, c):
        v = AM.validate_cmd(c)
        if v["op"] in AM.NEED_AGREE or v["op"] == "cameras":
            self.permit.check()
            self.permit.used()
        return super().command(c)

    def tick(self, now=None):
        super().tick(now)
        p = self.permit
        if p.on and self.working():
            p.used()
        elif p.on and p.now() >= p.until:
            with self.lock:
                self._forbid()
                self._changed()

    def _devices(self, *a):
        self.permit.check()                                      # asked again where the camera is really opened
        return super()._devices(*a)

    def _scan(self, cam):
        if self._half and cam.clock.now() - self._half.get("at", 0.0) > KEEP_S:
            self._half = {}
        return scan(cam, self._half)

    def _job_scan(self, size, camera):
        super()._job_scan(size, camera)
        if self.phase == "review":                               # it is done: the camera is not needed any more
            with self.lock:
                self._forbid()
                self._changed()

    def _job_cameras(self):
        super()._job_cameras()
        if not self.cameras:
            with self.lock:
                self.words = NO_CAMERA
                self._changed()

    def _do_discard(self, v):
        """Throwing the result away deletes the scan and its photo too."""
        super()._do_discard(v)
        import shutil
        shutil.rmtree(self.folder / "scan", ignore_errors=True)
        self.scan, self.have_scan, self.scan_id, self._photo = None, False, "", None

    def packet(self):
        return dict(super().packet(), permit=self.permit.packet())
