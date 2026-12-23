"""The camera of Live hands. One camera is opened once in a program, so this one is shared:

    a camera source in the grid plays it      its pictures are used, nothing is opened (stage.sources.camera calls claim, offer, free)
    nobody has it                             it is opened here, on a thread of its own
    a camera source wants it later            it is given up at once and its pictures come from there

The wall scan and Live hands keep out of each other's way in the engine: neither starts while the other has a camera. A picture is handed on and forgotten: `on_picture(bgr, t)`."""
import math
import threading
import time

SIZE, FPS = (640, 480), 30     # the networks look at a few hundred pixels: a larger picture only comes later
BACKOFF = (0.5, 1.0, 2.0, 5.0)
STALL = 2.0                    # seconds without a picture: open it again
AWAY = 1.5                     # seconds without a picture from the source that plays it


def names(run=None):
    """[(number, name), ...] of the cameras Windows offers, a connected phone among them. Opens none."""
    try:
        from ..rig.devices import camera_names
        return list(enumerate(camera_names(run)))
    except Exception:          # noqa: BLE001  no ffmpeg, or it lists nothing: by number then
        return [(i, f"Camera {i}") for i in range(4)]


class Camera:
    def __init__(self, on_picture, opener=None, now=time.monotonic, names=names):
        self.on_picture, self._opener, self._now, self._names = on_picture, opener, now, names
        self._cond = threading.Condition()
        self.want, self.name = None, None                            # the number of the camera that is wanted, or None: off
        self._users = {}                                             # camera sources that have it, or are opening it: owner -> number or name
        self._thread, self._held = None, None                        # the number this one has open
        self.state, self.error, self.last = "off", "", -math.inf
        self.shared, self.pictures = False, 0
        self._over = False

    # ---------------------------------------------------------------- any thread
    def start(self, number):
        with self._cond:
            self.want, self.name, self.state, self.error, self.last = int(number), None, "opening", "", -math.inf
            self.shared = False
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="stage-hands-camera", daemon=True)
                self._thread.start()
            self._cond.notify_all()

    def stop(self, wait=0.0):
        """Off. wait: seconds to wait until the camera is free again."""
        with self._cond:
            self.want, self.state, self.error, self.shared = None, "off", "", False
            self._cond.notify_all()
            if wait:
                self._cond.wait_for(lambda: self._held is None, wait)

    def close(self):
        self._over = True
        self.stop()

    @property
    def on(self):
        return self.want is not None

    @property
    def held(self):
        """The number of the camera that is open here, or None."""
        return self._held

    @property
    def silent(self):
        """A camera source has the camera, but no picture has come from it for a while."""
        return self.want is not None and self.shared and self._held is None and self._now() - self.last > AWAY

    def _is(self, ident):
        """Is that the wanted camera? A source may name it by its number or by the name Windows gives it."""
        return self.want is not None and (ident == self.name if isinstance(ident, str) else ident == self.want)

    def _look_up(self):
        """The wanted camera's name, asked for only when a source goes by one. It takes a moment: never on the render thread, never while the lock is held."""
        want = self.want
        if want is not None and self.name is None:
            name = dict(self._names()).get(want, "")
            if self.want == want:
                self.name = name

    # ---------------------------------------------------------------- a camera source's own thread
    def claim(self, owner, ident, wait=3.0):
        """A camera source is about to open a camera: it is given up here first."""
        if isinstance(ident, str):
            self._look_up()
        same = self._is(ident)
        with self._cond:
            self._users[owner] = ident
            self._cond.notify_all()
            if same:
                self._cond.wait_for(lambda: self._held is None, wait)

    def offer(self, owner, bgr):
        """A picture from a camera source."""
        ident = self._users.get(owner)
        if isinstance(ident, str) and self.name is None:
            self._look_up()
        if not self._is(ident):
            return
        self.shared, self.state, self.error = True, "ready", ""
        self._give(bgr)

    def free(self, owner):
        with self._cond:
            self._users.pop(owner, None)
            self._cond.notify_all()

    # ---------------------------------------------------------------- this one's thread
    def _give(self, bgr):
        self.last = t = self._now()
        self.pictures += 1
        try:
            self.on_picture(bgr, t)
        except Exception:      # noqa: BLE001  whoever looks at it must not stop the camera
            pass

    def _taken(self):
        return any(self._is(i) for i in list(self._users.values()))

    def _run(self):
        tries = 0
        while not self._over:
            if any(isinstance(i, str) for i in list(self._users.values())):
                self._look_up()
            with self._cond:
                self._cond.wait_for(lambda: self._over or (self.want is not None and not self._taken()), 1.0)
                number = self.want
                if self._over or number is None or self._taken():
                    continue
                if self.name is None and any(isinstance(i, str) for i in self._users.values()):
                    continue                                          # a source goes by a name: first it must be known whether that is this camera
                self._held = number                                   # said before it is opened: who asks now waits for it
            cap = None
            try:
                opener = self._opener
                if opener is None:
                    from ..sources.camera import cv2_opener as opener
                cap = opener(number, SIZE, FPS)
                got = time.monotonic()
                while not self._over and self.want == number and not self._taken():
                    ok, bgr = cap.read()
                    if ok and bgr is not None and getattr(bgr, "ndim", 0) == 3 and self.want == number:
                        got, tries = time.monotonic(), 0
                        self.shared, self.state, self.error = False, "ready", ""
                        self._give(bgr[:, :, :3])
                    elif time.monotonic() - got > STALL:
                        raise RuntimeError("the camera stopped sending pictures")
                    else:
                        time.sleep(0.005)
            except ImportError:
                self._say("Live hands needs the package opencv-python")
            except Exception as ex:   # noqa: BLE001  in use, unplugged, a driver's own error
                self._say(str(ex)[:200] or type(ex).__name__)
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:  # noqa: BLE001
                        pass
                with self._cond:
                    self._held = None
                    self._cond.notify_all()
                    if self.error and self.want == number:
                        self._cond.wait_for(lambda: self._over or self.want != number or self._taken(), BACKOFF[min(tries, len(BACKOFF) - 1)])
                        tries += 1

    def _say(self, words):
        with self._cond:
            if self.want is not None:
                self.state, self.error = "failed", words
