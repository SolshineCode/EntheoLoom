"""The viewer's place from a phone photo, inside Stage (the search itself: stage.rig.viewpoint).

1. `hold`: the panel asks for it together with FREEZE, so the picture that is kept here and the one that stays on the wall are the same.
2. A person takes a photo from where people sit. It comes in through POST /api/room/seen; only its pixels are used, and nothing of it is kept.
3. A thread finds the place. It arrives as three ordinary controls (comp/room_vx, room_vy, room_vz) and `room_seen` at 1: saved with the show, and undone like any."""
import threading

import numpy as np


class Seen:
    def __init__(self, room, set_=lambda values: None):
        self.room, self.set_ = room, set_                          # stage.mapping.room.State; how the found place gets to the controls
        self.lock = threading.Lock()
        self.want, self.shown, self.size, self.busy, self.words, self.good = False, None, None, False, "", None

    def hold(self, on=True):
        with self.lock:
            self.want = bool(on)
            self.shown = None
            self.words, self.good = ("Now photograph the whole projection from where people sit." if on else ""), None

    def capture(self, fbo, fw, fh, size):
        """Render thread, after the output was drawn: keeps this very picture."""
        a = np.frombuffer(fbo.read(viewport=(0, 0, fw, fh), components=3, alignment=1), np.uint8).reshape(fh, fw, 3)[::-1].copy()
        with self.lock:
            self.shown, self.size, self.want = a, tuple(size), False

    def add_photo(self, data):
        """Any thread. ValueError when the file cannot be used or there is no picture to compare it with."""
        from ..rig import photos
        with self.lock:
            if self.busy:
                raise ValueError("still busy with the photo before")
            if self.shown is None:
                raise ValueError("press Hold the picture first, then take the photo: it is compared with what is on the wall at that moment")
            shown, size = self.shown, self.size
        img = photos.load(data)
        with self.lock:
            self.busy, self.words, self.good = True, "Looking for the picture in the photo...", None
        threading.Thread(target=self._find, args=(img, shown, size), name="seen-from", daemon=True).start()

    def _find(self, img, shown, size):
        try:
            from ..rig import viewpoint as V
            r = V.find(img, shown, self.room.geometry(size))
            x, y, z = (float(v) for v in r["xyz"])
            self.set_(dict(room_vx=min(max(x, -1.5), 1.5), room_vy=min(max(y, -1.5), 1.5), room_vz=min(max(z, -2.0), 0.9), room_seen=1.0))
            words, good = " ".join(r["words"]), True
        except ImportError:
            words, good = "This needs the package opencv-python, which is not installed.", False
        except ValueError as ex:
            words, good = str(ex), False
        except Exception as ex:                                   # noqa: BLE001  a strange photo must not leave the page waiting
            words, good = f"The photo could not be used ({type(ex).__name__}).", False
        with self.lock:
            self.busy, self.words, self.good = False, words, good

    def api(self):
        with self.lock:
            return dict(measured=bool(self.room.geometry(self.size or (1920, 1080)).measured), held=self.shown is not None, waiting=self.want, busy=self.busy, words=self.words, good=self.good)
