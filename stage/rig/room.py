"""What the rig's tools talk to, real or simulated.

Display:  size (w, h), refresh (Hz), name
          fade(picture, seconds) -> (start, end)     cross-fade from what is shown now; returns when it is done
          hold(seconds)                              keep showing
          measure(seconds) -> dict(fps, worst_ms, late)     the real frame rate of the projector window
          native() -> (w, h)                         the display's own resolution
          alive() -> bool        close()             black, then gone
Camera:   size (w, h), name
          read() -> Frame(t, img)                    the next picture; t is the clock when it arrived
          lock() -> dict(setting -> words)           hold exposure, gain, white balance and focus still
          exposure(step) -> bool                     one step brighter (+1) or darker (-1); False when it cannot
          close()
Clock:    now(), sleep(seconds)

A picture is uint8, (h, w) grey or (h, w, 3) RGB, rows from the top. Positions are continuous: pixel i covers i .. i + 1.
"""
import time
from typing import NamedTuple

import numpy as np


class Stop(Exception):
    """The session must end or wait, with words for the person. `kind`: time, asked, camera, display, disk, hot, moving,
    relit (the room's light is another one now: begin the measurement again), unusable, done."""

    def __init__(self, kind, words):
        super().__init__(words)
        self.kind = kind


class Frame(NamedTuple):
    t: float
    img: np.ndarray


class Clock:
    def now(self):
        return time.perf_counter()                               # monotonic() moves in steps of 15 ms on Windows

    def sleep(self, s):
        time.sleep(max(0.0, s))


def grey(img):
    """float32 brightness of a picture."""
    if img.ndim == 2:
        return img.astype(np.float32)
    return img.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
