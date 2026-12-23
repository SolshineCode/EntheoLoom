"""Live hands without a camera and without a person, for the panel's stand-in server, for tests and for looking at the picture: two made-up hands that open, close, point and join their
fingertips. The desk behind it is the real one."""
import math
import time

import numpy as np

from . import desk, retarget as R
from .forms import form
from .track import Hand

OPEN = np.r_[np.full(15, 0.05), 0.9, 0.0]
FIST = np.r_[np.full(3, 0.7), np.ones(12), 0.5, 0.5]
POINT = np.r_[np.full(3, 0.7), np.full(3, 0.05), np.ones(9), 0.5, 0.5]
PALM = np.diag([-1.0, 1.0, -1.0])                    # fingers up, the palm to the camera


def hand(pose, side="right", turn=PALM, at=(0.3, 0.6), size=0.022):
    """A reading as the tracker would give it, of a hand in a pose (17 numbers). turn: as retarget.Fit.turn. at: the wrist in the picture, 0..1, y down."""
    p = np.r_[np.zeros((1, 3)), R.joints(pose)[0].reshape(20, 3)] * 0.9
    p = p @ np.asarray(turn, float).T * (-1 if side == "left" else 1, 1, 1)
    picture = np.stack([at[0] + p[:, 0] * size * 0.75, at[1] - p[:, 1] * size], 1)
    return Hand(side, p, picture, size, 0.95)


class Hands:
    """A tracker: what the two hands do t seconds after the beginning."""
    bright = 200.0
    STEPS = (OPEN, FIST, OPEN, POINT, form("gyan"), form("prithvi"), OPEN)

    def __init__(self, seconds=1.6):
        self.seconds, self.begin = seconds, None

    def forget(self):
        self.begin = None

    def see(self, bgr, t):
        self.begin = t if self.begin is None else self.begin
        x = (t - self.begin) / self.seconds
        k = min((x % 1.0) * 3, 1.0)
        i = int(x) % len(self.STEPS)
        pose = self.STEPS[i - 1] * (1 - k) + self.STEPS[i] * k if x >= 1 else self.STEPS[0]
        sway = 0.05 * math.sin(1.3 * t)
        return [hand(pose, "right", at=(0.28 + sway, 0.75)), hand(self.STEPS[(i + 2) % len(self.STEPS)], "left", at=(0.72 + sway, 0.78))]


class Camera:
    """Looks like stage.livehands.camera.Camera and opens nothing."""

    def __init__(self, now=time.monotonic):
        self.want, self.state, self.error, self.shared, self.held, self.silent = None, "off", "", False, None, False

    @property
    def on(self):
        return self.want is not None

    def start(self, number):
        self.want, self.state = number, "ready"

    def stop(self, wait=0.0):
        self.want, self.state = None, "off"

    def close(self):
        self.stop()


def make(state_dir, now=time.monotonic, **k):
    """A desk whose camera is made up. `read` is called by `step`, on the caller's thread."""
    d = desk.LiveHands(state_dir, tracker=Hands, camera=Camera(), now=now, **k)
    d._run = lambda: None
    d.pretend = Hands()
    return d


def step(d, dt):
    if d.on:
        d.read(d.pretend, np.full((240, 320, 3), 38, np.uint8), d._now())
    return d.frame(dt)
