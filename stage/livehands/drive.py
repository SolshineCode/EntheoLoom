"""From what the desk wants to what stage.mapping.hands takes ("THE ONE WAY IN", version 1). Nothing else in Live hands knows that module's 25 numbers.

    row     28 numbers of one drawn hand: the pose 17 (15 joints, spread, opposition), its turn 9 (3 x 3, row by row, in the axes of stage.livehands.retarget),
            its place 2 (outwards from the middle and up, half widths of the picture)"""
import math

import numpy as np

from ..mapping import hands as H
from . import retarget as R

OUT = 0.45                                           # hand lengths the wrist stands out of the wall
NEARER = 0.35                                        # and how much further when the hand comes nearer to the camera


def say(row, hold, near=0.0, turned=0.0):
    """(goal, hold, arm, whole) for Hands.live. near: 0..1; turned: the control room_hand_turn."""
    row = np.asarray(row, float)
    turn = row[17:26].reshape(3, 3)
    a = R.arm(turn)
    turn = R.drawn(a)                                # what an arm that comes out of the wall can hold: before the arm looks broken, the hand gives way
    goal = np.r_[row[:16], a.lift, a.lean, 1.0, near, 0.0, 0.0, (a.roll - 0.22) / H.ROLL, 0.0, row[16]]
    arm = (a.pitch - R.ARM[0], a.yaw - R.ARM[1] - math.radians(48.0) * turned, 0.0, 0.0)
    d, b = turn[:, 1], turn[:, 2]                    # the fingers, the back
    pitch = math.asin(min(max(float(d[1]), -1.0), 1.0))
    yaw = math.atan2(-float(d[0]), float(d[2])) if math.hypot(d[0], d[2]) > 1e-4 else 0.0
    f = np.array([-math.sin(yaw), 0.0, math.cos(yaw)])
    s = np.array([-math.cos(yaw), 0.0, -math.sin(yaw)])
    up = math.cos(pitch) * np.array([0.0, 1.0, 0.0]) - math.sin(pitch) * f
    return goal, float(hold), arm, (yaw, pitch, math.atan2(float(b @ s), float(b @ up)), 0.0, float(row[27]), OUT + NEARER * near), float(row[26])


def told(row, hold, n, near=0.0, turned=0.0):
    """What Hands.live(n) answers: `say` with the place on its own side of the picture (0 left, 1 right)."""
    goal, hold, arm, whole, outwards = say(row, hold, near, turned)
    yaw, pitch, roll, _, y, out = whole
    return goal, hold, arm, (yaw, pitch, roll, outwards * (1 if n else -1), y, out)
