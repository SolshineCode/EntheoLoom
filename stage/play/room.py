"""The room as a scene sees it: the things (stage.mapping.things) and what hides a figure to a part of a pixel (stage.mapping.hiding), as one.

    Rooms().want(sset)      render thread: the newest Room, or None until the first is ready; never waits

    Room    like Things (items, walls, all, output, at, top), but a cloth that hangs on a wall is a thing one can hide behind, label is 255 beside every surface, and `cover` is what
            stage.mapping.hiding.Veil takes. What a person said about a surface ("fairy": behind, front, off) holds for every figure"""
import math

import numpy as np

from ..mapping.hiding import NOWHERE, Covers
from ..mapping.things import Finder


class Room:
    def __init__(self, cover):
        t = cover.things
        self.cover, self.output, self.label, self.dist = cover, cover.output, cover.label, cover.dist
        hiding = set(np.unique(cover.label[cover.dist < 0]).tolist()) if t.all else set()
        self.all = tuple(x._replace(hides=x.n in hiding) for x in t.all)
        self.items = tuple(x for x in self.all if x.hides or x in t.items)
        self.walls = tuple(x for x in self.all if x not in self.items)
        self.things, self.spots = t, {}
        self.order = np.array([-1] + [x.order for x in self.all] + [-1] * (255 - len(self.all)))      # by number; what is not there counts as far behind

    def at(self, x, y):
        i, j = int(math.floor(x)), int(math.floor(y))
        w, h = self.output
        return int(self.label[j, i]) if 0 <= i < w and 0 <= j < h and self.dist[j, i] < 0 and self.label[j, i] != NOWHERE else 0

    def top(self, x, y):
        n = self.at(x, y)
        if n:
            return self.all[n - 1]
        t = self.things.top(x, y)
        return self.all[t.n - 1] if t is not None else None


class Rooms:
    def __init__(self, threaded=True):
        self.things, self.covers, self.now = Finder(threaded), Covers(threaded, also=Room), None

    def want(self, sset):
        t = self.things.want(sset)
        self.covers.want(t, {s["id"]: s["fairy"] for s in sset.surfaces if s.get("fairy")})
        if self.covers.now is not None:                                # `more` is set just before `now`
            self.now = self.covers.more
        return self.now


def find(sset):
    """The same at once."""
    r = Rooms(threaded=False)
    return r.want(sset)
