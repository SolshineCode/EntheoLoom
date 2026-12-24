"""Scans from several places of the webcam, the projector not touched: what each one added, whether another is worth it, and whether they belong together at all.

    relation(a, b)             "still" | "moved" | "unknown", px: did the projector keep its place between two scans? By the room's own marks (stage.rig.picture)
    Together                   which scans surely belong together, from such answers
    report(views, before)      in numbers and words: surface seen, seen twice, how sure the depth is, and where to put the webcam next

Why `relation` is needed: `views.compare` cannot tell. On real scans it called pairs 0.99 alike whose projector had moved by 13 and 18 px, and the measured room fits a projector
turned by 30 px nearly as well as one that stood still (0.95 photo px in place of 0.74). And why "unknown" is common: from places 25 degrees apart the same marks look too
different to be found again. Then only going back proves it: the webcam near its first place once more, and the projector where it was (`Together.closed`)."""
MOVED = 3.0                    # projector px: more than the measurement's own error between two scans
WIDE = 15.0                    # degrees between the webcam's places: less gives little depth
NEW = 0.03                     # share of the picture: a place that adds less surface than this adds none worth the time
DEPTH = 0.05                   # distances sure to this share are good enough
MOST = 4                       # places: more was never of use


def relation(a, b, rough=False):
    from . import picture as P
    f = P.compare(a, b, rough)
    if f.turn is None:
        return "unknown", None
    if f.still:
        return "still", 0.0
    d = P.moved(f.turn, a["size"])["typical"]
    return ("moved" if d > (MOVED if not rough else P.EXACT) else "still"), d


class Together:
    """names, oldest first; each has a group: scans of one group surely belong together."""
    def __init__(self):
        self.names, self.group, self.apart = [], {}, set()

    def add(self, name, found):
        """found: {older name: relation}."""
        self.names.append(name)
        self.group[name] = max(self.group.values(), default=0) + 1
        for o, r in found.items():
            if o in self.group and r == "still":
                self._join(o, name)
        for o, r in found.items():
            if o in self.group and r == "moved" and self.group[o] != self.group[name]:
                self.apart.add(frozenset((self.group[o], self.group[name])))

    def _join(self, a, b):
        g, h = self.group[a], self.group[b]
        self.group = {n: g if k == h else k for n, k in self.group.items()}
        self.apart = {p for p in (frozenset(g if k == h else k for k in q) for q in self.apart) if len(p) == 2}

    def closed(self, found):
        """Now, after the last scan, the room was looked at once more. Where the projector is as at one of the scans, it was so for all scans since."""
        still = [i for i, n in enumerate(self.names) if found.get(n) == "still"]
        if still:
            for n in self.names[still[0] + 1:]:
                if frozenset((self.group[self.names[still[0]]], self.group[n])) not in self.apart:
                    self._join(self.names[still[0]], n)
        return bool(still)

    def forget(self, keep):
        self.names = [n for n in self.names if n in keep]
        self.group = {n: g for n, g in self.group.items() if n in keep}

    def of(self, name):
        """How each other scan stands to this one: {name: "still" | "moved" | "unknown"}."""
        g = self.group.get(name)
        return {n: "still" if g is not None and k == g else "moved" if frozenset((k, g)) in self.apart else "unknown" for n, k in self.group.items() if n != name}


def _depth(views):
    """(share by which distances may be off, degrees between the places, x of the webcams beside the projector) or (None, degrees or None, why not)."""
    from . import roomfit as RF
    try:
        r = RF.solve(views)
    except RF.TooLittle as ex:
        return None, None, str(ex)
    low, high = r["range"].get("projector", (0.0, float("inf")))
    return (high - low) / 2 / r["projector"].focal, float(r["apart"]), [float(c.at[0]) for c in r["cameras"]]


def unseen(views, cell=16):
    """What no view has seen: dict(mask [rows, cols] of cells, share, at: (x, y) projector px of the middle of the largest part or None, hint: what to do about it, from where the
    webcam of the newest view stands)."""
    import cv2
    import numpy as np

    from . import views as V
    n = sum(V.seen(v, cell).astype(int) for v in views)
    gone = cv2.morphologyEx((n == 0).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    out = dict(mask=gone, share=round(float(gone.mean()), 4), at=None, hint="")
    k, lab, stats, _ = cv2.connectedComponentsWithStats(gone.astype(np.uint8), connectivity=8)
    if k < 2 or stats[1:, 4].max() < 0.004 * gone.size:
        return out
    big = 1 + int(stats[1:, 4].argmax())
    j, i = np.nonzero(lab == big)
    m = int(np.argmin((i - i.mean()) ** 2 + (j - j.mean()) ** 2))          # a place inside it, whatever its shape
    at = np.array([(i[m] + 0.5) * cell, (j[m] + 0.5) * cell])
    out["at"] = tuple(round(float(v)) for v in at)
    there, photo = V.cells(views[0], cell)
    a, b = np.nonzero(there)
    if len(a) < 40:
        return out
    pr = np.stack([(b + 0.5) * cell, (a + 0.5) * cell], 1)
    near = np.argsort(((pr - at) ** 2).sum(1))[:400]                       # what lies round about it says where it would be in the photo
    H, _ = cv2.findHomography(pr[near], photo[a, b][near], cv2.RANSAC, 8.0)
    if H is None:
        return out
    q = H @ [*at, 1.0]
    if q[2] * (H @ [*pr[near[0]], 1.0])[2] <= 0:
        return out
    x, y = q[:2] / q[2]
    h, w = views[0]["ok"].shape
    sides = [s for s, far in (("left", -x / w), ("right", x / w - 1), ("up", -y / h), ("down", y / h - 1)) if far > -0.02]
    out["hint"] = f"Turn the webcam {' and '.join(sides)} (as you face the wall): the largest part that is missing lies outside its view." if sides else (
        "The largest part that is missing is hidden behind something, or too dark: look at it from another side.")
    return out


def unseen_picture(view, gone, size, strong=60):
    """The room as the projector sees it, RGB, with what no scan has seen in red stripes."""
    import cv2
    import numpy as np

    from .silhouettes import picture_of
    pic = picture_of(view, size)
    pic = np.full((size[1], size[0], 3), 40, np.uint8) if pic is None else pic.copy()
    m = cv2.resize(gone.astype(np.uint8), tuple(size), interpolation=cv2.INTER_NEAREST) > 0
    y, x = np.indices(m.shape)
    pic[m] = pic[m] // 3 + np.array([90, 10, 8], np.uint8)
    pic[m & ((x + y) // 14 % 2 == 0)] = (255, strong, 40)
    return pic


def report(views, before=None):
    """views: newest first, all belonging together. before: the report without the newest. dict(places, seen, added, twice, depth, apart, worth, next, words)."""
    from . import views as V
    c, n = V.coverage(views), len(views)
    old = V.coverage(views[1:])["share"] if n > 1 else 0.0
    out = dict(places=n, seen=round(c["share"], 3), added=round(c["share"] - old, 3), twice=round(c["twice"], 3), depth=None, apart=None, worth=True, next="", words="")
    say = [f"Place {n}: {c['share']:.0%} of the picture is seen now" + (f", {out['added']:.0%} of it only from here" if n > 1 else "") + "."]
    side, trouble = None, None
    if n > 1:
        depth, apart, more = _depth(views)
        if apart is None:
            trouble = more
            say.append(f"The depth could not be measured: {more}")
        else:
            out.update(depth=None if depth == float("inf") else round(depth, 3), apart=round(apart, 1))
            say.append(f"The places lie {apart:.0f} degrees apart. " + (f"Distances are sure to about {max(depth, 0.01):.0%}." if out["depth"] is not None else "How sure the distances are cannot be said."))
            side = "right" if sum(more) < 0 else "left"                # x grows to the right, seen from the projector: go where the webcam was least
    missing = c["missing"][:2]
    good = out["depth"] is not None and out["depth"] <= DEPTH and out["apart"] >= WIDE
    better = before is None or before.get("depth") is None or out["depth"] is None or out["depth"] < 0.8 * before["depth"]
    if n >= MOST:
        out["worth"] = False
    elif n > 1 and trouble is None:
        out["worth"] = not (out["added"] < NEW and (good or not better))
    if not out["worth"]:
        say.append("Another place is no longer worth it: put the room together.")
    else:
        gone = f" Not seen yet: {' and '.join(p for p, _ in missing)}." if missing else ""
        out["next"] = (f"Now move the laptop{' to the ' + side if side else ' to one side'}, by about a quarter of the distance to the wall, and turn it so that it sees the whole picture again. "
                       f"Do not touch the projector or what it stands on.{gone}")
        say.append(out["next"])
    out["words"] = " ".join(say)
    return out
