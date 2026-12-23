"""What a surface made by a scan remembers: the shape as it was measured, beside the shape as it is now. No GL, no camera.

    "auto": {"scan": "20261222-054900", "found": {"corners": [...], "shape": "quad" | "poly", "mask": [...], "warp"?: {...}}}

The surface itself is an ordinary one and is edited like any other. The difference between what it is and `found` is what a
person changed, so a new scan can offer three things: keep mine, take the new one, or the new one with my changes put on top.
A surface made by hand has no `auto` and is never touched by a scan."""
import copy

from . import warp as W
from . import warp_layers as _more

CHOICES = ("keep", "new", "both")
KEYS = ("corners", "shape", "mask")
TOUCHED = 0.5                  # projector px: less is rounding, not an edit


def shape_of(s):
    """The geometry of a surface, without its looks."""
    out = {k: copy.deepcopy(s[k]) for k in KEYS}
    for k in ("warp", "cut"):
        if s.get(k):
            out[k] = copy.deepcopy(s[k])
    return out


def mark(s, scan):
    """Remember the surface as it is now as what scan `scan` found."""
    s["auto"] = dict(scan=str(scan)[:32], found=shape_of(s))
    return s


def clean(raw, output):
    """`auto` from untrusted JSON; ValueError when it is not one."""
    from . import surfaces as S
    if not isinstance(raw, dict) or not isinstance(raw.get("scan"), str) or not isinstance(raw.get("found"), dict) or "auto" in raw["found"]:
        raise ValueError("'auto' must hold a scan and what it found")
    s = S.clean_surface(dict({k: raw["found"][k] for k in (*KEYS, "warp", "cut") if k in raw["found"]}, id=1), output, strict=True)
    return dict(scan="".join(c for c in raw["scan"] if c.isprintable())[:32], found=shape_of(s))


def _px(s):
    return W.points_px(s) if W.active(s) else None


def edited(s):
    """Has a person changed the shape since the scan? (Looks, name and order do not count.)"""
    f = (s.get("auto") or {}).get("found")
    if f is None:
        return True

    def off(a, b):
        return len(a) != len(b) or any(abs(x - y) > TOUCHED for p, q in zip(a, b) for x, y in zip(p, q))
    if s["shape"] != f["shape"] or off(s["corners"], f["corners"]) or (s["shape"] == "poly" and off(s["mask"], f["mask"])):
        return True
    if (s.get("cut") or {}).get("rings") != (f.get("cut") or {}).get("rings"):
        return True
    a, b = _px(s), _px(f)
    if a is None or b is None:
        return a is not b
    w, v = s["warp"], f["warp"]
    return ((w["cols"], w["rows"], w["curve"]) != (v["cols"], v["rows"], v["curve"]) or off(a, b)
            or any(w.get(k) != v.get(k) for k in _more.EXTRAS))


def put(s, shape):
    """The surface with another shape; looks, name and order stay."""
    out = {k: v for k, v in s.items() if k not in (*KEYS, "warp", "cut", "auto")}
    out.update(copy.deepcopy(shape))
    return out


def merged(s, new, output):
    """What a person changed on `s` since its scan, put on top of a new measurement `new` (a shape). The grid keeps the
    person's number of cells. Returns a shape; ValueError when the changes no longer fit."""
    from . import surfaces as S
    f = s["auto"]["found"]

    def carry(now, was, fresh):
        return [[n[0] + a[0] - b[0], n[1] + a[1] - b[1]] for n, a, b in zip(fresh, now, was)]
    out = dict(shape=s["shape"], corners=carry(s["corners"], f["corners"], new["corners"]), mask=copy.deepcopy(new["mask"]))
    if s["shape"] != f["shape"] or len(s["mask"]) != len(f["mask"]) or len(new["mask"]) != len(f["mask"]):
        # another kind of outline, or other points: the person's outline stays, moved as the corners moved
        dx, dy = (sum(n[k] - b[k] for n, b in zip(new["corners"], f["corners"])) / 4.0 for k in (0, 1))
        out["mask"] = [[x + dx, y + dy] for x, y in s["mask"]]
    elif s["mask"]:
        out["mask"] = carry(s["mask"], f["mask"], new["mask"])
    mine, was, fresh = s.get("warp"), f.get("warp"), new.get("warp")
    if mine or fresh:
        base = mine or fresh
        n = (base["cols"], base["rows"])
        a, b, c = (W.resample(v, *n) if v else dict(W.new(*n), curve=base["curve"]) for v in (mine, was, fresh))
        if not mine:                                            # the person took the grid away: it stays away
            out["warp"] = dict(c, on=False) if was else c
        else:
            pts = [(z[0] + x[0] - y[0], z[1] + x[1] - y[1]) for x, y, z in zip(a["pts"], b["pts"], c["pts"])]
            out["warp"] = dict(c, on=mine["on"], curve=mine["curve"], shape=None, pts=W.Points(pts))
            out["warp"].update({k: copy.deepcopy(mine[k]) for k in ("fine", "pins", "cut", "input") if mine.get(k)})      # a scan makes none of these
    # a free shape a person changed stays theirs; else the new one is taken
    theirs = (s.get("cut") or {}).get("rings") != (f.get("cut") or {}).get("rings")
    if (s if theirs else new).get("cut"):
        out["cut"] = copy.deepcopy((s if theirs else new)["cut"])
    probe = S.clean_surface(dict(out, id=1), output, strict=True)
    return shape_of(probe)
