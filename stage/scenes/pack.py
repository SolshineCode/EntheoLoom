"""A room scene as data, and how it fits a room. Pure functions; needs numpy and OpenCV (stage.mapping.things).

    pack = capture(sset, layers, room, tempo, name)         what is on the wall now, by role
    fit(pack, sset, main=None) -> Fit(surfaces, main, says)  the same surfaces with other pictures on them, and in plain words what was decided

A pack never holds a place: no corners, cuts, masks, grids or measurements, and nothing that belongs to a material of a room (role, inset, border, extra light, feather).

    {"format": "stage-room-scene", "version": 1, "name": ..., "private": true, "tempo": 104.0 | null,
     "main": {"kind": "cloth", "frame": [x, y, w, h], "seen": [x, y, w, h], "safe": [x, y, w, h], "wide": 0.6, "style": {...}},
     "parts": {"wall": [style, ...], "leaf": [...]},
     "layers": [{"layer": {...}, "slot": {...}, "proportion": ["gen/wide"]}],        from the bottom up, as a show file keeps them, without uids
     "room": {"room_on": {...}, ...}}                                                  the Room look and the fairies underneath

frame: the part of the program picture that belongs to the main surface; beside it other surfaces may have theirs. seen: what of it was seen, 0..1, y down; safe: what of it has to be seen anywhere. wide: how much wider than high a square of the picture was on the wall (picture units, so 16:9 on a 16:9 wall is 1.78).
proportion: controls of a layer that say how wide its drawing is; they are multiplied by how far the picture had to be stretched here. With one of them the picture may take any shape."""
import copy
import math
from typing import NamedTuple

import numpy as np

from ..mapping import surfaces as S
from ..mapping import things as T

FORMAT, VERSION = "stage-room-scene", 1
FLAT, THINGS = ("wall", "cloth", "ceiling"), ("leaf", "plant", "pot", "ledge", "thing")
STYLE = ("content", "color", "opacity", "brightness", "glow", "look", "fairy")            # of a surface, besides its source
SAFE = 0.92                        # share of what was seen that has to be seen again: a little may be lost at the edges
LIKES = 4.0                        # a surface of the kind the scene was made for counts as so much larger
MOST = 32                          # styles of one kind
WORD = dict(wall="wall", cloth="cloth", ceiling="ceiling", leaf="leaf", plant="plant", pot="pot", ledge="table", thing="object")
MANY = dict(leaf="leaves", ceiling="ceilings", thing="objects")


class Fit(NamedTuple):
    surfaces: list
    main: object                   # the id of the main surface, None when there is no surface
    says: list                     # plain sentences
    stretch: float                 # 1: the picture has its own proportions; 1.5: half as wide again as it should be


class Seen(NamedTuple):
    thing: object                  # stage.mapping.things.Thing
    area: float                    # share of the output that is really seen of it
    window: tuple                  # u0, v0, u1, v1: that part of the surface's own square, y down
    full: float = 1.0              # how much of this window is really seen: less where an edge is slanted or something stands before it


def look_at(sset, th=None):
    """{surface id: Seen}, what lies in front of a surface taken away. th: the Things of this mapping, when somebody has them already; finding them takes seconds in a scanned room."""
    from ..mapping import cutout as K
    th = T.find(sset) if th is None else th
    (W, H), out = th.output, {}
    k = max(1, round(max(W, H) / 480))
    ys, xs = np.mgrid[k // 2:H:k, k // 2:W:k]
    small = xs.shape[1], xs.shape[0]
    free = th.dist[ys, xs] > 0
    for t in th.all:
        s = sset.get(t.id)
        if s is None:
            continue
        if t.hides:
            on = (th.label[ys, xs] == t.n) & ~free
        else:
            on = (np.asarray(K.raster(dict(rings=[[tuple(p) for p in r] for r in t.rings]), (small[0] * k, small[1] * k), small))[::-1] > 127) & free
        if on.sum() < 4:                                               # hidden, or no more than a splinter
            out[t.id] = Seen(t, 0.0, (0.0, 0.0, 1.0, 1.0))
            continue
        p = np.stack([xs[on] + 0.5, ys[on] + 0.5, np.ones(int(on.sum()))])
        q = np.asarray(sset.local_matrix(s), float) @ p
        q = np.clip(q[:2] / np.where(np.abs(q[2]) < 1e-9, 1e-9, q[2]), 0.0, 1.0)
        (u0, v0), (u1, v1) = np.percentile(q, 1.0, axis=1), np.percentile(q, 99.0, axis=1)      # a loose thread does not count
        win = float(u0), float(v0), float(max(u1, u0 + 0.02)), float(max(v1, v0 + 0.02))
        g = max(2, min(24, int(math.sqrt(on.sum() / 6))))                # a grid that this many points can fill
        cell = [np.clip(((q[i] - win[i]) / (win[i + 2] - win[i]) * g).astype(int), 0, g - 1) for i in (0, 1)]
        out[t.id] = Seen(t, float(on.sum()) * k * k / (W * H), win, float(len(np.unique(cell[0] * g + cell[1]))) / (g * g))
    return out


def _px(s):
    """How wide and high a surface is, px."""
    a = S.edge_lengths(s["corners"])
    return max((a[0] + a[2]) / 2, 1.0), max((a[1] + a[3]) / 2, 1.0)


def _shows(s):
    return s["enabled"] and s["opacity"] > 0 and s["content"] == "main"


def style_of(s):
    out = {k: copy.deepcopy(s[k]) for k in STYLE if k in s}
    out["source"] = dict(mode=s["source"]["mode"], rect=list(s["source"]["rect"])) if s["source"].get("rect") else dict(mode=s["source"]["mode"])
    return out


def capture(sset, layers=(), room=None, tempo=None, name="Room scene", private=True, seen=None):
    """layers: [{"layer": json, "slot": json}] from the bottom up."""
    seen = seen if seen is not None else look_at(sset) if sset.surfaces else {}
    on = [s for s in sset.surfaces if s["id"] in seen]
    shows = [s for s in on if _shows(s)]
    main = max(shows, key=lambda s: seen[s["id"]].area, default=None)
    out = dict(format=FORMAT, version=VERSION, name=S._name(name), private=bool(private), tempo=tempo, main=None, parts={}, room=copy.deepcopy(room or {}), layers=[])
    for l in layers:
        layer, slot = copy.deepcopy(l["layer"]), copy.deepcopy(l["slot"])
        layer.pop("uid", None)
        slot.pop("uid", None)
        out["layers"].append(dict(layer=layer, slot=slot, proportion=list(l.get("proportion", ()))))
    if main is not None:
        w, (u0, v0, u1, v1) = _px(main), seen[main["id"]].window
        if main["source"]["mode"] in ("full", "rect"):
            x, y, rw, rh = main["source"]["rect"] if main["source"]["mode"] == "rect" else (0.0, 0.0, 1.0, 1.0)
            frame = (x, y, rw, rh)
            box, unit = (x + u0 * rw, y + v0 * rh, x + u1 * rw, y + v1 * rh), (w[0] / rw, w[1] / rh)
        else:                                                          # one picture over several surfaces
            frame = (0.0, 0.0, 1.0, 1.0)
            M = np.asarray(sset.source_matrix(main), float)
            back = np.linalg.inv(np.asarray(sset.local_matrix(main), float))
            c = back @ np.array([[u0, u1, u1, u0], [v0, v0, v1, v1], [1.0] * 4])
            q = M @ (c / c[2])
            q = np.clip(q[:2] / q[2], 0.0, 1.0)
            box, mid = (*q.min(1), *q.max(1)), c[:2].mean(1) / c[2].mean()
            at = lambda x, y: (lambda v: v[:2] / v[2])(M @ np.array([x, y, 1.0]))
            unit = (1.0 / max(np.hypot(*(at(mid[0] + 1, mid[1]) - at(*mid))), 1e-9), 1.0 / max(np.hypot(*(at(mid[0], mid[1] + 1) - at(*mid))), 1e-9))
        cx, cy, bw, bh = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, max(box[2] - box[0], 0.04) * SAFE, max(box[3] - box[1], 0.04) * SAFE
        out["main"] = dict(kind=seen[main["id"]].thing.kind, frame=[round(float(v), 4) for v in frame], seen=[round(float(v), 4) for v in (box[0], box[1], box[2] - box[0], box[3] - box[1])], safe=[round(float(v), 4) for v in (cx - bw / 2, cy - bh / 2, bw, bh)], wide=round(float(unit[0] / unit[1]), 4), style=style_of(main))
    for s in sorted(on, key=lambda s: -seen[s["id"]].area):
        kept = out["parts"].setdefault(seen[s["id"]].thing.kind, [])
        st = style_of(s) if s["enabled"] else dict(style_of(s), content="black")
        if s is not main and st not in kept and len(kept) < MOST:
            kept.append(st)
    out["parts"] = {k: v for k, v in out["parts"].items() if v}
    return out


def _num(v, lo, hi, what):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"room scene: {what} must be a number")
    return min(max(float(v), lo), hi)


def _box(raw):
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError("room scene: what must be seen has to be four numbers")
    x, y = (_num(v, 0.0, 0.96, "what must be seen") for v in raw[:2])
    w, h = (_num(v, 0.04, 1.0, "what must be seen") for v in raw[2:])
    return [x, y, min(w, 1 - x), min(h, 1 - y)]


def _clean_style(raw):
    if not isinstance(raw, dict):
        raise ValueError("room scene: a style must be an object")
    probe = dict(id=1, name="x", corners=[[0, 0], [100, 0], [100, 100], [0, 100]], source=raw.get("source") if isinstance(raw.get("source"), dict) else {}, **{k: raw[k] for k in STYLE if k in raw})
    return style_of(S.clean_surface(probe, (200, 200)))


def clean(raw):
    """A pack from a file, made safe; ValueError in plain words when it is none. What an older or newer program wrote beside it is dropped."""
    if not isinstance(raw, dict) or raw.get("format") != FORMAT:
        raise ValueError("this is no room scene")
    if isinstance(raw.get("version"), int) and raw["version"] > VERSION:
        raise ValueError("this room scene was made with a newer Stage")
    out = dict(format=FORMAT, version=VERSION, name=S._name(raw.get("name") or "Room scene"), private=raw.get("private") is not False, tempo=None, main=None, parts={}, layers=[], room={})
    if raw.get("tempo") is not None:
        out["tempo"] = _num(raw["tempo"], 20.0, 500.0, "tempo")
    m = raw.get("main")
    if m is not None:
        if not isinstance(m, dict):
            raise ValueError("room scene: the main picture must be an object")
        safe = _box(m.get("safe"))
        out["main"] = dict(kind=m.get("kind") if m.get("kind") in T.KINDS else "wall", frame=_box(m["frame"]) if m.get("frame") is not None else [0.0, 0.0, 1.0, 1.0], seen=_box(m["seen"]) if m.get("seen") is not None else safe, safe=safe, wide=_num(m.get("wide", 1.78), 0.05, 20.0, "the proportions"),
                           style=_clean_style(m.get("style")))
    for k, v in (raw.get("parts") if isinstance(raw.get("parts"), dict) else {}).items():
        if k in T.KINDS and isinstance(v, list) and v:
            out["parts"][k] = [_clean_style(s) for s in v[:MOST]]
    from .. import model as md
    for l in (raw.get("layers") if isinstance(raw.get("layers"), list) else [])[:md.MAX_LAYERS]:
        if not isinstance(l, dict) or not isinstance(l.get("slot"), dict):
            raise ValueError("room scene: a layer holds no clip")
        layer, slot = md.Layer.from_json(l.get("layer"), "Scene").to_json(), md.ClipSlot.from_json(l["slot"]).to_json()
        layer.pop("uid")
        slot.pop("uid")
        pro = [p for p in (l.get("proportion") if isinstance(l.get("proportion"), list) else []) if isinstance(p, str) and p.startswith("gen/") and p[4:].isidentifier()][:4]
        out["layers"].append(dict(layer=layer, slot=slot, proportion=pro))
    bank = md.Composition.new(1, 1).bank
    mine = {k: v for k, v in (raw.get("room") if isinstance(raw.get("room"), dict) else {}).items() if k in bank.params and k.startswith(ROOM)}
    bank.load_json(mine)
    out["room"] = {k: v for k, v in bank.to_json().items() if k in mine}
    return out


ROOM = ("room_", "fairy_")


# ---- onto a room

def _span(want, x, y, best):
    """(px for one picture width, px for one picture height) within (least, most) each, with want = the first / the second if that can be. best: the second, if there is a choice."""
    lo, hi = max(y[0], x[0] / want), min(y[1], x[1] / want)
    if lo <= hi:
        py = min(max(best, lo), hi)
        return want * py, py
    return (x[0], y[1]) if x[0] / want > y[1] else (x[1], y[0])


def _place(pack, s, seen):
    """(the part of the picture that this surface gets, how far it is stretched, whether all that must be seen is seen)."""
    m, (W, H), (u0, v0, u1, v1) = pack["main"], _px(s), seen.window
    (x, y, w, h), (fx, fy, fw, fh) = m["safe"], m["frame"]
    least = W / fw, H / fh                                             # px for one picture width and height: a surface never shows more than its frame
    most = max((u1 - u0) * W / w, least[0]), max((v1 - v0) * H / h, least[1])      # larger than that, something that must be seen would be lost
    best = (u1 - u0) * W / m["seen"][2], (v1 - v0) * H / m["seen"][3]  # as much of it is seen as where it was made
    if any(l["proportion"] for l in pack["layers"]):                   # the drawing makes up for it
        px, py = (min(max(b, lo), hi) for b, lo, hi in zip(best, least, most))
    else:
        px, py = _span(m["wide"], (least[0], most[0]), (least[1], most[1]), min(best[1], best[0] / m["wide"]))
    rw, rh = min(W / px, fw), min(H / py, fh)
    rx = min(max(x + w / 2 - (u0 + u1) / 2 * rw, fx), fx + fw - rw)    # its middle comes to the middle of what is seen
    ry = min(max(y + h / 2 - (v0 + v1) / 2 * rh, fy), fy + fh - rh)
    whole = rx + u0 * rw <= x + 0.01 and rx + u1 * rw >= x + w - 0.01 and ry + v0 * rh <= y + 0.01 and ry + v1 * rh >= y + h - 0.01
    return [round(v, 5) for v in (rx, ry, rw, rh)], (px / py) / m["wide"], whole


def _word(k, n=1):
    return WORD[k] if n == 1 else MANY.get(k, WORD[k] + "s")


def _style_for(pack, kind, n):
    """(style, the kind it was made for) for the n-th surface of a kind that is not the main one."""
    group = FLAT if kind in FLAT else THINGS
    for k in (kind, *(k for k in group if k != kind), *(k for k in T.KINDS if k not in group)):
        if pack["parts"].get(k):
            return pack["parts"][k][n % len(pack["parts"][k])], k
    return None, None


def fit(pack, sset, main=None, seen=None):
    """seen: what look_at(sset) gave, when it is known already. main: the id of a surface that shall be the main one; else the largest that is seen, one of the kind the scene was made for first."""
    out, says = copy.deepcopy(sset.surfaces), []
    if not out:
        return Fit([], None, ["Nothing is mapped yet: the scene plays as one plain picture."], 1.0)
    seen = look_at(sset) if seen is None else seen
    m, able = pack["main"], [s for s in out if s["id"] in seen and s["enabled"] and seen[s["id"]].area > 0]
    if main is not None and all(s["id"] != main for s in out):
        raise ValueError("that surface is not there any more")
    head = next((s for s in out if s["id"] == main), None) if main is not None else max(able, key=lambda s: seen[s["id"]].area * (LIKES if m and seen[s["id"]].thing.kind == m["kind"] else 1.0), default=None)
    stretch, count, borrowed, dark = 1.0, {}, {}, []
    for s in sorted(out, key=lambda s: -(seen[s["id"]].area if s["id"] in seen else 0)):
        if s["id"] not in seen:
            continue
        kind = seen[s["id"]].thing.kind
        if s is head and m is not None:
            style = copy.deepcopy(m["style"])
            rect, stretch, whole = _place(pack, s, seen[s["id"]])
            style["source"] = dict(mode="rect", rect=rect)
            s["enabled"] = True
            says.append(f'"{s["name"]}" shows the main picture: {max(round(100 * seen[s["id"]].area), 1)} % of what the projector lights.')
            if kind != m["kind"] and any(seen[t["id"]].thing.kind == m["kind"] for t in able):
                says.append(f"It was made for a {_word(m['kind'])}, but this {_word(kind)} is much larger." if main is None else f"It was made for a {_word(m['kind'])}.")
            if not whole:
                says.append("Not all of the main picture is seen here.")
            if seen[s["id"]].full < 0.94:
                says.append(f"Its edges are slanted, or something stands before it: about {round(100 * (1 - seen[s['id']].full))} % of the main picture is cut off or covered.")
            if not 0.87 < stretch < 1.15 and not any(l["proportion"] for l in pack["layers"]):
                says.append(f"The picture is {'wider' if stretch > 1 else 'higher'} than it was made, by {round(100 * (max(stretch, 1 / stretch) - 1))} %.")
        else:
            n = count.get(kind, 0)
            count[kind] = n + 1
            style, of = _style_for(pack, kind, n)
            if style is None:
                style = dict(content="black", source=dict(mode="full"))
                dark.append(s["name"])
            elif of != kind:
                borrowed.setdefault(kind, of)
        for k in STYLE:
            s.pop(k, None) if k in S.EXTRAS else None
        s.update(copy.deepcopy({k: v for k, v in style.items() if k != "source"}), source=dict(style["source"]))
        s["source"].setdefault("rect", [0.0, 0.0, 1.0, 1.0])
    if m is None and pack["parts"]:
        says.append("The scene has no main picture; every surface shows its part.")
    for of in dict.fromkeys(borrowed.values()):
        new = [_word(k, 2) for k, o in borrowed.items() if o == of]
        says.append(f"The scene knows no {' or '.join(filter(None, (', '.join(new[:-1]), new[-1])))}: they get what the {_word(of, 2)} had.")
    if dark:
        says.append("Dark, because the scene has nothing for them: " + ", ".join(dark[:4]) + (f" and {len(dark) - 4} more" if len(dark) > 4 else "") + ".")
    here = {v.thing.kind for v in seen.values()}
    gone = [k for k in pack["parts"] if k not in here]
    if gone:
        says.append("Not in this room: " + ", ".join(_word(k, 2) for k in gone) + ".")
    return Fit([S.clean_surface(s, sset.output, strict=True) for s in out], head["id"] if head is not None else None, says, stretch)


def is_gone(slot):
    """A generator from a shader file that this computer has not got."""
    return getattr(slot, "_gen_gone", None) is not None


def md_check(comp):
    """The kept grid as this program reads it; ValueError when it cannot be used."""
    from .. import model as md
    return md.Composition.from_json(comp).to_json()
