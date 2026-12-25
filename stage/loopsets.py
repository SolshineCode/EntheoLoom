"""Sets of loops: two or three clips of the same length that belong together, with how each layer mixes and what it listens to.

A film cannot hear. So a look that reacts is kept in parts (stage.bake.scene): a calm base, the extra light it has when the music is loud, and what stands
before it. All parts were drawn by the same clock, so they lie exactly on each other, and Stage only has to move how much of each is seen. That is the part
that truly listens; the movement in the pictures was made to a made-up beat and follows Stage's tempo.

    <library>/sets/<id>.json     {format: "entheoloom-set", version: 1, id, name, bpm, beats, tags, size: "small" | "full", private?, transition?,
                                  layers: [{role, clip_id, blend, opacity, listens?: {source, floor, gain, attack_ms, release_ms, amount}}]}   bottom layer first

`commands` turns one into ordinary commands for an empty column, `listed` reads them all, `write` stores one. Nothing here touches a file that is there already."""
import json
import re
from pathlib import Path

FORMAT, VERSION, MOST = "entheoloom-set", 1, 3
_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,63}\Z")
KICK = dict(source="low", floor=0.15, gain=1.3, attack_ms=0.0, release_ms=180.0, amount=0.9)


def clean(d):
    """One set, checked. ValueError in words."""
    from .drivers import AUDIO_SOURCES
    from .effects import BLENDS
    if not isinstance(d, dict) or d.get("format") != FORMAT or d.get("version") != VERSION:
        raise ValueError("this is not a set of loops of this version")
    if not isinstance(d.get("id"), str) or not _ID.match(d["id"]):
        raise ValueError("a set's id is small letters, digits and -")
    layers = d.get("layers")
    if not isinstance(layers, list) or not 1 <= len(layers) <= MOST:
        raise ValueError(f"a set has 1 to {MOST} layers")
    num = lambda v, lo, hi, name: float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi else _bad(name)
    out = []
    for x in layers:
        if not isinstance(x, dict) or not isinstance(x.get("clip_id"), str) or not x["clip_id"]:
            raise ValueError("every layer names a clip")
        if x.get("blend") not in BLENDS:
            raise ValueError(f"a set does not know the blend {str(x.get('blend'))[:20]!r}")
        one = dict(role=str(x.get("role", ""))[:24], clip_id=x["clip_id"][:64], blend=x["blend"], opacity=num(x.get("opacity", 1.0), 0, 1, "opacity"))
        if x.get("listens"):
            s = x["listens"]
            if s.get("source") not in AUDIO_SOURCES:
                raise ValueError(f"a set cannot listen to {str(s.get('source'))[:20]!r}")
            one["listens"] = dict(source=s["source"], floor=num(s.get("floor", 0), 0, 0.95, "floor"), gain=num(s.get("gain", 1), 0, 8, "gain"), attack_ms=num(s.get("attack_ms", 0), 0, 2000, "attack_ms"),
                                  release_ms=num(s.get("release_ms", 150), 0, 5000, "release_ms"), amount=num(s.get("amount", 1), -1, 1, "amount"))
        out.append(one)
    return dict(format=FORMAT, version=VERSION, id=d["id"], name=str(d.get("name") or d["id"])[:80], bpm=num(d.get("bpm", 120), 20, 400, "bpm"), beats=num(d.get("beats", 16), 1, 4096, "beats"),
                tags=[str(t)[:24] for t in d.get("tags") or ()][:16], size="small" if d.get("size") == "small" else "full", private=d.get("private") is True, transition=d.get("transition") is True, layers=out)


def _bad(name):
    raise ValueError(f"{name} is out of range")


def folder(library_root):
    return Path(library_root) / "sets"


def write(library_root, d):
    """Stores a new set and gives its id; a name that is taken gets a number."""
    d = clean(d)
    at = folder(library_root)
    at.mkdir(parents=True, exist_ok=True)
    base, n = d["id"], 1
    while True:
        try:
            with open(at / f"{d['id']}.json", "x", encoding="utf-8") as f:
                json.dump(d, f, indent=1)
            return d["id"]
        except FileExistsError:
            n += 1
            d["id"] = f"{base[:58]}-{n}"


def listed(library_root, has=None):
    """Every readable set, by name. has(clip_id): whether that clip is there; a set that misses one says so (`missing`)."""
    out = []
    for p in sorted(folder(library_root).glob("*.json")) if folder(library_root).is_dir() else ():
        try:
            d = clean(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
        if has is not None:
            d["missing"] = sum(not has(x["clip_id"]) for x in d["layers"])
        out.append(d)
    return sorted(out, key=lambda d: d["name"].lower())


def get(library_root, sid):
    if not isinstance(sid, str) or not _ID.match(sid):
        raise ValueError("no such set")
    try:
        return clean(json.loads((folder(library_root) / f"{sid}.json").read_text(encoding="utf-8")))
    except OSError:
        raise ValueError("no such set") from None


def commands(d, layers, column, deck=0, launch=True):
    """Ordinary commands that put a set into `column`, on the layers given (bottom first), each with its mix and what it listens to."""
    if len(layers) < len(d["layers"]):
        raise ValueError(f"this set needs {len(d['layers'])} layers")
    out = []
    for x, l in zip(d["layers"], layers):
        path = f"clip/{deck}/{l}/{column}/opacity"
        out.append(dict(cmd="slot_from_library", deck=deck, layer=l, column=column, clip_id=x["clip_id"]))
        out.append(dict(cmd="layer_set", layer=l, blend=x["blend"]))
        s = x.get("listens")
        out.append(dict(cmd="set", path=path, value=0.0 if s else x["opacity"]))
        if s:
            out.append(dict(cmd="driver_add", path=path, spec=dict(kind="audio", amount=s["amount"] * x["opacity"], source=s["source"], floor=s["floor"], gain=s["gain"], attack_ms=s["attack_ms"], release_ms=s["release_ms"])))
    if launch:
        out += [dict(cmd="launch_cell", deck=deck, layer=l, column=column) for l in layers[:len(d["layers"])]]
    return out


def free_column(comp, layers, deck=0):
    """The first column empty on all those layers, or None."""
    slots = comp.decks[deck].slots
    return next((c for c in range(comp.decks[deck].columns) if all((l, c) not in slots for l in layers)), None)
