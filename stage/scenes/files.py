"""The files of a room scene: which it needs, whether they may leave this computer, and a scene as one file to give away.

    needs(pack, engine)          [File]: loops, 3D models, shaders with their pictures. Worker thread: reads the disk
    export(pack, still, files, out, marks)   the ONE place where a scene leaves the program. Refuses while the scene or one file of it is private
    read(path)                   (pack, still, {name in the archive: File}) of an archive somebody gave you: nothing is written yet
    install(pack, files, zip, engine)        puts its files into the library, under names of their own where a name is taken; gives the pack that asks for them by these names
    Marks                        what a person said about files, by their contents: a private picture stays private under any name, in any scene

Private is what nobody has said anything else about: a scene when it is saved, and a file without a known licence. Only a person lifts a mark (stage.scenes.desk asks who it is).
An archive (.roomscene) is a zip: scene.json, still.jpg, files.json, files/<kind>/<name>. Read with care: sizes, counts, names, checksums; nothing in it is run. A shader goes through stage.isf like any other."""
import copy
import hashlib
import json
import re
import threading
import zipfile
from pathlib import Path
from typing import NamedTuple

from . import pack as P

SUFFIX, FOLDER = ".roomscene", "room scenes"      # FOLDER: where installed files lie in the library and in its isf folder
MOST_FILES, MOST_BYTES, MOST_TEXT = 120, 1024 ** 3, 4 * 1024 * 1024
KINDS = dict(loop=(".mp4", ".mov", ".webm", ".mkv", ".avi", ".json", ".jpg", ".jpeg", ".png", ".webp", ".gif"), model=(".glb", ".json"), shader=(".fs", ".vs", ".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff"))
_NAME = re.compile(r"[^\\/:*?\"<>|\x00-\x1f]{1,120}")
_FREE = re.compile(r"\b(CC0|CC[ -]BY[A-Z -]*|MIT|public domain|BSD|Apache)\b", re.I)      # a licence that lets a file be passed on, written into a shader's credit line


class File(NamedTuple):
    kind: str                  # loop, model or shader
    what: str                  # the clip, model or shader it belongs to: how the scene asks for it
    name: str                  # its place below files/<kind>/
    path: Path                 # where it lies here; None for a file in an archive
    size: int
    sha: str
    credit: str                # who made it and under which licence, "" when nobody knows
    known: bool                # its licence is written down


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def _said(d):
    """(credit line, whether the licence is known, whether the file itself says it is private) from a sidecar."""
    d = d if isinstance(d, dict) else {}
    get = lambda *ks: next((" ".join(str(d[k]).split())[:300] for k in ks if isinstance(d.get(k), str) and d[k].strip()), "")
    licence, who = get("licence", "license"), get("credit", "source", "author", "title")
    private = d.get("private") is True or "private" in licence.lower()
    return ". ".join(x for x in (who, licence) if x), bool(licence) and not private, private


def _json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).stat().st_size < MOST_TEXT else {}
    except (OSError, ValueError, RecursionError):
        return {}


def ids_of(pack):
    """What the clips of a scene ask for: {("loop", id), ("model", name), ("shader", name)}."""
    from .. import effects as _fx
    from .. import meshes
    out = set()

    def one(i):
        if not isinstance(i, str) or not i:
            return
        if meshes.model_name(i) is not None:
            out.add(("model", meshes.model_name(i)))
        elif i.startswith("gen:"):
            if _fx.is_isf(i[4:]):
                out.add(("shader", i[4:]))
        elif ":" not in i:
            out.add(("loop", i))
    for l in pack["layers"]:
        s = l["slot"]
        one((s.get("clip") or {}).get("id"))
        one((s.get("skin") or {}).get("id"))                             # a loop on a model
        for x in (*(s.get("scene") or ()), *(s.get("morph") or ())):     # models that share its place, or that it turns into
            one(x)
        for f in (s.get("figures") or {}).get("figures", ()):
            if f.get("model"):
                one(meshes.PREFIX + f["model"])
        for e in (*(s.get("effects") or ()), *(l["layer"].get("effects") or ())):
            if isinstance(e, dict) and _fx.is_isf(e.get("type")):
                out.add(("shader", e["type"]))
    return out


def needs(pack, engine):
    """([File], [what is not on this computer])."""
    from .. import isf, meshes
    out, gone = [], []

    def add(kind, what, name, path, credit, known):
        out.append(File(kind, what, name, Path(path), Path(path).stat().st_size, digest(path), credit, known))
    shaders = {s.name: s for s in isf.scan(engine.isf_dir)[0]} if any(k == "shader" for k, _ in ids_of(pack)) else {}
    for kind, what in sorted(ids_of(pack)):
        try:
            if kind == "loop":
                rec = engine._get_library().get(what)
                if rec is None or rec.missing:
                    raise OSError
                side = rec.video.with_name(rec.slug + ".loop.json")
                d = _json(side)
                credit, known, _ = _said(dict(d.get("provenance") if isinstance(d.get("provenance"), dict) else {}, **{k: d[k] for k in ("licence", "license", "private") if k in d}))
                for p in dict.fromkeys(x for x in (rec.video, side, rec.thumbnail) if x is not None and Path(x).is_file()):
                    add(kind, what, Path(p).name, p, credit, known)
            elif kind == "model":
                p = meshes.path_of(engine.models_dir, meshes.PREFIX + what)
                side = p.with_suffix(".json")
                credit, known, _ = _said(_json(side))
                for x in (p, side) if side.is_file() else (p,):
                    add(kind, what, x.name, x, credit, known)
            else:
                s = shaders[what]
                root, credit = Path(engine.isf_dir).resolve(), " ".join(s.credit.split())[:300]
                known = bool(_FREE.search(credit)) and "private" not in (credit + " " + s.what).lower()
                for x in dict.fromkeys(Path(p) for p in (s.path, Path(s.path).with_suffix(".vs"), *s.images.values()) if Path(p).is_file()):
                    add(kind, what, x.resolve().relative_to(root).as_posix(), x, credit, known)
        except (OSError, KeyError, AttributeError, ValueError):
            gone.append(what)
    return out, gone


class Marks:
    """{checksum: private or not}, as a person said. Any thread."""

    def __init__(self, path):
        self.path, self.lock = Path(path), threading.Lock()
        d = _json(self.path)
        self.said = {k: v for k, v in d.items() if isinstance(k, str) and isinstance(v, bool)} if isinstance(d, dict) else {}

    def private(self, f):
        return self.said.get(f.sha, not f.known)

    def say(self, sha, private):
        with self.lock:
            self.said[sha] = bool(private)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps(self.said, indent=0), encoding="utf-8")
            tmp.replace(self.path)


def refusal(pack, files, gone, marks):
    """Why this scene may not leave, in plain words; "" when it may."""
    if pack["private"]:
        return f'"{pack["name"]}" is private: nothing of it leaves this computer. Whoever may share it lifts the mark first.'
    held = sorted({f.name for f in files if marks.private(f)})
    if held:
        return "These files are private, or nobody knows whether they may be passed on: " + ", ".join(held[:6]) + (f" and {len(held) - 6} more" if len(held) > 6 else "") + "."
    if gone:
        return "Not on this computer, so the scene would be incomplete: " + ", ".join(gone[:6]) + "."
    if len(files) > MOST_FILES or sum(f.size for f in files) > MOST_BYTES:
        return f"That is too much for one file: at most {MOST_FILES} files and {MOST_BYTES // 1024 ** 3} GB."
    return ""


def export(pack, still, files, gone, out, marks):
    """Writes the archive `out`. ValueError, and nothing written, when it may not leave. Every checksum is taken once more: a file that was changed after somebody said it may go does not go."""
    now = [f._replace(sha=digest(f.path), size=f.path.stat().st_size) for f in files]
    no = refusal(pack, now, gone, marks)
    if no:
        raise ValueError(no)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
            z.writestr("scene.json", json.dumps(pack, indent=1))
            z.writestr("files.json", json.dumps([dict(kind=f.kind, what=f.what, name=f.name, size=f.size, sha=f.sha, credit=f.credit, known=f.known) for f in now], indent=1))
            z.writestr("CREDITS.txt", "\n".join([pack["name"], ""] + sorted({f"{f.name}: {f.credit or 'no credit is written down'}" for f in now})) + "\n")
            if still:
                z.writestr("still.jpg", still)
            for f in now:
                z.write(f.path, f"files/{f.kind}/{f.name}")
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    return out


def _safe(kind, name):
    parts = name.split("/") if isinstance(name, str) else []
    if kind not in KINDS or not 1 <= len(parts) <= (4 if kind == "shader" else 1) or not all(_NAME.fullmatch(p) and p not in (".", "..") and p == p.strip(" .") for p in parts) or Path(parts[-1]).suffix.lower() not in KINDS[kind]:
        raise ValueError("this file holds something that does not belong into a room scene")
    return "/".join(parts)


def read(path):
    """(pack, still or None, [File] with no path). ValueError in plain words. Nothing is written and nothing is run."""
    try:
        with zipfile.ZipFile(path) as z:
            infos = {i.filename: i for i in z.infolist()}
            if len(infos) > MOST_FILES + 8 or len(infos) != len(z.infolist()) or sum(i.file_size for i in infos.values()) > MOST_BYTES:
                raise ValueError("this room scene is too large")
            small = lambda n: json.loads(z.read(n).decode("utf-8")) if n in infos and infos[n].file_size < MOST_TEXT else None
            pack, rows = P.clean(small("scene.json")), small("files.json")
            out = []
            for f in rows if isinstance(rows, list) else ():
                if not isinstance(f, dict) or not isinstance(f.get("what"), str) or not isinstance(f.get("sha"), str):
                    raise ValueError("the list of files in this room scene is damaged")
                name = _safe(f.get("kind"), f.get("name"))
                i = infos.get(f"files/{f['kind']}/{name}")
                if i is None or i.file_size != f.get("size"):
                    raise ValueError(f"{name[:60]} is missing in this room scene")
                out.append(File(f["kind"], f["what"][:200], name, None, i.file_size, f["sha"], str(f.get("credit") or "")[:300], f.get("known") is True))
            if {n for n in infos if n.startswith("files/") and not n.endswith("/")} - {f"files/{f.kind}/{f.name}" for f in out}:
                raise ValueError("this room scene holds files that its list does not name")
            still = z.read("still.jpg") if "still.jpg" in infos and infos["still.jpg"].file_size < MOST_TEXT else None
            return pack, still, out
    except (zipfile.BadZipFile, UnicodeDecodeError, OSError, RuntimeError, NotImplementedError, zipfile.LargeZipFile, RecursionError):
        raise ValueError("this is no room scene, or the file is damaged") from None
    except json.JSONDecodeError:
        raise ValueError("this room scene is damaged") from None


def _put(z, f, to):
    """One file out of the archive to its place, only if it is what the list says."""
    to.parent.mkdir(parents=True, exist_ok=True)
    tmp, h, n = to.with_name(to.name + ".tmp"), hashlib.sha256(), 0
    try:
        with z.open(f"files/{f.kind}/{f.name}") as src, open(tmp, "wb") as dst:
            for part in iter(lambda: src.read(1 << 20), b""):
                n += len(part)
                if n > f.size:
                    break
                h.update(part)
                dst.write(part)
        if n != f.size or h.hexdigest() != f.sha:
            raise ValueError(f"{f.name[:60]} is damaged")
        tmp.replace(to)
    finally:
        tmp.unlink(missing_ok=True)


def install(pack, files, archive, engine, sid):
    """The pack, asking for its files as they are called here. sid: the scene's id here, for the names of its folders. Worker thread."""
    from .. import isf, meshes
    lib, names, by = Path(engine.library_root), {}, {}
    for f in files:
        by.setdefault((f.kind, f.what), []).append(f)
    there = {s.name: s for s in isf.scan(engine.isf_dir)[0]}
    with zipfile.ZipFile(archive) as z:
        for (kind, what), some in by.items():
            if kind == "loop":
                if engine._get_library().get(what) is None:              # its id is in its own sidecar: the same loop is the same loop
                    for f in some:
                        _put(z, f, lib / FOLDER / sid / f.name)
            elif kind == "model":
                name = what
                if meshes.model_name(meshes.PREFIX + name) != name:
                    raise ValueError("a 3D model in this room scene has a name that cannot be used")
                have, glb = Path(engine.models_dir) / (name + ".glb"), next((f for f in some if f.name.lower().endswith(".glb")), None)
                if glb is None:
                    continue
                if have.exists() and digest(have) != glb.sha:
                    name = f"{name[:40]}-{sid}"[:60]
                names[meshes.PREFIX + what] = meshes.PREFIX + name
                if not (Path(engine.models_dir) / (name + ".glb")).exists():
                    for f in some:
                        _put(z, f, Path(engine.models_dir) / (name + Path(f.name).suffix.lower()))
            else:
                main = next((f for f in some if f.name.lower().endswith(".fs")), None)
                if main is None or what in there and digest(there[what].path) == main.sha:
                    continue
                stem = Path(main.name).stem + (f" {sid}" if what in there else "")
                for f in some:
                    own = f.name.lower().endswith((".fs", ".vs")) and Path(f.name).stem == Path(main.name).stem
                    _put(z, f, Path(engine.isf_dir) / FOLDER / sid / (Path(f.name).with_name(stem + Path(f.name).suffix) if own else Path(f.name)))
                new = next((s.name for s in isf.scan(engine.isf_dir)[0] if Path(s.path).stem == stem and sid in Path(s.path).parts), None)
                if new is not None:
                    names["gen:" + what], names[what] = "gen:" + new, new
    if not names:
        return pack

    def swap(v):
        if isinstance(v, dict):
            return {k: swap(x) for k, x in v.items()}
        if isinstance(v, list):
            return [swap(x) for x in v]
        return names.get(v, v) if isinstance(v, str) else v
    out = copy.deepcopy(pack)
    for l in out["layers"]:
        for k in ("clip", "skin", "scene", "morph", "effects"):
            if k in l["slot"]:
                l["slot"][k] = swap(l["slot"][k])
        l["layer"]["effects"] = swap(l["layer"].get("effects") or [])
        for f in (l["slot"].get("figures") or {}).get("figures", ()):
            if meshes.PREFIX + str(f.get("model")) in names:
                f["model"] = names[meshes.PREFIX + f["model"]][len(meshes.PREFIX):]
    return P.clean(out)
