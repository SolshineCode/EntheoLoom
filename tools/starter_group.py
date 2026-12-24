"""Builds the further groups of the starter pack: one zip a clip, the sets that belong to them, and the manifest that lists them beside the present clips.

    python tools/starter_group.py --library LIB --old starter-pack.json --out FOLDER

It uploads nothing. LIB holds the finished clips (stage.bake.harvest). The old manifest's `clips` are taken over unchanged, so versions of the program that do
not know groups go on seeing exactly what they see today. Checked for every clip: it is made up (no private mark, no path, no name of a person), it is silent,
it has a thumbnail, tags, tempo, beats, licence and credit. Every zip gets a SHA-256, and SHA256SUMS lists them all."""
import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from entheoloom import starter as st  # noqa: E402
from stage import loopsets as LS  # noqa: E402

# the best of them, not all: (group, title, words, for Lean Mode, scenes, ending of the slugs, how much they may weigh together in MB)
FIGURES = ("blocks-corner-calm", "blocks-front", "jaguar-pixel-corner-facing", "jaguar-stone-corner-facing", "bricks-plain-calm", "bricks-jaguar-pixel-calm-facing", "hands", "hands-hands")
GROUPS = (
    dict(id="depth", title="Depth and figures", words="Moving blocks, a jaguar that pushes out of the wall, two transitions, neon hands. For a normal computer.", lean=False, scenes=FIGURES, end="-hd", most=800),
    dict(id="depth-small", title="Depth and figures, small", words="The same scenes for a small tablet in Lean Mode, some with a layer that follows the music.", lean=True, scenes=FIGURES, end="-small", most=400),
)
PERSONAL = re.compile(r"[A-Za-z]:\\|/(?:home|Users)/|@")


def look(folder):
    """The clip's sidecar; ValueError when something about it may not be published."""
    slug = folder.name
    d = json.loads((folder / f"{slug}.loop.json").read_text(encoding="utf-8"))
    extra = (d.get("provenance") or {}).get("extra") or {}
    path = folder / f"{slug}.credits.json"
    credits = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if extra.get("private") or credits.get("private") or "private" in d.get("tags", []):
        raise ValueError(f"{slug} is marked private")
    for p in folder.glob("*.json"):
        found = PERSONAL.search(p.read_text(encoding="utf-8"))
        if found:
            raise ValueError(f"{slug}: {p.name} holds something personal: {found.group(0)!r}")
    measured = extra.get("flashing")
    if not isinstance(measured, dict) or measured.get("safe") is not True:
        raise ValueError(f"{slug} " + ("flickers: more than three large changes of light in a second" if measured else "was never measured for flashing") + "; it may not go into a pack")
    if not (credits.get("licence") and credits.get("entries") and d.get("beats") and d.get("bpm") and d.get("tags")):
        raise ValueError(f"{slug} lacks its licence, tempo, tags or credit")
    if not (folder / (d.get("thumbnail") or "none")).is_file():
        raise ValueError(f"{slug} has no thumbnail")
    if st.has_sound_track(folder / d["video"]):
        raise ValueError(f"{slug} has a sound track")
    return d


def pack(folder, out):
    """One zip with the clip's folder; the same bytes every time. Gives the manifest's entry."""
    d, path = look(folder), out / f"{folder.name}.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(folder.iterdir()):
            if p.is_file():
                info = zipfile.ZipInfo(f"{folder.name}/{p.name}", (2026, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(info, p.read_bytes())
    data = path.read_bytes()
    return dict(slug=folder.name, file=path.name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), beats=d["beats"], tags=[t for t in d["tags"] if t != "baked"], source="stage.bake")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--library", type=Path, required=True)
    ap.add_argument("--old", type=Path, required=True, help="the manifest that is published now")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    m = json.loads(a.old.read_text(encoding="utf-8"))
    before, groups, sums = json.dumps(m["clips"]), [], []
    sets = LS.listed(a.library)
    for g in GROUPS:
        folders, ids = [], set()
        for scene in g["scenes"]:
            hits = sorted(p for p in (a.library / "clips").glob(f"{scene}-*{g['end']}") if re.fullmatch(re.escape(scene) + r"-\d+" + re.escape(g["end"]), p.name))
            folders += hits
        mine = []
        if g["lean"]:                                                     # a set brings its parts along
            have = {json.loads((p / f"{p.name}.loop.json").read_text("utf-8"))["id"]: p for p in (a.library / "clips").iterdir() if p.name.endswith(g["end"])}
            for d in sets:
                if not d["private"] and any(d["id"].startswith(s + "-") for s in g["scenes"]) and all(x["clip_id"] in have for x in d["layers"]):
                    mine.append(d)
                    folders += [have[x["clip_id"]] for x in d["layers"]]
        clips = []
        for f in dict.fromkeys(folders):
            clips.append(pack(f, a.out))
            print(f"{clips[-1]['slug']:44s} {clips[-1]['bytes'] / 1e6:7.1f} MB", flush=True)
        weight = sum(c["bytes"] for c in clips) / 1e6
        print(f"== {g['title']}: {len(clips)} clips, {weight:.0f} MB of at most {g['most']}")
        if weight > g["most"]:
            raise SystemExit("too heavy: leave something out")
        if clips:
            groups.append(dict(id=g["id"], title=g["title"], words=g["words"], lean=g["lean"], clips=clips, sets=mine))
    m["groups"] = groups
    assert json.dumps(m["clips"]) == before
    path = a.out / "starter-pack.json"
    path.write_text(json.dumps(m, indent=1), encoding="utf-8")
    st.read_manifest(path.resolve().as_uri())
    for p in sorted(a.out.iterdir()):
        if p.name != "SHA256SUMS":
            sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}")
    (a.out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
