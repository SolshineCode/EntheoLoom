"""Room scenes as one file (stage/scenes/files.py): what may leave, what never does, and what a stranger's file cannot do."""
import json
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("cv2")
from stage import isf, meshes
from stage import model as md
from stage.scenes import files as F, pack as P

SHADER = """/*{ "ISFVSN": "2", "CREDIT": "%s", "CATEGORIES": ["Generator"], "DESCRIPTION": "%s", "IMPORTED": {"dots": {"PATH": "pics/dots.png"}}, "INPUTS": [{"NAME": "wide", "TYPE": "float", "MIN": 0.2, "MAX": 3.0, "DEFAULT": 1.0}] }*/
void main(){ gl_FragColor = IMG_NORM_PIXEL(dots, isf_FragNormCoord); }"""


def png(colour):
    import cv2
    import numpy as np
    return cv2.imencode(".png", np.full((8, 8, 3), colour, np.uint8))[1].tobytes()


def house(root, credit="Made by us, CC0", what="Dots", colour=40):
    """A computer with a library: one shader with a picture, one 3D model with its record."""
    lib = Path(root) / "lib"
    (lib / "isf" / "pics").mkdir(parents=True)
    (lib / "models").mkdir()
    (lib / "isf" / "Dots.fs").write_text(SHADER % (credit, what), encoding="utf-8")
    (lib / "isf" / "pics" / "dots.png").write_bytes(png(colour))
    (lib / "models" / "ball.glb").write_bytes(b"glTF" + bytes([colour]) * 60)
    (lib / "models" / "ball.json").write_text(json.dumps(dict(title="Ball", license="CC0", source="us")), encoding="utf-8")
    isf.load(lib / "isf")
    return SimpleNamespace(library_root=lib, isf_dir=lib / "isf", models_dir=lib / "models", _get_library=lambda: SimpleNamespace(get=lambda i: None))


@pytest.fixture(autouse=True)
def no_shaders_left():
    yield
    isf.load(Path("no such folder"))


def scene(private=False, model="ball"):
    c = md.Composition.new(2, 1)
    c.apply(dict(cmd="slot_set", deck=0, layer=0, column=0, clip=dict(id="gen:isf_dots", name="Dots", beats=4, frames=1, fps=60)))
    c.apply(dict(cmd="slot_set", deck=0, layer=1, column=0, clip=meshes.clip_dict("model:" + model)))
    c.apply(dict(cmd="set", path="clip/0/0/0/gen/wide", value=2.0))
    layers = [dict(layer=c.layers[i].to_json(), slot=c.slot(0, i, 0).to_json(), proportion=["gen/wide"] if i == 0 else []) for i in (0, 1)]
    return P.clean(dict(P.capture(P.S.SurfaceSet((100, 100)), layers, name="Two things"), private=private))


def test_a_scene_goes_out_and_comes_to_another_computer(tmp_path):
    e, marks = house(tmp_path / "a"), F.Marks(tmp_path / "marks.json")
    files, gone = F.needs(scene(), e)
    assert gone == [] and sorted(f.name for f in files) == ["Dots.fs", "ball.glb", "ball.json", "pics/dots.png"] and all(f.known for f in files)
    out = F.export(scene(), b"\xff\xd8still", files, gone, tmp_path / "x.roomscene", marks)
    assert "Dots.fs: Made by us, CC0" in zipfile.ZipFile(out).read("CREDITS.txt").decode()
    pack, still, got = F.read(out)
    assert still == b"\xff\xd8still" and len(got) == 4
    b = house(tmp_path / "b", colour=200)                                                   # there the same names mean other things
    (tmp_path / "b" / "lib" / "isf" / "Dots.fs").write_text(SHADER % ("someone", "Other dots"), encoding="utf-8")
    new = F.install(pack, got, out, b, "two-things")
    ids = [l["slot"]["clip"]["id"] for l in new["layers"]]
    assert ids == ["gen:isf_dots_two_things", "model:ball-two-things"] or ids[1] == "model:ball-two-things" and ids[0] != "gen:isf_dots", ids
    s = next(s for s in isf.scan(b.isf_dir)[0] if "gen:" + s.name == ids[0])
    assert Path(s.images["dots"]).read_bytes() == png(40) and (b.isf_dir / "pics" / "dots.png").read_bytes() == png(200)      # nobody's own picture was touched
    assert (b.models_dir / "ball.glb").read_bytes()[-1] == 200 and (b.models_dir / "ball-two-things.glb").read_bytes()[-1] == 40


@pytest.mark.parametrize("credit, what", [("private: artwork of a band", "Dots"), ("", "Dots"), ("found on the web", "Dots"), ("CC0", "PRIVATE. Dots")])
def test_a_private_or_unknown_file_never_leaves(tmp_path, credit, what):
    e, marks = house(tmp_path / "a", credit, what), F.Marks(tmp_path / "marks.json")
    files, gone = F.needs(scene(), e)
    assert {f.name for f in files if marks.private(f)} == {"Dots.fs", "pics/dots.png"}
    out = tmp_path / "x.roomscene"
    with pytest.raises(ValueError, match="pics/dots.png"):
        F.export(scene(), None, files, gone, out, marks)
    assert not list(tmp_path.glob("x.*"))


def test_a_private_scene_never_leaves_whatever_is_in_it(tmp_path):
    e, marks = house(tmp_path / "a"), F.Marks(tmp_path / "marks.json")
    with pytest.raises(ValueError, match="is private"):
        F.export(scene(private=True), None, *F.needs(scene(), e), tmp_path / "x.roomscene", marks)
    assert not list(tmp_path.glob("x.*"))


def test_the_mark_follows_the_contents_into_another_scene_and_under_another_name(tmp_path):
    e, marks = house(tmp_path / "a"), F.Marks(tmp_path / "marks.json")
    pic = next(f for f in F.needs(scene(), e)[0] if f.name.endswith("dots.png"))
    marks.say(pic.sha, True)
    (e.isf_dir / "pics" / "harmless.png").write_bytes(Path(pic.path).read_bytes())
    (e.isf_dir / "Dots.fs").write_text((SHADER % ("us, CC0", "Quite new")).replace("dots.png", "harmless.png"), encoding="utf-8")
    again = F.Marks(tmp_path / "marks.json")                                                # after a new start as well
    with pytest.raises(ValueError, match="harmless.png"):
        F.export(scene(), None, *F.needs(scene(), e), tmp_path / "x.roomscene", again)


def test_a_file_that_was_changed_after_somebody_allowed_it_does_not_go(tmp_path):
    e, marks = house(tmp_path / "a", credit=""), F.Marks(tmp_path / "marks.json")
    files, gone = F.needs(scene(), e)
    for f in files:
        marks.say(f.sha, False)
    F.export(scene(), None, files, gone, tmp_path / "ok.roomscene", marks)
    (e.isf_dir / "pics" / "dots.png").write_bytes(png(99))
    with pytest.raises(ValueError, match="dots.png"):
        F.export(scene(), None, files, gone, tmp_path / "x.roomscene", marks)


def tampered(tmp_path, change):
    e, marks = house(tmp_path / "a"), F.Marks(tmp_path / "marks.json")
    good, bad = F.export(scene(), None, *F.needs(scene(), e), tmp_path / "good.roomscene", marks), tmp_path / "bad.roomscene"
    with zipfile.ZipFile(good) as a:
        parts = {i.filename: a.read(i) for i in a.infolist()}
    change(parts)
    with zipfile.ZipFile(bad, "w") as b:
        for k, v in parts.items():
            b.writestr(k, v)
    return bad


def rename(parts, old, new):
    parts["files/" + new] = parts.pop("files/" + old)
    rows = json.loads(parts["files.json"])
    for r in rows:
        if r["kind"] + "/" + r["name"] == old:
            r["name"] = new.split("/", 1)[1]
    parts["files.json"] = json.dumps(rows).encode()


@pytest.mark.parametrize("change", [
    lambda p: rename(p, "shader/pics/dots.png", "shader/../../../evil.png"),
    lambda p: rename(p, "shader/pics/dots.png", "shader/C:/evil.png"),
    lambda p: rename(p, "shader/pics/dots.png", "shader/pics\\..\\evil.png"),
    lambda p: rename(p, "shader/Dots.fs", "shader/Dots.exe"),
    lambda p: rename(p, "model/ball.glb", "model/ball.py"),
    lambda p: p.update({"files/shader/extra.fs": b"x"}),
    lambda p: p.pop("files/model/ball.glb"),
    lambda p: p.update({"scene.json": b"{}"}),
    lambda p: p.update({"scene.json": b"no json"}),
    lambda p: p.update({"files.json": b'[7]'}),
])
def test_a_stranger_cannot_write_beside_the_library(tmp_path, change):
    with pytest.raises(ValueError) as x:
        F.read(tampered(tmp_path, change))
    assert "scene" in str(x.value)
    assert not list(tmp_path.rglob("evil*"))


def test_a_file_that_is_not_what_the_list_says_is_not_installed(tmp_path):
    def other(p):
        p["files/model/ball.glb"] = b"X" * len(p["files/model/ball.glb"])
    bad = tampered(tmp_path, other)
    pack, _, files = F.read(bad)
    b = house(tmp_path / "b")
    (b.models_dir / "ball.glb").unlink()
    with pytest.raises(ValueError, match="damaged"):
        F.install(pack, files, bad, b, "s")
    assert not (b.models_dir / "ball.glb").exists() and not list(Path(b.library_root).rglob("*.tmp"))


def test_something_that_is_no_archive_is_said_to_be_none(tmp_path):
    f = tmp_path / "x.roomscene"
    f.write_bytes(b"hello")
    with pytest.raises(ValueError, match="no room scene"):
        F.read(f)
