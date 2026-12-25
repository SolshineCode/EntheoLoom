"""tools/starter_group.py: the further groups of the starter pack from finished clips. Nothing private, personal or with sound may get in, and what is published today
stays as it is."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import starter_group as G  # noqa: E402
from entheoloom import starter as st  # noqa: E402
from stage import loopsets as LS  # noqa: E402
from stage.bake import harvest as H  # noqa: E402


def clip(lib, slug, size=2000, **credits):
    d = lib / "clips" / slug
    d.mkdir(parents=True)
    (d / f"{slug}.mov").write_bytes(b"\0" * size)
    (d / f"{slug}.jpg").write_bytes(b"x")
    (d / f"{slug}.loop.json").write_text(json.dumps(dict(format="psyloop", version=1, id=f"id-{slug}", video=f"{slug}.mov", thumbnail=f"{slug}.jpg", beats=8, bpm=120.0, tags=["baked", "blocks"], provenance=dict(extra=dict(flashing=dict(swings=1, safe=True))))))
    (d / f"{slug}.credits.json").write_text(json.dumps(dict(dict(licence="CC BY-SA 4.0", private=False, entries=[dict(name="EntheoLoom")]), **credits)))
    return d


@pytest.fixture
def made(tmp_path):
    lib = tmp_path / "lib"
    for s in ("blocks-corner-calm-120", "blocks-corner-calm-120-hd", "blocks-corner-calm-120-small", "blocks-corner-calm-base-120-small", "blocks-corner-calm-accent-120-small", "someone-else-120-hd"):
        clip(lib, s)
    LS.write(lib, H.the_set("blocks-corner-calm", dict(base="id-blocks-corner-calm-base-120-small", accent="id-blocks-corner-calm-accent-120-small")))
    old = tmp_path / "old.json"
    now = dict(slug="old-one", file="old-one.zip", bytes=9, sha256="0" * 64)
    old.write_text(json.dumps(dict(format="entheoloom-starter", version=1, licence="CC BY-SA 4.0", clips=[now])))
    return lib, old, tmp_path / "out", now


def run(made):
    lib, old, out, _ = made
    return G.main(["--library", str(lib), "--old", str(old), "--out", str(out)])


def test_two_groups_beside_what_is_there_now(made, tmp_path):
    lib, old, out, now = made
    assert run(made) == 0
    m = st.read_manifest((out / "starter-pack.json").as_uri())
    assert m["clips"] == [now]
    big, small = m["groups"]
    assert [c["slug"] for c in big["clips"]] == ["blocks-corner-calm-120-hd"] and not big["lean"] and big["sets"] == []
    assert {c["slug"] for c in small["clips"]} == {"blocks-corner-calm-120-small", "blocks-corner-calm-base-120-small", "blocks-corner-calm-accent-120-small"} and small["lean"]
    assert [d["id"] for d in small["sets"]] == ["blocks-corner-calm-120"], "the set comes with the clips it is made of"
    for c in big["clips"] + small["clips"]:
        data = (out / c["file"]).read_bytes()
        assert c["bytes"] == len(data) and c["sha256"] == hashlib.sha256(data).hexdigest() and c["beats"] == 8 and c["tags"] == ["blocks"]
    with zipfile.ZipFile(out / "blocks-corner-calm-120-hd.zip") as z:
        assert {n.split("/")[0] for n in z.namelist()} == {"blocks-corner-calm-120-hd"} and len(z.namelist()) == 4
    names = {line.split("  ")[1] for line in (out / "SHA256SUMS").read_text().splitlines()}
    assert names == {p.name for p in out.iterdir()} - {"SHA256SUMS"}


def test_the_same_clips_give_the_same_bytes(made):
    run(made)
    first = (made[2] / "SHA256SUMS").read_text()
    run(made)
    assert (made[2] / "SHA256SUMS").read_text() == first


@pytest.mark.parametrize("change, why", [(dict(private=True), "private"), (dict(licence=""), "licence"), (dict(entries=[]), "credit"),
                                         (dict(entries=[dict(name="C:\\Users\\somebody\\x")]), "personal"), (dict(entries=[dict(name="a@b.example")]), "personal")])
def test_what_may_not_be_published_stops_it(made, change, why):
    p = made[0] / "clips" / "blocks-corner-calm-120-hd" / "blocks-corner-calm-120-hd.credits.json"
    p.write_text(json.dumps(dict(json.loads(p.read_text()), **change)))
    with pytest.raises(ValueError, match=why):
        run(made)


def test_too_heavy_is_refused(made, monkeypatch):
    monkeypatch.setattr(G, "GROUPS", tuple(dict(g, most=0.0001) for g in G.GROUPS))
    with pytest.raises(SystemExit, match="too heavy"):
        run(made)


@pytest.mark.parametrize("measured, why", [(dict(swings=6, safe=False), "flickers"), (None, "never measured")])
def test_a_clip_over_the_limit_or_never_measured_cannot_get_in_unnoticed(made, measured, why):
    p = made[0] / "clips" / "blocks-corner-calm-120-hd" / "blocks-corner-calm-120-hd.loop.json"
    d = json.loads(p.read_text())
    d["provenance"]["extra"] = dict(flashing=measured) if measured else {}
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match=why):
        run(made)


def test_the_bake_marks_a_clip_that_flickers(made):
    folder = made[0] / "clips" / "blocks-corner-calm-120-hd"
    H.mark(folder, dict(swings=6, flashes=0.0, area=0.9, most=14.5, safe=False, whole=0.0))
    d, c = (json.loads((folder / f"blocks-corner-calm-120-hd.{k}.json").read_text()) for k in ("loop", "credits"))
    assert "flickers" in d["tags"] and "6 times" in c["licence_notes"] and d["provenance"]["extra"]["flashing"]["safe"] is False
    with pytest.raises(ValueError, match="flickers"):
        run(made)


def test_a_turning_transition_says_in_its_entry_how_often_a_point_changes(made):
    folder = made[0] / "clips" / "blocks-corner-calm-120-hd"
    H.mark(folder, dict(swings=0, flashes=0.0, area=0.0, most=1.0, safe=True, whole=0.0, changes=dict(black=2, white=2)))
    c = json.loads((folder / "blocks-corner-calm-120-hd.credits.json").read_text())
    assert "more than 2 times" in c["licence_notes"] and "2 over black, 2 over white" in c["licence_notes"]
