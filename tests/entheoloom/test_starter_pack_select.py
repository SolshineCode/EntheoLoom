"""tools/make_starter_pack.py picks clips by provenance: generators and made/owned clips go in, external and
unknown-origin clips stay out unless allow-listed, a cut-out follows its source, the deny list always wins."""
import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

from loopkit import sidecar as sc

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def pack():
    spec = importlib.util.spec_from_file_location("make_starter_pack", ROOT / "tools" / "make_starter_pack.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def clip(clips, slug, program="loopkit.ingest", origin=None, tags=("ingest",), **prov):
    d = clips / slug
    d.mkdir(parents=True)
    (d / f"{slug}.mov").write_bytes(b"v")
    p = dict(program=program, **prov)
    if origin:
        p["origin"] = origin
    data = sc.new_sidecar(video=f"{slug}.mov", width=64, height=48, fps=25, frames=10, beats=4, codec="hap",
                          tags=list(tags), provenance=p)
    sc.save(d / f"{slug}.loop.json", data)
    return d


def chosen(pack, clips, **kw):
    return {c.slug: c for c in pack.select(clips, **kw)}


def test_generators_and_made_or_owned_clips_go_in(pack, tmp_path):
    clips = tmp_path / "clips"
    clip(clips, "metatron-gold-s1-8b", program="loopstudio")
    clip(clips, "show-1-8b", program="loopkit.from_recording")
    clip(clips, "my-film-4b", origin="made")
    clip(clips, "bought-4b", origin="owned", tags=("ingest", "imported"))
    got = chosen(pack, clips, allow=(), deny=())
    assert all(c.include for c in got.values()), got
    assert "origin" in got["bought-4b"].reason and "loopstudio" in got["metatron-gold-s1-8b"].reason


def test_external_and_unknown_clips_stay_out_unless_allow_listed(pack, tmp_path):
    clips = tmp_path / "clips"
    clip(clips, "found-4b", origin="external", tags=("ingest", "imported"))
    clip(clips, "mystery-4b", tags=("ingest", "imported"))
    clip(clips, "veo-1-4b")                                  # unknown origin, CLI ingest
    clip(clips, "veo-2-4b", origin="external")
    got = chosen(pack, clips, allow=("veo-",), deny=())
    assert not got["found-4b"].include and "external" in got["found-4b"].reason
    assert not got["mystery-4b"].include and "unknown" in got["mystery-4b"].reason
    assert got["veo-1-4b"].include and got["veo-2-4b"].include and "allow" in got["veo-1-4b"].reason


def test_the_deny_list_wins_over_everything(pack, tmp_path):
    clips = tmp_path / "clips"
    clip(clips, "test-orb", origin="made")
    clip(clips, "people-dancing-1-4b", program="loopstudio")
    got = chosen(pack, clips, allow=("test-orb",), deny=("test-orb", "people-dancing"))
    assert not got["test-orb"].include and not got["people-dancing-1-4b"].include
    assert "deny" in got["test-orb"].reason


def test_a_cutout_follows_its_source_clip(pack, tmp_path):
    clips = tmp_path / "clips"
    clip(clips, "veo-a-4b")
    clip(clips, "found-4b", origin="external")
    c1 = clip(clips, "veo-a-4b-cutout", program="loopkit.cutout_video", source_name="veo-a-4b.mov")
    data = sc.load(c1 / "veo-a-4b-cutout.loop.json")
    data["provenance"]["cutout"] = {"applied": True, "source_clip": "veo-a-4b"}
    sc.save(c1 / "veo-a-4b-cutout.loop.json", data)
    clip(clips, "found-4b-cutout", program="loopkit.cutout_video", source_name="found-4b.mov")
    clip(clips, "orphan-cutout", program="loopkit.cutout_video", source_name="gone.mov")
    got = chosen(pack, clips, allow=("veo-a-4b",), deny=())
    assert got["veo-a-4b-cutout"].include and "veo-a-4b" in got["veo-a-4b-cutout"].reason
    assert not got["found-4b-cutout"].include and not got["orphan-cutout"].include


def test_folders_without_a_readable_sidecar_are_left_out(pack, tmp_path):
    clips = tmp_path / "clips"
    (clips / "empty").mkdir(parents=True)
    bad = clips / "broken"
    bad.mkdir()
    (bad / "broken.loop.json").write_text("{not json", "utf-8")
    got = chosen(pack, clips, allow=("empty", "broken"), deny=())
    assert not got["empty"].include and not got["broken"].include


def test_the_default_lists_keep_todays_hand_choices(pack):
    assert {"people-dancing", "emanating-light", "test-orb"} <= set(pack.DENY)
    assert any(a.startswith("deer-woman") for a in pack.ALLOW) and "veo-" in pack.ALLOW
    assert not any(a.startswith(("people-dancing", "emanating-light", "test-orb")) for a in pack.ALLOW)


def test_dry_run_prints_the_selection_and_writes_nothing(pack, tmp_path, capsys):
    clips = tmp_path / "lib" / "clips"
    clip(clips, "look-s1-8b", program="loopstudio")
    clip(clips, "found-4b", origin="external")
    out = tmp_path / "out"
    assert pack.main(["--dry-run", "--library", str(tmp_path / "lib"), str(out)]) == 0
    text = capsys.readouterr().out
    assert "look-s1-8b" in text and "found-4b" in text and "1 of 2" in text
    assert not out.exists()


def test_build_zips_only_the_selected_clips(pack, tmp_path):
    clips = tmp_path / "lib" / "clips"
    clip(clips, "look-s1-8b", program="loopstudio")
    clip(clips, "found-4b", origin="external", credit="someone else")
    out = tmp_path / "out"
    assert pack.main(["--library", str(tmp_path / "lib"), str(out)]) == 0
    man = json.loads((out / "starter-pack.json").read_text("utf-8"))
    assert [c["slug"] for c in man["clips"]] == ["look-s1-8b"]
    with zipfile.ZipFile(out / "look-s1-8b.zip") as z:
        assert sorted(z.namelist()) == ["look-s1-8b/look-s1-8b.loop.json", "look-s1-8b/look-s1-8b.mov"]
