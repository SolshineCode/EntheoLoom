"""loopkit.library: slugs, where files live, reserving a slug, and scanning a library folder."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import library as lib  # noqa: E402
from loopkit import sidecar as sc  # noqa: E402


def test_slugify():
    assert lib.slugify("Kaleido Beads #42!") == "kaleido-beads-42"
    assert lib.slugify("  ") == "untitled"
    assert lib.slugify("Ünï") == "n"
    assert len(lib.slugify("a" * 200)) <= 48
    assert lib.slugify("../../etc") == "etc"


@pytest.mark.parametrize("name", ["con", "nul", "aux", "com1", "lpt3", "prn"])
def test_slugify_avoids_windows_reserved(name):
    s = lib.slugify(name)
    assert s != name
    lib.check_slug(s)


@pytest.mark.parametrize("bad", ["", "A b", "../x", "x/y", "x" * 80, "con", "nul", "com1", "lpt9", "-x", "x-", "a--b", "Beads"])
def test_check_slug_rejects(bad):
    with pytest.raises(ValueError):
        lib.check_slug(bad)


def test_clip_paths_layout(tmp_path):
    p = lib.clip_paths(tmp_path, "beads", ext=".mov")
    assert p.dir == tmp_path / "clips" / "beads"
    assert p.video == p.dir / "beads.mov" and p.video_name == "beads.mov"
    assert p.sidecar == p.dir / "beads.loop.json"
    assert p.thumbnail == p.dir / "beads.jpg" and p.thumbnail_name == "beads.jpg"
    assert p.rel_video == "clips/beads/beads.mov" and p.rel_thumbnail == "clips/beads/beads.jpg"
    assert lib.clip_paths(tmp_path, "b", ext=".mp4").rel_video == "clips/b/b.mp4"


def test_clip_paths_rejects_bad_slug(tmp_path):
    for bad in ["", "A b", "../x", "x/y", "x" * 80, "con"]:
        with pytest.raises(ValueError):
            lib.clip_paths(tmp_path, bad)


def test_unique_slug_reserves_the_folder(tmp_path):
    s = lib.unique_slug(tmp_path, "Beads")
    assert s == "beads" and (tmp_path / "clips" / "beads").is_dir()
    assert lib.unique_slug(tmp_path, "Beads") == "beads-2"
    assert lib.unique_slug(tmp_path, "Beads") == "beads-3"


def test_unique_slug_survives_a_race(tmp_path, monkeypatch):
    """Another program creates the folder between our check and our mkdir."""
    real = Path.mkdir
    state = {"n": 0}

    def racing(self, *a, **k):
        if self.name == "beads" and state["n"] == 0:
            state["n"] += 1
            real(self, *a, **{**k, "exist_ok": True})  # the rival wins
            raise FileExistsError(str(self))
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "mkdir", racing)
    assert lib.unique_slug(tmp_path, "beads") == "beads-2"


def test_unique_slug_respects_length(tmp_path):
    long = "a" * 60
    s = lib.unique_slug(tmp_path, long)
    s2 = lib.unique_slug(tmp_path, long)
    assert s2 != s and len(s2) <= 48 and s2.endswith("-2")


def make_clip(root, slug, ext=".mov", codec="hap", **over):
    p = lib.clip_paths(root, slug, ext)
    p.dir.mkdir(parents=True, exist_ok=True)
    p.video.write_bytes(b"x")
    d = sc.new_sidecar(video=p.video_name, width=64, height=36, fps=30, frames=120, beats=8, codec=codec)
    d.update(over)
    sc.save(p.sidecar, d)
    return p


def test_scan_yields_valid_sidecars_with_relative_paths(tmp_path):
    make_clip(tmp_path, "a")
    make_clip(tmp_path, "b", tags=["neon"], thumbnail="b.jpg")
    (tmp_path / "clips" / "b" / "b.jpg").write_bytes(b"j")
    res = lib.scan(tmp_path)
    assert [c.slug for c in res.clips] == ["a", "b"]
    assert res.errors == [] and res.warnings == []
    assert res.clips[1].data["tags"] == ["neon"]
    assert res.clips[0].rel_sidecar == "clips/a/a.loop.json" and res.clips[0].rel_video == "clips/a/a.mov"
    assert res.clips[1].rel_thumbnail == "clips/b/b.jpg" and res.clips[0].rel_thumbnail is None


def test_scan_mp4_clip(tmp_path):
    make_clip(tmp_path, "h", ".mp4", "h264_intra")
    assert [c.slug for c in lib.scan(tmp_path).clips] == ["h"]


def test_scan_collects_errors_without_raising(tmp_path):
    make_clip(tmp_path, "good")
    bad = tmp_path / "clips" / "bad"
    bad.mkdir(parents=True)
    (bad / "bad.loop.json").write_text("{nope", encoding="utf-8")
    res = lib.scan(tmp_path)
    assert [c.slug for c in res.clips] == ["good"]
    assert len(res.errors) == 1 and res.errors[0][0] == "clips/bad/bad.loop.json"


def test_scan_survives_pathological_json(tmp_path):
    make_clip(tmp_path, "good")
    bad = tmp_path / "clips" / "bad"
    bad.mkdir(parents=True)
    (bad / "bad.loop.json").write_bytes(b"[" * 200000)
    res = lib.scan(tmp_path)
    assert [c.slug for c in res.clips] == ["good"] and len(res.errors) == 1


def test_scan_flags_missing_video(tmp_path):
    p = make_clip(tmp_path, "gone")
    p.video.unlink()
    res = lib.scan(tmp_path)
    assert res.clips == [] and "gone.mov" in res.errors[0][1]


def test_scan_video_stem_must_equal_slug(tmp_path):
    p = make_clip(tmp_path, "a")
    (p.dir / "other.mov").write_bytes(b"x")
    d = sc.load(p.sidecar)
    d["video"] = "other.mov"
    sc.save(p.sidecar, d)
    res = lib.scan(tmp_path)
    assert res.clips == [] and "slug" in res.errors[0][1]


def test_scan_reports_bad_folder_names(tmp_path):
    make_clip(tmp_path, "good")
    (tmp_path / "clips" / "Bad Name").mkdir()
    bad = ["clips/Bad Name"]
    try:
        (tmp_path / "clips" / "con").mkdir()
        bad.append("clips/con")
    except OSError:                          # Windows before 11 makes no folder of that name, so there is none to report
        pass
    res = lib.scan(tmp_path)
    assert [c.slug for c in res.clips] == ["good"]
    assert sorted(e[0] for e in res.errors) == bad


def test_scan_reports_orphan_videos(tmp_path):
    make_clip(tmp_path, "good")
    o = tmp_path / "clips" / "orph"
    o.mkdir()
    (o / "orph.mov").write_bytes(b"x")
    (tmp_path / "clips" / "empty").mkdir()
    res = lib.scan(tmp_path)
    assert [e[0] for e in res.errors] == ["clips/orph/orph.mov"] and "sidecar" in res.errors[0][1]


def test_scan_ignores_partial_files(tmp_path):
    make_clip(tmp_path, "a")
    (tmp_path / "clips" / "a" / "a.123.partial.mov").write_bytes(b"x")
    res = lib.scan(tmp_path)
    assert res.errors == [] and len(res.clips) == 1


def test_case_duplicates_helper():
    assert lib.case_duplicates(["a", "B", "b", "C"]) == {"B", "b"}
    assert lib.case_duplicates(["a", "b"]) == set()


def test_scan_excludes_case_duplicates(tmp_path, monkeypatch):
    make_clip(tmp_path, "good")
    monkeypatch.setattr(lib, "case_duplicates", lambda names: {"good"})
    res = lib.scan(tmp_path)
    assert res.clips == [] and "duplicate" in res.errors[0][1]


def test_scan_warns_for_missing_thumbnail_and_control_maps(tmp_path):
    make_clip(tmp_path, "a", thumbnail="a.jpg", control_maps={"energy": "energy.json"})
    res = lib.scan(tmp_path)
    assert len(res.clips) == 1 and res.errors == []
    assert sorted(w[0] for w in res.warnings) == ["clips/a/a.jpg", "clips/a/energy.json"]


def test_scan_clip_with_depth_control_map_is_clean(tmp_path):
    p = make_clip(tmp_path, "a", control_maps={"depth": "a.depth.mov"})
    (p.dir / "a.depth.mov").write_bytes(b"x")
    res = lib.scan(tmp_path)
    assert [c.slug for c in res.clips] == ["a"] and res.errors == [] and res.warnings == []
    assert lib.control_map_paths(res.clips[0]) == {"depth": "clips/a/a.depth.mov"}


def test_control_map_video_is_not_an_orphan_or_a_clip(tmp_path):
    p = make_clip(tmp_path, "a", control_maps={"depth": "a.depth.mov"})
    (p.dir / "a.depth.mov").write_bytes(b"x")
    (p.dir / "a.depth.77.partial.mov").write_bytes(b"x")
    res = lib.scan(tmp_path)
    assert len(res.clips) == 1 and res.errors == []


def test_scan_warns_when_a_control_map_names_the_clip_itself(tmp_path):
    make_clip(tmp_path, "a", control_maps={"depth": "a.mov", "x": "a.loop.json"})
    res = lib.scan(tmp_path)
    assert len(res.clips) == 1
    assert sorted(w[0] for w in res.warnings) == ["clips/a/a.loop.json", "clips/a/a.mov"]
    assert all("own" in w[1] for w in res.warnings)
    assert lib.control_map_paths(res.clips[0]) == {}


def _make_dir_link(link: Path, target: Path) -> bool:
    try:
        os.symlink(target, link, target_is_directory=True)
        return True
    except (OSError, NotImplementedError):
        pass
    if os.name == "nt":
        r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
        return r.returncode == 0
    return False


def test_scan_does_not_follow_links_out_of_the_library(tmp_path):
    lib_root = tmp_path / "lib"
    outside = tmp_path / "outside"
    make_clip(outside, "evil")
    make_clip(lib_root, "good")
    link = lib_root / "clips" / "evil"
    if not _make_dir_link(link, outside / "clips" / "evil"):
        pytest.skip("cannot create a symlink or junction here")
    res = lib.scan(lib_root)
    assert [c.slug for c in res.clips] == ["good"]
    assert any(e[0] == "clips/evil" and "outside" in e[1] for e in res.errors)


def test_scan_empty_or_missing_root(tmp_path):
    assert lib.scan(tmp_path).clips == []
    r = lib.scan(tmp_path / "nope")
    assert r.clips == [] and r.errors == [] and r.warnings == []
