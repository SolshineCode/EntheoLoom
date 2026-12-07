"""studio.export: batch export of look variations into the loop library through loopkit.

Pure helpers first, then tiny real exports (real ffmpeg HAP encoder, hidden GL context) into a temp library, and one
end-to-end export of a full 8-beat loop validated by loopkit's library scanner. GL / encoder tests skip when either
is missing.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import library, sidecar  # noqa: E402
from loopkit.encode import find_ffmpeg  # noqa: E402
from studio import VERSION  # noqa: E402
from studio import export as ex  # noqa: E402
from studio import looks as lk  # noqa: E402

TINY = dict(size=(64, 36), fps=8, bpm=120, beats=4)          # 16 frames


# ---------------------------------------------------------------- pure

def test_parse_size_and_lists():
    assert ex.parse_size("1280x720") == (1280, 720)
    assert ex.parse_size("64X36") == (64, 36)
    for bad in ("1280", "0x720", "axb", "1281x720x3"):
        with pytest.raises(ValueError):
            ex.parse_size(bad)
    assert ex.parse_ints("1,2, 3") == [1, 2, 3]
    assert ex.parse_names("neon,gold") == ["neon", "gold"]
    with pytest.raises(ValueError):
        ex.parse_ints("1,x")


def test_slug_is_a_valid_library_slug():
    look = lk.load("flower_of_life")
    s = ex.slug_for(look, "deep_sea", 12, 16)
    assert library.check_slug(s) == s and len(s) <= library.MAX_SLUG
    assert "flower-of-life" in s and "deep-sea" in s and "s12" in s and s.endswith("16b")


def test_variation_key_is_stable_and_sensitive():
    look = lk.load("ring_tunnel")
    base = dict(look=look, values=look.variation(1), seed=1, palette="neon", beats=8, bpm=120, fps=30,
                size=(1280, 720), codec="hap", supersample=2)
    k = ex.variation_key(**base)
    assert k == ex.variation_key(**base) and len(k) == 64
    for change in (dict(seed=2), dict(palette="gold"), dict(beats=16), dict(size=(640, 360)), dict(codec="hap_q"),
                   dict(values=dict(base["values"], beads=7.0))):
        assert ex.variation_key(**dict(base, **change)) != k


def test_bad_requests_are_refused_before_anything_is_written(tmp_path):
    with pytest.raises(ValueError):
        ex.check_request(lk.load("domain_warp"), alpha=True, size=(64, 36), codec=None)     # opaque look, alpha
    with pytest.raises(ValueError):
        ex.check_request(lk.load("ring_tunnel"), alpha=False, size=(66, 36), codec=None)    # HAP needs /4
    with pytest.raises(ValueError):
        ex.check_request(lk.load("ring_tunnel"), alpha=True, size=(64, 36), codec="hap_q")  # alpha needs hap_alpha
    assert not (tmp_path / "clips").exists()


# ---------------------------------------------------------------- real exports

@pytest.fixture(scope="module")
def ctx():
    moderngl = pytest.importorskip("moderngl")
    try:
        c = moderngl.create_standalone_context(require=330)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"no OpenGL 3.3 context: {e}")
    yield c
    c.release()


@pytest.fixture(scope="module")
def ff():
    info = find_ffmpeg()
    if not info.path or not info.hap:
        pytest.skip("no ffmpeg with a HAP encoder")
    return info.path


def _export(ctx, ff, lib, look="ring_tunnel", **kw):
    args = dict(TINY, seeds=[1], palettes=["neon"], alpha=False)
    args.update(kw)
    return ex.export(look, lib, ctx=ctx, ffmpeg=ff, log=lambda *a: None, **args)


def test_export_writes_a_valid_clip(ctx, ff, tmp_path):
    res = _export(ctx, ff, tmp_path)
    assert len(res) == 1 and res[0].status == "written"
    r = res[0]
    scan = library.scan(tmp_path)
    assert scan.errors == [] and scan.warnings == []
    assert [c.slug for c in scan.clips] == [r.slug]
    d = scan.clips[0].data
    assert d["codec"] == "hap" and d["frames"] == 16 and d["beats"] == 4 and d["bpm"] == 120.0
    assert (d["width"], d["height"]) == (64, 36) and d["fps"] == {"num": 8, "den": 1}
    assert d["loop_closure"] == "exact" and d["alpha"] == "none"
    assert d["seam"]["metric"] == "mad_lowres_v1" and d["seam"]["score"] is not None
    assert d["video_sha256"] and d["video_bytes"] > 0
    assert d["thumbnail"] and (tmp_path / "clips" / r.slug / d["thumbnail"]).is_file()
    assert "loopstudio" in d["tags"] and "tunnel" in d["tags"] and "neon" in d["tags"]
    assert d["palette"] and all(c.startswith("#") for c in d["palette"])
    pv = d["provenance"]
    assert pv["program"] == "loopstudio" and pv["preset"] == "ring_tunnel" and pv["seed"] == 1
    assert pv["code_version"] == VERSION and pv["source_hash"] and pv["closure_detail"].startswith("exact")
    extra = pv["extra"]
    assert extra["look"] == "ring_tunnel" and extra["palette"] == "neon" and extra["seed"] == 1
    assert extra["studio_version"] == VERSION and len(extra["key"]) == 64
    assert set(extra["params"]) == set(lk.load("ring_tunnel").params)


def test_second_run_skips_variations_already_present(ctx, ff, tmp_path):
    first = _export(ctx, ff, tmp_path)
    video = tmp_path / "clips" / first[0].slug / f"{first[0].slug}.mov"
    stamp = video.stat().st_mtime_ns
    again = _export(ctx, ff, tmp_path)
    assert [r.status for r in again] == ["skipped"] and again[0].slug == first[0].slug
    assert video.stat().st_mtime_ns == stamp
    assert len(list((tmp_path / "clips").iterdir())) == 1


def test_batch_makes_one_clip_per_seed_and_palette(ctx, ff, tmp_path):
    res = _export(ctx, ff, tmp_path, seeds=[1, 2], palettes=["neon", "gold"])
    assert [r.status for r in res] == ["written"] * 4
    assert len({r.slug for r in res}) == 4
    scan = library.scan(tmp_path)
    assert len(scan.clips) == 4 and not scan.errors
    keys = {c.data["provenance"]["extra"]["key"] for c in scan.clips}
    assert len(keys) == 4


def test_never_overwrites_a_clip_made_by_something_else(ctx, ff, tmp_path):
    look = lk.load("ring_tunnel")
    slug = ex.slug_for(look, "neon", 1, 4)
    d = tmp_path / "clips" / slug
    d.mkdir(parents=True)
    (d / f"{slug}.mov").write_bytes(b"not ours")
    sc = sidecar.new_sidecar(video=f"{slug}.mov", width=64, height=36, fps=8, frames=16, beats=4, codec="hap",
                             provenance={"program": "someone-else"})
    sidecar.save(d / f"{slug}.loop.json", sc)
    res = _export(ctx, ff, tmp_path)
    assert res[0].status == "written" and res[0].slug != slug
    assert (d / f"{slug}.mov").read_bytes() == b"not ours"
    assert sidecar.load(d / f"{slug}.loop.json")["provenance"]["program"] == "someone-else"


def test_alpha_export_for_a_transparent_look(ctx, ff, tmp_path):
    res = _export(ctx, ff, tmp_path, look="flower_of_life", alpha=True)
    d = library.scan(tmp_path).clips[0].data
    assert d["codec"] == "hap_alpha" and d["alpha"] == "channel" and d["alpha_premultiplied"] is False
    assert "alpha" in res[0].slug or d["provenance"]["extra"]["alpha"] is True


def test_feedback_look_export_records_warmup(ctx, ff, tmp_path):
    _export(ctx, ff, tmp_path, look="feedback_tunnel")
    d = library.scan(tmp_path).clips[0].data
    w = d["provenance"]["extra"]["warmup"]
    assert w["passes"] >= 2 and w["converged"] is True
    assert "warm-up" in d["provenance"]["closure_detail"]


def test_a_failed_encode_leaves_the_library_as_it_was(ctx, ff, tmp_path, monkeypatch):
    def broken_popen(*a, **k):
        raise OSError("encoder exploded")
    monkeypatch.setattr(ex, "POPEN", broken_popen)
    with pytest.raises(OSError):
        _export(ctx, ff, tmp_path)
    assert list((tmp_path / "clips").iterdir()) == []


def test_command_line(ctx, ff, tmp_path, capsys):
    rc = ex.main(["ring_tunnel", "--library", str(tmp_path), "--beats", "4", "--bpm", "120", "--seeds", "3",
                  "--palettes", "ice", "--size", "64x36", "--fps", "8"], ctx=ctx)
    out = capsys.readouterr().out
    assert rc == 0 and "written" in out and "seam" in out
    rc = ex.main(["no_such_look", "--library", str(tmp_path)], ctx=ctx)
    assert rc == 1


def test_end_to_end_full_loop_passes_the_seam_check(ctx, ff, tmp_path):
    """A real 8-beat loop at 120 BPM and 30 fps (120 frames), exported and validated by loopkit's scanner."""
    res = ex.export("metatron", tmp_path, ctx=ctx, ffmpeg=ff, beats=8, bpm=120, seeds=[7], palettes=["gold"],
                    size=(320, 180), fps=30, alpha=False, log=lambda *a: None)
    scan = library.scan(tmp_path)
    assert not scan.errors and not scan.warnings and len(scan.clips) == 1
    d = scan.clips[0].data
    assert d["frames"] == 120 and d["bpm"] == 120.0 and d["duration_s"] == 4.0
    assert d["seam"]["score"] <= 1.5 and not d["seam"]["stall"]
    assert res[0].seam["score"] == d["seam"]["score"]
