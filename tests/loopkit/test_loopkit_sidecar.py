"""loopkit.sidecar: versioned JSON sidecar, field-by-field cleaning, derived fields, atomic save."""
import copy
import hashlib
import json
import sys
import uuid
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import sidecar as sc  # noqa: E402


def good(**over):
    d = sc.new_sidecar(video="a.mov", width=1280, height=720, fps=30, frames=120, beats=8, codec="hap_q")
    d.update(over)
    return d


def test_new_sidecar_is_valid_and_has_defaults():
    d = good()
    assert d["format"] == "psyloop" and d["version"] == 1
    assert sc.validate(d) == d
    assert d["loop_closure"] == "exact" and d["alpha"] == "none" and d["seam"] is None
    assert d["tags"] == [] and d["cue_points"] == [] and d["control_maps"] == {} and d["thumbnail"] is None
    assert d["provenance"]["created"]
    assert d["fps"] == {"num": 30, "den": 1}
    assert d["bpm"] == 120.0 and d["duration_s"] == 4.0
    assert d["color"] == {"space": "bt709", "range": "full", "transfer": "srgb"}
    assert d["alpha_premultiplied"] is False and d["downbeat_frame"] == 0
    assert d["video_sha256"] is None and d["video_bytes"] is None


def test_id_is_uuid4_unique_and_preserved():
    a, b = good(), good()
    assert a["id"] != b["id"] and uuid.UUID(a["id"]).version == 4
    assert sc.validate(a)["id"] == a["id"]
    assert sc.validate(good(id=a["id"].upper()))["id"] == a["id"]
    assert sc.new_sidecar(video="a.mov", width=64, height=36, fps=30, frames=1, beats=1, codec="hap",
                          id=a["id"])["id"] == a["id"]


@pytest.mark.parametrize("bad", ["nope", "", 5, None])
def test_bad_id(bad):
    with pytest.raises(ValueError, match="id"):
        sc.validate(good(id=bad))


def test_missing_id():
    d = good()
    del d["id"]
    with pytest.raises(ValueError, match="id"):
        sc.validate(d)


def test_validate_does_not_mutate():
    d = good(bogus={"a": [1]})
    snap = copy.deepcopy(d)
    sc.validate(d)
    assert d == snap


@pytest.mark.parametrize("key,val", [
    ("format", "other"), ("version", 0), ("version", "1"), ("version", True), ("version", 2),
    ("video", "../x.mov"), ("video", "a/b.mov"), ("video", "C:x.mov"), ("video", r"a\b.mov"), ("video", ""),
    ("video", "con.mov"), ("video", "NUL.mov"), ("video", "com1.mov"), ("video", "LPT9.mov"), ("video", "x.mov."),
    ("video", "a b.mov"), ("video", "a" * 200 + ".mov"), ("video", "a.mp4"), ("video", 5), ("video", "x.mov\n"),
    ("width", 3), ("width", 16385), ("width", 0), ("width", "1280"), ("width", True),
    ("height", 3), ("height", 16385), ("height", -1),
    ("fps", 0), ("fps", "abc"), ("fps", float("nan")), ("fps", {"num": 30}), ("fps", True), ("fps", 5000),
    ("frames", 0), ("frames", 1_000_001), ("frames", 1.5), ("frames", True),
    ("beats", 0), ("beats", -2), ("beats", float("inf")), ("beats", "8"),
    ("loop_closure", "weird"), ("alpha", "yes"), ("codec", ""), ("codec", "prores"), ("codec", "HAP"),
    ("downbeat_frame", 120), ("downbeat_frame", -1), ("downbeat_frame", 1.5), ("downbeat_frame", True),
    ("video_sha256", "zz"), ("video_sha256", "a" * 63), ("video_sha256", 5),
    ("video_bytes", -1), ("video_bytes", "x"), ("video_bytes", True),
    ("seam", "x"), ("seam", {"metric": "m", "score": -1, "accel": None, "stall": False}),
    ("seam", {"metric": "m", "score": float("nan"), "accel": None, "stall": False}),
    ("seam", {"metric": "", "score": 1, "accel": 1, "stall": False}),
    ("seam", {"metric": "m", "score": 1, "accel": 1, "stall": "no"}),
    ("color", "x"), ("color", {"range": "wide"}), ("color", {"space": "rec2020"}), ("color", {"transfer": "pq"}),
    ("alpha_premultiplied", "yes"), ("thumbnail", "../t.jpg"), ("thumbnail", "a/b.jpg"), ("thumbnail", "nul.jpg"),
])
def test_bad_fields_raise_with_field_name(key, val):
    d = good()
    d[key] = val
    with pytest.raises(ValueError) as e:
        sc.validate(d)
    assert key in str(e.value)


@pytest.mark.parametrize("key", ["format", "version", "id", "video", "width", "height", "fps", "frames", "beats",
                                 "loop_closure", "alpha", "codec"])
def test_missing_required_field_raises(key):
    d = good()
    del d[key]
    with pytest.raises(ValueError, match=key):
        sc.validate(d)


def test_not_a_dict_raises():
    with pytest.raises(ValueError):
        sc.validate([1, 2])


def test_only_higher_version_rejected():
    with pytest.raises(ValueError, match="version"):
        sc.validate(good(version=99))
    assert sc.validate(good(version=1))["version"] == 1


def test_fps_is_normalised_to_a_rational_object():
    assert sc.validate(good(fps=29.97))["fps"] == {"num": 30000, "den": 1001}
    assert sc.validate(good(fps="60/2"))["fps"] == {"num": 30, "den": 1}
    assert sc.validate(good(fps={"num": 60, "den": 2}))["fps"] == {"num": 30, "den": 1}
    assert sc.validate(good(fps=23.976))["fps"] == {"num": 24000, "den": 1001}


def test_frames_and_beats_are_authoritative_bpm_is_derived():
    d = sc.validate(good(frames=83, beats=4, bpm=999, duration_s=999))
    assert d["bpm"] == pytest.approx(4 * 60 * 30 / 83, abs=1e-5)
    assert d["duration_s"] == pytest.approx(83 / 30, abs=1e-6)
    d2 = sc.validate(good(frames=240, beats=8))
    assert d2["bpm"] == 60.0 and d2["duration_s"] == 8.0


def test_ntsc_duration():
    d = sc.validate(good(fps=29.97, frames=1001, beats=8))
    assert d["duration_s"] == pytest.approx(1001 * 1001 / 30000, abs=1e-6)


def test_integral_floats_become_ints():
    d = sc.validate(good(beats=8.0, width=1280.0))
    assert d["beats"] == 8 and isinstance(d["beats"], int) and isinstance(d["width"], int)


def test_color_defaults_by_codec():
    assert good()["color"]["range"] == "full"
    h = sc.new_sidecar(video="a.mp4", width=64, height=36, fps=30, frames=30, beats=1, codec="h264_intra")
    assert h["color"] == {"space": "bt709", "range": "limited", "transfer": "srgb"}
    d = sc.validate(good(color={"range": "limited"}))
    assert d["color"] == {"space": "bt709", "range": "limited", "transfer": "srgb"}


def test_codec_must_match_video_extension():
    with pytest.raises(ValueError, match="video"):
        sc.validate(good(video="a.mp4", codec="hap"))
    with pytest.raises(ValueError, match="video"):
        sc.validate(good(video="a.mov", codec="h264_intra"))


def test_limits_accept_edges():
    assert sc.validate(good(width=4, height=4, frames=1, beats=1))["width"] == 4
    assert sc.validate(good(width=16384, height=16384, frames=1_000_000, beats=100))["frames"] == 1_000_000


def test_downbeat_frame():
    assert sc.validate(good(downbeat_frame=119))["downbeat_frame"] == 119


def test_seam_object_cleaned():
    s = {"metric": "mad_lowres_v1", "score": 1.02, "accel": None, "stall": False, "junk": 1}
    assert sc.validate(good(seam=s))["seam"] == {"metric": "mad_lowres_v1", "score": 1.02, "accel": None, "stall": False}
    assert sc.validate(good(seam=None))["seam"] is None
    assert sc.validate(good(seam={"metric": "m"}))["seam"] == {"metric": "m", "score": None, "accel": None, "stall": False}


def test_tags_cleaned_lowercase_deduped_short():
    out = sc.validate(good(tags=["Neon", "neon", " Beads ", "", 5, "x" * 50, "ok"]))
    assert out["tags"] == ["neon", "beads", "ok"]
    assert sc.validate(good(tags="neon"))["tags"] == []


def test_palette_valid_only_max_8():
    pal = ["#FF2A6D", "#05d9e8", "red", "#12345", "#abcdef"] + ["#000000"] * 8
    out = sc.validate(good(palette=pal))
    assert out["palette"][:3] == ["#ff2a6d", "#05d9e8", "#abcdef"] and len(out["palette"]) == 8


def test_cue_points_cleaned_and_sorted():
    cues = [{"name": "half", "beat": 4}, {"name": "drop", "beat": 0}, {"name": "", "beat": 1}, {"name": "x", "beat": "a"},
            {"name": "late", "beat": 99}, "junk"]
    assert sc.validate(good(cue_points=cues))["cue_points"] == [{"name": "drop", "beat": 0}, {"name": "half", "beat": 4}]


def test_control_maps_bare_filenames_only():
    out = sc.validate(good(control_maps={"energy": "a.json", "bad": "../x", "sub": "maps/a.json", "worse": "C:x",
                                         "dev": "nul.json", 3: "q"}))
    assert out["control_maps"] == {"energy": "a.json"}


def test_provenance_cleaned():
    out = sc.validate(good(provenance={"program": "studio", "seed": 7, "junk": 1, "preset": 5, "code_version": "x" * 600}))
    p = out["provenance"]
    assert p["program"] == "studio" and p["seed"] == 7 and "junk" not in p and p["preset"] is None
    assert p["code_version"] is None


def test_provenance_keeps_cutout_and_control_map_objects():
    cut = {"model": "facebook/sam2.1-hiera-small", "version": "ee5b", "applied": True, "feather_px": 0.0}
    maps = {"depth": {"model": "depth-anything/Depth-Anything-V2-Small-hf", "near": "white", "width": 480}}
    p = sc.validate(good(provenance={"program": "x", "cutout": cut, "control_maps": maps}))["provenance"]
    assert p["cutout"] == cut and p["control_maps"] == maps
    once = sc.validate(good(provenance={"cutout": cut}))
    assert sc.validate(once) == once


def test_provenance_drops_bad_cutout_and_control_map_objects():
    p = sc.validate(good(provenance={"cutout": "yes", "control_maps": {"depth": float("nan")}}))["provenance"]
    assert "cutout" not in p and "control_maps" not in p


def test_video_control_map_name_is_accepted():
    out = sc.validate(good(control_maps={"depth": "a.depth.mov"}))
    assert out["control_maps"] == {"depth": "a.depth.mov"}


def test_unknown_top_level_keys_preserved():
    d = good(future_field={"a": [1, 2, {"b": None}]}, note="hi")
    out = sc.validate(d)
    assert out["future_field"] == {"a": [1, 2, {"b": None}]} and out["note"] == "hi"


def test_unserialisable_extra_rejected():
    with pytest.raises(ValueError, match="thing"):
        sc.validate(good(thing={1, 2}))
    with pytest.raises(ValueError, match="thing"):
        sc.validate(good(thing=float("nan")))


def test_oversize_rejected():
    with pytest.raises(ValueError, match="too large"):
        sc.validate(good(blob="x" * 300_000))


def test_deeply_nested_extra_is_value_error():
    deep = []
    cur = deep
    for _ in range(50000):
        nxt = []
        cur.append(nxt)
        cur = nxt
    with pytest.raises(ValueError):
        sc.validate(good(deep=deep))


AWKWARD = [
    dict(tags=["  ABC  ", "abc", "İ", "x" * 24, "x" * 25, "a b"], palette=["#ABCDEF", "#abcdef"]),
    dict(cue_points=[{"name": "a" * 31 + " zzz", "beat": 1}, {"name": " " * 5 + "q", "beat": 0.5},
                     {"name": "same", "beat": 2}, {"name": "same", "beat": 2}]),
    dict(control_maps={"k" * 31 + " tail": "m.json", " pad ": "n.json"}),
    dict(fps=29.97, frames=1001, beats=8, id=str(uuid.uuid4()).upper()),
    dict(beats=8.0, width=1280.0, height=720.0, bpm="junk", duration_s=-5),
    dict(extra_nested={"b": [3, 2, 1], "a": {"z": 1.5, "y": (1, 2)}}, seam={"metric": "m", "score": 2, "accel": 3, "stall": True}),
    dict(provenance={"seed": "abc", "created": "2026-12-06T12:00:00+00:00", "program": "p" * 512}),
    dict(provenance={"created": "not a date", "program": "p" * 513}),
    dict(color={"range": "limited"}, alpha_premultiplied=True, downbeat_frame=5, video_sha256="AB" * 32, video_bytes=10),
]


@pytest.mark.parametrize("over", AWKWARD)
def test_validate_is_idempotent(over):
    once = sc.validate(good(**over))
    assert sc.validate(once) == once
    assert sc.validate(json.loads(json.dumps(once))) == once


def test_validate_idempotent_after_json_roundtrip_of_clean_dict():
    d = good(tags=["a", "b"])
    assert sc.validate(json.loads(json.dumps(d))) == d


def test_save_load_roundtrip_atomic(tmp_path):
    p = tmp_path / "sub" / "a.loop.json"
    d = good(tags=["neon"], extra_key=[1])
    sc.save(p, d)
    assert not [f for f in p.parent.iterdir() if f.name.endswith(".tmp")]
    assert sc.load(p) == sc.validate(d) and sc.load(p)["extra_key"] == [1]


def test_save_invalid_writes_nothing(tmp_path):
    p = tmp_path / "a.loop.json"
    with pytest.raises(ValueError):
        sc.save(p, good(width=0))
    assert not p.exists()


def test_load_bad_json_raises_valueerror(tmp_path):
    p = tmp_path / "a.loop.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        sc.load(p)


def test_load_missing_file_is_valueerror(tmp_path):
    with pytest.raises(ValueError):
        sc.load(tmp_path / "nope.json")


def test_load_survives_pathological_nesting(tmp_path):
    p = tmp_path / "a.loop.json"
    p.write_bytes(b"[" * 200000)
    with pytest.raises(ValueError):
        sc.load(p)
    p.write_bytes(b'{"a":' * 50000)
    with pytest.raises(ValueError):
        sc.load(p)


def test_load_refuses_oversize_before_parsing(tmp_path, monkeypatch):
    p = tmp_path / "a.loop.json"
    p.write_bytes(b" " * (sc.MAX_BYTES + 1))
    monkeypatch.setattr(sc.json, "loads", lambda *a, **k: pytest.fail("parsed an oversize file"))
    monkeypatch.setattr(sc.json, "load", lambda *a, **k: pytest.fail("parsed an oversize file"))
    with pytest.raises(ValueError, match="too large"):
        sc.load(p)


def test_load_non_utf8_is_valueerror(tmp_path):
    p = tmp_path / "a.loop.json"
    p.write_bytes(b'{"a": "\xff\xfe"}')
    with pytest.raises(ValueError):
        sc.load(p)


def test_load_accepts_utf8_bom(tmp_path):
    p = tmp_path / "a.loop.json"
    d = good()
    p.write_bytes(b"\xef\xbb\xbf" + json.dumps(d).encode("utf-8"))
    assert sc.load(p) == d


def test_save_retries_permission_error(tmp_path, monkeypatch):
    p = tmp_path / "a.loop.json"
    real, calls, sleeps = sc.os.replace, [], []

    def flaky(a, b):
        calls.append(1)
        if len(calls) <= 3:
            raise PermissionError("locked")
        return real(a, b)
    monkeypatch.setattr(sc.os, "replace", flaky)
    monkeypatch.setattr(sc.time, "sleep", sleeps.append)
    sc.save(p, good())
    assert len(calls) == 4 and sleeps == [0.05] * 3 and p.exists()


def test_save_gives_up_after_ten_and_cleans_tmp(tmp_path, monkeypatch):
    p = tmp_path / "a.loop.json"
    calls = []
    monkeypatch.setattr(sc.os, "replace", lambda a, b: calls.append(1) or (_ for _ in ()).throw(PermissionError("x")))
    monkeypatch.setattr(sc.time, "sleep", lambda s: None)
    with pytest.raises(PermissionError):
        sc.save(p, good())
    assert len(calls) == 10 and not p.exists() and not [f for f in tmp_path.iterdir() if f.name.endswith(".tmp")]


def test_save_failure_keeps_old_file(tmp_path, monkeypatch):
    p = tmp_path / "a.loop.json"
    sc.save(p, good())
    before = p.read_text(encoding="utf-8")
    monkeypatch.setattr(sc.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("boom")))
    with pytest.raises(OSError):
        sc.save(p, good(tags=["x"]))
    assert p.read_text(encoding="utf-8") == before
    assert not [f for f in tmp_path.iterdir() if f.name.endswith(".tmp")]


def test_fingerprint(tmp_path):
    p = tmp_path / "v.mov"
    data = b"abc" * 100_000
    p.write_bytes(data)
    assert sc.fingerprint(p) == (hashlib.sha256(data).hexdigest(), len(data))
    assert sc.fingerprint(p, chunk=7) == (hashlib.sha256(data).hexdigest(), len(data))
    q = tmp_path / "e.bin"
    q.write_bytes(b"")
    assert sc.fingerprint(q) == (hashlib.sha256(b"").hexdigest(), 0)


def test_clean_name_helper():
    assert sc.clean_name("a.mov", "video") == "a.mov"
    with pytest.raises(ValueError, match="video"):
        sc.clean_name("a/b", "video")


def test_clean_tags_is_public_and_matches_the_validator():
    assert sc.clean_tags(["Neon", "neon", " Beads ", "", 5, "x" * 50, "ok"]) == ["neon", "beads", "ok"]
    assert sc.clean_tags("neon") == [] and sc.clean_tags(None) == []
    assert len(sc.clean_tags([f"t{i}" for i in range(100)])) == sc.MAX_TAGS
    assert sc._tags is sc.clean_tags                                  # the old private name still works
