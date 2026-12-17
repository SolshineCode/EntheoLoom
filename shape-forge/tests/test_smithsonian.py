"""Smithsonian Open Access scans: search, choose a file, fetch, convert, install. No network: every request is faked."""
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from shape_forge import smithsonian as si
from shape_forge.glb import read_glb

DATA = Path(__file__).parent / "data" / "si_search.json"
MASK = "3d_package:aaaa1111-0000-0000-0000-000000000001"
BONE = "3d_package:bbbb2222-0000-0000-0000-000000000002"
AR_ONLY = "3d_package:cccc3333-0000-0000-0000-000000000003"
RESTRICTED = "3d_package:dddd4444-0000-0000-0000-000000000004"


def payload():
    return json.loads(DATA.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- search results

def test_each_cc0_3d_package_becomes_one_scan_and_restricted_ones_are_left_out():
    scans = si.parse_search(payload())
    ids = [s.package for s in scans]
    assert MASK in ids and BONE in ids and AR_ONLY in ids
    assert RESTRICTED not in ids
    mask = next(s for s in scans if s.package == MASK)
    assert mask.title == "Abraham Lincoln"
    assert mask.record_link == "http://n2t.net/ark:/65665/mask"
    assert mask.unit == "NPG"
    assert len(mask.files) == 5 and all(f.url.startswith("https://3d-api.si.edu/") for f in mask.files)


def test_the_plain_low_resolution_glb_is_preferred_over_draco_medium_and_full_resolution():
    mask = next(s for s in si.parse_search(payload()) if s.package == MASK)
    f = si.pick_file(mask)
    assert f.filename == "mask-100k-web.glb" and f.kind == "glb"


def test_a_raw_ply_scan_is_used_when_there_is_no_glb():
    bone = next(s for s in si.parse_search(payload()) if s.package == BONE)
    f = si.pick_file(bone)
    assert f.kind == "ply" and f.filename == "talus.ply"


def test_a_package_with_only_ar_or_zip_files_has_nothing_usable():
    ar = next(s for s in si.parse_search(payload()) if s.package == AR_ONLY)
    assert si.pick_file(ar) is None


def test_a_file_over_the_size_limit_is_not_chosen():
    mask = next(s for s in si.parse_search(payload()) if s.package == MASK)
    assert si.pick_file(mask, max_bytes=1_000_000) is None


def test_search_asks_the_open_access_api_for_3d_packages_with_the_users_key(monkeypatch):
    seen = {}

    def fake_get(url):
        seen["url"] = url
        return json.dumps(payload()).encode()
    monkeypatch.setenv("SI_API_KEY", "k123")
    scans = si.search("life mask", rows=7, get=fake_get, cache=None)
    assert scans and seen["url"].startswith("https://api.si.edu/openaccess/api/v1.0/search?")
    assert "api_key=k123" in seen["url"] and "rows=7" in seen["url"]
    assert "3d_package" in seen["url"] and "life" in seen["url"] and "mask" in seen["url"]


def test_without_a_key_search_uses_the_demo_key(monkeypatch):
    monkeypatch.delenv("SI_API_KEY", raising=False)
    seen = {}
    si.search("x", get=lambda u: seen.setdefault("u", u) and json.dumps(payload()).encode(), cache=None)
    assert "api_key=DEMO_KEY" in seen["u"]


def test_a_rate_limit_answer_says_how_to_get_a_key():
    def limited(url):
        return json.dumps({"error": {"code": "OVER_RATE_LIMIT", "message": "rate limit"}}).encode()
    with pytest.raises(si.SmithsonianError, match="api.data.gov"):
        si.search("x", get=limited, cache=None)


def test_search_results_are_cached_so_fetch_can_find_a_package_later(tmp_path):
    cache = tmp_path / "search.json"
    si.search("x", get=lambda u: json.dumps(payload()).encode(), cache=cache)
    found = si.cached_scan(MASK, cache=cache)
    assert found.title == "Abraham Lincoln"
    with pytest.raises(si.SmithsonianError, match="search"):
        si.cached_scan("3d_package:nope", cache=cache)


def test_a_second_search_adds_to_the_cache_instead_of_replacing_it(tmp_path):
    cache = tmp_path / "search.json"
    p1 = payload()
    p1["response"]["rows"] = p1["response"]["rows"][:1]
    p2 = payload()
    p2["response"]["rows"] = p2["response"]["rows"][1:2]
    si.search("a", get=lambda u: json.dumps(p1).encode(), cache=cache)
    si.search("b", get=lambda u: json.dumps(p2).encode(), cache=cache)
    assert si.cached_scan(MASK, cache=cache) and si.cached_scan(BONE, cache=cache)


# ---------------------------------------------------------------- PLY

def _ply_ascii(verts, faces):
    head = ["ply", "format ascii 1.0", f"element vertex {len(verts)}", "property float x", "property float y",
            "property float z", f"element face {len(faces)}", "property list uchar int vertex_indices", "end_header"]
    body = [" ".join(map(str, v)) for v in verts] + [" ".join(map(str, [len(f), *f])) for f in faces]
    return ("\n".join(head + body) + "\n").encode()


def _ply_binary(verts, faces, colours=True):
    head = ["ply", "format binary_little_endian 1.0", "comment scan", f"element vertex {len(verts)}",
            "property float x", "property float y", "property float z"]
    if colours:
        head += ["property uchar red", "property uchar green", "property uchar blue"]
    head += [f"element face {len(faces)}", "property list uchar int vertex_indices", "end_header"]
    out = ("\n".join(head) + "\n").encode()
    for v in verts:
        out += struct.pack("<3f", *v) + (bytes([10, 20, 30]) if colours else b"")
    for f in faces:
        out += struct.pack("<B", len(f)) + struct.pack(f"<{len(f)}i", *f)
    return out


SQUARE = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0.5, 0.5, 1)]
SQUARE_FACES = [(0, 1, 2, 3), (0, 1, 4)]          # a quad and a triangle


@pytest.mark.parametrize("maker", [_ply_ascii, _ply_binary])
def test_a_ply_scan_becomes_a_glb_with_quads_split_into_triangles(tmp_path, maker):
    src = tmp_path / "s.ply"
    src.write_bytes(maker(SQUARE, SQUARE_FACES))
    out = tmp_path / "s.glb"
    si.ply_to_glb(src, out)
    m = read_glb(out)
    assert len(m.triangles) == 3
    assert np.allclose(sorted(map(tuple, m.positions.round(6))), sorted(SQUARE))


def test_a_ply_without_faces_is_refused(tmp_path):
    src = tmp_path / "pts.ply"
    src.write_bytes(_ply_ascii(SQUARE, []))
    with pytest.raises(si.SmithsonianError, match="point cloud|faces"):
        si.ply_to_glb(src, tmp_path / "o.glb")


# ---------------------------------------------------------------- fetch and install

def _tiny_glb(**extra):
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32).tobytes()
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                          "min": [0, 0, 0], "max": [1, 1, 0]}],
           "bufferViews": [{"buffer": 0, "byteLength": len(pos)}], "buffers": [{"byteLength": len(pos)}], **extra}
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    body = struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(pos), 0x004E4942) + pos
    return struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body


def test_fetch_downloads_the_chosen_glb_and_records_where_it_came_from(tmp_path):
    mask = next(s for s in si.parse_search(payload()) if s.package == MASK)
    urls = []

    def fake_download(url, dest):
        urls.append(url)
        Path(dest).write_bytes(_tiny_glb())
    out = si.fetch(mask, "lincoln", tmp_path, download=fake_download)
    assert out == tmp_path / "lincoln.glb" and out.exists()
    assert urls == [next(f.url for f in mask.files if f.filename == "mask-100k-web.glb")]
    src = json.loads((tmp_path / "lincoln.json").read_text(encoding="utf-8"))
    assert src["title"] == "Abraham Lincoln" and src["license"] == "CC0"
    assert src["record_link"] == "http://n2t.net/ark:/65665/mask" and src["package"] == MASK
    assert src["file"] == "mask-100k-web.glb"


def test_fetch_converts_a_ply_scan(tmp_path):
    bone = next(s for s in si.parse_search(payload()) if s.package == BONE)
    out = si.fetch(bone, "talus", tmp_path,
                   download=lambda url, dest: Path(dest).write_bytes(_ply_binary(SQUARE, SQUARE_FACES)))
    assert out.suffix == ".glb" and len(read_glb(out).triangles) == 3
    assert not list(tmp_path.glob("*.ply"))          # the download is not left behind


def test_fetch_refuses_a_draco_glb_that_slipped_through(tmp_path):
    mask = next(s for s in si.parse_search(payload()) if s.package == MASK)

    def draco(url, dest):
        Path(dest).write_bytes(_tiny_glb(extensionsRequired=["KHR_draco_mesh_compression"]))
    with pytest.raises(si.SmithsonianError, match="Draco|compress"):
        si.fetch(mask, "lincoln", tmp_path, download=draco)


def test_fetch_refuses_a_bad_name(tmp_path):
    mask = next(s for s in si.parse_search(payload()) if s.package == MASK)
    with pytest.raises(si.SmithsonianError, match="name"):
        si.fetch(mask, "Bad Name!", tmp_path, download=lambda u, d: None)


def test_fetch_says_so_when_nothing_is_usable(tmp_path):
    ar = next(s for s in si.parse_search(payload()) if s.package == AR_ONLY)
    with pytest.raises(si.SmithsonianError, match="no .glb or .ply"):
        si.fetch(ar, "ar", tmp_path, download=lambda u, d: None)


def test_install_copies_the_model_and_its_source_record_into_the_library(tmp_path):
    scans = tmp_path / "scans"
    scans.mkdir()
    (scans / "lincoln.glb").write_bytes(_tiny_glb())
    (scans / "lincoln.json").write_text('{"title": "Abraham Lincoln"}', encoding="utf-8")
    lib = tmp_path / "lib"
    si.install("lincoln", lib, scans=scans)
    assert (lib / "models" / "lincoln.glb").exists() and (lib / "models" / "lincoln.json").exists()


def test_the_cli_search_prints_package_ids_titles_and_the_chosen_file(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(si, "_http_get", lambda url: json.dumps(payload()).encode())
    monkeypatch.setattr(si, "CACHE", tmp_path / "search.json")
    assert si.main(["search", "life", "mask"]) == 0
    out = capsys.readouterr().out
    assert MASK in out and "Abraham Lincoln" in out and "mask-100k-web.glb" in out
    assert AR_ONLY not in out                         # nothing usable: not listed
