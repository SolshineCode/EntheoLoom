"""Broken or hostile input is reported, not obeyed."""
import io
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from shape_forge import smithsonian as si
from shape_forge.glb import read_glb

ROOT = Path(__file__).resolve().parents[1]


def _glb(path, doc, binary):
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    binary += b"\0" * (-len(binary) % 4)
    body = struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(binary), 0x004E4942) + binary
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body)
    return path


@pytest.mark.parametrize("acc,view", [(dict(count=300000), {}), (dict(count=3, byteOffset=24), {}),
                                      ({}, dict(byteStride=4000)), ({}, dict(byteLength=10**9)), (dict(count=-1), {})])
def test_an_accessor_that_reaches_past_its_data_is_an_error_not_a_crash(tmp_path, acc, view):
    pos = np.zeros((3, 3), np.float32).tobytes()
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
           "accessors": [dict(dict(bufferView=0, componentType=5126, count=3, type="VEC3"), **acc)],
           "bufferViews": [dict(dict(buffer=0, byteOffset=0, byteLength=len(pos)), **view)], "buffers": [{"byteLength": len(pos)}]}
    with pytest.raises(ValueError):
        read_glb(_glb(tmp_path / "bad.glb", doc, pos))


class _Answer(io.BytesIO):
    def __init__(self, url):
        super().__init__(b"data")
        self._url = url

    def geturl(self):
        return self._url


@pytest.mark.parametrize("landed", ["http://3d-api.si.edu/x.glb", "https://evil.example/x.glb"])
def test_a_download_redirected_off_the_smithsonian_is_refused(tmp_path, monkeypatch, landed):
    monkeypatch.setattr(si.urllib.request, "urlopen", lambda req, timeout: _Answer(landed))
    with pytest.raises(si.SmithsonianError, match="redirect"):
        si._download(si.FILES_HOST + "x.glb", tmp_path / "x.glb")
    assert not (tmp_path / "x.glb").exists()


@pytest.mark.parametrize("bad", [99, -1])
def test_a_ply_face_pointing_at_no_vertex_is_refused(tmp_path, bad):
    ply = tmp_path / "s.ply"
    ply.write_text("ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
                   "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
                   f"0 0 0\n1 0 0\n0 1 0\n3 0 1 {bad}\n", encoding="ascii")
    with pytest.raises(si.SmithsonianError, match="vertex"):
        si.ply_to_glb(ply, tmp_path / "out.glb")


@pytest.mark.parametrize("data", [b"glTF", b"glTF" + b"\0" * 8, b"glTF" + struct.pack("<IIII", 2, 100, 50, 0x4E4F534A) + b"{nope"])
def test_a_short_or_broken_download_is_refused_with_a_message(tmp_path, data):
    (tmp_path / "x.glb").write_bytes(data)
    assert si._glb_refusal(tmp_path / "x.glb")


def test_install_refuses_a_name_that_leaves_the_scans_folder(tmp_path):
    (tmp_path / "outside.glb").write_bytes(b"glTF")
    (tmp_path / "scans").mkdir()
    with pytest.raises(si.SmithsonianError, match="name"):
        si.install("../outside", tmp_path / "lib", scans=tmp_path / "scans")


def test_the_package_carries_the_repository_licence_and_cannot_be_published():
    pkg = json.loads((ROOT / "package.json").read_text("utf-8"))
    assert pkg["license"] == "AGPL-3.0-or-later" and pkg["private"] is True and "main" not in pkg
