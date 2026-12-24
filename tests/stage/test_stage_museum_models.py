"""The list of museum models: only CC0, only from the museum, every one credited, and a file that is not the known one is not kept."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[2] / "tools" / "museum"
spec = importlib.util.spec_from_file_location("museum_fetch", HERE / "fetch.py")
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)
ROWS = json.loads((HERE / "models.json").read_text("utf-8"))


def test_every_model_is_cc0_from_the_museum_and_credited():
    credits = (HERE / "CREDITS.md").read_text("utf-8")
    assert len(ROWS) >= 6 and len({r["name"] for r in ROWS}) == len(ROWS)
    for r in ROWS:
        assert r["licence"] == "CC0" and r["file"].startswith(F.HOST) and len(r["sha256"]) == 64
        assert r["title"] and r["id"] and r["record"].startswith("http")
        assert all(x in credits for x in (r["name"], r["title"], r["record"]))
    assert "our own" in credits.lower() and "general knowledge" in credits


def test_a_file_is_checked_kept_and_not_fetched_twice(tmp_path):
    data = b"glTF" + bytes(50)
    row = dict(ROWS[0], bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    calls = []

    def opener(ask, timeout):
        calls.append(ask.full_url)
        return io.BytesIO(data)
    assert F.fetch(row, tmp_path, opener) == "fetched" and F.fetch(row, tmp_path, opener) == "there"
    assert len(calls) == 1 and (tmp_path / (row["name"] + ".json")).is_file()


@pytest.mark.parametrize("change", [dict(sha256="0" * 64), dict(licence="CC BY-NC"), dict(file="https://example.org/a.glb")])
def test_a_wrong_file_licence_or_place_leaves_nothing(tmp_path, change):
    data = b"glTF" + bytes(50)
    row = dict(ROWS[0], bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    row.update(change)
    with pytest.raises(ValueError):
        F.fetch(row, tmp_path, lambda ask, timeout: io.BytesIO(data))
    assert not list(tmp_path.iterdir())


def test_no_model_file_is_in_the_repository():
    assert not [p for p in HERE.rglob("*") if p.suffix in (".glb", ".npz", ".ply", ".obj")]


def test_the_tools_can_be_read_and_name_no_folder_of_anybody():
    for p in HERE.glob("*.py"):
        text = p.read_text("utf-8")
        compile(text, p.name, "exec")
        assert "Users" not in text and ":/" not in text.replace("https:/", ""), p.name
