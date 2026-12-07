"""loopkit/FORMAT.md cannot drift: its example sidecar must validate unchanged and every field must be documented."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import library as lib  # noqa: E402
from loopkit import sidecar as sc  # noqa: E402

DOC = Path(__file__).resolve().parents[2] / "loopkit" / "FORMAT.md"


def example():
    m = re.search(r"```json\n(.*?)\n```", DOC.read_text(encoding="utf-8"), re.S)
    assert m, "FORMAT.md needs a ```json example"
    return json.loads(m.group(1))


def test_example_is_valid_and_canonical():
    ex = example()
    assert sc.validate(ex) == ex


def test_example_has_every_known_field():
    assert set(example()) == set(sc.FIELDS)


def test_every_field_has_a_table_row():
    text = DOC.read_text(encoding="utf-8")
    for f in sc.FIELDS:
        assert re.search(rf"^\|\s*`{f}`\s*\|", text, re.M), f"{f} is not documented in FORMAT.md"


def test_example_loads_from_a_library_folder(tmp_path):
    ex = example()
    slug = Path(ex["video"]).stem
    p = lib.clip_paths(tmp_path, slug, Path(ex["video"]).suffix)
    p.dir.mkdir(parents=True)
    p.video.write_bytes(b"x")
    (p.dir / ex["thumbnail"]).write_bytes(b"j")
    (p.dir / ex["control_maps"]["energy"]).write_text("{}")
    sc.save(p.sidecar, ex)
    res = lib.scan(tmp_path)
    assert [c.slug for c in res.clips] == [slug] and res.errors == [] and res.warnings == []
    assert res.clips[0].data == ex


def test_doc_states_the_layout_and_version():
    text = DOC.read_text(encoding="utf-8")
    assert "clips/<slug>/" in text and ".loop.json" in text and "psyloop" in text
