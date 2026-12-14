"""The agent skill stays true to the workspace: valid front matter, and what it names exists."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills" / "entheoloom-shapes" / "SKILL.md"


def test_front_matter_has_a_name_and_description():
    text = SKILL.read_text(encoding="utf-8")
    m = re.match(r"^---\nname: ([a-z0-9-]+)\ndescription: (.+?)\n---\n", text, re.S)
    assert m and m.group(1) == "entheoloom-shapes" and len(m.group(2)) < 1024


def test_every_module_and_scene_it_names_exists():
    text = SKILL.read_text(encoding="utf-8")
    for mod in set(re.findall(r"-m (shape_forge\.\w+)", text)):
        assert (ROOT / (mod.replace(".", "/") + ".py")).exists(), mod
    assert (ROOT / "scenes" / "city_street.sculta").exists()
    assert "test_the_starter_set_is_there" in (ROOT / "tests" / "test_scenes.py").read_text(encoding="utf-8")


def test_the_header_examples_in_the_skill_parse():
    from shape_forge.scene import parse_header
    text = SKILL.read_text(encoding="utf-8")
    lines = re.findall(r"^# entheoloom: .*$", text, re.M)
    assert len(lines) >= 2
    for ln in lines:
        parse_header(ln)
