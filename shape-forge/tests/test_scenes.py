"""Every scene in scenes/ builds strictly, passes its checks, and EntheoLoom reads it."""
from pathlib import Path

import pytest

from shape_forge.build import SCENES, run_sculta
from shape_forge.check import check_model
from shape_forge.entheoloom import meshes
from shape_forge.scene import read_header

ALL = sorted(SCENES.glob("*.sculta"))
NAME_OK = __import__("re").compile(r"^[a-z0-9][a-z0-9_-]{0,57}$")
LOADS = __import__("re").compile(r"""\bload\(\s*["']([^"']+)["']""")


def test_the_starter_set_is_there():
    names = {p.stem for p in ALL}
    assert {"city_street", "tunnel_ribs", "shaft", "arch_canyon", "temple", "crystal_cluster", "crystal_cave",
            "psy_cavern", "glow_burrow", "stair_city", "stair_well"} <= names


@pytest.mark.parametrize("src", ALL, ids=[p.stem for p in ALL])
def test_scene_builds_and_passes(src, tmp_path):
    assert NAME_OK.match(src.stem), "EntheoLoom model names are lower case letters, digits, - and _"
    from shape_forge.build import ROOT
    needs = [n for n in LOADS.findall(src.read_text(encoding="utf-8")) if not (ROOT / n).exists()]
    if needs:
        pytest.skip(f"needs {', '.join(needs)}: fetch it with shape_forge.smithsonian (scans/ is not in git)")
    out = tmp_path / f"{src.stem}.glb"
    run_sculta(src, out)
    h = read_header(src)
    r = check_model(out, h)
    assert r.ok, r.problems
    m = meshes()
    if m is not None:
        assert m.load_glb(out).triangles > 0
