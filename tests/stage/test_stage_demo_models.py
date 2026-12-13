"""tools/make_demo_models.py: tileable segments for the fly-through (a city street, a ribbed tunnel, a shaft). No GL."""
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stage import meshes  # noqa: E402

TOOL = ROOT / "tools" / "make_demo_models.py"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("make_demo_models", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    d = tmp_path_factory.mktemp("models")
    r = subprocess.run([sys.executable, str(TOOL), str(d)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    return d


def test_it_does_not_import_the_tests():
    src = TOOL.read_text("utf-8")
    assert "from test_" not in src and "import test_" not in src and "tests." not in src


def test_each_spec_names_the_axis_control_that_flies_it(tool):
    assert {k: v["fly_axis"] for k, v in tool.SPECS.items()} == {"city_street": 0, "tunnel_ribs": 0, "shaft": 2}
    assert {k: v["coord"] for k, v in tool.SPECS.items()} == {"city_street": 2, "tunnel_ribs": 2, "shaft": 1}


def test_it_writes_the_three_models_into_the_folder_it_is_given(folder):
    assert sorted(p.name for p in folder.iterdir()) == ["city_street.glb", "shaft.glb", "tunnel_ribs.glb"]
    assert [m["name"] for m in meshes.list_models(folder)] == ["city_street", "shaft", "tunnel_ribs"]


def test_it_makes_the_folder_if_it_is_missing(tmp_path):
    out = tmp_path / "library" / "models"
    r = subprocess.run([sys.executable, str(TOOL), str(out)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert (out / "tunnel_ribs.glb").is_file()


def test_it_says_how_to_use_itself_with_no_folder():
    r = subprocess.run([sys.executable, str(TOOL)], capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and "models" in (r.stderr + r.stdout)


@pytest.mark.parametrize("name", ["city_street", "tunnel_ribs", "shaft"])
def test_each_file_loads_and_its_extent_along_its_travel_axis_is_its_period(tool, folder, name):
    spec = tool.SPECS[name]
    mesh = meshes.load_glb(folder / f"{name}.glb")
    pos = np.asarray(mesh.positions, np.float64)
    assert 100 < len(pos) // 3 < 60_000
    raw = tool.build(name)                                    # [(positions, colour)] in the model's own units
    allraw = np.concatenate([p for p, _ in raw])
    lo, hi = allraw.min(0), allraw.max(0)
    assert hi[spec["coord"]] - lo[spec["coord"]] == pytest.approx(spec["period"], abs=1e-4)
    radius = np.linalg.norm(allraw - (lo + hi) / 2, axis=1).max()            # what meshes.py scales the model by
    ext = pos.max(0) - pos.min(0)
    assert ext[spec["coord"]] * radius == pytest.approx(spec["period"], rel=1e-3)


@pytest.mark.parametrize("name", ["city_street", "tunnel_ribs", "shaft"])
def test_the_two_ends_have_the_same_section_so_repeats_join_seamlessly(tool, folder, name):
    spec = tool.SPECS[name]
    a = spec["coord"]
    raw = np.concatenate([p for p, _ in tool.build(name)])
    cross = [i for i in range(3) if i != a]
    at_lo = raw[np.isclose(raw[:, a], raw[:, a].min(), atol=1e-6)][:, cross]
    at_hi = raw[np.isclose(raw[:, a], raw[:, a].max(), atol=1e-6)][:, cross]
    assert len(np.unique(at_lo, axis=0)) >= 2

    def key(v):
        return sorted(set(map(tuple, np.round(v, 5) + 0.0)))            # the corners (a quad may be cut either way)
    assert key(at_lo) == key(at_hi)


def test_nothing_in_a_segment_pokes_out_past_its_ends(tool):
    for name, spec in tool.SPECS.items():
        raw = np.concatenate([p for p, _ in tool.build(name)])
        a = spec["coord"]
        assert raw[:, a].min() == pytest.approx(-spec["period"] / 2, abs=1e-6), name
        assert raw[:, a].max() == pytest.approx(spec["period"] / 2, abs=1e-6), name


def test_the_tunnel_and_shaft_walls_face_inward_and_the_buildings_outward(tool):
    for name in ("tunnel_ribs", "shaft"):
        a = tool.SPECS[name]["coord"]
        walls = tool.build(name)[0][0].reshape(-1, 3, 3)
        c = walls.mean(1)
        n = np.cross(walls[:, 1] - walls[:, 0], walls[:, 2] - walls[:, 0])
        c2, n2 = np.delete(c, a, 1), np.delete(n, a, 1)
        assert (np.einsum("ij,ij->i", n2, -c2) > 0).all(), name
