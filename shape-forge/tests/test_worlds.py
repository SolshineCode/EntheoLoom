"""The worlds to explore (tools/make_worlds.py): written the same every time, and each has somewhere to fly into."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from shape_forge.build import ROOT, SCENES, run_sculta
from shape_forge.check import check_model
from shape_forge.entheoloom import meshes
from shape_forge.scene import read_header

spec = importlib.util.spec_from_file_location("make_worlds", ROOT / "tools" / "make_worlds.py")
mw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mw)
NAMES = sorted(mw.WORLDS)


def test_there_are_caves_and_impossible_cities():
    assert {"psy_cavern", "glow_burrow", "stair_city", "stair_well"} <= set(NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_the_scene_in_the_folder_is_what_its_design_writes(name, tmp_path, monkeypatch):
    monkeypatch.setattr(mw, "SCENES", tmp_path)
    mw.WORLDS[name]()
    again = (tmp_path / f"{name}.sculta").read_text(encoding="utf-8")
    assert again == (SCENES / f"{name}.sculta").read_text(encoding="utf-8"), "run tools/make_worlds.py and commit the scene"
    mw.WORLDS[name]()
    assert (tmp_path / f"{name}.sculta").read_text(encoding="utf-8") == again          # nothing random
    assert "original design" in again.lower()


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = {}
    d = tmp_path_factory.mktemp("worlds")
    for name in NAMES:
        run_sculta(SCENES / f"{name}.sculta", d / f"{name}.glb")
        out[name] = d / f"{name}.glb"
    return out


@pytest.mark.parametrize("name", NAMES)
def test_a_world_is_light_enough_to_repeat_and_passes_the_fly_checks(name, built):
    r = check_model(built[name], read_header(SCENES / f"{name}.sculta"))
    assert r.ok, r.problems
    assert r.triangles <= 80_000                         # drawn several times over in a frame


@pytest.mark.parametrize("name", NAMES)
def test_a_world_has_room_to_fly_into_beyond_its_corridor_and_walls_that_stop_the_camera(name, built):
    m = meshes()
    if m is None or not hasattr(m, "occupancy"):
        pytest.skip("EntheoLoom's stage package is not beside shape-forge")
    h = read_header(SCENES / f"{name}.sculta")
    mesh = m.load_glb(built[name])
    coord = {"y": 2, "x": 0, "z": 1}[h.travel]           # Sculta's travel axis in the model's (glTF) axes
    pos = np.asarray(mesh.positions, np.float64)
    corridor = m.find_corridor(pos, coord)
    space = m.occupancy(pos, coord)
    assert corridor is not None and space is not None
    (a0, b0), (a1, b1) = corridor
    mid = np.array([(a0 + a1) / 2, (b0 + b1) / 2])
    half = max(a1 - a0, b1 - b0) / 2
    far = 0.0
    for k in range(space["occ"].shape[2]):
        at = (k + 0.5) / space["occ"].shape[2] * space["length"]
        for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            want = mid + 8.0 * half * np.array([np.cos(ang), np.sin(ang)])
            t = m.reachable(space, mid, want, at)
            assert t < 1.0, "a wall must stop the camera somewhere on the way out"
            far = max(far, t * 8.0 * half)
    assert far > 2.0 * half, "there is a chamber or a street to fly into, at least a corridor's width beyond its edge"


def test_a_file_that_is_not_a_model_is_a_problem_not_a_crash(tmp_path):
    h = read_header(SCENES / "psy_cavern.sculta")
    for i, junk in enumerate((b"", b"glTF", b"not a model at all" * 50, bytes(range(256)) * 8)):
        p = tmp_path / f"bad{i}.glb"
        p.write_bytes(junk)
        r = check_model(p, h)
        assert not r.ok and r.problems
