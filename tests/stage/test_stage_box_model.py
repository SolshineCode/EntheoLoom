"""tools/make_box_model.py: a box of measured sides as a .glb, for calibrating a real box (stage.mapping.objects). Its
landmarks are the 8 corners and the 6 face centres (gate G1 was passed with face centres marked). No GL."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stage import meshes  # noqa: E402

TOOL = ROOT / "tools" / "make_box_model.py"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("make_box_model", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_box_has_its_corners_and_face_centres_as_landmarks(tool, tmp_path, capsys):
    assert tool.main(["make_box_model.py", "300", "200", "150", str(tmp_path / "models")]) == 0
    path = tmp_path / "models" / "box_300x200x150.glb"
    assert "box_300x200x150.glb" in capsys.readouterr().out
    mesh = meshes.load_glb(path)
    assert mesh.triangles == 12
    pts = meshes.model_points(mesh, meshes.glb_landmarks(path))
    assert pts["landmarks"] == 14 and pts["total"] == 8
    half = np.array([300.0, 200.0, 150.0]) / np.linalg.norm([300.0, 200.0, 150.0])     # corners at radius 1
    p = np.array(pts["points"])
    assert np.allclose(np.abs(p[:8]), half, atol=1e-4) and len({tuple(np.sign(q)) for q in p[:8]}) == 8
    centres = p[8:14]
    want = [s * half[a] * np.eye(3)[a] for a in range(3) for s in (-1, 1)]
    assert all(min(np.abs(centres - w).max(1)) < 1e-4 for w in want)
    n = np.array(pts["normals"])[8:14]                           # a face centre's normal is its face's
    assert np.allclose(n, np.sign(centres) * (np.abs(centres) > 1e-6), atol=1e-3)
    assert len(pts["points"]) == 14 and len(pts["normals"]) == 14


def test_the_cache_serves_them_and_the_stamp_knows_them(tool, tmp_path):
    tool.main(["x", "300", "200", "150", str(tmp_path)])
    c = meshes.PointsCache(tmp_path)
    a = c.get("model:box_300x200x150")
    assert a["landmarks"] == 14
    plain = meshes.model_points(meshes.load_glb(tmp_path / "box_300x200x150.glb"))
    assert plain["landmarks"] == 8 and meshes.points_stamp(plain) != a["stamp"]


def test_sizes_are_checked_and_fractions_are_named(tool, tmp_path, capsys):
    assert tool.main(["x"]) == 2 and tool.main(["x", "300", "200", str(tmp_path)]) == 2
    assert tool.main(["x", "300", "0", "150", str(tmp_path)]) == 2
    assert tool.main(["x", "300", "abc", "150", str(tmp_path)]) == 2
    assert tool.main(["x", "300", "200", "99999999", str(tmp_path)]) == 2
    assert "millimetres" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []
    assert tool.main(["x", "300.5", "200", "150", str(tmp_path)]) == 0
    assert (tmp_path / "box_300p5x200x150.glb").exists()                  # a model's name has no dot in it
    assert meshes.model_name("model:box_300p5x200x150") is not None       # the id the panel will send


def test_landmarks_in_a_file_are_read_carefully(tool, tmp_path):
    data = tool.demo.glb_bytes([(tool.demo.box((-1, -1, -1), (1, 1, 1)), (0.8, 0.8, 0.8))])
    assert meshes.glb_landmarks(data) == []                      # a file without them
    for extras, n in (({"stage_landmarks": [[0, 0, 0.5], [0.1, 0.2, 0.3]]}, 2), ({"stage_landmarks": "x"}, 0),
                      ({"stage_landmarks": [[0, 0], [1, 2, "a"], [0, 0, float("1e9")], [0, 0, 0.25]]}, 1), ("junk", 0),
                      ({"stage_landmarks": [[0, 0, 0.001 * i] for i in range(500)]}, meshes.EXTRA_LANDMARKS_MAX)):
        got = meshes.glb_landmarks(tool.demo.glb_bytes([(tool.demo.box((-1, -1, -1), (1, 1, 1)), (0.8, 0.8, 0.8))], extras=extras))
        assert len(got) == n, extras
    assert meshes.glb_landmarks(b"not a model") == []            # never raises: the model itself says what is wrong
    mesh = meshes.load_glb(data)
    twice = meshes.model_points(mesh, [[0.0, 0.0, 0.5], [0.0, 0.0, 0.5], list(np.array(mesh.positions[0], float))])
    assert twice["landmarks"] == 9                               # one new place once; a corner is not listed again
