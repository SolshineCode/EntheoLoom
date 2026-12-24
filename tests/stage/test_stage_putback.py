"""stage.mapping.putback: the room model, the form and the scan go along with the surfaces when the projector was turned, and are left alone when it was carried."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage.mapping import blocks as B, forms as M, putback as PB  # noqa: E402
from stage.rig.sim import rot  # noqa: E402
from test_stage_blocks import CENTRE, FOCAL, room_file  # noqa: E402
from test_stage_forms import pillar  # noqa: E402

SIZE = (640, 360)
K = np.array([[FOCAL, 0, CENTRE[0]], [0, FOCAL, CENTRE[1]], [0, 0, 1.0]])
R = rot(0.02, -0.012)


def homography(R, K=K):
    H = K @ R @ np.linalg.inv(K)
    return H / H[2, 2]


def test_a_turned_projector_is_told_from_a_carried_one():
    got, rest = PB.turning(homography(R), FOCAL, CENTRE, SIZE)
    assert np.allclose(got, R, atol=1e-9) and rest < 1e-6
    wall = np.array([0, 0, 1 / 3.0])                                       # seen from 6 cm further left: a flat wall 3 m away also gives a 3 x 3, but no turning makes it
    carried = K @ (np.eye(3) + np.outer([0.10, 0.02, 0.15], wall)) @ np.linalg.inv(K)
    assert PB.turning(carried, FOCAL, CENTRE, SIZE)[1] > PB.CARRIED


def test_the_walls_are_where_the_light_finds_them_now(tmp_path):
    f = room_file(tmp_path)
    old = B.load(f)
    H = homography(R)
    assert PB.room(f, H) == ""
    new = B.load(f)
    q = np.random.default_rng(1).uniform([60, 40], [580, 320], (60, 2))
    p = np.c_[q, np.ones(60)] @ H.T
    (a, wa), (b, wb) = B.on_walls(old, q), B.on_walls(new, p[:, :2] / p[:, 2:])
    k = wa == wb
    assert k.mean() > 0.95 and np.abs(a[k] @ R.T * (np.linalg.norm(b[k], axis=1) / np.linalg.norm(a[k], axis=1))[:, None] - b[k]).max() < 2e-3
    assert np.allclose(np.array(new.axes), np.array(old.axes) @ R.T, atol=1e-5)
    PB.undo([f])
    assert np.allclose(B.load(f).walls[0][0], old.walls[0][0])


def test_a_carried_projector_leaves_the_room_model_alone_and_says_so(tmp_path):
    f = room_file(tmp_path)
    was = f.read_bytes()
    assert "Scan again" in PB.room(f, [[1.02, 0, 30], [0, 1.09, 0], [0, 0, 1]]) and f.read_bytes() == was


def test_the_form_goes_along(tmp_path):
    f = pillar(tmp_path)
    old = M.load(f)
    P = np.array([[old.focal, 0, old.centre[0]], [0, old.focal, old.centre[1]], [0, 0, 1.0]])
    H = homography(R, P)
    assert PB.form(f, H) == ""
    new = M.load(f)
    ys, xs = np.nonzero(old.data[5:-5, 5:-5, 2] > 0.99)
    at = np.stack([(xs + 5.5) * old.step, (ys + 5.5) * old.step, np.ones(len(xs))], 1) @ H.T
    q = at[:, :2] / at[:, 2:] / old.step
    m = ((q > 1) & (q < [new.data.shape[1] - 1, new.data.shape[0] - 1])).all(1)
    i = np.floor(q[m]).astype(int)
    assert (new.data[i[:, 1], i[:, 0], 2] > 0.5).mean() > 0.98
    X = np.linalg.inv(P) @ np.stack([(xs + 5.5) * old.step, (ys + 5.5) * old.step, np.ones(len(xs))]) * old.data[ys + 5, xs + 5, 1]
    assert np.abs(new.data[i[:, 1], i[:, 0], 1] - (R @ X)[2][m])[new.data[i[:, 1], i[:, 0], 2] > 0.99].max() < 0.02


def test_files_all_go_or_are_named(tmp_path):
    (tmp_path / "scan").mkdir()
    np.savez(tmp_path / "scan" / "decode.npz", px=np.full((4, 4), 100.0, np.float32), py=np.full((4, 4), 50.0, np.float32), ok=np.ones((4, 4), bool), size=np.array(SIZE))
    room_file(tmp_path)
    (tmp_path / "form.npz").write_bytes(b"broken")
    done, say = PB.files(tmp_path, tmp_path / "scan", homography(R))
    assert [p.name for p in done] == ["room3d.json", "decode.npz"] and "form.npz could not" in say[0]
    with np.load(tmp_path / "scan" / "decode.npz") as d:
        want = homography(R) @ [100, 50, 1]
        assert np.allclose([d["px"][0, 0], d["py"][0, 0]], want[:2] / want[2], atol=1e-3)
    PB.undo(done)
    with np.load(tmp_path / "scan" / "decode.npz") as d:
        assert (d["px"] == 100).all()
    assert json.loads((tmp_path / "room3d.json").read_text())["version"] == 1


def test_a_scan_that_cannot_be_saved_leaves_everything_as_it_was(tmp_path):
    import pytest

    from stage.mapping import putback as PB
    scan = tmp_path / "wall_scan" / "scan"
    scan.mkdir(parents=True)
    (scan / "decode.npz").write_bytes(b"old")

    def full(folder):
        (folder / "decode.npz").write_bytes(b"half")
        raise OSError("the disk is full")
    with pytest.raises(OSError):
        PB.files(tmp_path, scan, [[1, 0, 5], [0, 1, 0], [0, 0, 1]], full)
    assert (scan / "decode.npz").read_bytes() == b"old" and [p.name for p in scan.parent.iterdir()] == ["scan"]
