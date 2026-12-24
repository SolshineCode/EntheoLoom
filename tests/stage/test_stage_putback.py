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


def test_the_turning_is_the_one_that_fits_best_on_the_wall():
    """A measured movement is never exact: here a small turn with a few px of error at the corners, as marks on a wall give it. The turning found must explain it as well as the true one
    does, and never worse than no turning at all."""
    import cv2
    rng = np.random.default_rng(5)
    small = rot(0.006, -0.004)
    grid = np.stack(np.meshgrid(np.linspace(0, SIZE[0], 5), np.linspace(0, SIZE[1], 4)), -1).reshape(-1, 2).astype(float)
    go = lambda H, p: (lambda q: q[:, :2] / q[:, 2:])(np.c_[p, np.ones(len(p))] @ np.asarray(H).T)
    for _ in range(20):
        H, _m = cv2.findHomography(grid, go(homography(small), grid) + rng.normal(0, 1.2, grid.shape), 0)
        got, rest = PB.turning(H, FOCAL, CENTRE, SIZE)
        true = np.median(np.linalg.norm(go(H, grid) - go(homography(small), grid), axis=1))
        assert rest < 2.0 * true + 0.3 and rest < np.median(np.linalg.norm(go(H, grid) - grid, axis=1)), (rest, true)
        assert np.abs(got - small).max() < 0.006


def test_the_walls_are_where_the_light_finds_them_now(tmp_path):
    f = room_file(tmp_path)
    old = B.load(f)
    H = homography(R)
    assert PB.room(f, H) == (True, "")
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
    done, words = PB.room(f, [[1.12, 0, -0.06 * SIZE[0]], [0, 1.12, -0.06 * SIZE[1]], [0, 0, 1]])          # pushed nearer: the picture shrinks, and no turning does that
    assert not done and "Scan again" in words and f.read_bytes() == was


def test_what_turning_explains_for_the_most_part_goes_along_and_the_rest_is_said(tmp_path):
    f = room_file(tmp_path)
    H = homography(rot(0.05, -0.02))
    H = np.array([[1.012, 0, 0], [0, 1.03, 0], [0, 0, 1]]) @ H                # turned, and carried a little
    _, rest = PB.turning(H, FOCAL, CENTRE, SIZE)
    assert rest > 0
    old = PB.CARRIED
    try:
        PB.CARRIED = rest * 0.8                                            # just beyond the limit, but far less than the movement
        done, words = PB.room(f, H)
    finally:
        PB.CARRIED = old
    assert done and "only to about" in words and "Scan again" in words


def test_the_form_goes_along(tmp_path):
    f = pillar(tmp_path)
    old = M.load(f)
    P = np.array([[old.focal, 0, old.centre[0]], [0, old.focal, old.centre[1]], [0, 0, 1.0]])
    H = homography(R, P)
    assert PB.form(f, H) == (True, "")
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


def test_the_whole_room_goes_along_with_its_light_walls_seat_and_rims(tmp_path):
    """space.npz, the room as one distance a projector pixel: two walls that meet in a corner, looked at by a projector that is then turned. Compared with what the turned one would see."""
    import cv2
    size, step, focal, centre = (640, 360), 2, 500.0, np.array([320.0, 400.0])
    walls = np.array([[0, 0, -1.0, 0, 0, 1.3], [-0.8, 0, -0.6, 0.35, 0, 1.0]])
    walls[:, :3] /= np.linalg.norm(walls[:, :3], axis=1)[:, None]
    K = np.array([[focal, 0, centre[0]], [0, focal, centre[1]], [0, 0, 1.0]])

    def seen(R, w=size[0] // step, h=size[1] // step, st=step):
        """(z, which wall) for each cell of a projector turned by R."""
        x, y = np.meshgrid((np.arange(w) + 0.5) * st, (np.arange(h) + 0.5) * st)
        ray = np.stack([(x - centre[0]) / focal, (y - centre[1]) / focal, np.ones_like(x)], -1)
        z = np.stack([(R @ q[3:]) @ (R @ q[:3]) / np.minimum(ray @ (R @ q[:3]), -1e-6) for q in walls])
        return z.min(0).astype(np.float32), z.argmin(0)
    R = cv2.Rodrigues(np.array([0.02, -0.035, 0.01]))[0]
    turn = K @ R @ np.linalg.inv(K)
    z, k = seen(np.eye(3))
    zf, kf = seen(np.eye(3), size[0], size[1], 1)
    edge = lambda k: np.where(k == 0, 1, -1) * np.minimum(cv2.distanceTransform((k == 0).astype(np.uint8), cv2.DIST_L2, 5) + cv2.distanceTransform((k == 1).astype(np.uint8), cv2.DIST_L2, 5), 64)
    paint = lambda k: np.stack([np.where(k == 0, 200, 40)] * 3, -1).astype(np.uint8)
    f = tmp_path / "space.npz"
    np.savez_compressed(f, version=1, z=z, broad=z, here=np.full(z.shape, 255, np.uint8), focal=focal, centre=centre, size=np.array(size, np.int32), step=step, pieces=k.astype(np.int16), light=paint(k),
                        unit=2.0, seat=np.array([0.6, 0.1, 0.1]), walls=walls, rim=np.rint(edge(kf) * 100).astype(np.int16), report="{}")
    done, say = PB.files(tmp_path, tmp_path / "none", turn)
    assert [p.name for p in done] == ["space.npz"] and not say
    with np.load(f) as q:
        now = {n: q[n] for n in q.files}
    want, kw = seen(R)
    inside = np.s_[25:-25, 25:-25]                                        # beyond the old picture nothing was measured
    off = np.abs(now["z"] / want - 1)[inside]
    assert np.median(off) < 0.002 and np.percentile(off, 98) < 0.02, (np.median(off), np.percentile(off, 98))
    assert (now["pieces"] == kw)[inside].mean() > 0.98 and (np.abs(now["light"].astype(int) - paint(kw)) < 60)[inside].mean() > 0.97
    rf = edge(seen(R, size[0], size[1], 1)[1])
    assert np.median(np.abs(now["rim"] / 100.0 - rf)[50:-50, 50:-50]) < 1.5
    assert np.allclose(now["seat"], R @ [0.6, 0.1, 0.1]) and np.allclose(now["walls"][:, :3], walls[:, :3] @ R.T) and np.allclose(now["walls"][:, 3:], walls[:, 3:] @ R.T)
    assert now["light"].dtype == np.uint8 and now["rim"].dtype == np.int16 and float(now["unit"]) == 2.0
    PB.undo(done)
    with np.load(f) as q:
        assert (q["z"] == z).all()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["space.npz"]
