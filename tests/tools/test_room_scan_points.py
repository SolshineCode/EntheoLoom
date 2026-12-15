"""Scan-assisted calibration points (tools/room_scan.py `points`, stage.mapping.objscan): the simulated room of
test_room_scan.py with a box standing in front of the wall. No camera, no window: the "photos" are computed."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT), str(Path(__file__).resolve().parent)]
import room_scan as rs  # noqa: E402
from stage.mapping import objscan  # noqa: E402
from test_room_scan import CAM, PROJ, shoot  # noqa: E402

BOX = (slice(90, 190), slice(200, 330))               # camera rows, columns the box's front face covers
BOX_SHIFT = (41.0, -13.0)                             # what standing off the wall does to its projector pixels


def box_room():
    cam_quad = np.float32([[60, 40], [420, 28], [438, 244], [48, 236]])
    proj_quad = np.float32([[0, 0], [PROJ[0], 0], [PROJ[0], PROJ[1]], [0, PROJ[1]]])
    H = cv2.getPerspectiveTransform(cam_quad, proj_quad)
    ys, xs = np.mgrid[0:CAM[1], 0:CAM[0]]
    p = cv2.perspectiveTransform(np.stack([xs, ys], -1).astype(np.float32).reshape(-1, 1, 2), H).reshape(CAM[1], CAM[0], 2)
    px, py = p[..., 0].copy(), p[..., 1].copy()
    box = np.zeros(px.shape, bool)
    box[BOX] = True
    px[box] += BOX_SHIFT[0]
    py[box] += BOX_SHIFT[1]
    seen = (px >= 0) & (px < PROJ[0]) & (py >= 0) & (py < PROJ[1])
    return px, py, box, seen


@pytest.fixture(scope="module")
def capture(tmp_path_factory):
    """A capture folder as `room_scan.py capture` leaves it, from the simulated room."""
    out = tmp_path_factory.mktemp("scan")
    px, py, box, seen = box_room()
    rng = np.random.default_rng(5)
    none = np.zeros_like(box)
    for name, img in rs.patterns(*PROJ):
        cv2.imwrite(str(out / f"{name}.png"), shoot(img, px, py, seen, none, rng))
    colour = np.full((CAM[1], CAM[0], 3), 190, np.uint8)
    colour[box] = (200, 205, 210)
    cv2.imwrite(str(out / "colour.png"), colour)
    (out / "scan.json").write_text(json.dumps(dict(size=PROJ)), encoding="utf-8")
    return dict(out=out, px=px, py=py, box=box, seen=seen)


def test_points_writes_the_photo_and_the_decode(capture):
    out = capture["out"]
    info = rs.points(out)
    assert (out / "photo.jpg").stat().st_size > 1000 and (out / "decode.npz").exists()
    assert info["size"] == list(PROJ) and info["photo"] == [CAM[0], CAM[1]] and 0.5 < info["trusted"] <= 1.0
    scan = objscan.load(out)
    assert scan.size == PROJ and scan.photo == (CAM[0], CAM[1]) and scan.px.shape == (CAM[1], CAM[0])
    assert rs.main(["points", str(out)]) is None            # the command line does the same


def test_lookup_gives_the_projector_pixel_under_a_camera_pixel(capture):
    scan = objscan.load(rs.points(capture["out"]) and capture["out"])
    px, py = capture["px"], capture["py"]
    worst = 0.0
    for cx, cy in ((230, 120), (300, 150), (215, 105), (100, 60), (400, 200)):       # three on the box, two on the wall
        got = objscan.lookup(scan, cx, cy)
        err = max(abs(got["x"] - px[cy, cx]), abs(got["y"] - py[cy, cx]))
        worst = max(worst, err)
        assert got["n"] >= 5 and got["spread"] <= rs.STRIPE
    assert worst <= 3.0, worst                               # good to about 2 px before nudging, as the plan says
    assert rs.lookup is objscan.lookup


def test_lookup_refuses_an_edge_and_a_place_the_projector_does_not_reach(capture):
    scan = objscan.load(capture["out"]) if (capture["out"] / "decode.npz").exists() else objscan.load(rs.points(capture["out"]) and capture["out"])
    with pytest.raises(ValueError, match="edge"):
        objscan.lookup(scan, 200, 140)                       # half on the box, half on the wall behind it
    with pytest.raises(ValueError, match="does not reach|not light"):
        objscan.lookup(scan, 10, 10)                         # outside the projected frame
    for bad in ((-5, 10), (CAM[0] + 3, 10), (float("nan"), 3)):
        with pytest.raises(ValueError):
            objscan.lookup(scan, *bad)


def test_a_missing_or_broken_scan_says_so(tmp_path, capture):
    with pytest.raises(ValueError, match="no scan"):
        objscan.load(tmp_path)
    (tmp_path / "decode.npz").write_bytes(b"junk")
    (tmp_path / "photo.jpg").write_bytes(b"junk")
    with pytest.raises(ValueError, match="could not be read"):
        objscan.load(tmp_path)
    box = objscan.ScanBox(tmp_path / "nothing")
    assert box.info() is None and box.photo() is None
    with pytest.raises(ValueError, match="no scan"):
        box.lookup(1, 2)
    rs.points(capture["out"])
    box = objscan.ScanBox(capture["out"])
    info = box.info()
    assert info["size"] == list(PROJ) and info["photo"] == [CAM[0], CAM[1]] and isinstance(info["stamp"], int)
    assert box.photo()[:2] == b"\xff\xd8" and box.lookup(230, 120)["n"] >= 5
    assert box.info() == info                                # read once, not at every question


# ------------------------------------------------------------------ review before the push

def _write_scan(folder, px, py, ok, size=(160, 120)):
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "decode.npz", px=px, py=py, ok=ok, size=np.array(size, np.int32))
    (folder / "photo.jpg").write_bytes(b"\xff\xd8\xff\xd9")


def test_a_decode_with_values_that_are_not_numbers_never_answers_with_one(tmp_path):
    ys, xs = np.mgrid[0:60, 0:80]
    px, py = (xs * 2.0).astype(np.float32), (ys * 2.0).astype(np.float32)
    px[20:40, 30:50] = np.nan
    py[5:9, 5:9] = np.inf
    _write_scan(tmp_path, px, py, np.ones((60, 80), bool))
    scan = objscan.load(tmp_path)
    assert not scan.ok[20:40, 30:50].any() and not scan.ok[5:9, 5:9].any() and scan.ok[50, 70]
    with pytest.raises(ValueError, match="does not reach"):
        objscan.lookup(scan, 40, 30)                         # all of it broken: no answer, never NaN
    for cx, cy in ((29, 30), (51, 20), (10, 7), (70, 50)):   # beside the broken patch: the good pixels answer
        got = objscan.lookup(scan, cx, cy)
        assert np.isfinite([got["x"], got["y"], got["spread"]]).all() and abs(got["x"] - 2 * cx) < 0.5, (cx, cy, got)
    scan.px[50, 70] = np.nan                                 # even one that slipped past loading
    got = objscan.lookup(scan, 70, 50)
    assert np.isfinite([got["x"], got["y"]]).all()


def test_a_decode_is_checked_by_its_headers_before_anything_is_unpacked(tmp_path, monkeypatch):
    import io
    import zipfile
    good = np.zeros((60, 80), np.float32)

    def npz(**arrays):
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        (tmp_path / "decode.npz").write_bytes(buf.getvalue())
        (tmp_path / "photo.jpg").write_bytes(b"\xff\xd8\xff\xd9")

    size = np.array([160, 120], np.int32)
    loaded = []
    real = zipfile.ZipFile.read
    monkeypatch.setattr(zipfile.ZipFile, "read", lambda self, *a, **k: loaded.append(a) or real(self, *a, **k))
    real_open = zipfile.ZipExtFile.read
    monkeypatch.setattr(zipfile.ZipExtFile, "read", lambda self, n=-1: loaded.append(n) or real_open(self, n))
    cases = dict(huge=dict(px=np.zeros((9000, 9000), np.float32), py=good, ok=good > 1, size=size),          # 300 MB unpacked, 300 KB packed
                 dims=dict(px=np.zeros((4, 60, 80), np.float32), py=good, ok=good > 1, size=size),
                 kind=dict(px=good.astype(np.complex64), py=good, ok=good > 1, size=size),
                 okkind=dict(px=good, py=good, ok=good, size=size),
                 mismatch=dict(px=good, py=np.zeros((61, 80), np.float32), ok=good > 1, size=size),
                 missing=dict(px=good, py=good, size=size),
                 extra=dict(px=good, py=good, ok=good > 1, size=size, more=np.zeros((5000, 5000), np.float32)),
                 bigsize=dict(px=good, py=good, ok=good > 1, size=np.zeros(10 ** 6, np.int32)))
    for name, arrays in cases.items():
        npz(**arrays)
        loaded.clear()
        with pytest.raises(ValueError, match="could not be read"):
            objscan.load(tmp_path)
        most = max([n for n in loaded if isinstance(n, int)] + [0])
        assert most <= 4096 and not [a for a in loaded if not isinstance(a, int)], (name, loaded[:6])     # only headers were read
    npz(px=good.astype(np.float64), py=good, ok=good > 1, size=size)        # float64 is fine, and so is the plain case
    assert objscan.load(tmp_path).px.dtype == np.float32
