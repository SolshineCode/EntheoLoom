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
