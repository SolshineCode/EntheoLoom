"""tools/room_scan.py against a simulated room: a camera that sees a wall at a slant, with two "leaves" standing off it
(their projector pixels are shifted, as parallax does) in front of the lower left."""
import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import room_scan as rs  # noqa: E402
from stage.mapping import surfaces as sf  # noqa: E402

PROJ = (640, 400)
CAM = (480, 270)
SHIFT = (-34.0, 9.0)                      # what standing off the wall does to a leaf's projector position


def leaf_mask(shape, centre, axes, angle):
    m = np.zeros(shape, np.uint8)
    cv2.ellipse(m, centre, axes, angle, 0, 360, 1, -1)
    return m.astype(bool)


def room():
    """(px, py): the projector pixel each camera pixel sees; leaves: camera mask; seen: inside the projected frame."""
    cam_quad = np.float32([[60, 40], [420, 28], [438, 244], [48, 236]])
    proj_quad = np.float32([[0, 0], [PROJ[0], 0], [PROJ[0], PROJ[1]], [0, PROJ[1]]])
    H = cv2.getPerspectiveTransform(cam_quad, proj_quad)
    ys, xs = np.mgrid[0:CAM[1], 0:CAM[0]]
    pts = np.stack([xs, ys], -1).astype(np.float32).reshape(-1, 1, 2)
    p = cv2.perspectiveTransform(pts, H).reshape(CAM[1], CAM[0], 2)
    px, py = p[..., 0].copy(), p[..., 1].copy()
    leaves = leaf_mask(px.shape, (130, 170), (34, 18), 30) | leaf_mask(px.shape, (215, 196), (26, 15), -40)
    px[leaves] += SHIFT[0]
    py[leaves] += SHIFT[1]
    seen = (px >= 0) & (px < PROJ[0]) & (py >= 0) & (py < PROJ[1])
    return px, py, leaves, seen


def shoot(pattern, px, py, seen, leaves, rng):
    """What the camera would see of one projector picture: reflectance, ambient light and noise."""
    refl = np.where(leaves, 0.45, 0.8)
    xi, yi = np.clip(px.astype(int), 0, PROJ[0] - 1), np.clip(py.astype(int), 0, PROJ[1] - 1)
    light = np.where(seen, pattern[yi, xi] / 255.0, 0.0)
    img = 255 * (0.08 + refl * light * 0.85) + rng.normal(0, 3, px.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def scanned():
    px, py, leaves, seen = room()
    rng = np.random.default_rng(3)
    shots = {name: shoot(img, px, py, seen, leaves, rng) for name, img in rs.patterns(*PROJ)}
    colour = np.full((CAM[1], CAM[0], 3), 190, np.uint8)          # BGR, the room lit white
    colour[leaves] = (40, 130, 50)
    colour[~seen] = (10, 10, 10)
    return dict(px=px, py=py, leaves=leaves, seen=seen, shots=shots, colour=colour, decoded=rs.decode(shots, PROJ))


def test_the_patterns_start_white_and_black_and_pair_every_stripe_with_its_inverse():
    pats = rs.patterns(*PROJ)
    names = [n for n, _ in pats]
    assert names[:2] == ["white", "black"] and len(set(names)) == len(names)
    by = dict(pats)
    for n in names:
        assert by[n].shape == (PROJ[1], PROJ[0])
        if n.endswith("+"):
            assert np.array_equal(by[n], 255 - by[n[:-1] + "-"])


def test_decoding_recovers_where_each_camera_pixel_looks(scanned):
    dx, dy, ok = scanned["decoded"]
    seen = scanned["seen"]
    assert ok[seen].mean() > 0.9 and ok[~seen].mean() < 0.02
    good = ok & seen
    assert np.percentile(np.abs(dx - scanned["px"])[good], 98) <= rs.STRIPE
    assert np.percentile(np.abs(dy - scanned["py"])[good], 98) <= rs.STRIPE


def test_the_wall_is_fitted_and_what_stands_off_it_is_found(scanned):
    dx, dy, ok = scanned["decoded"]
    H = rs.fit_wall(dx, dy, ok)
    off = rs.off_wall(dx, dy, ok, H, tol=12)
    leaves, seen = scanned["leaves"], scanned["seen"]
    assert off[leaves & ok].mean() > 0.95
    assert off[~leaves & seen & ok].mean() < 0.01


def test_only_green_things_are_leaves_unless_asked_for_everything(scanned):
    g = rs.greenish(scanned["colour"])
    assert g[scanned["leaves"]].all() and not g[~scanned["leaves"]].any()


def test_each_leaf_becomes_a_surface_stage_accepts_placed_where_the_projector_must_light_it(scanned):
    dx, dy, ok = scanned["decoded"]
    px, py, leaves = scanned["px"], scanned["py"], scanned["leaves"]
    found = rs.find_leaves(scanned["shots"], scanned["colour"], PROJ, min_area=200)
    polys = found["polygons"]
    assert len(polys) == 2 and all(3 <= len(p) <= 8 for p in polys)
    lit = np.zeros((PROJ[1], PROJ[0]), np.uint8)
    for p in polys:
        cv2.fillPoly(lit, [np.int32(p)], 1)
    want = np.zeros_like(lit)
    ys, xs = np.nonzero(leaves & scanned["seen"])
    for x, y in zip(px[ys, xs].astype(int), py[ys, xs].astype(int)):
        cv2.circle(want, (int(x), int(y)), 2, 1, -1)
    inter = np.logical_and(lit, want).sum()
    assert inter / np.logical_or(lit, want).sum() > 0.7

    base = [sf.new_surface(3, PROJ)]
    out = rs.leaf_surfaces(polys, base, PROJ)
    assert out[0] == base[0] and [s["id"] for s in out[1:]] == [4, 5]
    cmd = sf.validate_cmd(dict(cmd="surf", op="replace", surfaces=out), output=PROJ)
    for s, p in zip(cmd["surfaces"][1:], polys):
        assert s["shape"] == "poly" and s["content"] == "solid" and len(s["mask"]) == len(p)


def test_a_scan_with_nothing_off_the_wall_finds_no_leaves_and_leaves_the_layout_alone():
    px, py, _, seen = room()
    flat = np.zeros_like(seen)
    ys, xs = np.mgrid[0:CAM[1], 0:CAM[0]]
    cam_quad = np.float32([[60, 40], [420, 28], [438, 244], [48, 236]])
    H = cv2.getPerspectiveTransform(cam_quad, np.float32([[0, 0], [PROJ[0], 0], list(PROJ), [0, PROJ[1]]]))
    p = cv2.perspectiveTransform(np.stack([xs, ys], -1).astype(np.float32).reshape(-1, 1, 2), H).reshape(CAM[1], CAM[0], 2)
    rng = np.random.default_rng(4)
    shots = {n: shoot(i, p[..., 0], p[..., 1], seen, flat, rng) for n, i in rs.patterns(*PROJ)}
    found = rs.find_leaves(shots, np.full((CAM[1], CAM[0], 3), 190, np.uint8), PROJ)
    assert found["polygons"] == []


@pytest.mark.parametrize("show,content,mode", [("solid", "solid", "full"), ("picture", "main", "span"), ("glow", "glow", "full")])
def test_leaves_can_show_a_colour_the_picture_or_an_edge_glow(show, content, mode):
    """Only the picture follows the music: a mapped surface's own colour is steady."""
    poly = [[10.0, 10.0], [90.0, 20.0], [60.0, 80.0]]
    s = sf.validate_cmd(dict(cmd="surf", op="replace", surfaces=rs.leaf_surfaces([poly], [], PROJ, show=show)), output=PROJ)["surfaces"][0]
    assert s["content"] == content and s["source"]["mode"] == mode and (content != "glow" or s["glow"] > 0)
