"""stage.rig.drift.turned: when the picture is moved back onto the wall, everything that is seen must go along. It once moved the corners and left every cut-out where it was."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage.mapping import measured as MS, surfaces as S  # noqa: E402
from stage.rig import drift as D, fit, sim  # noqa: E402

SIZE = (640, 400)
TURN = np.array([[1.01, 0.012, 9.0], [-0.008, 0.99, -6.0], [1e-5, -2e-5, 1.0]])
LEAF = [[200.0, 90.0], [330.0, 80.0], [420.0, 180.0], [340.0, 300.0], [210.0, 260.0]]
HOLE = [[270.0, 150.0], [320.0, 150.0], [320.0, 200.0], [270.0, 200.0]]


def go(p, turn=TURN):
    q = np.c_[np.asarray(p, float), np.ones(len(p))] @ np.asarray(turn).T
    return q[:, :2] / q[:, 2:]


def leaf(**kw):
    return dict(S.new_surface(1, SIZE, corners=[[180, 70], [440, 70], [440, 320], [180, 320]]), cut=dict(rings=[LEAF, HOLE]), **kw)


def test_a_cut_out_moves_with_its_holes_and_so_does_what_the_scan_had_found():
    s = MS.mark(S.clean_surface(leaf(), SIZE), "x")
    t = D.turned(s, TURN.tolist(), SIZE)
    for was, now in zip((LEAF, HOLE), t["cut"]["rings"]):
        assert np.abs(go(was) - now).max() < 0.02
    assert np.abs(go(s["corners"]) - t["corners"]).max() < 0.02 and not MS.edited(t), "still as the scan found it, only elsewhere"


def test_what_ends_at_the_pictures_edge_goes_on_ending_there():
    wall = [[0.0, 0.0], [640.0, 0.0], [640.0, 210.0], [300.0, 260.0], [0.0, 240.0]]
    s = dict(S.new_surface(1, SIZE), cut=dict(rings=[wall]))
    t = D.turned(s, TURN.tolist(), SIZE)
    r = np.array(t["cut"]["rings"][0])
    assert np.allclose(r[0], [0, 0]) and np.allclose(r[1], [640, 0]) and r[2][0] == 640 and r[4][0] == 0, "no dark strip along the edge"
    assert np.abs(r[3] - go([wall[3]])[0]).max() < 0.02 and np.allclose(t["corners"], S.full_quad(SIZE))
    beyond = D.moved_places([[-40.0, 100.0], [700.0, 100.0]], TURN, SIZE)
    assert beyond[0][0] <= -40 and beyond[1][0] >= 700, "corners outside the picture stay outside"


def test_no_field_with_projector_places_can_be_forgotten():
    """Every field a surface can have is in one of the two lists, and every one that holds places is moved."""
    warp = dict(on=True, cols=2, rows=2, curve="smooth", pts=[[x / 2, y / 2 + 0.05 * (x == 1)] for y in range(3) for x in range(3)])
    full = dict(leaf(warp=warp, warp_b=dict(warp, curve="straight")), shape="poly", mask=[[190, 80], [430, 80], [430, 310], [190, 310]], **{k: v for k, v in S.EXTRAS.items()})
    full.update(look="lines", role="object", inset=2.0, surround="border", surround_width=9.0, surround_level=0.5, boost=2.0)
    s = MS.mark(S.clean_surface(full, SIZE, strict=True), "x")
    assert not set(S.PLACES) & set(S.NO_PLACES) and set(S.EXTRAS) <= set(S.NO_PLACES)
    assert set(s) <= set(S.PLACES) | set(S.NO_PLACES), "a new field: say in stage.mapping.surfaces whether it holds places, and move it in stage.rig.drift.turned"
    assert set(S.PLACES) <= set(s)
    t = D.turned(s, TURN.tolist(), SIZE)
    for k in ("corners", "mask", "cut", "auto"):
        assert t[k] != s[k], k
    uv = np.random.default_rng(1).random((50, 2))
    for k in ("warp", "warp_b"):
        a, b = (fit.places(dict(x, warp=x[k], cut=None, shape="quad"), uv) for x in (s, t))
        assert np.abs(go(a) - b).max() < 0.6, k
    for k in S.NO_PLACES:
        assert t.get(k) == s.get(k), k


def test_out_of_reach_is_refused():
    assert D.turned(leaf(), [[1, 0, 900], [0, 1, 0], [0, 0, 1]], SIZE) is None


@pytest.fixture(scope="module")
def draw():
    pytest.importorskip("moderngl")
    from stage.rig.stage_picture import StagePicture
    try:
        d = StagePicture()
    except Exception as ex:                                               # noqa: BLE001
        pytest.skip(f"no graphics: {ex}")
    yield d
    d.close()


def test_the_light_itself_is_back_on_its_place_after_the_correction(draw, capsys):
    """Measured on the picture, as a photo of the wall shows it: Stage's own drawing of a cut-out, on a wall whose projector was shoved."""
    r = sim.Room("flat", projector=SIZE, camera=(640, 360), noise=0.0, events=[dict([("kind", "shove"), ("from", 5.0)])], shove=(0.02, -0.012, 0.006))

    def lit(surface):
        pic = draw(fit.store_of(surface, SIZE), np.full((90, 160, 3), 255, np.uint8), SIZE)
        r.display.fade(pic, 0.5)
        r.clock.sleep(0.5)
        return r.picture(r.clock.now()).max(-1) > 90
    s = S.clean_surface(leaf(), SIZE)
    before = lit(s)
    r.clock.t = 6.0
    q = np.random.default_rng(1).uniform([40, 40], [600, 360], (60, 2))
    import cv2
    H = cv2.findHomography(q, r.proj_pixel(r.wall_at(q), True))[0]
    shoved, back = lit(s), lit(D.turned(s, H.tolist(), SIZE))
    beside = [np.logical_xor(before, x).sum() / before.sum() for x in (shoved, back)]
    with capsys.disabled():
        print(f"\n  light beside its place: {beside[0]:.1%} after the shove, {beside[1]:.1%} after the correction")
    assert before.sum() > 5000 and beside[0] > 0.10 and beside[1] < 0.02
