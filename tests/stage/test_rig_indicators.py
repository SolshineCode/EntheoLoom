"""stage.rig.indicators: the seven lights, each made wrong on purpose in a made-up room, and only that one."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage.rig import indicators as I, light as L, markers as MK  # noqa: E402
from test_rig_picture import room  # noqa: E402


def lights(r, cam, scan, stirred=False):
    size = tuple(cam.light.size)
    a = [cam.photo(p, 4) for p in (L.flat(size, 0), L.flat(size, MK.LEVEL), MK.pattern(size, "large"))]
    out = I.read(*a, size, scan, stirred)
    assert [x["name"] for x in out["lights"]] == list(I.NAMES) and all(x["words"][-1] in ".?" and x["state"] in I.WORST for x in out["lights"]), out["lights"]
    return out, {x["name"]: x for x in out["lights"]}


def states(d):
    return {k: v["state"] for k, v in d.items()}


GOOD = dict.fromkeys(I.NAMES, "good")


def test_all_is_well():
    out, d = lights(*room())
    assert states(d) == GOOD, d
    assert I.worst(out["lights"]) == "good" and out["arrows"] == []


def test_without_a_scan_it_says_what_it_cannot_know():
    r, cam, _ = room()
    _, d = lights(r, cam, None)
    assert states(d) == dict(GOOD, way="none", fits="none", webcam="none") and "70 seconds" in d["fits"]["words"]


def test_no_light_at_all():
    r, cam, s = room()
    r.light, r._still = 0.0004, (None, None)
    out, d = lights(r, cam, s)
    assert d["light"]["state"] == "stop" and set(states(d).values()) == {"stop", "none"} and I.worst(out["lights"]) == "stop"


@pytest.mark.parametrize("look,side,arrow,word", [((0.0, -0.20, 2.0), "top", "up", "back"), ((0.0, -1.15, 2.0), "bottom", "down", "forward"), ((0.65, -0.68, 2.0), "left", "left", "to the left"),
                                                 ((-0.75, -0.68, 2.0), "right", "right", "to the right")])
def test_cut_off_at_one_side_it_says_which_way(look, side, arrow, word):
    r, cam, s = room(look=look)
    out, d = lights(r, cam, s)
    assert d["whole"]["state"] == "look" and side in d["whole"]["words"] and word in d["whole"]["words"] and arrow in out["arrows"] and len(out["arrows"]) <= 2, d["whole"]


def test_a_person_or_a_new_thing_in_the_light():
    r, cam, s = room()
    _, d = lights(r, cam, s, stirred=True)
    assert d["way"]["state"] == "look" and "moves" in d["way"]["words"]
    r, cam, s = room()
    uv, lit, on, thing, paint = r._map(False)
    h, w = lit.shape
    paint = paint.copy()
    paint[int(.55 * h):int(.9 * h), int(.62 * w):int(.8 * w)] *= 0.12                 # a dark coat hung there
    r._maps[(False, False)] = (uv, lit, on, thing, paint)
    _, d = lights(r, cam, s)
    assert d["way"]["state"] == "look" and "lower right" in d["way"]["words"], d["way"]


def test_room_light_and_blur():
    r, cam, s = room(ambient=0.06)
    assert lights(r, cam, s)[1]["dark"]["state"] == "look"
    r, cam, s = room(ambient=0.5)
    assert lights(r, cam, s)[1]["dark"]["state"] == "stop"


def test_blur_is_measured_on_the_squares_themselves():
    import cv2
    size, lay = (1920, 1080), MK.layout((1920, 1080))
    sharp, ids = MK.pattern(size).astype(np.float32), np.arange(lay.count)
    got = MK.Reading(lay, ids, lay.corners(ids), size, size, 0)
    keeps = [I._crisp(got, cv2.GaussianBlur(sharp, (0, 0), b), np.zeros_like(sharp)) for b in (0.8, 3.0, 8.0, 14.0)]
    assert keeps[0] > 0.9 and keeps == sorted(keeps, reverse=True) and keeps[1] > I.SOFT > keeps[2] and keeps[3] < I.BLURRED, keeps


def test_a_moved_picture_and_a_moved_webcam_are_two_lights():
    out, d = lights(*room("shove"))
    assert states(d) == dict(GOOD, fits="stop") and "17 projector pixels too far" in d["fits"]["words"] and out["fit"]["turn"]
    out, d = lights(*room(carry=(0.12, -0.05, 0.08)))
    assert states(d) == dict(GOOD, webcam="look") and "changes nothing on the wall" in d["webcam"]["words"]
