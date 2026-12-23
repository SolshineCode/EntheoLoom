"""A photo from another place in automatic mapping: it adds what the webcam cannot see, and changes nothing when it does not fit.
Simulated rooms; no projector, no camera, no graphics card."""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from PIL import Image  # noqa: E402

from stage.mapping import automap as A  # noqa: E402
from stage.rig import markers as MK, sim  # noqa: E402
from test_stage_automap import Rig as Base  # noqa: E402

SIZE = (1280, 800)
WHERE = dict(right=dict(camera_at=(0.7, -0.4, -0.2)), left=dict(camera_at=(-0.8, -0.9, 0.1)))


class Rig(Base):
    """As in the scan's tests, with a projector big enough for the markers, and a scan that is worked out, not acted."""

    def __init__(self, folder, **kw):
        super().__init__(folder, **kw)
        self.store.attach_output(None, SIZE)

    def scanned(self, part=lambda px, py: np.ones(px.shape, bool), scene=None):
        """Put a finished scan of the room in place, seen only where `part` says."""
        from stage.rig import find, lens as LN
        r = sim.Room(scene or self.scene, projector=SIZE, camera=(960, 540), k1=0.0)
        px, py, lit = r.truth()
        ok = lit & part(px, py)
        scan = dict(px=px.astype(np.float32), py=py.astype(np.float32), ok=ok, size=SIZE, sigma=np.full(px.shape, 0.1, np.float32),
                    white=np.where(lit, 200.0, 5.0).astype(np.float32), black=np.zeros(px.shape, np.float32), photo=np.zeros((*px.shape, 3)), why=[], seconds=60.0, lit=float(lit.mean()), trusted=1.0, outliers=0, discarded=0, noise=0.5)
        lens = LN.straight((960, 540))
        a = self.auto
        a._keep(scan, dict(lens=lens, sure=True, words="ok"), "s1")
        a.scan, a.lens, a.scan_id, a.have_scan, a.phase = scan, lens, "s1", True, "review"
        a.proposals = [a._plain(dict(p, match=None)) for p in find.propose(scan, lens)]
        return self.got()


def photo(scene="objects", where="right", kind="large", pattern=None, **kw):
    r = sim.Room(scene, **{**dict(projector=SIZE, camera=(1400, 1050), k1=0.02, noise=2.5, blur=0.8, look=(0.0, -0.65, 2.0)), **WHERE[where], **kw})
    r.display.b = MK.pattern(SIZE, kind) if pattern is None else pattern
    r.display.start = -9.0
    b = io.BytesIO()
    Image.fromarray(np.repeat(r.picture(0.0)[..., None], 3, 2)).save(b, "JPEG", quality=90)
    return b.getvalue()


@pytest.fixture(scope="module")
def shots():
    return dict(right=photo(), left=photo(where="left"), other=photo("corner"), wall=photo(pattern=np.full(SIZE[::-1], 200, np.uint8)))


def add(rig, data):
    rig.auto.add_photo(data)
    rig.wait()
    return rig.got()


def names(d):
    return [p["name"] for p in d["proposals"]]


def test_a_photo_adds_what_the_webcam_could_not_see(tmp_path, shots, capsys):
    rig = Rig(tmp_path)
    before = rig.scanned(lambda px, py: px < 700)                             # the right half is hidden from the webcam
    d = add(rig, shots["right"])
    with capsys.disabled():
        print("\n  " + d["photo_words"] + "\n  " + d["seen"] + "\n  " + str(names(d)))
    assert d["phase"] == "review" and names(d)[:len(before["proposals"])] == names(before), "what was there is untouched"
    new = [p for p in d["proposals"] if p.get("view") == 1]
    assert new and all(p["name"].startswith("Photo 1") for p in new) and "agree" in d["photo_words"] and "adds" in d["photo_words"]
    box = max(new, key=lambda p: np.mean([c[0] for c in p["surface"]["corners"]]))
    assert np.mean([c[0] for c in box["surface"]["corners"]]) > 700, "it lies where the webcam saw nothing"
    assert d["photos"][0]["check"]["verdict"] == "same" and rig.auto.photo(1)[:2] == b"\xff\xd8" and rig.auto.photo(2) is None
    # its surfaces are changed and used like any other
    i = names(d).index(new[0]["name"])
    d = rig.do("set", i=i, cols=2, rows=2)
    assert d["proposals"][i]["cols"] == 2 and d["proposals"][i]["view"] == 1
    rig.do("apply")
    assert len(rig.surfaces) == len(d["proposals"])


def test_a_photo_that_shows_nothing_new_adds_nothing(tmp_path, shots):
    rig = Rig(tmp_path)
    before = rig.scanned()
    d = add(rig, shots["left"])
    assert names(d) == names(before) and "nothing new" in d["photo_words"] and len(d["photos"]) == 1 and "from two places" in d["seen"]


@pytest.mark.parametrize("which, words", [("wall", "could not be read"), ("bent", "does not fit the webcam's scan")])
def test_a_photo_that_does_not_match_changes_nothing(tmp_path, shots, which, words):
    rig = Rig(tmp_path)
    rig.scanned()
    if which == "bent":                                                    # the projector was knocked and refocused since
        s = rig.auto.scan
        x, y = s["px"].copy(), s["py"].copy()
        s["px"], s["py"] = x + 60 * np.sin(y / 90.0), y + 45 * np.cos(x / 120.0)
    before = rig.got()
    d = add(rig, shots["wall" if which == "wall" else "right"])
    assert words in d["photo_words"] and "Nothing was changed" in d["photo_words"]
    assert d["proposals"] == before["proposals"] and d["photos"] == [] and d["phase"] == before["phase"] and not list(tmp_path.glob("photos/*"))


def test_without_a_webcam_photos_alone_find_the_wall_and_check_each_other(tmp_path, shots):
    rig = Rig(tmp_path)
    d = add(rig, shots["right"])
    assert d["phase"] == "review" and "Wall" in names(d) and d["photos"][0]["check"] is None and rig.opened == 0
    d = add(rig, shots["left"])
    assert d["photos"][1]["check"]["verdict"] == "same" and d["phase"] == "review"
    d = rig.do("forget", i=1)
    assert len(d["photos"]) == 1 and all(p["view"] == 1 for p in d["proposals"]) and rig.auto.photo(1) is not None
    with pytest.raises(ValueError, match="no such photo"):
        rig.do("forget", i=4)


def test_a_new_scan_and_a_bad_file(tmp_path, shots):
    rig = Rig(tmp_path)
    with pytest.raises(ValueError, match="HEIC"):
        rig.auto.add_photo(b"\0\0\0\x18ftypheic" + b"\0" * 64)
    with pytest.raises(ValueError, match="empty"):
        rig.auto.add_photo(b"")
    assert rig.got()["phase"] == "idle" and rig.got()["photos"] == []
    add(rig, shots["right"])
    rig.auto.photos *= A.MAX_PHOTOS
    with pytest.raises(ValueError, match="at most"):
        rig.auto.add_photo(shots["right"])


def test_the_still_pattern_is_put_up_and_taken_down(tmp_path):
    rig = Rig(tmp_path)
    for bad in (dict(op="still"), dict(op="still", on=1), dict(op="still", on=True, kind="tiny"), dict(op="forget", i=0)):
        with pytest.raises(ValueError):
            rig.auto.command(dict(bad, cmd="automap"))
    rig.why = "a recording is running"
    with pytest.raises(ValueError, match="recording"):
        rig.do("still", on=True)
    rig.why = ""
    rig.do("still", on=True, kind="small", wait=False)
    d = rig.got()
    assert d["still"] == "small" and d["preview"] is False and rig.auto.packet()["still"] == "small"
    import time
    end = time.time() + 10
    wall = rig.store.wall
    while time.time() < end and not (wall.up and wall._b is not None and wall._b.max() > 0):
        wall.frame(0, SIZE)
        time.sleep(0.01)
    assert np.array_equal(wall._b, MK.pattern(SIZE, "small"))
    rig.store.dark = True
    rig.auto.tick()
    assert not wall.up and rig.got()["still"] is None, "BLACKOUT takes it down"


def test_the_photos_words_reach_the_panel_as_json(tmp_path, shots):
    rig = Rig(tmp_path)
    add(rig, shots["right"])
    d = json.loads(rig.auto.api()[1])
    assert set(d["photos"][0]) >= {"title", "markers", "of", "share", "check", "size"} and "view" not in d["photos"][0]
