"""Several webcam positions put together into one map of the room, from the panel's side. Simulated; no projector, no camera."""
import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage.mapping import automap as A, cutout as K, measured as MS  # noqa: E402
from test_rig_planes import PROJ, leaf_truth, leaf_view  # noqa: E402
from test_stage_automap import Rig as Base  # noqa: E402

PLACES = [(0.75, -0.55, -0.1), (0.80, -0.62, -0.1)]


def shelve(folder, places=PLACES):
    """Keep finished scans as the job does, the last one the newest."""
    for k, at in enumerate(places):
        v, r, _ = leaf_view(at)
        f = folder / "scans" / f"20261222-12000{k}"
        f.mkdir(parents=True)
        np.savez_compressed(f / "decode.npz", px=v["px"], py=v["py"], ok=v["ok"], size=np.array(PROJ, np.int32))
        np.savez_compressed(f / "quality.npz", sigma=v["sigma"], white=v["white"], black=v["black"])
        cv2.imwrite(str(f / "photo.jpg"), v["photo"][..., ::-1])
    return r


class Rig(Base):
    def __init__(self, folder, **kw):
        super().__init__(folder, **kw)
        self.store.attach_output(None, PROJ)


def test_the_room_is_put_together_shown_with_what_nobody_saw_and_taken_over(tmp_path):
    r = shelve(tmp_path)
    rig = Rig(tmp_path)
    assert rig.got()["scans"] == 2 and rig.got()["room"] is None
    d = rig.do("room")
    assert d["phase"] == "review" and rig.opened == 0, "it needs no camera"
    kinds = [(p["role"], p["view"]) for p in d["proposals"]]
    assert kinds.count(("wall", A.ROOM)) == 1 and kinds.count(("object", A.ROOM)) == 1
    assert d["room"]["scans"] == 2 and d["room"]["unseen"] > 0.005 and "hidden from every scan (red)" in d["words"]
    img = cv2.imdecode(np.frombuffer(rig.auto.photo(A.ROOM), np.uint8), 1)
    red = (img[..., 2] > 180) & (img[..., 1] < 120)
    assert img.shape[:2] == PROJ[::-1] and abs(np.median(np.nonzero(red)[1]) - d["room"]["near"][0]) < 60
    with pytest.raises(ValueError, match="several scans"):
        rig.do("set", i=0, cols=2, rows=2)
    rig.do("set", i=1, name="Leaf")
    rig.do("apply")
    wall, leaf = rig.surfaces
    assert (wall["role"], leaf["role"], leaf["look"], leaf["name"]) == ("wall", "object", "film", "Leaf")
    a, true = K.raster(leaf["cut"], PROJ, PROJ)[::-1] > 127, leaf_truth(r)
    assert (a & true).sum() / (a | true).sum() > 0.9 and not MS.edited(leaf)
    # the same room again: the leaf is known, and a hand's change is not lost
    rig.store.command(dict(cmd="surf", op="cut", id=leaf["id"], do="move", r=0, i=0, x=leaf["cut"]["rings"][0][0][0] + 9, y=leaf["cut"]["rings"][0][0][1]))
    assert MS.edited(rig.surfaces[1])
    d = rig.do("room")
    p = next(p for p in d["proposals"] if p["role"] == "object")
    assert p["match"] == leaf["id"] and p["choice"] == "keep"


def test_a_scan_of_another_size_is_left_out_and_said(tmp_path):
    shelve(tmp_path)
    rig = Rig(tmp_path)
    rig.store.attach_output(None, (1920, 1080))
    d = rig.do("room")
    assert "resolution" in d["photo_words"] and d["proposals"] == [] and d["phase"] != "review"


def test_scans_are_kept_only_when_asked(tmp_path):
    rig = Base(tmp_path)
    for bad in (dict(op="scan", agree=True, more=1), dict(op="scan", more=True)):
        with pytest.raises(ValueError):
            rig.auto.command(dict(bad, cmd="automap"))
    with pytest.raises(ValueError, match="scan the wall first"):
        rig.do("room")
    assert rig.do("scan", agree=True)["scans"] == 1
    import time
    time.sleep(1.1)
    assert rig.do("scan", agree=True, more=True)["scans"] == 2
    time.sleep(1.1)
    assert rig.do("scan", agree=True)["scans"] == 1, "a new beginning"
