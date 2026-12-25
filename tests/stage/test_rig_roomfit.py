"""stage.rig.roomfit: lenses, places and distances from scans of a simulated room whose truth is known. No graphics card, no camera."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage.rig import roomfit as F, sim_box as B  # noqa: E402

SMALL = dict(csize=(480, 270), cfocal=345.0)


@pytest.fixture(scope="module")
def three():
    room, views = B.three_views(B.BoxRoom(**SMALL))
    return room, views, F.measure(views)


def test_the_lenses_are_found_from_nothing(three):
    room, _, m = three
    P, c = m["projector"], m["cameras"]
    assert abs(P.focal / 1350 - 1) < 0.01 and abs(P.centre[1] - 1400) < 14 and abs(c[0].focal / 345 - 1) < 0.01 and abs(c[0].bend - 0.04) < 0.01
    low, high = m["range"]["projector"]
    assert low <= 1350 * 1.003 and high >= 1350 * 0.997 and max(m["off"]) < 0.2 and m["apart"] > 20


def test_every_point_is_where_it_is_up_to_one_scale(three):
    room, views, m = three
    c = m["cloud"]
    m0 = np.ones(len(c["X"]), bool)
    d = np.concatenate([(c["px"][m0] - room.pc) / room.pf, np.ones((m0.sum(), 1))], 1)
    t, k, _ = room.cast(np.zeros(3), d)
    truth, scale = d * t[:, None], np.median(t / c["X"][m0][:, 2])
    e = np.linalg.norm(c["X"][m0] * scale - truth, axis=1) / np.linalg.norm(truth, axis=1)
    inside = np.isfinite(e)
    assert np.median(e[inside]) < 0.004 and np.percentile(e[inside], 90) < 0.02 and set(k[inside]) == {0, 1, 2, 3, 4}, "walls and boxes alike"


def test_walls_and_upright_axes(three):
    _, _, m = three
    a = sorted(F.angle(m["parts"][i], m["parts"][j]) for i, j in ((0, 1), (0, 2), (1, 2)))
    assert a[0] > 89 and m["square"] is not None and any("ASSUMED SQUARE" in w for w in m["words"])
    N = np.stack([m["parts"][i]["square"] for i in m["square"]["parts"]])
    assert np.allclose(N @ N.T, np.eye(3), atol=1e-9)
    assert m["level"] and np.allclose(m["axes"], np.diag([1, -1, -1]), atol=0.02)


def test_square_walls_can_be_switched_off(three):
    _, views, m = three
    free = F.measure(views, square=False)
    assert not free.get("square") and not any("square" in p for p in free["parts"]) and not any("ASSUMED" in w for w in free["words"])


def test_walls_that_are_not_square_are_left_as_they_are():
    walls = [B.ROOM[0], ("left", (-1.6, 0, 0), (1, 0, -0.35), 0.7), B.ROOM[2]]
    _, views = B.three_views(B.BoxRoom(walls=walls, **SMALL))
    m = F.measure(views)
    assert m["square"] is None and abs(min(F.angle(a, b) for a in m["parts"][:3] for b in m["parts"][:3] if a is not b) - 70.7) < 1.5
    assert any("nothing was assumed" in w for w in m["words"])


def test_the_tape_gives_metres_and_a_second_one_is_only_compared(three):
    room, views, _ = three
    at = lambda q: (lambda d: d[0] * room.cast(np.zeros(3), d)[0][0])(np.array([[(q[0] - 960) / 1350, (q[1] - 1400) / 1350, 1.0]]))
    seen = [k for k in ((x, y) for x in range(100, 1900, 90) for y in range(60, 1000, 90)) if F.cloud_near(three[2], views, k) is not None and abs(at(k)[2] - 3.0) < 1e-6]
    a, b, c, d = seen[0], seen[-1], seen[len(seen) // 3], seen[-4]
    real = lambda p, q: float(np.linalg.norm(at(p) - at(q)))
    m = F.measure(views, tape=[(a, b, real(a, b)), (c, d, real(c, d) * 1.05), ((5, 5), (8, 1079), 1.0)])
    assert abs(m["checks"][0]["off"] + 0.0476) < 0.01
    assert any("-4." in w or "-5." in w for w in m["words"])


@pytest.mark.parametrize("why,views", [
    ("One scan", lambda r: [r.view(*B.PLACES[0])]),
    ("nearly the same place", lambda r: [r.view((-1.0, 0.1, 0.3), (0.1, -0.8, 3.0)), r.view((-0.9, 0.1, 0.3), (0.1, -0.8, 3.0), seed=1)]),
])
def test_too_little_is_refused_with_the_reason(why, views):
    with pytest.raises(F.TooLittle, match=why):
        F.solve(views(B.BoxRoom(**SMALL)))


def test_one_flat_wall_is_refused():
    r = B.BoxRoom(walls=[("back", (0, 0, 3.0), (0, 0, -1), 0.8)], boxes=[], **SMALL)
    with pytest.raises(F.TooLittle, match="one flat wall"):
        F.solve([r.view(*p, seed=i) for i, p in enumerate(B.PLACES)])


def test_a_projector_that_was_moved_between_the_scans_is_noticed():
    r = B.BoxRoom(**SMALL)
    a, b = r.view(*B.PLACES[0]), r.view(*B.PLACES[1], seed=1)
    b["px"] = np.where(b["ok"], b["px"] + 40 + 0.03 * b["py"], 0)               # turned and tipped a little
    b["ok"] &= b["px"] < 1919
    try:
        m = F.solve([a, b])
    except F.TooLittle:
        return
    assert max(m["off"]) > 0.5 or m["range"]["projector"][1] - m["range"]["projector"][0] > 0.1 * m["projector"].focal, "or it says so"


def test_the_command_writes_a_model_or_says_why_not(three, tmp_path, capsys):
    from stage.rig import __main__ as M, scan as SC
    for i, v in enumerate(three[1][:2]):
        (tmp_path / str(i)).mkdir()
        SC.save(dict(v, direct=v["ok"], weak=np.zeros_like(v["ok"]), steady={}, seconds=0, discarded=0, noise=1.0, outliers=0, lit=1.0, trusted=1.0, why=""), tmp_path / str(i))
    assert M.main(["room", str(tmp_path / "0"), "--out", str(tmp_path / "m")]) == 1 and "One scan shows no depth" in capsys.readouterr().out
    assert M.main(["room", str(tmp_path / "0"), str(tmp_path / "1"), "--not-square", "--use", str(tmp_path / "st"), "--out", str(tmp_path / "m")]) == 0
    said = capsys.readouterr().out
    from stage.mapping import blocks as BL
    assert BL.load(tmp_path / "st" / "room3d.json").measured and "cameras" not in (tmp_path / "st" / "room3d.json").read_text("utf-8")
    assert "nothing was assumed" in said and (tmp_path / "m" / "room.json").is_file() and len(F.load(tmp_path / "m")["cloud"]["X"]) > 10000


def test_the_file_comes_back_as_it_was(three, tmp_path):
    _, _, m = three
    d = F.save(m, tmp_path / "room")
    back = F.load(tmp_path / "room")
    assert abs(back["projector"].focal - m["projector"].focal) < 1e-9
    assert len(d["id"]) == 12 and np.abs(back["cloud"]["px"] - m["cloud"]["px"]).max() <= 1 / 32 + 1e-6 and back["words"] == m["words"]
    q = np.array([[0.1, -0.4, 1.0]])
    assert np.allclose(back["cameras"][1].pixel(q), m["cameras"][1].pixel(q), atol=0.01)
