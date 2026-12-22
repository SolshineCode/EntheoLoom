"""One map of a room from scans taken from several places. Simulated rooms; no projector, no camera."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage.mapping import surfaces as S  # noqa: E402
from stage.rig import __main__ as M, capture, light as L, mapshow as MS, planes as PL, scan as SC, silhouettes as SL, sim  # noqa: E402

PROJ, CAM = (1280, 800), (960, 540)
FROM = dict(right=dict(camera_at=(0.65, -0.35, -0.25)), left=dict(camera_at=(-0.7, -0.6, -0.1)))


def view(scene, where, hide=None, noise=0.15, shade=None):
    r = sim.Room(scene, projector=PROJ, camera=CAM, k1=0.0, **FROM[where])
    px, py, lit = r.truth()
    rng = np.random.default_rng(1)
    ok = lit if hide is None else lit & ~hide(px, py)
    white = np.where(lit, 180.0, 5.0) if shade is None else np.where(lit, shade(px, py), 5.0)
    if hide is not None:                                          # what stands in the way is dark, and names no place on the wall
        white = np.where(hide(px, py), 3.0, white)
    return dict(px=(px + rng.normal(0, noise, px.shape)).astype(np.float32), py=(py + rng.normal(0, noise, py.shape)).astype(np.float32), ok=ok, size=PROJ,
                sigma=np.full(px.shape, noise, np.float32), white=white.astype(np.float32), black=np.zeros(px.shape, np.float32)), r


def stems(px, py):
    """Things that cut the wall into five strips and a leaf-shaped hole."""
    return (np.abs(px % 260 - 130 + 0.2 * py - 60) < 9) | (((px - 300) / 60) ** 2 + ((py - 250) / 28) ** 2 < 1)


def area(s):
    from stage.mapping import cutout as K
    return K.raster(s["cut"], PROJ, PROJ)[::-1] > 127


def over(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def test_a_wall_cut_up_by_stems_is_one_surface_and_stems_and_leaf_lie_on_it(capsys):
    a, _ = view("flat", "right", stems)
    b, _ = view("flat", "left", stems)
    surf, d = SL.scene([a, b])
    x, y = np.meshgrid(np.arange(PROJ[0]) + 0.5, np.arange(PROJ[1]) + 0.5)
    front = np.any([area(s) for s in surf[1:]], axis=0)
    with capsys.disabled():
        print(f"\n  wall {area(surf[0]).mean():.0%} of the picture in {len(d['walls'])} surface(s); stems and leaf IoU {over(front, stems(x, y)):.2f}")
    assert len(d["walls"]) == 1 and area(surf[0]).mean() > 0.95 and over(front, stems(x, y)) > 0.8
    S.validate_cmd(dict(cmd="surf", op="replace", surfaces=surf))


def test_a_box_and_a_disc_before_a_wall_are_told_apart():
    a, r = view("objects", "right")
    b, _ = view("objects", "left")
    surf, d = SL.scene([a, b])
    x, y = np.meshgrid(np.arange(4, PROJ[0], 8) + 0.5, np.arange(4, PROJ[1], 8) + 0.5)
    p = r.wall_at(np.stack([x, y], -1))
    thing = cv2.resize(r.thing(p[..., 0], p[..., 1]).astype(np.uint8), PROJ, interpolation=cv2.INTER_NEAREST)
    got = {k: max(over(area(s), thing == k) for s in surf) for k in (1, 2)}
    assert got[1] > 0.85 and got[2] > 0.8, got


def test_two_colours_in_one_plane_are_two_walls_that_meet_and_one_view_fills_the_other():
    def shade(px, py):
        return np.where(px > 700, 70.0, 180.0)
    a, _ = view("flat", "right", lambda x, y: y > 500, shade=shade)
    b, _ = view("flat", "left", lambda x, y: y < 300, shade=shade)
    surf, d = SL.scene([a, b])
    y, x = np.mgrid[0:PROJ[1], 0:PROJ[0]]
    assert len(d["walls"]) == 2 and max(over(area(s), x > 700) for s in surf) > 0.95 and max(over(area(s), x < 700) for s in surf) > 0.95


def test_other_sizes_are_refused():
    a, _ = view("flat", "right")
    with pytest.raises(ValueError, match="resolutions"):
        PL.gather([a, dict(a, size=(640, 400))])


def flat_draw(store, rgb, size):
    """Enough of Stage's drawing for a test: every outline filled with the picture's mean."""
    img = np.zeros((size[1], size[0]), np.uint8)
    for s in store.output().set.surfaces:
        cv2.fillPoly(img, [np.rint(s["mask"] or s["corners"]).astype(np.int32)], int(np.mean(rgb)))
    return img


def test_a_map_is_shown_photographed_and_scored_and_a_wrong_one_is_seen(tmp_path):
    r = sim.Room("objects", projector=(640, 400), camera=(640, 360), bounce=0.1)
    cam = capture.Shooter(L.Light(r.display, r.clock), r.camera, r.clock)
    cam.measure_delay()
    scan = SC.scan(cam)
    good = S.new_surface(1, (640, 400), "Good", corners=[[60, 60], [250, 60], [250, 300], [60, 300]])
    out = MS.show(cam, flat_draw, [good], tmp_path, scan, hold=1.0, say=lambda w: None)
    assert out[0]["hit"] > 0.97 and out[0]["spill"] < 0.02 and {"colours.jpg", "grid.jpg", "01.jpg", "report.json"} <= {p.name for p in tmp_path.iterdir()}
    assert np.diff([h[0] for h in r.display.history]).min() >= 0.5
    dark = cam.photo(L.flat((640, 400), 0))
    p = cam.photo(flat_draw(MS.store([good], (640, 400)), 255, (640, 400)))
    wrong = MS.score(p, dark, scan, dict(good, corners=[[x + 150, y] for x, y in good["corners"]]))
    assert wrong["hit"] < 0.5


def test_merge_and_show_from_the_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(M.SE, "default_home", lambda: tmp_path / "home")          # never the real sessions
    for k, w in enumerate(("right", "left")):
        a, _ = view("objects", w)
        (tmp_path / f"s{k}").mkdir()
        np.savez_compressed(tmp_path / f"s{k}" / "decode.npz", px=a["px"], py=a["py"], ok=a["ok"], size=np.array(PROJ, np.int32))
        np.savez_compressed(tmp_path / f"s{k}" / "quality.npz", sigma=a["sigma"], white=a["white"], black=a["black"])
    out = tmp_path / "m.json"
    assert M.main(["merge", str(tmp_path / "s0"), str(tmp_path / "s1"), "--out", str(out)]) == 0
    said = capsys.readouterr().out
    assert "They agree" in said and out.with_suffix(".png").exists() and len(MS.load(out)[0]) >= 3
    assert M.main(["show", str(out), "--sim", "flat"]) == 1 and "needs --session" in capsys.readouterr().err and not (tmp_path / "home").exists()
    monkeypatch.setattr(M, "_draw", lambda ctx: flat_draw)
    assert M.main(["show", str(out), "--sim", "flat", "--session", str(tmp_path / "s"), "--hold", "0"]) == 0
    assert (tmp_path / "s" / "map-01" / "report.json").exists() and "Photos and report" in capsys.readouterr().out
    (tmp_path / "bad.json").write_text(json.dumps(dict(size=[1, 2])))
    assert M.main(["show", str(tmp_path / "bad.json"), "--sim", "flat"]) == 1 and "not a map file" in capsys.readouterr().err


# ------------------------------------------------------------------ silhouettes

def test_things_before_a_wall_are_outlined_by_the_light_they_take_from_it(capsys):
    a, r = view("objects", "right")
    b, _ = view("objects", "left")
    for v in (a, b):                                              # the things themselves cannot be read at all: black and shiny
        w = r.thing
        p = np.stack([np.clip(v["px"], 0, PROJ[0]), np.clip(v["py"], 0, PROJ[1])], -1)
        q = r.wall_at(p[::4, ::4])
        t = cv2.resize(w(q[..., 0], q[..., 1]).astype(np.uint8), CAM, interpolation=cv2.INTER_NEAREST) > 0
        v["ok"], v["white"] = v["ok"] & ~t, np.where(t, 2.0, v["white"]).astype(np.float32)
    _, d = SL.scene([a, b])
    free, got = d["free"], d["things"]
    x, y = np.meshgrid(np.arange(0, PROJ[0], 4) + 2.0, np.arange(0, PROJ[1], 4) + 2.0)
    p = r.wall_at(np.stack([x, y], -1))
    truth = cv2.resize(r.thing(p[..., 0], p[..., 1]).astype(np.uint8), PROJ, interpolation=cv2.INTER_NEAREST)
    iou2 = [max(float((o["mask"] & (truth == k)).sum() / (o["mask"] | (truth == k)).sum()) for o in got) for k in (1, 2)]
    with capsys.disabled():
        print(f"\n  silhouettes against the truth: box {iou2[0]:.2f}, disc {iou2[1]:.2f}; {len(got)} things")
    assert min(iou2) > 0.85 and (free[truth == 0] > 0.5).mean() > 0.97


def test_rings_follow_a_leaf_with_a_hole():
    m = np.zeros((400, 600), np.uint8)
    cv2.ellipse(m, (300, 200), (160, 70), 20, 0, 360, 1, -1)
    cv2.circle(m, (330, 210), 18, 0, -1)
    r = SL.rings(m.astype(bool))
    back = np.zeros_like(m)
    for q, hole in sorted(r, key=lambda x: x[1]):
        cv2.fillPoly(back, [np.rint(q * 16 - 8).astype(np.int32)], 0 if hole else 1, cv2.LINE_8, 4)
    assert [h for _, h in r].count(True) == 1 and len(r) == 2 and (back & m).sum() / (back | m).sum() > 0.985
    assert sum(len(q) for q, _ in r) < 80
