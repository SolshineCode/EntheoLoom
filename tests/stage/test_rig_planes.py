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
    assert min(iou2) > 0.85 and (free[truth == 0] > 0.5).mean() > 0.95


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


def soft_leaf(at, angle=20, size=(500, 700)):
    m = np.zeros((size[0] * 4, size[1] * 4), np.uint8)
    cv2.ellipse(m, (int(at[0] * 4), int(at[1] * 4)), (360, 140), angle, 0, 360, 1, -1)
    cv2.line(m, (int(at[0] * 4), int(at[1] * 4)), (int(at[0] * 4) - 200, size[0] * 4), 1, 28)
    return 1.0 - cv2.GaussianBlur(cv2.resize(m.astype(np.float32), size[::-1], interpolation=cv2.INTER_AREA), (0, 0), 1.0)


def test_a_leaf_that_moved_between_scans_is_put_where_the_newest_has_it():
    new, old = soft_leaf((400, 200)), soft_leaf((408, 195))
    back, told = SL.aligned(new, old)
    assert abs(told[0]["moved"][0] + 8) <= 1 and abs(told[0]["moved"][1] - 5) <= 1 and told[0]["after"] > 0.85 > told[0]["before"]
    apart = lambda a, b: ((a < 0.5) ^ (b < 0.5)).sum()
    assert apart(new, back) < 0.25 * apart(new, old)
    still, told = SL.aligned(new, new)
    assert told[0]["moved"] == [0.0, 0.0] and apart(new, still) == 0


def test_views_vote_and_a_stem_that_only_dims_the_wall_is_kept():
    a = np.ones((300, 400), np.float32)
    a[100:160, 100:180] = 0.0
    b, c = a.copy(), a.copy()
    a[:, 250:256] = 0.0                                            # hidden from this camera only
    for v in (a, b, c):
        v[20:280, 320:323] = 0.55                                   # too thin to darken any pixel fully
    m, _ = SL.voted([a, b, c])
    assert m[130, 140] and not m[130, 252] and m[40:260, 320:323].mean() > 0.95 and m.mean() < 0.06


def test_an_outline_is_laid_on_the_half_light_line_finer_than_a_pixel():
    x, y = np.meshgrid(np.arange(400) + 0.5, np.arange(300) + 0.5)
    r = np.hypot(x - 200.3, y - 150.2)
    free = (1 / (1 + np.exp(-(r - 80.4) / 0.8))).astype(np.float32)
    rough = r < 82.0                                               # a mask a pixel and a half too wide
    off = lambda q: np.abs(np.hypot(q[:, 0] - 200.3, q[:, 1] - 150.2) - 80.4)
    plain, fine = SL.rings(rough)[0][0], SL.rings(rough, 0.3, 0.8, free=free)[0][0]
    assert np.median(off(plain)) > 1.0 and off(fine).max() < 0.4


def test_walls_that_meet_end_in_the_line_their_planes_give(capsys):
    a, r = view("corner", "right")
    b, _ = view("corner", "left")
    _, d = SL.scene([a, b])
    assert d["seams"], "the two faces of the wedge meet in an edge"
    x, y = np.full(9, 0.0), np.linspace(-1.0, -0.55, 9)             # the wedge's edge stands at x = 0 in the room, 0.34 m out
    p = r.proj_pixel(np.stack([x, y, np.full(9, r.wall - 0.34)], -1))
    off = min(np.abs(p @ q[:2] + q[2]).max() for q in d["seams"].values())
    with capsys.disabled():
        print(f"\n  the computed edge lies within {off:.2f} projector px of the true one")
    assert off < 2.0


def test_light_thrown_back_by_a_wall_is_no_spill_but_a_shifted_surface_is():
    r = sim.Room("flat", projector=(640, 400), camera=(640, 360), k1=0.0)
    px, py, lit = r.truth()
    scan = dict(px=px, py=py, ok=lit, size=(640, 400), white=np.where(lit, 150.0, 5.0), black=np.zeros(px.shape))
    s = S.new_surface(1, (640, 400), "S", corners=[[60, 60], [250, 60], [250, 300], [60, 300]])
    on = lit & (px > 60) & (px < 250) & (py > 60) & (py < 300)
    x = np.arange(640)[None] / 640.0
    bounce = 150 * (0.45 - 0.2 * x) * lit
    good = MS.score(np.where(on, 150.0, bounce), 0.0, scan, s)
    assert good["hit"] == 1.0 and good["spill"] < 0.002
    off = lit & (px > 100) & (px < 290) & (py > 60) & (py < 300)
    assert MS.score(np.where(off, 150.0, bounce), 0.0, scan, s)["spill"] > 0.01


# ------------------------------------------------------------------ hidden from every camera is not blocked

LEAF_AT, LEAF_R, LEAF_Z = (0.10, -0.75), 0.13, 1.45                      # a round leaf that floats well before a wall 2 m away


def leaf_view(cam_at, thing_reads=True):
    """What a camera sees of a wall with a leaf before it: the wall lit, the leaf's shadow on it, and the leaf itself in the way."""
    r = sim.Room("flat", projector=PROJ, camera=CAM, k1=0.0, camera_at=cam_at)
    px, py, lit = r.truth()
    x, y = np.meshgrid(np.arange(CAM[0]) + 0.5, np.arange(CAM[1]) + 0.5)
    d = r.cam_rays(np.stack([x, y], -1))
    t = (LEAF_Z - r.cam_at[2]) / d[..., 2]
    p = r.cam_at + d * t[..., None]
    on_leaf = np.hypot(p[..., 0] - LEAF_AT[0], p[..., 1] - LEAF_AT[1]) < LEAF_R
    wall = np.stack([(px - r.pc[0]) / r.pf * r.wall, (py - r.pc[1]) / r.pf * r.wall], -1)
    shaded = lit & (np.hypot(wall[..., 0] * LEAF_Z / r.wall - LEAF_AT[0], wall[..., 1] * LEAF_Z / r.wall - LEAF_AT[1]) < LEAF_R)
    q = r.proj_pixel(p)
    px, py = np.where(on_leaf, q[..., 0], px), np.where(on_leaf, q[..., 1], py)
    rng = np.random.default_rng(3)
    white = np.where(lit, 170.0, 5.0)
    white = np.where(shaded, 62.0, white)                                  # what the room throws back
    white = np.where(on_leaf, 55.0 if thing_reads else 20.0, white)
    read = (lit & ~shaded & ~on_leaf) | (on_leaf & thing_reads)
    photo = np.repeat(white[..., None], 3, 2)
    photo[on_leaf] = (30, 60, 25) if thing_reads else (12, 24, 10)
    n = lambda: rng.normal(0, 0.15, px.shape)
    return dict(px=np.where(read, px + n(), rng.uniform(0, PROJ[0], px.shape)).astype(np.float32), py=np.where(read, py + n(), rng.uniform(0, PROJ[1], px.shape)).astype(np.float32),
                ok=read, size=PROJ, sigma=np.where(read, 0.15, 9.0).astype(np.float32), white=white.astype(np.float32), black=np.zeros(px.shape, np.float32),
                photo=photo.astype(np.uint8)), r, on_leaf


def leaf_truth(r):
    x, y = np.meshgrid(np.arange(PROJ[0]) + 0.5, np.arange(PROJ[1]) + 0.5)
    X, Y = (x - r.pc[0]) / r.pf * LEAF_Z, (y - r.pc[1]) / r.pf * LEAF_Z
    return np.hypot(X - LEAF_AT[0], Y - LEAF_AT[1]) < LEAF_R


@pytest.mark.parametrize("reads", [True, False])
def test_wall_hidden_from_every_camera_is_unknown_and_no_ghost_of_the_leaf(reads, capsys):
    """Two cameras almost side by side: behind the leaf lies wall neither can see, right beside the leaf's own place on the projector."""
    a, r, _ = leaf_view((0.75, -0.55, -0.1), reads)
    b, _, _ = leaf_view((0.80, -0.62, -0.1), reads)
    surf, d = SL.scene([a, b])
    true = leaf_truth(r)
    front = np.any([t["mask"] for t in d["things"]] or [np.zeros(PROJ[::-1], bool)], axis=0)
    ghost = float((front & ~cv2.dilate(true.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)).sum() / true.sum())
    with capsys.disabled():
        print(f"\n  leaf {'read itself' if reads else 'black, known by its shadow'}: IoU {over(front, true):.2f}, ghost {ghost:.1%} of its size, unseen {d['unseen'].sum() / true.sum():.0%}")
    assert over(front, true) > 0.85 and ghost < 0.03, "only the leaf is a thing"
    assert d["unseen"].sum() > 0.4 * true.sum() and not (d["unseen"] & true).sum() > 0.1 * true.sum(), "and what was hidden is reported"


def test_a_third_place_settles_the_unknown():
    a, r, _ = leaf_view((0.75, -0.55, -0.1))
    c, _, _ = leaf_view((-0.8, -0.6, -0.1))
    _, d = SL.scene([a, c])
    assert d["unseen"].sum() < 0.05 * leaf_truth(r).sum()


def test_the_ceiling_and_a_cloth_are_named():
    h, w = 400, 640
    y, x = np.mgrid[0:h, 0:w]
    top, wall, cloth = y < 120, (y >= 120) & (x < 400), (y >= 120) & (x >= 400)
    flat, near = np.eye(3), np.array([[1.0, 0, 3.0], [0, 1.0, 0], [0, 0, 1.0]])
    walls = [dict(H=[flat]), dict(H=[near]), dict(H=[flat])]
    line = np.array([0.0, 1.0, -120.0])
    say = lambda way: SL.roles(walls, [wall, cloth, top], {(0, 2): line, (1, 2): line}, [dict(nearer=np.array(way))])
    assert say([8.0, 0.0]) == ["wall", "cloth", "ceiling"], "displaced as things in front are"
    assert say([-8.0, 0.0]) == ["cloth", "wall", "ceiling"]


def test_the_tip_of_a_leaf_without_proof_stays_but_a_ghost_on_a_thin_end_does_not():
    m = np.zeros((300, 500), np.uint8)
    cv2.ellipse(m, (150, 150), (90, 35), 0, 0, 360, 1, -1)
    proof = m.astype(bool) & (np.arange(500)[None] < 200)                    # the right end of the leaf was never seen
    cv2.line(m, (240, 150), (300, 150), 1, 5)
    cv2.ellipse(m, (370, 150), (70, 28), 0, 0, 360, 1, -1)                    # and a ghost hangs on by a stem
    keep, unseen = SL.proven(m.astype(bool), proof)
    assert keep[150, 225] and not keep[150, 370] and unseen[150, 370] and not unseen[150, 225]
