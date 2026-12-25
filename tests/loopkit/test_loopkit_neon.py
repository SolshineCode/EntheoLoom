"""Neon from a picture (loopkit.neon), on drawings made here."""
import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from loopkit import neon as N

RED, BLUE, GREEN, GREY = (220, 40, 30), (30, 60, 230), (40, 200, 60), (190, 190, 190)


def paper(w=900, h=700, c=(255, 255, 255)):
    return np.full((h, w, 3), c, np.uint8)


def fish(w=1000, h=700):
    """A picture of our own: a striped fish with a black back fin, a round eye and three bubbles."""
    a = paper(w, h, (250, 248, 240))
    cv2.ellipse(a, (460, 360), (270, 150), 0, 0, 360, (250, 140, 40), -1, cv2.LINE_AA)
    for x in (350, 470, 590):
        cv2.ellipse(a, (x, 360), (26, int(150 * math.sqrt(1 - ((x - 460) / 270) ** 2)) - 12), 0, 0, 360, (40, 90, 230), -1, cv2.LINE_AA)
    cv2.fillPoly(a, [np.array([(715, 360), (880, 240), (850, 360), (880, 480)])], (230, 50, 60), cv2.LINE_AA)
    cv2.polylines(a, [np.array([(715, 360), (880, 240), (850, 360), (880, 480)])], True, (0, 0, 0), 9, cv2.LINE_AA)
    cv2.ellipse(a, (460, 360), (270, 150), 0, 0, 360, (0, 0, 0), 9, cv2.LINE_AA)
    cv2.fillPoly(a, [np.array([(340, 215), (440, 90), (590, 110), (560, 210), (460, 200)])], (5, 5, 5), cv2.LINE_AA)      # the fin: a large black area
    cv2.circle(a, (270, 330), 30, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(a, (270, 330), 30, (0, 0, 0), 7, cv2.LINE_AA)
    for x, y, r in ((130, 260, 24), (90, 180, 17), (140, 110, 12)):
        cv2.circle(a, (x, y), r, (60, 200, 210), 6, cv2.LINE_AA)
        cv2.circle(a, (x, y), r + 5, (0, 0, 0), 5, cv2.LINE_AA)
    return a


def light(a, **k):
    return N.draw(N.trace(a, **k), (a.shape[1], a.shape[0]))


def points(a):
    return np.concatenate([l.at for l in N.trace(a)]) * max(a.shape[:2])


@pytest.mark.parametrize("thick", [5, 9, 15])
def test_a_stroke_becomes_one_line_along_its_middle(thick):
    a = paper()
    cv2.line(a, (150, 200), (750, 500), (0, 0, 0), thick, cv2.LINE_AA)
    lines = N.trace(a)
    assert len(lines) == 1 and not lines[0].closed
    p = lines[0].at * 900
    n = np.array([300, -600]) / math.hypot(300, 600)
    off = (p - (150.5, 200.5)) @ n
    assert np.abs(off[10:-10]).max() < 1.2 and np.ptp(p[:, 0]) > 575, "in the middle, and the whole of it"


def test_a_slanted_line_has_no_steps():
    a = paper()
    cv2.line(a, (150, 200), (750, 330), (0, 0, 0), 9, cv2.LINE_AA)
    p = N.trace(a)[0].at * 900
    off = ((p - (150.5, 200.5)) @ (np.array([130, -600]) / math.hypot(130, 600)))[25:-25]
    assert off.std() < 0.25
    v = light(a).max(2)
    ridge = v[:, 200:700].max(0)
    assert ridge.std() / ridge.mean() < 0.03, "and shines evenly"


def test_a_large_black_area_becomes_an_outline():
    a = paper()
    cv2.circle(a, (450, 350), 160, (0, 0, 0), -1, cv2.LINE_AA)
    lines = N.trace(a)
    assert len(lines) == 1 and lines[0].closed
    r = np.hypot(*(lines[0].at * 900 - (450.5, 350.5)).T)
    assert np.abs(r - 160).max() < 4
    v = light(a).max(2)
    assert v[345:355, 445:455].max() < 0.05 < 0.6 < v[350, 285:296].max()


def test_a_black_area_at_the_border_is_not_framed():
    a = paper()
    a[:, 600:] = 0
    p = points(a)
    assert np.abs(p[:, 0] - 600).max() < 4, "only the side that is seen in the picture"


def test_the_colour_comes_from_beside_the_line():
    a = paper(900, 700, (255, 255, 255))
    for x, c in ((150, RED), (450, BLUE), (750, GREY)):
        cv2.rectangle(a, (x - 100, 150), (x + 100, 550), c, -1)
        cv2.line(a, (x, 200), (x, 500), (0, 0, 0), 9, cv2.LINE_AA)
    got = {}
    for l in N.trace(a):
        got[round(float(l.at[:, 0].mean()) * 900 / 300 - 0.5)] = l.colour[len(l.colour) // 2]
    assert got[0][0] > 0.99 and got[0][1:].max() < 0.35
    assert got[1][2] > 0.99 and got[1][:2].max() < 0.35
    assert got[2].min() > 0.7, "beside grey it is white"


def test_one_colour_for_all_when_it_is_asked_for():
    assert all(np.allclose(l.colour, (0, 1, 0.5)) for l in N.trace(fish(), colour=(0, 0.8, 0.4)))


def test_light_strokes_on_black_keep_their_colour():
    a = paper(900, 700, (0, 0, 0))
    cv2.line(a, (150, 350), (750, 350), GREEN, 8, cv2.LINE_AA)
    lines = N.trace(a)
    assert len(lines) == 1 and np.abs(lines[0].at[:, 1] * 900 - 350.5).max() < 1.5
    c = lines[0].colour[200]
    assert c[1] > 0.99 and max(c[0], c[2]) < 0.4


def test_two_lines_that_run_side_by_side_become_one():
    a = paper(1000, 700)
    cv2.line(a, (100, 350), (900, 350), (0, 0, 0), 5, cv2.LINE_AA)
    cv2.line(a, (300, 358), (700, 358), (0, 0, 0), 2, cv2.LINE_AA)           # nearer than two tubes are wide
    cv2.line(a, (300, 450), (700, 450), (0, 0, 0), 5, cv2.LINE_AA)           # and one that is far enough away
    y = np.concatenate([l.at[:, 1] for l in N.trace(a) if 0.4 < l.at[:, 0].mean() < 0.6]) * 1000
    assert len(N.trace(a)) == 2 and ((np.abs(y - 350.5) < 3) | (np.abs(y - 450.5) < 3)).all()


def test_a_line_that_joins_another_one_ends_on_it():
    a = paper(1000, 700)
    cv2.ellipse(a, (500, 350), (300, 200), 0, 0, 360, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.ellipse(a, (500, 350), (120, 198), 0, 0, 360, (0, 0, 0), 5, cv2.LINE_AA)      # it touches the outer one above and below
    lines = sorted(N.trace(a), key=lambda l: -len(l.at))
    outer = lines[0].at * 1000
    for l in lines[1:]:
        if not l.closed:
            for e in (l.at[0], l.at[-1]):
                assert np.hypot(*(outer - e * 1000).T).min() < 2.5


def test_the_outline_of_a_thing_in_a_photo_is_one_closed_line_and_its_veins_end_on_it():
    a, leaf = leaf_photo()
    lines = N.trace(a)
    rings = [l for l in lines if l.closed]
    ring = max(rings, key=lambda l: len(l.at)).at * 1000
    rim = cv2.findContours(leaf.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0][:, 0]
    d = np.hypot(*(rim[:, None] - ring[None]).transpose(2, 0, 1))
    assert d.min(1).max() < 9 and d.min(0).max() < 9, "all round, and nowhere else"
    for l in lines:
        if not l.closed:
            x, y = (l.at * 1000).round().astype(int).T
            assert leaf[np.clip(y, 0, 699), np.clip(x, 0, 999)].mean() > 0.9, "the veins lie in the leaf"


def test_a_leaf_in_a_photo_is_green_all_round():
    for l in N.trace(leaf_photo()[0]):
        assert (l.colour[:, 1] > 0.95).all() and l.colour[:, [0, 2]].max() < 0.75


def test_a_ring_with_a_small_gap_is_closed_and_one_with_a_large_gap_is_not():
    a = paper(1000, 700)
    cv2.ellipse(a, (250, 350), (150, 150), 0, 3, 357, (0, 0, 0), 7, cv2.LINE_AA)
    cv2.ellipse(a, (700, 350), (150, 150), 0, 30, 330, (0, 0, 0), 7, cv2.LINE_AA)
    left, right = sorted(N.trace(a), key=lambda l: l.at[:, 0].mean())
    assert left.closed and not right.closed


def leaf_photo(w=1000, h=700):
    """What a photo of a leaf is like: soft light, a blurred ground, noise, veins a little lighter than the blade."""
    rng = np.random.default_rng(1)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    ground = cv2.GaussianBlur(rng.random((h, w, 3)).astype(np.float32), (0, 0), 60)
    ground = 0.30 + 1.6 * (ground - ground.mean()) + 0.1 * (x / w)[..., None]
    t = (x - 180) / 640
    half = 150 * np.sqrt(np.clip(4 * t * (1 - t), 0, 1)) * (1 - 0.3 * t)
    v = y - 350 - 40 * np.sin(3 * t)
    leaf = ((np.abs(v) < half) & (t > 0) & (t < 1)).astype(np.float32)
    vein = np.exp(-(v / 4) ** 2) + sum(np.exp(-((np.abs(v) - 1.1 * (x - x0)) / 3.0) ** 2) * (x > x0) for x0 in range(230, 760, 75))
    c = np.stack([0.18 + 0 * x, 0.42 + 0.12 * t, 0.12 + 0 * x], 2) * (0.85 + 0.25 * (y / h))[..., None] + 0.20 * np.clip(vein, 0, 1)[..., None]
    k = cv2.GaussianBlur(leaf, (0, 0), 1.2)[..., None]
    a = ground * (1 - k) + c * k + rng.normal(0, 0.015, (h, w, 1))
    return (np.clip(a, 0, 1) * 255).astype(np.uint8), leaf > 0


def pencil(w=1000, h=700):
    """A pencil drawing: grey uneven strokes on toned paper, no colour, hatching."""
    rng = np.random.default_rng(2)
    a = np.full((h, w), 214, np.float32)
    strokes = np.zeros((h, w), np.float32)
    cv2.ellipse(strokes, (500, 350), (260, 200), 8, 0, 360, 1, 4, cv2.LINE_AA)
    cv2.ellipse(strokes, (500, 350), (110, 200), 8, 0, 360, 1, 3, cv2.LINE_AA)
    cv2.line(strokes, (500, 545), (470, 660), 1, 4, cv2.LINE_AA)
    a -= strokes * 105 * (0.75 + 0.5 * cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 6))
    a += cv2.GaussianBlur(rng.normal(0, 14, (h, w)).astype(np.float32), (0, 0), 0.9)
    return np.repeat(np.clip(a, 0, 255).astype(np.uint8)[..., None], 3, 2)


def test_a_photo_of_a_leaf_gives_the_leaf():
    a, leaf = leaf_photo()
    p = points(a)
    rim = cv2.dilate(leaf.astype(np.uint8), np.ones((3, 3), np.uint8)) - cv2.erode(leaf.astype(np.uint8), np.ones((3, 3), np.uint8))
    far = cv2.distanceTransform(1 - rim, cv2.DIST_L2, 5)
    x, y = np.clip(p.round().astype(int), 0, (999, 699)).T
    assert leaf[y, x].mean() + (far[y, x] < 6).mean() * (1 - leaf[y, x].mean()) > 0.85, "hardly anything from the blurred ground"
    drawn = np.zeros(leaf.shape, np.uint8)
    drawn[y, x] = 1
    near = cv2.distanceTransform(1 - drawn, cv2.DIST_L2, 5)
    assert (near[rim > 0] < 8).mean() > 0.8, "and its outline is whole"


def test_a_pencil_drawing_gives_its_strokes_and_not_its_paper():
    a = pencil()
    lines = N.trace(a)
    v = N.draw(lines, (1000, 700)).max(2)
    assert v[345:355, 235:250].max() > 0.5 or v[300:400, 235:250].max() > 0.5
    assert 3 <= len(lines) <= 14 and v[40:120, 40:160].max() < 0.05


def test_a_white_drawing_on_black():
    a = 255 - pencil()
    a = (a.astype(int) - 40).clip(0, 255).astype(np.uint8)
    lines = N.trace(a)
    v = N.draw(lines, (1000, 700)).max(2)
    assert 3 <= len(lines) <= 14 and v[300:400, 235:250].max() > 0.5 and v[40:120, 40:160].max() < 0.05


def test_what_is_transparent_is_no_ink():
    a = np.zeros((700, 900, 4), np.uint8)
    cv2.circle(a, (450, 350), 200, (*RED, 255), -1, cv2.LINE_AA)
    cv2.line(a, (350, 350), (550, 350), (0, 0, 0, 255), 9, cv2.LINE_AA)
    r = np.hypot(*(points(a) - (450.5, 350.5)).T)
    assert r.max() < 215


def test_a_picture_without_strokes_gives_its_edges():
    a = paper(900, 700, (90, 140, 220))
    cv2.circle(a, (450, 350), 180, (240, 190, 60), -1, cv2.LINE_AA)
    r = np.hypot(*(points(a) - (450.5, 350.5)).T)
    assert np.abs(r - 180).max() < 6 and len(r) > 0.8 * 2 * math.pi * 180 * N.WORK / 900 / 2


def test_an_empty_picture_says_so():
    with pytest.raises(ValueError, match="no lines"):
        N.trace(paper())
    with pytest.raises(ValueError, match="no picture"):
        N.trace(np.zeros((700, 900), np.uint8))


def test_crossing_strokes_go_on_through_each_other():
    a = paper()
    cv2.line(a, (150, 350), (750, 350), (0, 0, 0), 8, cv2.LINE_AA)
    cv2.line(a, (450, 100), (450, 600), (0, 0, 0), 8, cv2.LINE_AA)
    lens = sorted(float(np.hypot(*np.diff(l.at * 900, axis=0).T).sum()) for l in N.trace(a))
    assert len(lens) == 2 and lens[0] > 470 and lens[1] > 570


def test_the_ground_is_black_and_nothing_is_blown_out():
    v = light(fish())
    assert (v == 0).all(2).mean() > 0.25, "true black away from the tubes"
    assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1.0
    assert (v.min(2) > 0.98).mean() < 0.001 and 0.8 < np.percentile(v.max(2), 99.5)


def test_the_glow_has_several_widths_and_only_gets_weaker_outwards():
    a = paper()
    cv2.line(a, (100, 350), (800, 350), (0, 0, 0), 8, cv2.LINE_AA)
    v = light(a).max(2)[350:480, 450]
    assert (np.diff(v[2:]) <= 1e-3).all() and v[12] > 0.08 and v[30] > 0.015 and v[125] == 0


def test_the_same_picture_at_half_the_size_is_the_same_neon():
    a = fish()
    big, small = light(a), light(cv2.resize(a, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    shrunk = cv2.GaussianBlur(cv2.resize(big, (500, 350), interpolation=cv2.INTER_AREA), (0, 0), 3)
    assert np.abs(shrunk - cv2.GaussianBlur(small, (0, 0), 3)).mean() < 0.012


def test_over_black_the_rgba_is_the_light():
    v = light(fish())
    a = N.to_rgba(v)
    assert a.dtype == np.uint8 and a.shape == (700, 1000, 4)
    back = a[..., :3].astype(float) / 255 * a[..., 3:].astype(float) / 255
    assert np.abs(back - v).max() < 2.1 / 255 and (a[v.max(2) == 0] == 0).all()


def test_light_that_moves_needs_no_new_tracing():
    a = fish()
    lines = N.trace(a)
    half = N.draw(lines, (1000, 700), bright=lambda i, l: (l.at[:, 0] < 0.5).astype(float))
    whole = N.draw(lines, (1000, 700))
    assert half[:, 700:].max() < 0.02 and np.allclose(half[:, :300], whole[:, :300], atol=0.02)


def test_the_fish_is_whole():
    lines = N.trace(fish())
    assert 9 <= len(lines) <= 30
    v = light(fish()).max(2)
    assert v[205:215, 380:520].max() > 0.5 and v[130:180, 440:540].max() < 0.35, "the fin is an outline"


def turns(line, step=6):
    """The sharpest bend between places `step` points apart, in degrees, away from its ends."""
    p = line.at[::step]
    d = np.diff(p, axis=0)
    a = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    return np.degrees(np.abs(np.diff(a))[2:-2])


def test_an_outline_does_not_kink_where_a_stroke_touches_the_area():
    a = paper()
    cv2.circle(a, (450, 300), 120, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.line(a, (100, 425), (800, 425), (0, 0, 0), 9, cv2.LINE_AA)            # it touches the disc from below
    for l in N.trace(a):
        if l.closed:
            r = np.hypot(*(l.at * 900 - (450.5, 300.5)).T)
            assert np.abs(r - 120).max() < 11 and turns(l).max() < 90


def test_flat_colours_without_a_stroke_are_outlined_too_in_their_own_colour():
    a = fish()
    blue = [l for l in N.trace(a) if l.colour.mean(0)[2] > 0.8 and l.colour.mean(0)[1] < 0.6]
    assert len(blue) == 3 and all(l.closed for l in blue)
    x = sorted(float(l.at[:, 0].mean()) * 1000 for l in blue)
    assert np.allclose(x, (350, 470, 590), atol=6)


def test_soft_shading_makes_no_lines():
    a = paper(900, 700)
    a[:] = (np.linspace(120, 230, 900)[None, :, None] * (1.0, 0.8, 0.5)).astype(np.uint8)
    cv2.line(a, (150, 350), (750, 350), (0, 0, 0), 9, cv2.LINE_AA)
    assert len(N.trace(a)) == 1


def test_a_tube_is_lightest_along_its_middle():
    a = paper(900, 700, RED)
    cv2.line(a, (100, 350), (800, 350), (0, 0, 0), 8, cv2.LINE_AA)
    v = N.draw(N.trace(a), (1800, 1400))[:, 900]
    y = int(v.max(1).argmax())
    assert v[y].min() > 0.5 and v[y - 4].min() < 0.75 * v[y].min(), "nearly white inside, its colour at the sides"
    assert v[y - 9, 0] > 2.5 * v[y - 9, 1], "and round it the glow is the colour itself"


def test_light_runs_along_the_tubes_and_the_loop_closes():
    t = N.Tubes(N.trace(fish()), (500, 350))
    n = 60
    v = [t.light(N.running(k / n)) for k in range(n + 1)]
    assert np.abs(v[0] - v[n]).max() < 1e-5
    step = [np.abs(a - b).mean() for a, b in zip(v, v[1:])]
    assert max(step) < 1.5 * min(step) and max(step) > 0, "evenly, no jump where it closes"
    whole = [x.mean() for x in v]
    assert max(whole) < 1.12 * min(whole), "the picture as a whole does not pulse"


from loopkit import encode as enc, ingest as ing

needs_hap = pytest.mark.skipif(not enc.find_ffmpeg().hap, reason="no ffmpeg with a HAP encoder")


def saved(tmp_path, a, name="fish.png"):
    p = tmp_path / name
    assert cv2.imwrite(str(p), a[..., ::-1])
    return p


@needs_hap
def test_a_picture_goes_into_the_library_as_neon(tmp_path):
    small = cv2.resize(fish(), (400, 280), interpolation=cv2.INTER_AREA)
    c, = ing.ingest(saved(tmp_path, small), tmp_path / "library", neon="still")
    d = c.sidecar
    assert d["frames"] == 1 and "neon" in d["tags"] and "neon" in d["provenance"]["closure_detail"]
    assert (d["width"], d["height"]) == (1440, 1008), "a small picture is drawn large: curves lose nothing"
    plain, = ing.ingest(tmp_path / "fish.png", tmp_path / "library")
    assert "neon" not in plain.sidecar["tags"] and plain.sidecar["width"] == 400


@needs_hap
def test_running_light_is_a_loop_of_whole_beats(tmp_path):
    a = paper(200, 160)
    cv2.line(a, (20, 80), (180, 80), (0, 0, 0), 4, cv2.LINE_AA)
    c, = ing.ingest(saved(tmp_path, a), tmp_path / "library", neon="run", beat_lengths=(1,), bpm=120, max_side=320)
    d = c.sidecar
    assert d["frames"] == 30 and d["beats"] == 1 and d["loop_closure"] == "exact" and (d["width"], d["height"]) == (320, 256)


def test_neon_is_refused_when_it_cannot_be(tmp_path):
    with pytest.raises(ValueError, match="neon must be"):
        ing.ingest_image("x.png", tmp_path, neon="blink")
    assert not (tmp_path / "library").exists()


@needs_hap
def test_an_empty_picture_leaves_the_library_as_it_was(tmp_path):
    with pytest.raises(ValueError, match="no lines"):
        ing.ingest(saved(tmp_path, paper(200, 160)), tmp_path / "library", neon="still")
    assert not list((tmp_path / "library").rglob("*.json"))


def test_the_frames_of_a_loop_come_in_their_order():
    a = paper(200, 160)
    cv2.line(a, (20, 80), (180, 80), (0, 0, 0), 4, cv2.LINE_AA)
    got = list(N.frames(a, 9, 320))
    t = N.Tubes(N.trace(a), (320, 256))
    assert len(got) == 9 and all((g == N.to_rgba(t.light(N.running(k / 9)))).all() for k, g in enumerate(got))


def test_a_ring_has_no_seam():
    a = paper()
    cv2.circle(a, (450, 350), 200, (0, 0, 0), 9, cv2.LINE_AA)
    l, = N.trace(a)
    b = N.running(0.3)(0, l)
    assert l.closed and np.abs(np.diff(np.concatenate([b, b[:1]]))).max() < 0.02
