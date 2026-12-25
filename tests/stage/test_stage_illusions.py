"""Illusions on a measured room (stage.mapping.illusions): what the eye shall believe, measured. The room is made up; the drawing needs a graphics card, off screen."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage.mapping import illusions as I, looking as L  # noqa: E402
import illusion_room as IR  # noqa: E402

LAMP = np.array([0.16, -0.62, 0.62])


@pytest.fixture(scope="module")
def ctx():
    moderngl = pytest.importorskip("moderngl")
    try:
        c = moderngl.create_standalone_context(require=330)
    except Exception as ex:                                               # noqa: BLE001
        pytest.skip(f"no graphics: {ex}")
    yield c
    c.release()


@pytest.fixture
def draw(drawer):
    drawer.over = {}                                                       # what one test sets is not the next one's
    return drawer


@pytest.fixture(scope="module")
def drawer(ctx):
    d = I.Illusions(ctx)

    def go(sp, size=IR.SIZE, t=0.0, **k):
        s = I.settings(sp, t, **k)
        for a in ("rim", "low", "shade"):
            s[a] = go.over.get(a, s[a])
        for a in ("size", "power"):
            if a in go.over:
                s[a] = (go.over[a], s[a][1])
        s["tint"] = go.over.get("tint", s["tint"])
        tex = d.draw(sp, size, s)
        return np.frombuffer(tex.read(), np.uint8).reshape(size[1], size[0], 4)[::-1, :, :3]
    go.over = {}
    yield go
    d.release()


def test_the_way_things_face_is_found_and_edges_stay_sharp():
    f, what = IR.room()
    n = I.facing(f)
    assert np.allclose(np.linalg.norm(n, axis=-1), 1, atol=1e-4)
    wall = ~np.any([m for m in what.values()], axis=0)
    assert np.percentile(np.degrees(np.arccos(np.clip(-n[wall][:, 2], -1, 1))), 99) < 1.0
    side = what["side"]
    assert np.percentile(np.degrees(np.arccos(np.clip(n[side][:, 0], -1, 1))), 95) < 3.0
    d = IR.rays()[what["pot"]] * f.data[..., 0][what["pot"]][:, None]
    out = np.stack([d[:, 0] + 0.38, np.zeros(len(d)), d[:, 2] - 0.82], 1) / 0.07
    assert np.median(np.degrees(np.arccos(np.clip((out * n[what["pot"]]).sum(1), -1, 1)))) < 4.0


def corners_of_the_shadow(lamp, card=None):
    """Where a point lamp throws the card's corners on the wall, in projector pixels. card: its cells; the made-up scan knows its edge to a cell only."""
    out, X, Y = [], IR.CARD["x"], IR.CARD["y"]
    if card is not None:
        ys, xs = np.nonzero(card)
        X = [(v * IR.STEP - IR.CENTRE[0]) / IR.FOCAL * IR.CARD["z"] for v in (xs.min(), xs.max() + 1)]
        Y = [(v * IR.STEP - IR.CENTRE[1]) / IR.FOCAL * IR.CARD["z"] for v in (ys.min(), ys.max() + 1)]
    for x, y in ((0, 0), (1, 0), (1, 1), (0, 1)):
        c = np.array([X[x], Y[y], IR.CARD["z"]])
        w = lamp + (c - lamp) * (IR.WALL_Z - lamp[2]) / (c[2] - lamp[2])
        out.append((w[0] / w[2] * IR.FOCAL + IR.CENTRE[0], w[1] / w[2] * IR.FOCAL + IR.CENTRE[1]))
    return np.array(out)


@pytest.mark.parametrize("lamp", [LAMP, np.array([0.25, -0.15, 0.5]), np.array([-0.45, -0.60, 0.66])])
def test_a_shadow_lies_where_geometry_puts_it(draw, lamp):
    f, what = IR.room(("card",))
    draw.over = dict(size=0.004, rim=0.0, low=0.0, power=0.2, shade=0.0)
    a = shadow_alone(draw, f, lamp)
    q = corners_of_the_shadow(lamp, what["card"])
    (x0, y0), (x1, y1) = q.min(0), q.max(0)
    card = np.array([[IR.CARD["x"][i] / 0.8 * IR.FOCAL + 960, IR.CARD["y"][i] / 0.8 * IR.FOCAL + 900] for i in (0, 1)])
    off = []
    for y in np.linspace(y0 + 30, y1 - 30, 9).astype(int):                       # along rows, then along columns: where the light has half its strength
        for x, sign in ((x0, 1), (x1, -1)):
            if 40 < x < 1880 and 20 < y < 1060 and not (card[0, 1] - 6 < y < card[1, 1] + 6 and card[0, 0] - 45 < x < card[1, 0] + 45):
                r = a[y - 3:y + 4, int(x) - 40:int(x) + 40].mean(0)
                off.append(edge(r, sign) - 40 + int(x) - x)
    for x in np.linspace(x0 + 30, x1 - 30, 9).astype(int):
        for y, sign in ((y0, 1), (y1, -1)):
            if 40 < y < 1040 and 20 < x < 1900 and not (card[0, 0] - 6 < x < card[1, 0] + 6 and card[0, 1] - 45 < y < card[1, 1] + 45):
                r = a[int(y) - 40:int(y) + 40, x - 3:x + 4].mean(1)
                off.append(edge(r, sign) - 40 + int(y) - y)
    larger = (IR.WALL_Z - lamp[2]) / (IR.CARD["z"] - lamp[2])                      # than the card: a cell of the scan as well
    assert len(off) >= 9 and np.abs(off).max() < max(3.0, 0.8 * IR.STEP * larger), np.round(off, 1)


def shadow_alone(draw, f, lamp):
    """How much of the lamp is seen, 0..1: the picture through the same one without the card."""
    empty, _ = IR.room(())
    return np.clip(L.light(draw(I.space(f), lamp=lamp)) / np.maximum(L.light(draw(I.space(empty), lamp=lamp)), 1e-3), 0, 1.2)


def edge(r, sign):
    """Where a row of light goes through half: sign 1 from light to dark."""
    r = r if sign > 0 else r[::-1]
    half = 0.5
    assert r[:8].mean() > 0.9 and r[-8:].mean() < 0.1, "there is a shadow"
    k = int(np.argmax(r < half))
    at = k - (half - r[k]) / max(r[k - 1] - r[k], 1e-9) + 0.5
    return at if sign > 0 else len(r) - at


def test_our_light_and_the_projectors_own_make_the_light_of_the_lamp(draw):
    f, what = IR.room(("side",))
    draw.over = dict(size=0.004, rim=0.0, low=0.0, power=0.10, shade=0.0, tint=[(1, 1, 1), (0, 0, 0)])      # white: a deep colour has channels so weak that their 256 steps would be measured
    lamp = np.array([0.05, -0.35, 0.55])
    a = L.light(draw(I.space(f), lamp=lamp))[::2, ::2]
    P = IR.rays() * f.data[..., :1]
    n = np.where(what["side"][..., None], [1.0, 0, 0], [0, 0, -1.0])
    real = (n * -P).sum(-1) / np.linalg.norm(P, axis=-1) ** 3                      # what a white surface there gives back of the projector's light
    to = lamp - P
    r = np.linalg.norm(to, axis=-1)
    want = np.maximum((n * to).sum(-1), 0) / r / (r * r + 0.004 ** 2)
    m = (a > 0.02) & (a < 0.28) & (real > 0.24)                                    # neither too dark for 256 steps nor where it bends at the top
    m[:4], m[-4:], m[:, :4], m[:, -4:] = 0, 0, 0, 0
    k = a[m] * real[m] / want[m]
    assert m.mean() > 0.2 and np.percentile(np.abs(k / np.median(k) - 1), 95) < 0.025


def test_a_lamp_where_the_projector_stands_paints_no_shadow_that_shows(draw):
    f, what = IR.room()
    sp = I.space(f)
    empty, _ = IR.room(())
    draw.over = dict(rim=0.0, low=0.0, shade=0.0, size=0.004, power=0.09)
    lamp = np.array([1e-4, 0.0, 0.0])
    f, what = IR.room(("card", "pot"))
    a, b = L.light(draw(I.space(f), lamp=lamp)), L.light(draw(I.space(empty), lamp=lamp))
    wall = ~np.repeat(np.repeat(what["card"] | what["pot"], 2, 0), 2, 1)
    dark = wall & (a < 0.8 * b * (a[wall].mean() / b[wall].mean()))
    import cv2
    far = cv2.distanceTransform(wall.astype(np.uint8), cv2.DIST_L2, 5)
    assert not (dark & (far > 3)).any(), "every shadow of theirs lies on the projector's own"


def test_shadows_get_softer_the_further_they_fall(draw):
    f, _ = IR.room(("card",))
    draw.over = dict(size=0.05, rim=0.0, low=0.0, power=0.2, shade=0.0)
    wide = []
    for z in (0.90, 0.72):                                                         # the same card nearer to the wall and further from it
        IR.CARD["z"], was = z, IR.CARD["z"]
        g, _ = IR.room(("card",))
        lamp = np.array([0.1, -0.32, 0.45])
        q = corners_of_the_shadow(lamp)
        IR.CARD["z"] = was
        a = shadow_alone(draw, g, lamp)
        x, y = q[:, 0].min(), int(q[:, 1].mean())
        r = a[y - 3:y + 4, int(x) - 120:int(x) + 45].mean(0)
        lo, hi = 0.0, 1.0
        inside = (r > lo + 0.1 * (hi - lo)) & (r < lo + 0.9 * (hi - lo))
        wide.append(int(inside.sum()))
    assert wide[1] > 1.4 * wide[0], wide


def test_it_is_a_good_picture_by_its_own_measure(draw):
    f, what = IR.room()
    sp = I.space(f)
    draw.over = {}
    for t in (12.0, 21.0, 36.0):
        a, b = draw(sp, t=t), draw(sp, t=t + 1 / 60)
        assert L.darkness(a) > 0.45 and L.burnt(a) < 0.02
        assert a.max() > 150, "and yet there is light"
        assert L.moving(a, b) < 0.12


@pytest.fixture(scope="module")
def shine(ctx):
    d = I.Illusions(ctx)

    def go(sp, t=0.0, size=IR.SIZE, over=None, **k):
        s = dict(I.turned(sp, t, **k), **(over or {}))
        import cv2
        t = d.draw(sp, size, s)
        assert size[0] < 1600 or t.size == (size[0] // 2, size[1] // 2), "drawn half as fine; whoever lays it on the wall smooths it, as here"
        return cv2.resize(np.frombuffer(t.read(), np.uint8).reshape(t.size[1], t.size[0], 4)[::-1, :, :3], size, interpolation=cv2.INTER_LINEAR)
    yield go
    d.release()


def green(what):
    """The made-up room's card as a plant."""
    return what["card"] if "card" in what else what["leaf"] | what["stem"]


def test_turned_round_the_shadow_itself_is_the_light_and_lies_where_geometry_puts_it(shine):
    import cv2
    f, what = IR.room(("card",))
    a = L.light(shine(I.space(f, plant=green(what)), lamp=LAMP, over=dict(size=(1e-5, 1e-5))))      # a point: no soft edge
    q = corners_of_the_shadow(LAMP, what["card"])
    want = cv2.fillPoly(np.zeros(a.shape, np.uint8), [np.round(q * 16).astype(np.int32)], 1, cv2.LINE_8, 4) > 0
    got = a > 0.10 * a.max()
    near = lambda m, d: cv2.dilate(m.astype(np.uint8), np.ones((2 * d + 1,) * 2, np.uint8)) > 0
    real = near(np.repeat(np.repeat(what["card"], 2, 0), 2, 1), 8)                 # no light of ours falls there, and the scan knows the card's edge to a cell only
    larger = (IR.WALL_Z - LAMP[2]) / (IR.CARD["z"] - LAMP[2])
    d = int(np.ceil(max(3.0, 0.8 * IR.STEP * larger)))
    assert (want & ~real).sum() > 20000
    assert not (got & ~near(want, d) & ~real).any(), "no light outside the shadow"
    rim = want & near(~want, 1)
    assert (near(got, d) | real)[rim].mean() > 0.98, "and it reaches its edge everywhere"


def test_turned_round_the_room_is_dark_and_the_projectors_own_shadows_cannot_be_seen(shine):
    import cv2
    f, what = IR.room()
    sp = I.space(f, plant=green(what))
    for t in (9.0, 20.0, 40.0, 70.0):
        a, b = shine(sp, t), shine(sp, t + 1 / 60)
        l = L.light(a)
        assert L.darkness(a) > 0.60 and L.burnt(a) < 0.02 and L.moving(a, b) < 0.12
        assert a.max() > 110, "and yet there is light"
        thing = np.repeat(np.repeat(np.any(list(what.values()), axis=0), 2, 0), 2, 1)
        beside = (cv2.dilate(thing.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0) & ~thing
        shines = cv2.dilate((l > 0.05 * l.max()).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        assert l[beside & ~shines].max(initial=0) < 0.05 * l.max(), "beside a real shadow there is nothing it could stand out from"


def test_turned_round_it_begins_and_ends_behind_the_real_plant_and_only_plants_shine(shine):
    f, what = IR.room()
    sp = I.space(f, plant=green(what))
    assert np.allclose(I.turned(sp, 0.0)["lamp"], 0) and np.allclose(I.turned(sp, I.WAY)["lamp"], 0)
    real = np.repeat(np.repeat(green(what), 2, 0), 2, 1)
    import cv2
    far = cv2.distanceTransform((~real).astype(np.uint8), cv2.DIST_L2, 5) > 12
    assert L.light(shine(sp, 0.01))[far].max() < 0.02
    assert shine(sp, 20.0).max() > 110
    none = I.space(f, plant=np.zeros_like(green(what)))
    assert shine(none, 20.0).max() <= 1, "the pot and the edge of the cloth throw no light"


# ------------------------------------------------------------------ two lamps: what one sees at a glance, at every moment of the round

def linear(a):
    return (np.asarray(a, float) / 255) ** 2.2


def pools(a):
    """(warm, cool): where which lamp's light lies, as masks."""
    e = linear(a)
    lit = e.max(-1) > 0.10
    return lit & (e[..., 0] > 1.6 * e[..., 2]), lit & (e[..., 2] > 1.6 * e[..., 0]), lit


def middle(m, w):
    ys, xs = np.nonzero(m)
    k = w[m]
    return np.array([(xs * k).sum(), (ys * k).sum()]) / k.sum()


TIMES = [k * I.ROUND / 8 for k in range(8)]


def test_at_every_moment_there_are_two_pools_of_light_and_darkness_between_and_round_them(draw):
    f, _ = IR.room()
    sp = I.space(f)
    for t in TIMES:
        a = draw(sp, t=t)
        warm, cool, lit = pools(a)
        e = linear(a).max(-1)
        assert warm.mean() > 0.02 and cool.mean() > 0.02, (t, "one of them is missing", warm.mean(), cool.mean())
        assert (lit & ~warm & ~cool).sum() < 0.12 * lit.sum(), (t, "a mixture that is neither")
        assert L.darkness(a) > 0.45, (t, "an even wash")
        assert np.percentile(e, 99) > 0.45, (t, "seen by daylight too")
        gap = np.linalg.norm(middle(warm, e) - middle(cool, e))
        assert gap > 0.22 * IR.SIZE[0], (t, "they stand together", gap)


def test_they_wander_so_that_one_sees_it_and_nothing_jumps(draw):
    f, _ = IR.room()
    sp = I.space(f)
    for t in TIMES[::2]:
        a, b, c = draw(sp, t=t), draw(sp, t=t + 1 / 60), draw(sp, t=t + 2.0)
        assert L.moving(a, b) < 0.12
        for k in (0, 1):
            one, two = pools(a)[k], pools(c)[k]
            went = np.linalg.norm(middle(one, linear(a).max(-1)) - middle(two, linear(c).max(-1)))
            assert went > 0.02 * IR.SIZE[0], (t, k, went)


def test_the_round_closes_without_a_seam():
    f, _ = IR.room()
    sp = I.space(f)
    a, b = I.settings(sp, 0.0), I.settings(sp, I.ROUND - 1e-6)
    assert np.allclose(a["lamp"], b["lamp"], atol=1e-4) and np.allclose(a["power"], b["power"], rtol=1e-3)
    apart = [np.linalg.norm(np.subtract(*I.settings(sp, t)["lamp"])) for t in np.linspace(0, I.ROUND, 200)]
    assert min(apart) > 0.3, "never together: there both colours would lie everywhere and every shadow behind its own thing"


def test_the_plant_throws_a_crisp_dark_shadow_in_a_pool_and_it_sweeps(draw):
    import cv2
    f, what = IR.room()
    g = f._replace(data=np.where(green(what)[..., None], IR.room(())[0].data, f.data))
    sp, bare = I.space(f), I.space(g)
    real = cv2.dilate(np.repeat(np.repeat(green(what), 2, 0), 2, 1).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    seen, shades = 0, []
    for t in np.arange(0, I.ROUND, I.ROUND / 12):
        s = I.settings(sp, t)
        a, b = linear(draw(sp, t=t)).max(-1), linear(draw(bare, t=t)).max(-1)
        m = (b > 0.15) & (a < 0.45 * b) & ~real
        shades.append(m)
        seen += m.mean() > 0.004
        assert s["size"][0] < 0.02 and s["size"][1] < 0.02, "small lamps: crisp edges"
    assert seen >= 6, "most of the time a shadow of the plant stands in somebody's light"
    both = [(p & q).sum() / max((p | q).sum(), 1) for p, q in zip(shades, shades[1:]) if p.any() and q.any()]
    assert np.mean(both) < 0.5, "and it does not stand still"


def test_each_lamp_can_be_seen_itself(draw):
    f, _ = IR.room()
    sp = I.space(f)
    for t in TIMES[::2]:
        s, e = I.settings(sp, t), linear(draw(sp, t=t))
        for k in (0, 1):
            x, y, z = s["lamp"][k]
            px, py = (int(round(v / z * IR.FOCAL + c)) for v, c in zip((x, y), IR.CENTRE))
            if not (30 < px < IR.SIZE[0] - 30 and 30 < py < IR.SIZE[1] - 30):
                continue
            spot, ring = e[py - 4:py + 5, px - 4:px + 5].min(-1).mean(), e[max(py - 60, 0):py + 60, max(px - 60, 0):px + 60].min(-1)
            assert spot > 0.5 and spot > 2.5 * np.median(ring), (t, k, "a small white heart in its coloured light", spot, np.median(ring))
