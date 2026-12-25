"""stage.mapping.neon: contours as thin lines. The drawing tests need a graphics card, are small and off screen."""
import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage.mapping import facing as F, hands as Hd, neon as N, room as R  # noqa: E402
from test_stage_room_look import ON, SIZE, Show, box, ctx, store  # noqa: E402,F401

W, H = SIZE
WALL = dict(corners=box(0, 0, *SIZE))
THING = dict(corners=box(120, 60, 200, 140), role="object")
NEON = dict(ON, room_kind=6.0, room_size=40.0, room_act=0.0)      # everything lit: how it is played has tests of its own


def ring(cx, cy, r, n=80):
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1).tolist()


# ------------------------------------------------------------------ the shapes

def test_distances_are_exact_and_the_way_along_is_mirrored():
    pytest.importorskip("cv2")
    f = N.build((200, 160), [(1, "wall", [[(20.3, 10.6), (180.3, 10.6), (180.3, 150.6), (20.3, 150.6)]])])
    d, s = f.data[..., 0], f.data[..., 1]
    y, x = np.nonzero(f.ids)
    want = np.minimum.reduce([x + 0.5 - 20.3, 180.3 - x - 0.5, y + 0.5 - 10.6, 150.6 - y - 0.5])
    off = np.abs(d[y, x] - want)[want > 0.5]
    assert (off < 0.05).mean() > 0.98 and off.max() < 0.5, "to a part of a pixel, or lines would not be even; only where two sides meet may it take the other"
    assert abs(s[20, 60] - s[20, 139]) < 1.5 and abs(s[80, 25] - s[80, 175]) < 1.5
    assert (f.ids[:9] == 0).all() and (f.data[:9, :, 0] == N.FAR).all()


def test_lines_go_round_what_lies_on_a_wall_and_parts_have_numbers():
    pytest.importorskip("cv2")
    f = N.build((200, 160), [(1, "wall", [[(0, 0), (200, 0), (200, 160), (0, 160)]]), (2, "thing", [ring(100, 80, 30)])])
    assert f.ids[80, 100] == 2 and f.ids[5, 5] == 1
    assert abs(f.data[80, 100, 0] - 30) < 1.2, "in the thing's middle: its own outline"
    assert abs(f.data[80, 140, 0] - 10) < 1.2, "beside it: the wall's lines follow the thing"


def test_what_is_mirrored_is_one_and_long_parts_get_rings():
    pytest.importorskip("cv2")
    arm = lambda s: [[100 + s * (x - 100), y] for x, y in ((130, 60), (190, 20), (195, 30), (140, 75))]
    f = N.build((200, 160), [(1, "thing", [ring(100, 80, 25)]), (2, "thing", [arm(1)]), (3, "thing", [arm(-1)])])
    a, b = f.parts[1], f.parts[2]
    assert a[2] == b[2] == N.RINGS and a[3] == b[3] != f.parts[0][3]
    along = f.data[..., 2]
    y, x = np.nonzero(f.ids == 2)
    m = f.ids[y, 199 - x] == 3
    assert np.abs(along[y, x] - along[y, 199 - x])[m].max() < 2.5 and m.mean() > 0.9


def test_a_mapping_that_cannot_be_worked_out_leaves_the_film(monkeypatch):
    f = N.Fields(threaded=False)
    monkeypatch.setattr(N, "build", lambda *a: 1 / 0)
    f.want(store(WALL).output().set)
    assert f.ready() is None and "ZeroDivision" in f.error


# ------------------------------------------------------------------ the sweeps

def test_sweeps_follow_strong_beats_but_not_too_often():
    v = dict(R.DEFAULTS, room_sweep=0.8)
    s, cast = N.Sweeps(), 0
    for k in range(60 * 10):
        n = len(s.fronts) + s.step
        s.frame(v, dict(level=0.5, kick=float(k % 30 < 4)), 1 / 60)
        cast += len(s.fronts) + s.step > n
        assert len(s.fronts) <= N.FRONTS and s.uniforms()["fronts"].count(-9.0) == N.FRONTS - len(s.fronts)
    assert 5 <= cast <= 11
    calm = N.Sweeps()
    for k in range(60 * 10):
        calm.frame(v, dict(level=0.5, kick=float(k % 30 < 4)), 1 / 60, calm=True)
    assert calm.step + len(calm.fronts) <= 4
    never = N.Sweeps()
    for k in range(600):
        never.frame(dict(v, room_sweep=0.0), dict(kick=float(k % 30 < 4)), 1 / 60)
    assert never.step == 0 and not never.fronts


def test_a_front_that_is_over_is_everybodys_state():
    s = N.Sweeps()
    s._since = 9.0
    assert s.cast() and not s.cast()
    for _ in range(200):
        s.frame(dict(R.DEFAULTS, room_sweep=0.0), {}, 1 / 60)
    assert s.step == 1 and s.fronts == []


# ------------------------------------------------------------------ the picture

def steady(show, **v):
    """The picture once the shapes are worked out; the clock stands still while they are."""
    for _ in range(2000):
        show.frame(values=dict(NEON, **v))
        n = show.out._neon
        if n is not None and n.field is not None and not n.fields.busy:
            break
        time.sleep(0.005)
    return show.frame(values=dict(NEON, **v), dt=1 / 60)


def test_neon_on_walls_and_things_black_between_and_dark_in_a_blackout(ctx):  # noqa: F811
    pytest.importorskip("cv2")
    st = store(WALL, THING)
    show = Show(ctx, st, grey=90)
    a = steady(show)
    assert show.out.gate.error == "" and show.out._neon.fields.error == ""
    for part in (a[62:138, 122:198], a[5:50, 5:300]):
        assert part.max() > 170 and np.median(part.max(-1)) < 85 and part.max(-1).min() < 30, "thin bright lines, dark between them"
    show.st.dark = True
    assert show.frame(dark=True).max() == 0
    show.st.dark = False
    assert show.frame(master=0.0).max() == 0
    st.command(dict(cmd="surf", op="set", id=2, look="film"))
    assert (steady(show)[70:130, 130:190] == 90).all()


def test_lines_have_the_same_width_everywhere(ctx):  # noqa: F811
    pytest.importorskip("cv2")
    n, st = N.Neon(ctx), store(dict(corners=[[20, 20], [300, 60], [280, 190], [40, 170]]))
    n.fields = N.Fields(threaded=False)
    v = dict(R.DEFAULTS, room_size=60.0, room_dash=0.0, room_pattern=1.0)
    t = n.draw(st.output().set, SIZE, N.settings(v, N.Sweeps(), 0.0, R.State().space(SIZE)))
    g = np.frombuffer(t.read(), np.uint8).reshape(H, W, 4)[::-1, :, :3].max(-1).astype(float)
    f = N.build(SIZE, [(1, "wall", [[(20, 20), (300, 60), (280, 190), (40, 170)]])])
    d, share = f.data[..., 0], []
    for lo, hi in ((20, 25), (35, 40), (50, 54)):                          # between the lines and on them, for each side of the shape alike
        m = (d > lo) & (d < hi) & (f.ids == 1)
        share.append((g[m] > 0.6 * g.max()).mean())
    assert g.max() > 170 and all(s < 0.55 for s in share)
    n.release()


def test_dark_things_get_more_light_in_their_lines_and_stay_dark_between_them(ctx):  # noqa: F811
    pytest.importorskip("cv2")
    n, st = N.Neon(ctx), store(WALL, dict(corners=box(60, 40, 260, 160), role="object"))
    n.fields = N.Fields(threaded=False)
    got = {}
    for lift in (0.0, 1.0):
        t = n.draw(st.output().set, SIZE, N.settings(dict(R.DEFAULTS, room_lift=lift, room_pattern=1.0), N.Sweeps(), 0.0, R.State().space(SIZE)))
        got[lift] = np.frombuffer(t.read(), np.uint8).reshape(H, W, 4)[::-1, :, :3].astype(float).copy()
    leaf, wall = np.s_[45:155, 65:255], np.s_[4:32, 4:300]
    assert got[1.0][leaf].mean() > 1.35 * got[0.0][leaf].mean() and 0.6 < got[1.0][wall].mean() / got[0.0][wall].mean() < 0.9, "the wall steps back a little"
    assert np.percentile(got[1.0][leaf].max(-1), 20) < 60, "the ground between the lines stays dark"
    n.release()


def form_of(z, here=None):
    here = np.ones_like(z) if here is None else here
    return np.stack([z, z, here, 0 * z], -1).astype(np.float32)


def test_walls_and_their_corners_are_flat_and_a_trunk_is_round():
    pytest.importorskip("cv2")
    x, y = np.meshgrid(np.linspace(-0.37, 0.37, 320), np.linspace(-0.21, 0.21, 180))
    corner = np.minimum(1.0 / (1 + 0.4 * x), 0.95 / np.maximum(1 - 0.9 * x, 0.2))          # two walls that meet
    noise = 1 + 0.004 * np.random.default_rng(2).normal(size=x.shape)
    assert (N.round_pieces(corner, np.ones(x.shape)) > 127).mean() < 0.01 and (N.round_pieces(corner * noise, np.ones(x.shape)) > 127).mean() < 0.08
    trunk = np.abs(x) < 0.06
    z = np.where(trunk, 0.9 - np.sqrt(np.maximum(0.06 ** 2 - x ** 2, 0)), 0.9)
    r = N.round_pieces(z * noise, trunk) > 127
    assert r[trunk].mean() > 0.9 and r[~trunk].mean() < 0.05


def test_with_a_measured_form_drawn_shapes_win_and_it_stands_alone_where_nothing_is_drawn(ctx):  # noqa: F811
    pytest.importorskip("cv2")
    from stage.mapping import surfaces as S
    n = N.Neon(ctx)
    n.fields = N.Fields(threaded=False)
    x = (np.arange(160) - 80) / 80
    half = np.abs(x) < 0.3
    z = np.tile(np.where(half, 1 - 0.1 * np.sqrt(np.maximum(1 - (x / 0.3) ** 2, 0)), 1.0), (100, 1))
    tex = lambda a, c, t: ctx.texture((160, 100), c, a.tobytes(), dtype=t, alignment=1)
    here = np.tile(half, (100, 1)).astype(np.float32)
    round_ = tex((here * 255).astype(np.uint8), 1, "f1")
    form = (tex(form_of(z), 4, "f4"), 320, 200, (160.0, 100.0, 430.0, 0.0), round_)
    st, space = store(WALL, THING), R.State().space(SIZE)

    def shot(sset, true, f):
        t = n.draw(sset, SIZE, N.settings(dict(R.DEFAULTS, room_true=true), N.Sweeps(), 0.0, space), f)
        return np.frombuffer(t.read(), np.uint8).reshape(H, W, 4)[::-1, :, :3].astype(int).copy()
    drawn = shot(st.output().set, 0.0, None)
    assert (shot(st.output().set, 0.0, form) == drawn).all(), "0: as if there were no form"
    both = shot(st.output().set, 0.5, form)
    assert (both[:, :80] == drawn[:, :80]).all() and (both[:, 240:] == drawn[:, 240:]).all(), "where it is flat the drawn shapes stay as they are"
    assert np.abs(both - drawn)[:, 118:202].max() > 60, "on what is round, rings"
    alone = shot(st.output().set, 1.0, form)
    assert np.abs(alone - drawn).max() > 60
    empty = S.SurfaceSet(SIZE, [S.new_surface(1, SIZE, "Full frame")])
    form2 = (tex(form_of(z, here), 4, "f4"), *form[1:])
    a = shot(empty, 0.5, form2)
    assert a[:, :100].max() < 8 and a[:, 120:200].max() > 120, "nothing is drawn: the form alone, and nothing beside it"
    n.release()


def test_off_nothing_of_it_is_made_and_lean_mode_shows_plain_lines(ctx):  # noqa: F811
    show = Show(ctx, store(WALL))
    show.frame(values=ON)
    assert show.out._neon is None
    show.st.room.lean = "simple"
    a = show.frame(values=NEON, dt=0.05)
    assert show.out._neon is None and a.std() > 15


def ball(n=48):
    """A smooth ball as a model's vertices, with rings from its south pole to its north pole."""
    a, b = np.linspace(0, math.pi, n + 1), np.linspace(0, 2 * math.pi, 2 * n + 1)
    p = lambda i, j: (math.sin(a[i]) * math.cos(b[j]), math.cos(a[i]), math.sin(a[i]) * math.sin(b[j]))
    t = [p(*q) for i in range(n) for j in range(2 * n) for q in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j), (i + 1, j + 1), (i, j + 1))]
    t = np.float32(t)
    return np.concatenate([t, t, t[:, 1:2], np.zeros((len(t), 1), np.float32)], 1)


def test_a_model_stands_before_the_lines_and_has_an_outline_and_rings(ctx):  # noqa: F811
    pytest.importorskip("cv2")
    n, st = N.Neon(ctx, "."), store(WALL)
    n.fields = N.Fields(threaded=False)
    v = dict(R.DEFAULTS, room_size=40.0, room_shape=2.0, room_px=0.0, room_big=0.3, room_turn=0.0, room_strength=1.0)
    n.models.name, n.models._got = "ball", (ball(),)
    s = N.settings(v, N.Sweeps(), 0.0, R.State().space(SIZE), model="ball")
    a = np.frombuffer(n.draw(st.output().set, SIZE, s).read(), np.uint8).reshape(H, W, 4)[::-1].astype(int)
    yy, xx = np.mgrid[0:H, 0:W] + 0.5
    r = np.hypot(xx - W / 2, yy - H / 2)
    size = 0.3 * 0.5 / 1.35                                                # in distances to the wall; it stands before it
    R_ = 1.35 * W * math.tan(math.asin(size / (1 - 0.95 * size)))
    assert (a[r < R_ - 3][:, 3] == 255).all(), "it hides what is behind it"
    rim = a[np.abs(r - R_ + 1.2) < 0.7][:, :3].max(-1)
    assert np.percentile(rim, 15) > 130, "its outline is closed"
    inside = a[r < R_ * 0.8][:, :3].max(-1)
    assert inside.max() > 150 and np.median(inside) < 90, "rings, and dark between them"
    v["room_shape"] = 0.0
    b = np.frombuffer(n.draw(st.output().set, SIZE, N.settings(v, N.Sweeps(), 0.0, R.State().space(SIZE), model="ball")).read(), np.uint8).reshape(H, W, 4)[::-1]
    assert (b[r < R_ - 3][:, 3] < 255).any()
    n.release()


def test_a_front_changes_no_large_area_at_once(ctx):  # noqa: F811
    pytest.importorskip("cv2")
    n, st = N.Neon(ctx), store(WALL, THING)
    n.fields = N.Fields(threaded=False)
    v, s, mean = dict(R.DEFAULTS, room_size=40.0, room_sweep=1.0, room_music=1.0), N.Sweeps(), []
    for k in range(240):
        s.frame(v, dict(level=0.6, low=0.8 * float(k % 30 < 6), kick=float(k % 30 < 4)), 1 / 60)
        t = n.draw(st.output().set, SIZE, N.settings(v, s, k / 60, R.State().space(SIZE)))
        g = np.frombuffer(t.read(), np.uint8).reshape(H, W, 4)[..., :3].astype(float) / 255
        mean.append(float((g ** 2.2 @ np.array([0.2126, 0.7152, 0.0722])).mean()))
    # light of the whole picture, a tenth of full white or more, there and back within a third of a second, would be a flash
    m = np.array(mean)
    assert max(abs(m[k:k + 20].max() - m[k:k + 20].min()) for k in range(220)) < 0.10
    n.release()


# ------------------------------------------------------------------ the hands

def test_a_hand_holds_together_in_every_pose():
    p, tri = Hd.skin()
    assert np.isfinite(p).all() and p.shape[1] == 16 and tri.max() == len(p) - 1 and len(tri) < 45000
    assert np.abs(p[:, 12:].sum(1) - 1).max() < 0.02 and p[:, 8:12].max() == 16
    edges = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1), axis=0)
    near = (p[edges, 1].min(1) > -10)                                      # the arm's end is drawn out on purpose
    rng = np.random.default_rng(3)
    for k in range(10):
        pose = np.concatenate([rng.uniform(0, 0.8, 15), rng.uniform((0, -0.9, -0.2), (1.2, 1.0, 0.2))])
        b = Hd.bones(np.append(pose, rng.uniform(0, 1)))[0]
        assert np.abs(np.linalg.det(b[:, :3, :3]) - 1).max() < 1e-6
        at = (np.einsum("nkij,nj->nki", b[p[:, 8:12].astype(int)], np.append(p[:, :3], np.ones((len(p), 1)), 1)) * p[:, 12:, None]).sum(1)[:, :3]
        d = np.linalg.norm(at[edges[near, 0]] - at[edges[near, 1]], axis=1)
        assert d.max() < 1.6 and np.percentile(d, 99.5) < 0.7, "one skin, nowhere torn"


def moving(secs, start=None, beat=30, **v):
    """The hands' numbers frame by frame."""
    s, v, out = start or N.Sweeps(), {**R.DEFAULTS, "room_act": 0.0, 'room_hands': 2.0, 'room_sweep': 0.7, **v}, []
    for k in range(int(secs * 60)):
        s.frame(v, dict(level=0.6, kick=float(k % beat < 4)), 1 / 60)
        out.append(np.stack([o.x.copy() for o in s.hands.each]))
    return s, np.array(out)


def test_hands_come_in_cast_on_strong_beats_and_withdraw_without_a_jump():
    s, a = moving(12, room_hand_life=1.0)
    space = R.State().space(SIZE)
    assert s.hands.on and a[-1, :, 18].min() > 0.95 and len(s.hands.bodies(space)) == 2
    assert np.abs(np.diff(a, axis=0)).max() < 0.25 and np.abs(np.diff(a, 2, axis=0)).max() < 0.08, "they move and never snap"
    assert a[..., 19].max() > 0.4 and a[..., 16].max() > 0.6 and a[..., 16].min() < -0.4, "a cast lifts the palms; else they hang"
    late = a[200:]
    assert np.abs(late[:, 0] - late[:, 1]).max() < 1e-6, "a pair is mirrored"
    assert np.abs(np.diff(late, axis=0)).max((1, 2)).min() > 1e-4, "never still"
    begun = np.flatnonzero(np.diff(a[:, 0, 16]) > 0.02)                    # the wrist lifts
    assert len(begun) and np.diff(begun)[np.diff(begun) > 60].size < 4, "they finish a cast, and breathe, before the next one, however many beats there are"
    n = len(s.fronts)
    s._since, s.hands.since = 9.0, 1.0
    s.cast()
    assert s.hands.since == 1.0, "one is not broken off for another"
    s.fronts.pop()
    s._since, s.hands.since = 9.0, 9.0
    s.cast()
    assert s.hands.since == 0.0 and s.fronts[n:] == [-0.09], "the front leaves when they are out in front"
    for _ in range(600):
        s.frame(dict(R.DEFAULTS, room_hands=0.0), {}, 1 / 60)
    assert not s.hands.on and s.hands.bodies(space) == []


@pytest.mark.parametrize("eye", [(0.0, 0.0, 0.0), (0.5, 0.2, -0.3), (-0.4, -0.2, 0.2)])
def test_hands_come_out_of_the_wall_at_the_viewer(eye):
    st = R.State()
    st.frame(dict(room_seen=1.0, room_vx=eye[0], room_vy=eye[1], room_vz=eye[2]), 0.0)
    space = st.space((1920, 1080))
    s, _ = moving(6, room_hand_life=0.0, room_sweep=0.0)
    for b, m in s.hands.bodies(space):
        ahead = m[:3, 1] / np.linalg.norm(m[:3, 1])
        assert 25 < F.readable(ahead, m[:3, 3], space.eye) < 62, "they reach at the viewer, far enough outwards for the forearm to be seen"
        assert Hd.openings([(b, m)], space), "and there is a place where they come out"
        c = Hd.openings([(b, m)], space)[0][0][:3]
        assert np.linalg.norm(m[:3, 3] - c) > 0.45 * Hd.LONG * np.linalg.norm(m[:3, 1]), "at least a palm's length of forearm stands out of the wall"
        near = space.nearness(0)
        wrist, tip = (near @ m @ b[k] @ np.array([*at, 1.0]) for k, at in ((0, (0, 0, 0)), (10, Hd.DIGITS[1]["root"] + Hd.DIGITS[1]["ahead"] * 11)))
        knuckle = near @ m @ b[0] @ np.array([*Hd.DIGITS[1]["root"], 1.0])
        assert 0.15 < min(tip, knuckle) < wrist < 1.0 and tip < wrist + 0.01, "the hand reaches at the viewer, curved fingers and all, and never into their face"
        assert near @ m @ np.array([0, -30.0, 0, 1]) > 1.0, "the arm comes out of the wall"
    a, b = Hd.palms(s.hands.bodies(space), space)
    assert a[0] < b[0]


def test_beside_a_corner_a_hand_keeps_clear_of_the_next_wall():
    from stage.mapping import blocks as B
    g = B.flat((1920, 1080))
    side = (np.array([1.0, 0, 0]), np.array([-0.16, 0, 1.0]), np.array([0, 0, 1.0]), np.array([0, -1.0, 0]))      # a wall that comes forward just left of the middle
    g = g._replace(walls=(*g.walls, side))
    s, _ = moving(6, room_hand_life=0.0, room_sweep=0.0)
    slant = (np.array([0.94, 0, -0.34]), np.array([-0.05, 0, 1.0]), np.array([0.34, 0, 0.94]), np.array([0, -1.0, 0]))      # one that runs away from the viewer: the left hand comes out of it
    for g, eye in ((g, (0.0, 0.0, 0.0)), (g, (0.3, 0.0, 0.0)), (g._replace(walls=(g.walls[0], slant)), (0.0, 0.0, 0.0))):
        for b, m in s.hands.bodies(F.Space(g, eye)):
            v = Hd.skin()[0]
            v = v[v[:, 1] > 0][::7]
            at = (np.einsum("nkij,nj->nki", b[v[:, 8:12].astype(int)], np.append(v[:, :3], np.ones((len(v), 1)), 1)) * v[:, 12:, None]).sum(1)
            X = (m @ at.T).T[:, :3]
            assert min(((X - w[1]) @ w[0]).min() for w in g.walls) > 0, "the whole hand stands in the room"


def rooms():
    from stage.mapping import blocks as B
    flat = B.flat((1920, 1080))
    a = math.radians(50)
    n = np.array([math.cos(a), 0.0, -math.sin(a)])                          # a corner: the left wall comes forward
    left = (n, np.array([-0.18, 0, 1.0]), np.array([math.sin(a), 0, math.cos(a)]), np.array([0, -1.0, 0]))
    return dict(flat=flat, corner=flat._replace(walls=(*flat.walls, left)), tall=B.flat((1080, 1080)))


@pytest.mark.parametrize("room", ["flat", "corner", "tall"])
@pytest.mark.parametrize("wish", [dict(), dict(room_hand_big=0.9, room_hand_life=1.0), dict(room_hand_big=0.5, room_hand_y=0.45, room_hand_apart=0.8), dict(room_hands=1.0, room_hand_y=-0.5)])
def test_no_finger_leaves_the_picture_in_a_minute_of_movement_and_casts(room, wish):
    g, s = rooms()[room], N.Sweeps()
    v = {**R.DEFAULTS, "room_hands": 2.0, "room_sweep": 0.8, **wish}
    for eye in ((0.0, 0.0, 0.0), (0.25, 0.1, -0.2)):
        space, jumps, was = F.Space(g, eye), 0.0, None
        for k in range(60 * 30):
            s.frame(v, dict(level=0.6, low=0.7 * float(k % 30 < 8), kick=float(k % 30 < 4)), 1 / 60)
            if k < 150 or k % 3:
                continue
            both = s.hands.bodies(space)
            at = []
            for b, m in both:
                X = (np.einsum("kij,kj->ki", b[Hd._KB], Hd._KP) @ m.T)[:, :3]
                p, seen = F.pixels(space, X), (X @ space.normals.T - space.off > 0).all(1)      # what is inside a wall already is not seen: a hand may withdraw sideways
                assert not seen.any() or p[seen].min() > 0 and p[seen].max() < 1, (k, p[seen].min(0), p[seen].max(0))
                at.append(p[3])                                              # at the wrist: fingers may be quick
            if was is not None:
                jumps = max(jumps, np.abs(np.array(at) - was).max())
            was = np.array(at)
        assert jumps < max(0.07, 0.115 * v["room_hand_big"]), "and it is kept in without a jerk, for a hand of its size"


def test_the_one_way_in_holds_a_hand_and_lets_go():
    space, v = R.State().space((1920, 1080)), {**R.DEFAULTS, "room_hands": 2.0, "room_sweep": 0.0}
    s = N.Sweeps()
    for _ in range(240):
        s.frame(v, {}, 1 / 60)
    goal = np.array([0.1, 0.2, 0.3] * 5 + [0.5, 0.2, 0.1, 1.0, 0.0, 0.0, 0.0, 3.0, 0.0])
    before = s.hands.bodies(space)[0][1]
    s.hands.live = lambda n: (goal, 1.0, (0.3, 0.2, 0.1, 0.05)) if n == 0 else None
    for k in range(18):
        s.frame(v, {}, 1 / 60)
    a, b = s.hands.each
    assert np.abs(a.x[:15] - goal[:15]).max() < 0.05 and a.x[24] == pytest.approx(0, abs=0.02), "it is there within a third of a second"
    assert b.hold == 0 and np.abs(b.x[:15] - goal[:15]).max() > 0.05, "the other one is free"
    assert np.linalg.norm(s.hands.bodies(space)[0][1][:3, 3] - before[:3, 3]) > 0.02
    s.hands.live = lambda n: (np.full(24, np.nan), 1.0, (0,) * 4)
    s.frame(v, {}, 1 / 60)
    assert np.isfinite(a.x).all() and a.hold == 0
    s.hands.live = lambda n: (np.append(goal, 1.0), 1.0, (0,) * 4, (0.0, math.pi / 2, 0.0, -0.3 if n == 0 else 0.3, -0.2, 0.3))
    for k in range(90):
        s.frame(v, {}, 1 / 60)
    for (q, m), side in zip(s.hands.bodies(space), (-1, 1)):
        hand = m @ q[0]
        assert F.readable(-hand[:3, 2], m[:3, 3], space.eye) < 6 and hand[:3, 1] @ space.over > 0.98 * np.linalg.norm(hand[:3, 1]), "the palm at the viewer, fingers up"
        assert (np.linalg.det(m[:3, :3]) > 0) == (side < 0), "a right hand and a left hand"
        assert ((m @ q[0] @ np.array([0, 0, 0, 1.0]))[:3] @ space.right) * side > 0
    for _ in range(300):
        s.frame({**v, "room_hands": 0.0}, {}, 1 / 60)
    assert not s.hands.on, "whoever holds them, Hands at 0 sends them away"


def test_a_cast_shows_the_palm_to_the_viewer():
    s, _ = moving(6, room_sweep=0.0)
    space, best = R.State().space((1920, 1080)), 180.0
    s.hands.cast()
    v = dict(R.DEFAULTS, room_hands=2.0, room_sweep=0.0)
    for _ in range(100):                                                    # a gentle one takes a good second to open
        s.frame(v, {}, 1 / 60)
        b, m = s.hands.bodies(space)[0]
        best = min(best, F.readable(-(m @ b[0])[:3, 2], m[:3, 3], space.eye))
    assert best < 45, "the palm looks at the viewer, spread outwards as the arms are"


def test_hands_hide_what_is_behind_them_and_only_the_wanted_one_is_there(ctx):  # noqa: F811
    pytest.importorskip("cv2")
    n, st = N.Neon(ctx), store(WALL)
    n.fields = N.Fields(threaded=False)
    s, _ = moving(5, room_hand_life=0.0)
    v = dict(R.DEFAULTS, room_hands=2.0, room_size=40.0)

    def alpha(hands):
        n.draw(st.output().set, SIZE, N.settings(v, s, 0.0, R.State().space(SIZE), hands=hands))
        return np.frombuffer(n.space[0].read(), np.float32).reshape(H, W, 4)[::-1, :, 2] > 0.5, np.frombuffer(n.target[0].read(), np.uint8).reshape(H, W, 4)[::-1, :, 3]
    solid, a = alpha(s.hands)
    assert 0.05 < solid.mean() < 0.4 and (a[solid] == 255).all(), "nothing shines through them"
    assert solid[:, :W // 2].any() and solid[:, W // 2:].any()
    s.hands.shown = 1
    one, _ = alpha(s.hands)
    assert not one[:, :W // 4].any() and one.mean() > 0.02
    n.release()


def test_a_hand_is_one_form_whatever_it_lies_on(ctx):  # noqa: F811
    """Its lines and its light must not change where the wall below it ends and a dark cloth begins."""
    pytest.importorskip("cv2")
    n = N.Neon(ctx)
    n.fields = N.Fields(threaded=False)
    s, _ = moving(5, room_hand_life=0.0)
    v, got = dict(R.DEFAULTS, room_hands=2.0, room_size=40.0, room_lift=1.0), []
    for st in (store(WALL), store(WALL, dict(corners=box(W * 0.2, 0, W * 0.8, H), role="object"))):
        sset = st.output().set
        assert n.known(sset)
        n.murk = 0.4
        n.draw(sset, SIZE, N.settings(v, s, 0.0, R.State().space(SIZE), hands=s.hands))
        solid = np.frombuffer(n.space[0].read(), np.float32).reshape(H, W, 4)[..., 2] > 0.5
        got.append(np.frombuffer(n.target[0].read(), np.uint8).reshape(H, W, 4)[..., :3].astype(int))
    assert solid[:, int(W * 0.2):int(W * 0.8)].sum() > 300 and (solid[:, :int(W * 0.2)].sum() > 40 or solid[:, int(W * 0.8):].sum() > 40)
    assert np.abs(got[0] - got[1])[solid].max() <= 1
    n.release()


def test_a_sleeve_goes_on_beyond_the_corner_of_the_room(ctx):  # noqa: F811
    from stage.mapping import blocks as B
    n, st = N.Neon(ctx), store(WALL)
    n.fields = N.Fields(threaded=False)
    flat = B.flat(SIZE)
    a, z = 0.7, float(flat.walls[0][1][2])
    left = (np.array([np.cos(a), 0.0, -np.sin(a)]), np.array([-0.1 * z, 0.0, z]), np.array([np.sin(a), 0.0, np.cos(a)]), np.array([0, -1.0, 0]))      # comes forward left of the middle
    g = flat._replace(walls=(*flat.walls, left))
    y, x = np.mgrid[0:H, 0:W] + 0.5
    who = B.on_walls(g, np.stack([x.ravel(), y.ravel()], 1))[1].reshape(H, W)
    assert 0.2 < (who == 1).mean() < 0.7
    edge = int((who[H // 2] == 1).sum())
    pics = []
    for eye in ((0.0, 0.0, 0.0), (0.1, 0.05, 0.0)):
        s = N.settings(dict(R.DEFAULTS, room_size=40.0), N.Sweeps(), 0.0, F.Space(g, eye))
        size = 0.12 * z
        s.update(alone=True, holes=[(np.array([0.06 * z, 0.0, z, 1.0]), np.array([size, 0, 0]), np.array([0, size, 0]), 0)])
        n.draw(st.output().set, SIZE, s)
        pics.append(np.frombuffer(n.target[0].read(), np.uint8).reshape(H, W, 4)[::-1].astype(int))
    for p in pics:
        on = p[..., 3] > 100
        assert on[:, edge - 25:edge - 2].sum() > 200 and on[:, edge + 2:edge + 25].sum() > 200, "it lies on both walls"
        assert abs(on[:, edge - 2].sum() - on[:, edge + 1].sum()) <= 4, "and has no step at the corner"
    n.release()


def sixteen_bars(room="flat", every=6, **v):
    """(the hands' numbers, the room) through all they do with music in sixteen bars, casts and all."""
    space, s = F.Space(rooms()[room] if isinstance(room, str) else room, (0.0, 0.0, 0.0)), N.Sweeps()
    v = dict(R.DEFAULTS, **{**dict(room_hands=2.0, room_hand_big=0.62, room_hand_apart=0.22), **v})
    for k in range(60 * 34):
        s.frame(v, dict(level=0.6, low=math.exp(-5 * (k % 30) / 30), kick=float(k % 30 < 3)), 1 / 60, bar=k / 120)
        got = s.hands.ahead(space, (0.0, 0.0))
        if k > 150 and k % every == 0:
            yield v, s, space, got


@pytest.mark.parametrize("room", ["flat", "corner"])
def test_an_arm_does_only_what_an_arm_can_do_and_two_never_come_out_of_one_place(room):
    """Through sixteen bars: no wrist is folded, and two arms never read as one long arm with a hand at each end."""
    bent, apart = [], []
    for _, _, _, (bodies, _, holes) in sixteen_bars(room):
        for b, m in bodies:
            arm, hand = m[:3, 1], m[:3, :3] @ b[0][:3, 1]
            bent.append(math.degrees(math.acos(min(float(arm @ hand) / float(np.linalg.norm(arm) * np.linalg.norm(hand)), 1.0))))
        if len(holes) == 2 and min(h[0][3] for h in holes) > 0.5:
            (a, _, u, _), (b, _, w, _) = holes
            apart.append(np.linalg.norm(a[:3] - b[:3]) / (np.linalg.norm(u) + np.linalg.norm(w)))
    assert len(bent) > 500 and max(bent) < 51, max(bent)
    assert len(apart) > 200 and min(apart) > 1.3, min(apart)


def bends(o):
    """(4 fingers from the index, 3 joints) radians, as drawn."""
    return Hd._NIL + Hd._PER * np.asarray(o.x[:15]).reshape(5, 3)[1:]


def test_no_finger_is_ever_a_hook():
    """Straight knuckles and bent tips are a claw. In every frame of sixteen bars, casts and all: the middle joint hardly more bent than the knuckle, the last at most two thirds of the middle one, and no
    knuckle bent back."""
    rest, spread = [], []
    for v, s, _, _ in sixteen_bars(every=1):
        for o in s.hands.each:
            a = bends(o)
            assert (a[:, 1] <= np.maximum(a[:, 0], 0) + Hd.HOOK + 1e-6).all() and (a[:, 2] <= 0.66 * np.maximum(a[:, 1], 0) + 1e-6).all() and a[:, 0].min() > -0.12, a.round(2)
            spread.append(o.x[15])
            if s.hands.since > 4.0 and o.x[18] > 0.95:
                rest.append(a[:, 0])
    m = np.median(rest, 0)
    assert (np.diff(m) > 0).all(), "more bent from the index to the little finger"
    assert np.median(spread) < 0.36 and 0.45 < max(spread) < 1.0, "nearly together, and wide only for a moment"


@pytest.mark.parametrize("bend", [np.zeros(5), np.full(5, 0.5), np.full(5, 1.3), np.array([0.1, 0.0, 0.2, 0.9, 1.4]), Hd.REST, Hd.GATHER, Hd.OPEN])
def test_the_joints_are_coupled_whatever_is_asked_for(bend):
    x = Hd.soft(bend, np.asarray(bend) + 0.6, np.asarray(bend) + 0.9)       # joints that trail far behind
    a = Hd._NIL + Hd._PER * x.reshape(5, 3)[1:]
    assert np.allclose(a[:, 0], bend[1:]) and (a[:, 1] <= a[:, 0] + Hd.HOOK + 1e-9).all() and (a[:, 2] <= 0.66 * a[:, 1] + 1e-9).all()
    assert np.allclose(Hd.unhooked(x), x), "what is right already stays"
    claw = np.tile([0.0, 1.0, 1.0], 5)
    a = Hd._NIL + Hd._PER * Hd.unhooked(claw).reshape(5, 3)[1:]
    assert (a[:, 1] <= Hd.HOOK + 1e-9).all() and (Hd.unhooked(claw, 0.0) == claw).all(), "and what is told stays as it is told"


def test_a_movement_runs_from_the_arm_outwards_and_the_tips_come_last():
    """The arm, the wrist, the knuckles from the little finger to the index, then joint by joint."""
    o = Hd._One(1)
    o.x[18] = 1.0
    a, b = np.zeros(25), np.zeros(25)
    b[:15], b[15:18], b[18:25] = 0.5, 0.5, 0.5
    a[18] = b[18] = 1.0
    o.x[:], half = a, np.full(25, np.nan)
    keep, Hd.unhooked = Hd.unhooked, lambda x, much=1.0: x                  # the springs alone
    try:
        for k in range(240):
            o.frame(b, 1 / 60, False)
            half = np.where(np.isnan(half) & (o.x >= 0.25) & (b > a), k / 60, half)
    finally:
        Hd.unhooked = keep
    arm, wrist = half[20], half[16]
    knuckles, middle, tips = (half[[3 * i + j for i in (4, 3, 2, 1)]] for j in range(3))      # from the little finger
    assert arm < wrist < knuckles[0], (arm, wrist, knuckles)
    assert all((np.diff(x) > 0.01).all() for x in (knuckles, middle, tips)) and (knuckles < middle).all() and (middle < tips).all()
    assert 0.03 < (wrist - arm) < 0.14 and 0.03 < (tips - middle).mean() < 0.14


def test_a_gesture_keeps_its_exact_form():
    from stage.mapping import mudras as MU
    s, p = N.Sweeps(), MU.Player()
    s.hands.show = p.tell
    p.play(["gyan"])
    v = dict(R.DEFAULTS, room_hands=2.0)
    for k in range(420):
        p.frame(1 / 60)
        s.frame(v, dict(level=0.5), 1 / 60, bar=k / 120)
    o = s.hands.each[1]
    want = p.tell(1).goal
    assert np.abs(o.x[:15] - want[:15]).max() < 0.01 and o.pose[19] == 0.0, "nothing of the loose hand is mixed in"


def test_two_hands_look_the_same_size_whichever_wall_each_lies_on():
    size = [[], []]
    for v, s, space, (bodies, _, _) in sixteen_bars("corner", every=30):
        if len(bodies) == 2 and min(o.x[18] for o in s.hands.each) > 0.98:
            for k, (b, m) in enumerate(bodies):
                p = F.pixels(space, (np.einsum("kij,kj->ki", b[Hd._KB], Hd._KP) @ m.T)[:, :3]) * (16, 9)
                size[k].append(np.linalg.norm(np.ptp(p, axis=0)))
    a, b = np.median(size, 1)
    assert len(size[0]) > 20 and 0.82 < a / b < 1.22, (a, b)


@pytest.mark.parametrize("room", ["flat", "corner"])
def test_the_fingers_of_two_hands_do_not_tangle(room):
    free = []
    for v, s, space, (bodies, _, _) in sixteen_bars(room, every=12):
        if len(bodies) == 2 and min(o.x[18] for o in s.hands.each) > 0.95:
            a, b = (F.pixels(space, (np.einsum("kij,kj->ki", b[Hd._KB], Hd._KP) @ m.T)[:, :3])[:, 0] for b, m in bodies)
            free.append(b.min() - a.max())
    assert len(free) > 60 and (np.array(free) < 0).mean() < 0.03 and min(free) > -0.02, (min(free), np.median(free))


@pytest.mark.parametrize("room", ["flat", "corner", "tall"])
def test_hands_find_their_place_before_they_are_seen(room):
    """Or they come out in one place and slide to another. And nobody waits long for them."""
    s, space, was, step, out = N.Sweeps(), F.Space(rooms()[room], (0.05, 0.1, -0.1)), None, [], None
    v = dict(R.DEFAULTS, room_hands=2.0, room_hand_big=0.9, room_hand_apart=0.7, room_hand_y=0.3)
    for k in range(180):
        s.frame(v, dict(level=0.6), 1 / 60, bar=k / 120)
        s.hands.bodies(space)
        fit = np.array(s.hands._fit) if s.hands._fit is not None else None
        if max(o.x[18] for o in s.hands.each) > 0.05:
            out = k if out is None else out
            assert s.hands.ready
            if was is not None:
                step.append(np.abs(fit - was).max())
            was = fit
    assert out < 45 and max(step) < 1e-6, (out, max(step))


def test_a_hand_in_the_wall_darkens_nothing_there():
    """While one hand is alone, the place where the other one waits is as bright as the rest: both palms are where the seen hand is, and they part without a jump."""
    was, step, alone = None, [], 0
    for v, s, space, _ in sixteen_bars(every=1):
        p, out = np.array(N.settings(v, s, 0.0, space, hands=s.hands)["palms"]).reshape(-1, 2), [o.x[18] for o in s.hands.each]
        if min(out) < 0.35 and max(out) > 0.99 and len(p) == 2:
            alone += 1
            assert np.abs(p[0] - p[1]).max() < 0.02
        if was is not None:
            step.append(np.abs(p - was).max())
        was = p
    assert alone > 30 and max(step) < 0.08, (alone, max(step))


def test_open_palms_look_at_the_viewer_for_a_good_part_of_sixteen_bars():
    seen = []
    for v, s, space, (bodies, _, _) in sixteen_bars(every=15):
        seen += [F.readable(-(m @ b[0])[:3, 2], m[:3, 3], space.eye) < 60 for b, m in bodies]
    assert 0.28 < np.mean(seen) < 0.75, "and they hang in between, or a raised hand would say nothing"


def test_no_end_of_an_arm_is_seen(ctx):  # noqa: F811
    """Where the arm meets the wall it has dissolved: along its outline there the picture hardly changes from inside to outside."""
    cv2 = pytest.importorskip("cv2")
    n, st = N.Neon(ctx), store(WALL)
    n.fields, checked = N.Fields(threaded=False), 0
    from stage.mapping import blocks as B
    from stage.mapping.facing import pixels
    for v, s, space, got in sixteen_bars(B.flat(SIZE), every=120):      # (the room in the picture's own px, as in the show)
        n.draw(st.output().set, SIZE, dict(N.settings(v, s, 0.0, space, hands=s.hands), alone=True))
        a = np.frombuffer(n.target[0].read(), np.uint8).reshape(H, W, 4)[::-1, :, 3].astype(float) / 255
        solid = np.frombuffer(n.space[0].read(), np.float32).reshape(H, W, 4)[::-1]
        body, far = (solid[..., 2] > 0.5).astype("u1"), solid[..., 3] * np.linalg.norm(space.g.middle - space.eye)
        rim_in, rim_out = body - cv2.erode(body, np.ones((3, 3), "u1")), cv2.dilate(body, np.ones((3, 3), "u1")) - body
        for (b, m), hole in zip(got[0], got[2]):
            size = np.linalg.norm(m[:3, 1])
            if (m[:3, 3] - hole[0][:3]) @ m[:3, 1] / size < 12 * size:      # hardly any arm: the hand itself is just coming out
                continue
            at, side = pixels(space, np.array([hole[0][:3], hole[0][:3] + space.over * size * 4.0])) * SIZE
            y, x = np.mgrid[0:H, 0:W]
            near = np.hypot(x - at[0], y - at[1]) < np.linalg.norm(side - at)
            there = near & (rim_in > 0) & (np.abs(far - np.linalg.norm(hole[0][:3] - space.eye)) < 8 * size)      # the arm at its root, not a hand that is seen before it
            if there.sum() > 5 and (near & (rim_out > 0)).sum() > 5:
                checked += 1
                assert abs(a[there].mean() - a[near & (rim_out > 0)].mean()) < 0.30
    assert checked > 4
    n.release()


def test_the_lines_of_a_hand_run_on_over_the_corner_of_the_room(ctx):  # noqa: F811
    """How close they lie is measured between neighbouring pixels: also there, where the next wall begins."""
    from stage.mapping import blocks as B
    pytest.importorskip("cv2")
    n, st = N.Neon(ctx), store(WALL)
    n.fields = N.Fields(threaded=False)
    s, _ = moving(5, room_hand_life=0.0, room_sweep=0.0)
    flat, seen, off = B.flat(SIZE), 0, 0
    z, y, x = float(flat.walls[0][1][2]), *(np.mgrid[0:H, 0:W] + 0.5)
    for at in (-0.35, -0.25, -0.15):
        left = (np.array([np.cos(0.7), 0.0, -np.sin(0.7)]), np.array([at * z, 0.0, z]), np.array([np.sin(0.7), 0.0, np.cos(0.7)]), np.array([0, -1.0, 0]))
        g = flat._replace(walls=(*flat.walls, left))
        edge = int((B.on_walls(g, np.stack([x.ravel(), y.ravel()], 1))[1].reshape(H, W)[H // 2] == 1).sum())
        n.draw(st.output().set, SIZE, N.settings(dict(R.DEFAULTS, room_hands=2.0, room_size=40.0), s, 0.0, F.Space(g, (0.0, 0.0, 0.0)), hands=s.hands))
        a = np.frombuffer(n.space[0].read(), np.float32).reshape(H, W, 4)
        for row in a[:, edge - 6:edge + 6]:
            if (row[:, 2] > 0.5).all() and np.ptp(row[:, 3]) < 0.05:
                seen += 1
                off += row[4:8, 1].max() >= 4 * max(row[:3, 1].max(), row[9:, 1].max())      # (a seam of the skin itself may lie there in a row or two)
    assert seen > 15 and off < 0.15 * seen, (seen, off, "hands do lie across the corner here")
    n.release()


def test_a_sleeve_ends_before_the_next_arm_and_its_strands_do_not_cross_an_arm_that_stands_out():
    space = R.State().space((1920, 1080))
    z = float(space.g.walls[0][1][2])
    r = 0.05 * z
    hole = lambda x, y=0.0, open_=1.0: (np.array([x * z, y * z, z, open_]), np.array([r, 0, 0]), np.array([0, r, 0]), 0)
    long_ = lambda *h: N.sleeves_of(h, [], space)[:, 0].tolist()
    assert long_(hole(0.0)) == [4.0, 4.0] and long_(hole(0.0), hole(0.6)) == [4.0, 4.0]
    a = long_(hole(0.15), hole(0.0))
    assert 1.0 <= a[0] < 2.0 and a[1] == 4.0, "only the one that lies in the way of the other is shorter"
    assert long_(hole(0.15), hole(0.0, 0.3)) == [4.0, 4.0] and long_(hole(0.15), hole(0.0, open_=0.0)) == [4.0, 4.0]
    steps = [long_(hole(0.15), hole(0.0, y))[0] for y in np.linspace(0, 0.3, 300)]
    assert np.abs(np.diff(steps)).max() < 0.08, "and never at once"

    def body(way):
        m = np.eye(4)
        m[:3, 1] = np.array(way) / np.linalg.norm(way) * 0.01 * z
        m[:3, 3] = np.array([0.0, 0.0, z]) + m[:3, 1] * 20
        return None, m
    assert N.sleeves_of([hole(0.0)], [body((1.0, 0.0, -0.3))], space)[0, 1] > 0.95 and N.sleeves_of([hole(0.0)], [body((0.1, 0.9, -1.0))], space)[0, 1] < 0.05


def test_a_program_is_told_only_what_is_new_and_never_keeps_an_old_value():
    class U:
        def __init__(self):
            self.got = []
        value = property(None, lambda self, v: self.got.append(v))

        def write(self, raw):
            self.got.append(raw)

    class Prog(dict):
        extra = None
    p = Prog(a=U(), b=U())
    for a, b in ((1.0, 1), (1.0, 2), (2.0, 2), (1.0, 2)):
        N.Neon._put(p, a=a, b=np.array([b, 0.0]), nobody=3)
    assert p["a"].got == [1.0, 2.0, 1.0] and len(p["b"].got) == 2


# ------------------------------------------------------------------ which way things face

def test_a_face_stays_readable_from_the_viewers_place_through_its_whole_swing():
    for eye in ((0.0, 0.0, 0.0), (0.7, 0.3, -0.4), (-0.6, -0.3, 0.3)):
        st = R.State()
        st.frame(dict(room_seen=1.0, room_vx=eye[0], room_vy=eye[1], room_vz=eye[2]), 0.0)
        space, worst = st.space((1920, 1080)), 0.0
        for t in np.linspace(0, 60, 400):
            s = N.settings(dict(st.values, room_shape=2.0, room_px=0.4, room_py=0.2, room_turn=0.5), N.Sweeps(), t, space, model="x")
            at, wall, size, clock, front, across = s["place"]
            m = space.model(at, wall, size, dict(F.DEFAULT), F.swing(*clock), front, across)
            worst = max(worst, F.readable(m[:3, 2], at, space.eye))
        assert 20 < worst <= F.SWING + 0.5


def test_a_record_beside_a_model_counts_wherever_it_is_drawn(tmp_path):
    from stage import meshes
    from test_stage_meshes import glb
    data = glb([(np.float32([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 1, 0], [0, 0, 2]]), np.array([[0, 1, 2], [3, 4, 5]]), 4)])
    (tmp_path / "a.glb").write_bytes(data)
    plain = meshes.load_glb(tmp_path / "a.glb")
    (tmp_path / "a.json").write_text('{"facing": {"front": [0, -2, 0], "up": [0, 0, 1], "swing": 10}}')
    turned = meshes.load_glb(tmp_path / "a.glb")
    m = F.own(F.written(tmp_path / "a.glb"))
    assert np.allclose(m @ [0, -1, 0], [0, 0, 1]) and np.allclose(m @ [0, 0, 1], [0, 1, 0])
    assert np.allclose(turned.positions, plain.positions @ m.T, atol=1e-6) and np.allclose(turned.normals, plain.normals @ m.T, atol=1e-6)
    r = F.record(tmp_path / "a.glb")
    assert r["front"] == (0.0, 0.0, 1.0) and r["swing"] == 10, "it is not turned twice"
    (tmp_path / "a.json").write_text("not a record")
    assert np.allclose(meshes.load_glb(tmp_path / "a.glb").positions, plain.positions)
    assert F.record(tmp_path / "none.glb") == F.DEFAULT
    lying = np.random.default_rng(1).uniform(-1, 1, (300, 3)) * (1, 0.1, 1)
    assert np.allclose(F.own(F.record(tmp_path / "none.glb", lying)) @ [0, 1, 0], [0, 0, 1])
    for bad in ({"front": [0, 0, 0]}, {"front": [0, 1, 0]}, {"pose": "sideways"}, {"swing": -1}, {"swing": True}, []):
        with pytest.raises(ValueError):
            F.clean(bad)


def test_whoever_steers_the_show_reads_which_way_things_face_and_can_set_it():
    from stage import assistant as A, assistant_context as X
    from stage.mapping.outputs import MappingStore
    st = MappingStore(None, program_size=SIZE)
    assert st.packet()["facing"] == ""
    st.room.model = "jaguar_face"
    st.room.frame(dict(room_on=1.0, room_kind=6.0, room_shape=2.0, room_hands=2.0, room_seen=1.0, room_vx=0.3, room_vy=0.1, room_vz=-0.2), 0.0)
    said = st.packet()["facing"]
    assert "0.30 right, 0.10 above" in said and "jaguar_face looks at the viewer" in said and "two hands reach at the viewer" in said
    assert said in X.build("{}", dict(mapping=dict(facing=said)))
    st.room.frame(dict(room_across=1.0, room_turn=0.8), 0.0)
    assert "along the wall, goes round, so its face is lost" in st.packet()["facing"]
    for path in ("room_front", "room_across", "room_hand_turn", "room_seen", "room_vx"):
        A.check_command(dict(cmd="set", path=f"comp/{path}", value=0.1))
    assert "hands look at the audience (room_seen" in A.build_manual()


@pytest.mark.parametrize("room", ["flat", "corner"])
def test_the_arms_keep_their_place_in_the_wall_and_the_hands_do_not_tremble(room):
    s, space = N.Sweeps(), F.Space(rooms()[room], (0.05, 0.1, -0.1))
    v, was, seen, step = {**R.DEFAULTS, "room_hands": 2.0, "room_sweep": 0.8, "room_hand_big": 0.62}, None, [], []
    for k in range(60 * 20):
        s.frame(v, dict(level=0.6, low=0.7 * float(k % 30 < 8), kick=float(k % 30 < 4)), 1 / 60)
        bodies = s.hands.bodies(space)
        if k < 150:
            continue
        now = [o[0][:3] for o in Hd.openings(bodies, space)], [m[:3, 3].copy() for _, m in bodies]
        assert len(now[0]) == 2, "both come out of a wall"
        if was is not None:
            seen.append(max(np.linalg.norm(a - b) for a, b in zip(now[0], was[0])))
            step.append(np.concatenate([a - b for a, b in zip(now[1], was[1])]))
        was = now
    assert max(seen) < 0.012, "the sleeve stays where it is while the hand moves"
    turned = [a @ b < 0 and min(np.linalg.norm(a), np.linalg.norm(b)) > 0.01 for a, b in zip(step, step[1:])]
    assert sum(turned) == 0, "no hand jumps to and fro from frame to frame"
    assert s.hands._fit[3] >= 0.8, "and they are not shrunk away"


def test_the_skins_are_whole_and_exchangeable():
    on, cuts = Hd.arcs()
    p = Hd.skin()[0]
    assert len(on) == len(p) and np.isfinite(on).all() and 0 <= on[:, 1].min() and on[:, 1].max() <= 1
    region = np.floor(on[:, 0] / 32)
    assert set(region.astype(int)) == {0, 1, 2, 3}      # back and fingers, thumb, ball of the thumb, palm
    assert (np.diff(cuts, axis=1) > 0).all()
    inside = on[:, 0] - 32 * region
    assert inside.min() > 1 and inside.max() < 31, "no value runs into the next region"
    assert Hd.CUTS * len(cuts) == 70, "as the shader has it"


def test_a_shape_between_two_hands_leaves_them_their_room():
    s, v = N.Sweeps(), {**R.DEFAULTS, "room_hands": 2.0, "room_shape": 2.0, "room_big": 0.6}
    st = R.State()
    for _ in range(240):
        s.frame(v, {}, 1 / 60)
    space = st.space((1920, 1080))
    got = N.settings(v, s, 0.0, space, model="x", hands=s.hands)
    at, _, radius = got["place"][:3]
    assert radius <= 0.201 * space.half(space.wall_at(v["room_px"], v["room_py"])[0])
    for o in Hd.openings(got["bodies"], space):
        assert np.linalg.norm(o[0][:3] - space.wall_at(v["room_px"], v["room_py"])[0]) > radius, "they come out beside it"


def test_the_helpers_hands_follow_what_is_worked_out_in_every_frame_and_never_stand_still():
    space, v = R.State().space((1920, 1080)), {**R.DEFAULTS, "room_hands": 2.0, "room_sweep": 0.8}
    helped, plain, lazy = N.Sweeps(), N.Sweeps(), N.Sweeps()
    off, seen, held = [], [], []
    for k in range(60 * 8):
        sig = dict(level=0.6, kick=float(k % 30 < 4))
        for s in (helped, plain, lazy):
            s.frame(v, sig, 1 / 60)
        got, want, slow = helped.hands.ahead(space, (0.0, 0.0)), plain.hands.bodies(space), lazy.hands.ahead(space, (0.0, 0.0))
        helped.hands.prepare()
        if k > 120:
            assert len(got[0]) == len(want) == len(got[1]) == len(got[2]) == 2
            off.append(max(np.linalg.norm(a[1][:3, 3] - b[1][:3, 3]) for a, b in zip(got[0], want)))
            seen.append(got[0][1][1][:3, 3].copy())
            held.append(slow[0][1][1][:3, 3].copy())
    assert np.median(off) < 0.01 and max(off) < 0.12, "two or three frames behind, no more"
    for at in (seen, held):
        step = np.linalg.norm(np.diff(at, axis=0), axis=1)
        assert (step > 0).mean() > 0.98 and step.max() < 0.05, "they move in every frame, whoever asks"


def played(bars, act=1.0, hands=2.0, live=None, show=None):
    s, v, out = N.Sweeps(), {**R.DEFAULTS, "room_hands": hands, "room_sweep": 0.5, "room_act": act}, []
    s.hands.live, s.hands.show = live, show
    for k in range(int(bars * 120)):
        bar = k / 120
        s.frame(v, dict(level=0.6, kick=float(k % 30 < 4)), 1 / 60, bar=bar)
        out.append((bar, s.act, [o.x.copy() for o in s.hands.each], s.hands.since))
    return s, out


def test_eight_bars_are_a_phrase_that_opens_and_draws_a_breath():
    _, out = played(16)
    reach = np.array([o[1][1] for o in out])
    bar = np.array([o[0] for o in out])
    assert reach[(bar > 0.1) & (bar < 1)].max() < 0.3 and reach[(bar > 4.3) & (bar < 7.4)].min() > 1.5 and reach[(bar > 7.8) & (bar < 8)].min() < 0.3
    grows = reach[(bar > 0.1) & (bar < 4.2)]
    assert (np.diff(grows) > -1e-9).all(), "it only opens, in small steps"
    assert np.abs(np.diff(reach[(bar > 0.1) & (bar < 3.9)])).max() < 0.02, "without a jump"
    assert {o[1][2] for o in out} == {0.0, 1.0}, "one phrase from the middle, one shape by shape"
    assert played(1, act=0.0)[0].act[0] == 0.0


def test_the_hands_do_different_things_over_sixteen_bars():
    _, out = played(16)
    bar, x = np.array([o[0] for o in out]), np.array([o[2] for o in out])
    at = lambda a, b: (bar > a) & (bar < b)
    assert x[at(5.0, 5.8), 0, 18].max() < 0.35 and x[at(5.0, 5.8), 1, 18].min() > 0.9, "one hand alone"
    assert np.ptp(x[at(12.8, 13.9)], axis=0)[:, 16].max() < 0.35 * np.ptp(x[at(0.8, 1.9)], axis=0)[:, 16].max(), "stillness"
    assert x[at(11.0, 11.9), :, 19].min() > 0.8, "a slow reach"
    assert np.abs(np.diff(x[120:], axis=0)).max() < 0.25, "and nothing jumps in between"
    _, out = played(6, hands=1.0)
    assert min(o[2][1][18] for o in out if o[0] > 2) > 0.9, "the only hand stays"
    goal = np.zeros(24)
    goal[18] = 1.0
    _, out = played(6, live=lambda n: (goal, 1.0, (0.0,) * 4))
    assert min(o[2][0][18] for o in out if o[0] > 2) > 0.9, "somebody's own hands stay, too"


def test_large_walls_get_ornaments_of_different_kinds_and_a_shell_grows_from_a_corner():
    pytest.importorskip("cv2")
    box = lambda x0, y0, x1, y1: [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]]
    f = N.build((1200, 600), [(1, "wall", box(0, 0, 640, 600)), (2, "wall", box(640, 0, 1200, 330)), (3, "wall", box(640, 330, 1200, 600)), (4, "thing", box(100, 100, 130, 130))])
    kinds = [round(float(p[2]), 1) for p in f.parts[:3]]
    assert sorted(kinds) == [5.0, 5.1, 5.2] and kinds[0] == 5.0, "each another one, the largest wall has the flower"
    shell = f.parts[kinds.index(5.1)]
    x0, y0, x1, y1 = ((640, 0, 1200, 330), (640, 330, 1200, 600))[kinds.index(5.1) - 1]
    assert min(abs(shell[0] - x0), abs(shell[0] - x1)) < 3 and min(abs(shell[1] - y0), abs(shell[1] - y1)) < 3
    assert f.parts[3][2] < 5, "a small thing keeps its lines"


def test_an_ornament_is_mirrored_and_has_no_filled_places(ctx):  # noqa: F811
    pytest.importorskip("cv2")
    n, st = N.Neon(ctx), store(dict(corners=[[0, 0], [SIZE[0], 0], [SIZE[0], SIZE[1]], [0, SIZE[1]]]))
    n.fields = N.Fields(threaded=False)
    v = dict(R.DEFAULTS, room_size=30.0, room_act=0.0, room_dash=0.0)
    a = np.frombuffer(n.draw(st.output().set, SIZE, N.settings(v, N.Sweeps(), 0.0, R.State().space(SIZE))).read(), np.uint8).reshape(SIZE[1], SIZE[0], 4)[..., :3].max(-1).astype(float)
    n.release()
    assert np.abs(a - a[:, ::-1]).mean() < 12, "both halves alike"
    assert a.max() > 170 and np.median(a) < 110


def test_while_everything_is_lit_a_group_of_shapes_rests():
    act = [N.Sweeps().played(1.0, b / 8, False) for b in range(0, 64)]
    assert all(a[1] > 1.3 for a in act[35:58]) and act[40][3] // 8 != act[56][3] // 8, "another group every two bars"

# ------------------------------------------------------------------ what an independent review found

def busy(change, frames=300, sizes=((1920, 1080),)):
    """The show's order of things, with the real helper: a frame, what is asked for the picture, the picture done."""
    st = R.State()
    v = {**R.DEFAULTS, "room_on": 1.0, "room_kind": 6.0, "room_hands": 2.0, "room_seen": 1.0}
    out = []
    for k in range(frames):
        v.update(change(k))
        st.frame(v, 1 / 60, loud=0.5, sig=dict(level=0.5, kick=float(k % 30 < 4)))
        for size in sizes:
            out.append(N.settings(st.values, st.sweeps, st.t, st.space(size), hands=st.sweeps.hands))
        st.after()
    return st, out


def test_the_viewers_place_may_be_dragged_while_the_helper_works():
    st, out = busy(lambda k: dict(room_vx=0.4 * math.sin(k / 20), room_vy=0.1 * math.cos(k / 13)))
    assert all(len(s["bodies"]) == 2 for s in out[60:])
    at = np.array([s["bodies"][1][1][:3, 3] for s in out[150:]])
    assert np.abs(np.diff(at, axis=0)).max() < 0.06, "and the hands follow without a jump"


def test_two_outputs_of_different_size_build_their_room_once(monkeypatch):
    from stage.mapping import blocks as B
    made = []
    flat = B.flat
    monkeypatch.setattr(B, "flat", lambda size: (made.append(size), flat(size))[1])
    busy(lambda k: {}, frames=60, sizes=((1920, 1080), (1280, 800)))
    assert len(made) == 2


def test_without_a_helper_thread_the_hands_are_there_all_the_same(monkeypatch):
    import concurrent.futures as CF

    def none(*a, **k):
        raise RuntimeError("can't start new thread")
    monkeypatch.setattr(CF.ThreadPoolExecutor, "submit", none)
    st, out = busy(lambda k: {}, frames=120)
    assert len(out[-1]["bodies"]) == 2 and st.sweeps.hands._helper is False


def test_a_job_that_fails_costs_nothing():
    st, _ = busy(lambda k: {}, frames=90)
    h, whole = st.sweeps.hands, Hd.Hands._all
    h._all = lambda space, middle, drawn: whole(h, space, middle, drawn) if drawn is None else 1 / 0
    for k in range(30):
        st.frame(dict(st.values), 1 / 60)
        assert len(N.settings(st.values, st.sweeps, st.t, st.space((1920, 1080)), hands=h)["bodies"]) == 2
        st.after()


def test_a_frozen_picture_stands_still_and_after_a_gap_they_start_where_they_are():
    st, out = busy(lambda k: {}, frames=200)
    h, space = st.sweeps.hands, st.space((1920, 1080))
    a = h.ahead(space, (0.0, 0.0))
    st.after()
    assert h.ahead(space, (0.0, 0.0)) is a, "the same frame gives the same hands"
    for _ in range(300):                                                # a blackout: the show goes on, nothing is drawn
        st.frame(dict(st.values), 1 / 60)
    first = h.ahead(space, (0.0, 0.0))[0][1][1][:3, 3].copy()
    st.after()
    step = []
    for _ in range(12):
        st.frame(dict(st.values), 1 / 60)
        now = h.ahead(space, (0.0, 0.0))[0][1][1][:3, 3].copy()
        st.after()
        step.append(np.linalg.norm(now - first))
        first = now
    assert max(step) < 0.04


@pytest.mark.parametrize("hands", [1.0, 2.0])
def test_one_hand_or_two_nobody_pops_in_or_out(hands):
    from stage.mapping import mudras as MU
    s, p, v = N.Sweeps(), MU.Player(), {**R.DEFAULTS, "room_hands": hands, "room_sweep": 0.0, "room_act": 0.0}
    s.hands.show = p.tell
    was = None
    for k in range(60 * 14):
        if k == 60 * 4:
            p.play(["gyan"])
        if k == 60 * 8:
            p.play([])
        if k == 60 * 11:
            v["room_hands"] = 3.0 - hands
        p.frame(1 / 60)
        s.frame(v, {}, 1 / 60)
        now = {o.n: float(o.x[18]) for o in s.hands._drawn()}
        if was is not None:
            for n in set(now) ^ set(was):
                assert max(now.get(n, 0.0), was.get(n, 0.0)) < 0.05, (k, "a hand is shown or taken away only while it is in the wall")
        was = now
    assert s.hands.shown == int(3 - hands)


def test_a_sliver_among_the_shapes_does_not_cost_the_others():
    pytest.importorskip("cv2")
    box = lambda x0, y0, x1, y1: [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]]
    for k in range(12):
        x = 200 + 0.21 * k
        f = N.build((640, 360), [(1, "wall", box(0, 0, 640, 360)), (2, "thing", box(x, 60, x + 1.1, 300)), (3, "thing", box(400, 100, 500, 200))])
        assert np.isfinite(f.data).all() and np.isfinite(f.parts).all() and (f.ids == 3).sum() > 9000
