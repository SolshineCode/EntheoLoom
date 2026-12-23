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
from stage.mapping import neon as N, room as R  # noqa: E402
from test_stage_room_look import ON, SIZE, Show, box, ctx, store  # noqa: E402,F401

W, H = SIZE
WALL = dict(corners=box(0, 0, *SIZE))
THING = dict(corners=box(120, 60, 200, 140), role="object")
NEON = dict(ON, room_kind=6.0, room_size=40.0)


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
        assert part.max() > 170 and np.median(part.max(-1)) < 70 and part.max(-1).min() < 30, "thin bright lines, dark between them"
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
    t = n.draw(st.output().set, SIZE, N.settings(v, N.Sweeps(), 0.0, size=SIZE))
    g = np.frombuffer(t.read(), np.uint8).reshape(H, W, 4)[::-1, :, :3].max(-1).astype(float)
    f = N.build(SIZE, [(1, "wall", [[(20, 20), (300, 60), (280, 190), (40, 170)]])])
    d, share = f.data[..., 0], []
    for lo, hi in ((20, 25), (35, 40), (50, 54)):                          # between the lines and on them, for each side of the shape alike
        m = (d > lo) & (d < hi) & (f.ids == 1)
        share.append((g[m] > 0.6 * g.max()).mean())
    assert g.max() > 170 and all(s < 0.55 for s in share)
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
    s = N.settings(v, N.Sweeps(), 0.0, model="ball", size=SIZE)
    a = np.frombuffer(n.draw(st.output().set, SIZE, s).read(), np.uint8).reshape(H, W, 4)[::-1].astype(int)
    yy, xx = np.mgrid[0:H, 0:W] + 0.5
    r = np.hypot(xx - W / 2, yy - H / 2)
    R_ = 0.3 * W / 2 / math.sqrt(1 - 0.09 * 0.95 ** 2)                      # a ball looks a little larger than its middle
    assert (a[r < R_ - 3][:, 3] == 255).all(), "it hides what is behind it"
    rim = a[np.abs(r - R_ + 1.2) < 0.7][:, :3].max(-1)
    assert np.percentile(rim, 15) > 130, "its outline is closed"
    inside = a[r < R_ * 0.8][:, :3].max(-1)
    assert inside.max() > 150 and np.median(inside) < 90, "rings, and dark between them"
    v["room_shape"] = 0.0
    b = np.frombuffer(n.draw(st.output().set, SIZE, N.settings(v, N.Sweeps(), 0.0, model="ball", size=SIZE)).read(), np.uint8).reshape(H, W, 4)[::-1]
    assert (b[r < R_ - 3][:, 3] < 255).any()
    n.release()


def test_a_front_changes_no_large_area_at_once(ctx):  # noqa: F811
    pytest.importorskip("cv2")
    n, st = N.Neon(ctx), store(WALL, THING)
    n.fields = N.Fields(threaded=False)
    v, s, mean = dict(R.DEFAULTS, room_size=40.0, room_sweep=1.0, room_music=1.0), N.Sweeps(), []
    for k in range(240):
        s.frame(v, dict(level=0.6, low=0.8 * float(k % 30 < 6), kick=float(k % 30 < 4)), 1 / 60)
        t = n.draw(st.output().set, SIZE, N.settings(v, s, k / 60, size=SIZE))
        g = np.frombuffer(t.read(), np.uint8).reshape(H, W, 4)[..., :3].astype(float) / 255
        mean.append(float((g ** 2.2 @ np.array([0.2126, 0.7152, 0.0722])).mean()))
    # light of the whole picture, a tenth of full white or more, there and back within a third of a second, would be a flash
    m = np.array(mean)
    assert max(abs(m[k:k + 20].max() - m[k:k + 20].min()) for k in range(220)) < 0.10
    n.release()


# ------------------------------------------------------------------ the hands

def test_a_hand_holds_together_in_every_pose():
    from stage.mapping import hands as Hd
    rng, faces = np.random.default_rng(3), Hd.triangles().reshape(-1, 3)
    for pose in [*Hd.POSES.values(), *(rng.uniform((0, 0, 0, 0, 0, 0, -0.6), (1, 1, 1, 1, 1, 1.1, 0.4)) for _ in range(12))]:
        m = Hd.mesh(pose)
        assert np.isfinite(m).all() and m.shape[1] == 8 and faces.max() == len(m) - 1
        assert np.abs(np.linalg.norm(m[:, 3:6], axis=1) - 1).max() < 1e-3
        arm, *fingers = [p for p, _ in Hd.parts(pose)]
        for f in fingers:
            step = np.linalg.norm(np.diff(f.mean(1), axis=0), axis=1)
            assert step.max() < 0.06, "one bending tube, nowhere torn or folded"
            assert (np.linalg.norm(arm[..., :].reshape(-1, 3) - f[0].mean(0), axis=1).min()) < 0.2, "its root lies in the palm"


def moving(secs, start=None, beat=30, **v):
    """The hands' numbers frame by frame."""
    s, v, out = start or N.Sweeps(), dict(R.DEFAULTS, room_hands=2.0, room_sweep=0.7, **v), []
    for k in range(int(secs * 60)):
        s.frame(v, dict(level=0.6, kick=float(k % beat < 4)), 1 / 60)
        out.append(np.concatenate([s.hands.pose, s.hands.at]))
    return s, np.array(out)


def test_hands_come_in_cast_on_strong_beats_and_withdraw_without_a_jump():
    s, a = moving(12, room_hand_life=1.0)
    assert s.hands.on and a[-1][7] > 0.95 and len(s.hands.bodies(1.6)) == 2
    assert np.abs(np.diff(a, axis=0)).max() < 0.16 and np.abs(np.diff(a, 2, axis=0)).max() < 0.05, "it moves and never snaps"
    pushes = a[:, 8]
    assert pushes.max() > 0.4 and pushes.min() > -0.05 and (a[:, 5] > 0.85).any() and (a[200:, 1:5].max(1) > 0.35).any(), "it opens wide, and closes again"
    s.hands.since = 9.0
    n = len(s.fronts)
    s._since = 9.0
    s.cast()
    assert s.hands.since == 0.0 and s.fronts[n:] == [-0.09], "the front leaves when they are out in front"
    gone, b = N.Sweeps(), None
    s2, b = moving(4, start=s, room_hand_life=1.0)
    v = dict(R.DEFAULTS, room_hands=0.0)
    for _ in range(600):
        s.frame(v, {}, 1 / 60)
    assert not s.hands.on and s.hands.bodies(1.6) == [] and not gone.hands.on


def test_hands_hide_what_is_behind_them_and_are_each_others_mirror(ctx):  # noqa: F811
    pytest.importorskip("cv2")
    n, st = N.Neon(ctx), store(WALL)
    n.fields = N.Fields(threaded=False)
    s, _ = moving(5, room_hand_life=0.0)
    v = dict(R.DEFAULTS, room_hands=2.0, room_size=40.0, room_hand_big=0.6)
    from stage.mapping import hands as Hd

    def alpha(hands):
        n.draw(st.output().set, SIZE, N.settings(v, s, 0.0, size=SIZE, hands=hands))
        return np.frombuffer(n.space[0].read(), np.float32).reshape(H, W, 4)[::-1, :, 2] > 0.5, np.frombuffer(n.target[0].read(), np.uint8).reshape(H, W, 4)[::-1, :, 3]
    solid, a = alpha(s.hands)
    assert 0.08 < solid[:, :W // 2].mean() < 0.6 and (a[solid] == 255).all(), "nothing shines through them"
    assert (solid ^ solid[:, ::-1]).mean() < 0.02
    s.hands.shown = 1
    one, _ = alpha(s.hands)
    assert not one[:, :W // 4].any() and one[:, W // 2:].mean() > 0.08
    assert len(Hd.mesh(s.hands.pose)) < 6000
    n.release()
