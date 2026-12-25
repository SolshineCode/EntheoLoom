"""stage.mapping.forms: the Room looks on the true form of trunks, bushes, rocks. The drawing tests need a graphics card, are small and off screen."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage.mapping import blocks as B, forms as M, room as R  # noqa: E402
from test_stage_room_look import ON, SIZE, Show, box, ctx, store  # noqa: E402,F401

FOCAL, CENTRE = 1.0 * SIZE[0], (160.0, 220.0)


def pillar(tmp_path, bumps=0.006, name="form.npz"):
    """A round pillar with ridges in the middle of the picture, as stage.rig.form saves it; nothing beside it."""
    step, (w, h) = 2, SIZE
    y, x = np.mgrid[0:h // step, 0:w // step]
    u = ((x + 0.5) * step - 160) / 45.0
    here = np.clip((1 - np.abs(u)) * 12, 0, 1)
    broad = 1.0 - 0.14 * np.sqrt(np.clip(1 - u * u, 0, 1))
    np.savez(tmp_path / name, version=1, z=(broad - bumps * np.cos(u * 25)).astype(np.float32), broad=broad.astype(np.float32), here=np.rint(here * 255).astype(np.uint8), focal=FOCAL, centre=np.array(CENTRE),
             size=np.array(SIZE), step=step, pieces=(here > 0).astype(np.int16), report='{"words": ["good"]}')
    return tmp_path / name


def beat(**kw):
    return dict(dict(bass=0.0, level=0.3, rings=[(9.0, 0.0)] * 4), **kw)


# ------------------------------------------------------------------ choosing, and where the form comes from

def test_the_choice_reaches_walls_and_things_alike_and_a_surface_may_choose():
    s = dict(content="main")
    for n, k in enumerate(("lamp", "waves", "crystals")):
        assert R.shown(s, "wall", 3.0 + n) == R.shown(s, "thing", 3.0 + n) == R.shown(dict(s, look=k), "wall") == R.FORMS[k] == 14 + n
    assert R.shown(dict(s, content="black"), "wall", 3.0) == 0 and R.shown(s, "thing", 2.0) == 0
    assert set(R.FORMS) == set(M.KINDS)


def test_outlines_drawn_by_hand_are_taken_to_be_round():
    f = M.guess(SIZE, [[box(120, 0, 200, 200)], [box(20, 20, 60, 60), box(30, 30, 50, 50)]])
    z, here = f.data[..., 0], f.data[..., 2]
    row = z[here.shape[0] // 2]
    at = lambda px: row[int(px / f.step)]
    assert not f.measured and here[int(100 / f.step), int(160 / f.step)] == 1 and here[int(100 / f.step), int(90 / f.step)] == 0 and here[int(40 / f.step), int(40 / f.step)] < 0.5
    assert at(160) < at(130) < at(121) <= 1.0 and abs((1 - at(160)) - 40 / f.focal) < 0.02, "half a pipe, about as deep as half its width"


def test_the_measured_form_comes_first_and_a_broken_one_gives_way(tmp_path):
    st = store(dict(corners=box(100, 0, 220, 200)))
    s, sset = M.Source(threaded=False), st.output().set
    assert not s.get(tmp_path / "form.npz", sset).measured
    pillar(tmp_path)
    assert s.get(tmp_path / "form.npz", sset).measured and s.error == ""
    (tmp_path / "form.npz").write_bytes(b"nonsense" * 9)
    assert not s.get(tmp_path / "form.npz", sset).measured and s.error
    assert M.words(pillar(tmp_path)) == ["good"]


def test_the_lamp_stays_beside_the_thing_and_in_front_of_it(tmp_path):
    f = M.load(pillar(tmp_path))
    x, y, wide, high, front = f.middle
    for t in range(0, 90, 3):
        s = M.settings(R.DEFAULTS, f, float(t), 0.0, beat(bass=1.0, level=1.0))
        a = np.array(s["lamps"][0])
        assert ((a[0] - x) / wide) ** 2 + ((a[1] - y) / high) ** 2 > 0.9 and 0.05 < a[2] < front


# ------------------------------------------------------------------ the drawing

@pytest.fixture
def forms(ctx):  # noqa: F811
    f = M.Forms(ctx, threaded=False)
    yield f
    f.release()


def picture(forms, f, kind, t=2.0, size=SIZE, be=None, calm=False, **v):
    tex = forms.draw(f, size, kind, M.settings(dict(R.DEFAULTS, **v), f, t, t * 0.24, be or beat(), calm))
    return np.frombuffer(tex.read(), np.uint8).reshape(size[1], size[0], 4)[::-1, :, :3].astype(int)


@pytest.mark.parametrize("kind", M.KINDS)
def test_light_falls_on_the_thing_only_and_is_thick_and_bright(forms, tmp_path, kind):
    f = M.load(pillar(tmp_path))
    a = picture(forms, f, kind, room_size=20.0)
    assert (a[:, :112] == 0).all() and (a[:, 208:] == 0).all(), "nothing beside it"
    on = a[:, 120:200].max(-1)
    assert on.max() > 170 and (on > 60).mean() > 0.15 and on.std() > 25
    assert np.abs(picture(forms, f, kind, t=6.0, room_size=20.0) - a).mean() > 1, "it moves"


def test_the_true_relief_throws_the_light_not_a_picture_of_it(forms, tmp_path):
    rough, smooth = M.load(pillar(tmp_path)), M.load(pillar(tmp_path, 0.0, "smooth.npz"))
    side = {}
    for t in (0.5 * math.pi / 0.33, 1.5 * math.pi / 0.33):              # the lamp on the right, then on the left
        a = picture(forms, smooth, "lamp", t=t, room_light2=0.0, room_depth=0.01).max(-1)
        side[t] = a[:, 165:200].mean() - a[:, 120:155].mean()
    one, two = side.values()
    assert one > 25 and two < -25
    across = lambda f: np.abs(np.diff(picture(forms, f, "lamp", t=1.0, room_light2=0.0).max(-1)[60:140, 125:195], axis=1)).mean()
    assert across(rough) > 2 * across(smooth), "ridges catch the light"


def test_waves_bend_over_the_form(forms, tmp_path):
    a = picture(forms, M.load(pillar(tmp_path, 0.0)), "waves", room_size=20.0, room_fine=0.0).max(-1)
    assert (a[:, 120:200] < 30).mean() > 0.45, "more than half dark, but for the soft edges"
    top = [int(np.argmax(a[90:, x] > 80)) for x in (126, 160)]
    assert abs(top[0] - top[1]) >= 4, "the same wave lies elsewhere in the middle than at the side"


def test_crystals_grow_with_the_music_and_with_how_far_they_push(forms, tmp_path):
    f = M.load(pillar(tmp_path))
    tall = {}
    for name, be, v in (("still", beat(), {}), ("loud", beat(bass=1.0, level=1.0), {}), ("deep", beat(), dict(room_depth=0.18))):
        picture(forms, f, "crystals", be=be, room_size=20.0, **v)
        base, stand = (np.frombuffer(x.read(), "f4").reshape(-1, 4) for x in forms.targets["seeds"][2:])
        k = base[:, 3] > 0
        assert k.sum() > 20 and np.allclose(np.linalg.norm(stand[k, :3], axis=1), 1, atol=1e-3) and ((stand[k, :3] * base[k, :3]).sum(1) < 0).mean() > 0.9, "they stand towards the light"
        tall[name] = stand[k, 3].mean()
    assert tall["loud"] > 1.15 * tall["still"] and tall["deep"] > 1.8 * tall["still"]


def flashes(frames, fps):
    """The most pairs of opposite changes of a tenth of full light in any second, of any spot (WCAG's general flash, for each spot by itself instead of a quarter of the picture)."""
    lum = np.array(frames, float) / 255
    lum = (lum ** 2.2) @ np.array([0.2126, 0.7152, 0.0722])
    x = lum.reshape(len(lum), -1)
    last, way, turns = x[0].copy(), np.zeros(x.shape[1], int), np.zeros(x.shape, int)
    for i, v in enumerate(x):
        up, down = v - last > 0.1, last - v > 0.1
        turns[i] = (up & (way <= 0)) | (down & (way >= 0))
        way = np.where(up, 1, np.where(down, -1, way))
        last = np.where(up | down | (way > 0) & (v > last) | (way < 0) & (v < last), v, last)
    each = np.cumsum(turns, 0)
    n = int(fps)
    return (each[n:] - each[:-n]).max(0) / 2 if len(each) > n else each[-1] / 2


@pytest.mark.parametrize("kind", M.KINDS)
def test_with_a_loud_beat_no_spot_flashes(forms, tmp_path, kind):
    """125 beats a minute, snares, everything loud: ten seconds, and no more than the three flashes a second that are allowed, over any quarter of the thing."""
    f, st, fps, out = M.load(pillar(tmp_path)), R.State(), 30, []
    v = dict(room_on=1.0, room_kind=3.0 + M.KINDS.index(kind), room_size=20.0)
    for i in range(10 * fps):
        t = i / fps
        sig = dict(kick=1.0 if t % 0.48 < 0.05 else 0.0, low=1.0 if t % 0.48 < 0.10 else 0.1, snare=1.0 if (t + 0.48) % 0.96 < 0.05 else 0.0, level=0.8)
        st.frame(v, 1 / fps, loud=0.8, sig=sig)
        tex = forms.draw(f, SIZE, kind, M.settings(st.values, f, st.t, st.phase, st.beat))
        out.append(np.frombuffer(tex.read(), np.uint8).reshape(SIZE[1], SIZE[0], 4)[::4, 118:202:3, :3])
    got = flashes(out, fps)
    print(kind, "flashes a second: worst spot", got.max(), "quarter of the thing", np.percentile(got, 75))
    assert np.percentile(got, 75) <= 1.5 and np.percentile(got, 99) <= 3.0


# ------------------------------------------------------------------ in Stage's output

def settle(show, **kw):
    for _ in range(3):
        a = show.frame(**kw)
    return a


def test_in_the_output_without_any_mapping_it_is_dark_beside_the_form(ctx, tmp_path):  # noqa: F811
    import time
    st = store()
    st.room.form_file = pillar(tmp_path)
    show = Show(ctx, st, grey=90)
    for kind in (3.0, 4.0, 5.0):
        for _ in range(100):
            a = show.frame(values=dict(ON, room_kind=kind, room_size=20.0), dt=0.05)
            if show.out._forms and show.out._forms.source.form is not None:
                break
            time.sleep(0.02)
        a = settle(show, values=dict(ON, room_kind=kind, room_size=20.0), dt=0.05)
        assert show.out.gate.error == "" and a[:, :110].max() == 0 and a[:, 120:200].max() > 120
    half = settle(show, master=0.5)
    assert half.max() < 0.75 * a.max()
    st.dark = True
    assert show.frame(dark=True).max() == 0
    st.dark = False
    st.room.lean = "simple"
    assert (show.frame() == 90).all(), "not in Lean Mode: the film"
    show.out.release()
    assert show.out._forms is None


def test_a_single_surface_shows_it_and_the_others_keep_the_film(ctx, tmp_path):  # noqa: F811
    import time
    st = store(dict(corners=box(0, 0, 320, 200), look="film"), dict(corners=box(100, 0, 220, 200), look="crystals"))
    st.room.form_file = pillar(tmp_path)
    show = Show(ctx, st, grey=90)
    for _ in range(100):
        a = show.frame(values=dict(ON, room_size=20.0), dt=0.05)
        if show.out._forms and show.out._forms.source.form is not None:
            break
        time.sleep(0.02)
    a = settle(show, dt=0.05)
    assert (a[:, 5:95] == 90).all() and a[50:150, 101:110].max() < 20 and a[:, 120:200].std() > 20


def test_off_nothing_of_it_is_made(ctx):  # noqa: F811
    show = Show(ctx, store())
    show.frame()
    show.frame(values=ON)
    assert show.out._forms is None and B.GRID
