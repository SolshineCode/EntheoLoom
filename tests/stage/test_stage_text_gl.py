"""Text cells on the GPU (stage/render/textlayer.py). Needs an OpenGL 3.3 context."""
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

moderngl = pytest.importorskip("moderngl")

from stage import text as tx  # noqa: E402
from stage.render import Compositor, textlayer  # noqa: E402
from test_stage_effects import fxe  # noqa: E402
from test_stage_render import EXACT, FakeCache, draw, flat, layer, plan, read  # noqa: E402

W, H = 320, 180


@pytest.fixture(scope="module")
def ctx():
    try:
        c = moderngl.create_standalone_context(require=330)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"no OpenGL 3.3 context: {e}")
    yield c
    c.release()


@pytest.fixture()
def env(ctx):
    cache = FakeCache(ctx)
    cache.add("mid", [flat((0.5, 0.5, 0.5))])
    comp = Compositor(ctx, cache, size=(W, H), flash_limit=False, **EXACT)
    comp._text.wait = True
    tex = ctx.texture((W, H), 4, dtype="f2")
    fbo = ctx.framebuffer([tex])
    yield dict(ctx=ctx, comp=comp, fbo=fbo, cache=cache)
    comp.release()
    fbo.release()
    tex.release()


def tdraw(text="HELLO", font="", st=None, effects=None, opacity=1.0, place=None, **gen):
    d = draw("gen:text", opacity=opacity, effects=effects, **(place or {}))
    d["gen"] = gen
    d["text"] = dict(text=text, font=font, id=1, **(st or dict(run=0.0, ticks=0, since=1.0)))
    return d


def shot(env, *draws, blend="alpha", under=False, **kw):
    ls = [layer([draw("mid")], uid="U")] if under else []
    env["comp"].render(plan(*ls, layer(list(draws), blend=blend, uid="T"), **kw), env["fbo"])
    return read(env["fbo"])


def ink(img, t=0.5):
    ys, xs = np.nonzero(img[..., :3].max(-1) > t)
    return xs.min(), xs.max(), ys.min(), ys.max()


def test_nothing_is_drawn_and_no_font_is_read_until_something_is_typed(env):
    env["comp"]._text.wait = False
    for text in ("", "  \n "):
        assert shot(env, tdraw(text)).max() == 0.0
    t = env["comp"]._text
    assert t._pool is None and t._prog is None and t._worker._faces is None and t.texture_bytes() == 0
    d = draw("gen:text")
    d["gen"] = {}
    assert shot(env, d).max() == 0.0                       # a transient slot with no text at all


def test_text_is_centred_upright_and_as_high_as_its_size(env):
    img = shot(env, tdraw("H", size=0.5))
    x0, x1, y0, y1 = ink(img)
    assert (x0 + x1) / 2 == pytest.approx(W / 2, abs=2) and (y0 + y1) / 2 == pytest.approx(H / 2, abs=1.5)
    assert y1 - y0 + 1 == pytest.approx(0.7 * 0.5 * H, abs=2)
    l = shot(env, tdraw("L", size=0.5))[..., 0] > 0.5
    ys, xs = np.nonzero(l)
    left, right = l[:, xs.min() + 2], l[:, xs.max() - 2]
    assert left.sum() > 4 * right.sum() and np.nonzero(right)[0].mean() > np.nonzero(left)[0].mean()       # the foot points right, at the bottom


def test_around_the_letters_the_picture_below_is_untouched(env):
    plain = shot(env, tdraw(""), under=True)
    img = shot(env, tdraw("H", size=0.5, r=1.0, g=0.0, b=0.0), under=True)
    assert np.array_equal(img[:, :60], plain[:, :60])
    assert img[..., 0].max() > 0.98 and img[..., 1].min() < 0.02


def test_controls_move_colour_and_fade_it(env):
    a, b = ink(shot(env, tdraw("H", size=0.3))), ink(shot(env, tdraw("H", size=0.3, x=0.5, y=0.5)))
    assert b[0] - a[0] == pytest.approx(W / 4, abs=1.5) and a[2] - b[2] == pytest.approx(H / 4, abs=1.5)
    narrow, wide = ink(shot(env, tdraw("HH", size=0.3))), ink(shot(env, tdraw("HH", size=0.3, spacing=0.5)))
    assert (wide[1] - wide[0]) - (narrow[1] - narrow[0]) == pytest.approx(0.5 * 0.3 * H, abs=2)
    assert shot(env, tdraw("H", size=0.5, opacity=0.5)).max() <= 1.0
    half = tdraw("H", size=0.5)
    half["gen"]["opacity"] = 0.5
    assert shot(env, half).max() == pytest.approx(0.5, abs=0.02)


def test_the_clip_s_place_applies_as_to_any_clip(env):
    a = ink(shot(env, tdraw("H", size=0.3)))
    b = ink(shot(env, tdraw("H", size=0.3, place=dict(scale=2.0))))
    assert b[3] - b[2] == pytest.approx(2 * (a[3] - a[2]), abs=3)
    c = ink(shot(env, tdraw("I", size=0.6, place=dict(rotate=0.25))))
    assert c[1] - c[0] > 2 * (c[3] - c[2])


def test_outline_hollow_glow_and_shadow(env):
    full = shot(env, tdraw("H", size=0.6))
    out = shot(env, tdraw("H", size=0.6, outline=0.5, outline_r=1.0, outline_g=0.0, outline_b=0.0))
    assert ink(out)[0] < ink(full)[0] - 2 and out[H // 2, W // 2, 1] > 0.9                       # wider, the letter still white
    hollow = shot(env, tdraw("H", size=0.6, fill=0.0, outline=0.3, outline_r=1.0, outline_g=1.0, outline_b=1.0), under=True)
    assert hollow[H // 2, W // 2] == pytest.approx([0.5] * 3, abs=0.02) and hollow.max() > 0.95     # the picture shows through
    glow = shot(env, tdraw("H", size=0.6, glow=1.0, glow_size=1.0, glow_r=0.0, glow_g=0.0, glow_b=1.0))
    x0 = ink(full)[0]
    ramp = glow[H // 2, x0 - 30:x0 - 2, 2]
    assert ramp[0] < 0.2 < ramp[-1] and (np.diff(ramp) >= -0.01).all()                         # it falls off smoothly
    sh = shot(env, tdraw("H", size=0.6, shadow=1.0, shadow_x=1.0, shadow_y=0.0, shadow_soft=0.0), under=True)
    assert sh[H // 2, ink(full)[1] + 5].max() < 0.1


def test_no_seam_where_two_glows_meet(env):
    img = shot(env, tdraw("OO", size=0.5, fill=0.0, glow=1.0, glow_size=1.0, glow_r=1.0, glow_g=1.0, glow_b=1.0))
    assert img.max() <= 1.0 and img[H // 2 - 2:H // 2 + 2, W // 2 - 3:W // 2 + 3].std() < 0.1


def test_the_atlas_halves_exactly_as_often_as_it_is_halved():
    rng = np.random.default_rng(1)
    for sizes in ([], [(78, 76)], [(5, 3), (17, 9), (33, 40)], [(61, 47)] * 9):
        pics = {i: rng.uniform(-1, 1, s).astype(np.float16) for i, s in enumerate(sizes)}
        a, at = textlayer.pack(pics)
        assert a.shape[0] % 8 == 0 and a.shape[1] % 8 == 0
        for k, p in pics.items():
            x, y = at[k]
            assert np.array_equal(a[y:y + p.shape[0], x:x + p.shape[1]], p)


@pytest.mark.parametrize("size", [0.05, 0.3, 1.0])
def test_edges_are_about_one_pixel_wide_at_every_size(ctx, env, size):
    env["comp"].render(plan(layer([tdraw("I", size=size)], blend="alpha")), env["fbo"])
    row = read(env["fbo"])[H // 2, :, 0]
    soft = ((row > 0.05) & (row < 0.95)).sum()
    stem = 0.1625 * size * H                                                      # of the bundled font's I, in pixels: 1.5 at 0.05
    # its light adds up to its width wherever the pixels lie (at 0.05 it is halved between two of them, 0.73 each at most)
    assert soft <= 4 and 0.9 * stem < row.sum() < stem + 0.5 and (stem < 2 or row.max() > 0.95), (stem, row[row > 0.01])


def test_accents_and_missing_letters_draw_something(env):
    a, b = shot(env, tdraw("E", size=0.5)), shot(env, tdraw("\u00c9", size=0.5))
    a, b = ink(a, 0.25), ink(b, 0.25)                    # (their foot lights row 121 by exactly 0.5: "over 0.5" would be a toss-up)
    assert b[2] < a[2] - 3 and b[3] == a[3] == 121
    assert shot(env, tdraw("\U000f1234", size=0.5)).max() > 0.5 and env["comp"].stats()["text"]["missing_letters"] == 1
    assert shot(env, tdraw("A", font="No Such Font", size=0.5)).max() > 0.9 and env["comp"].stats()["text"]["missing_fonts"] == 1


def test_words_ticker_effects_blackout_and_layer_opacity(env):
    st = lambda **k: dict(dict(run=0.0, ticks=0, since=1.0), **k)                             # noqa: E731
    one = shot(env, tdraw("AA BB", size=0.2, anim=tx.A_WORDS, st=st()))
    two = shot(env, tdraw("AA BB", size=0.2, anim=tx.A_WORDS, st=st(ticks=1)))
    assert ink(one)[1] < W / 2 < ink(two)[1] and np.array_equal(one[:, :W // 2 - 8], two[:, :W // 2 - 8])     # the first word does not move
    tick = lambda r: shot(env, tdraw("AA\nBB", size=0.2, anim=tx.A_TICKER, st=st(run=r)))          # noqa: E731
    assert tick(0.0).max() < 0.5 and ink(tick(8.0))[0] < ink(tick(6.0))[0]
    inv = shot(env, tdraw("H", size=0.5, effects=[fxe("tint", amount=1.0)]))
    assert np.abs(inv - shot(env, tdraw("H", size=0.5))).max() > 0.2
    assert shot(env, tdraw("H", size=0.5), master=0.0).max() == 0.0


def test_one_word_at_a_time_stands_in_the_middle(env):
    st = lambda k: dict(run=0.0, ticks=k, since=1.0)                                          # noqa: E731
    for k in range(3):
        a = ink(shot(env, tdraw("HOH IIIH\nHH", size=0.2, anim=tx.A_ONE, st=st(k))))
        assert (a[0] + a[1]) / 2 == pytest.approx(W / 2, abs=2) and (a[2] + a[3]) / 2 == pytest.approx(H / 2, abs=2)


def test_the_render_thread_never_makes_letters_and_never_waits(env):
    """A slow font: frames go on, the old text stays until the new one is ready."""
    t = env["comp"]._text
    assert shot(env, tdraw("OLD", size=0.3)).max() > 0.9
    t.wait = False
    gate, seen = threading.Event(), []
    real = t._worker.make

    def slow(*a, **k):
        seen.append(threading.current_thread() is threading.main_thread())
        gate.wait(5.0)
        return real(*a, **k)
    t._worker.make = slow
    old = shot(env, tdraw("OLD", size=0.3))
    t0 = time.perf_counter()
    for _ in range(5):
        assert np.array_equal(shot(env, tdraw("NEW ONE", size=0.3)), old)
    assert time.perf_counter() - t0 < 2.0
    gate.set()
    end = time.monotonic() + 10
    while np.array_equal(shot(env, tdraw("NEW ONE", size=0.3)), old) and time.monotonic() < end:
        time.sleep(0.01)
    assert ink(shot(env, tdraw("NEW ONE", size=0.3)))[0] < ink(old)[0] and seen and not any(seen)


def test_a_failing_font_costs_the_text_and_not_the_show(env):
    def boom(*a, **k):
        raise OSError("disk")
    env["comp"]._text._worker.make = boom
    img = shot(env, tdraw("H", size=0.5), under=True)
    assert img[5, 5].max() == pytest.approx(0.5, abs=0.02) and env["comp"].stats()["text"]["failed"] == 1


def test_warm_texts_are_ready_before_they_are_launched_and_memory_is_bounded(env):
    t = env["comp"]._text
    p = plan(layer([], uid="T"))
    p["text_warm"] = [(f"TEXT {i}", "") for i in range(6)]
    for _ in range(12):
        env["comp"].render(p, env["fbo"])
    assert sum(e.atlas is not None for e in t._texts.values()) == 6
    for i in range(80):
        shot(env, tdraw(f"N{i}", size=0.2))
        for e in t._texts.values():
            e.used -= 1.0
    assert len(t._texts) <= textlayer.KEEP_TEXTS + 1 and t._bytes() <= textlayer.KEEP_BYTES


def test_a_text_of_many_letters_stays_within_the_atlas_cap(env):
    text = "".join(chr(c) for c in range(0x21, 0x7f)) + "\n" + "".join(chr(c) for c in range(0xc0, 0x17f))
    assert shot(env, tdraw(text, size=0.9)).max() > 0.5
    a = next(iter(env["comp"]._text._texts.values())).atlas
    assert a.w * a.h <= 1.5 * textlayer.MAX_TEXELS
