"""The looks only the 3D pass can make (faces bursting apart, twist, ripple, copies, see-through shells, bloom, film
colours, depth scan) and skins (a clip wrapped onto the surface). Needs an OpenGL 3.3 context."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

moderngl = pytest.importorskip("moderngl")

from stage import effects as fx  # noqa: E402
from stage.render import Compositor  # noqa: E402
from test_stage_meshes import CUBE_T, CUBE_V, cube_glb, glb  # noqa: E402
from test_stage_models_gl import lit, mdraw, read4  # noqa: E402
from test_stage_render import EXACT, FakeCache, flat, layer, plan, rgba  # noqa: E402

W, H = 160, 90
LOOKS = ("explode", "shrink", "twist", "ripple", "copies", "spread", "xray", "echo", "glow", "iridescence", "scan")
SKIN = ("skin", "mapping", "skin_scale", "skin_scroll")
PLAIN = dict(speed=0.0, tilt=0.3, edges=0.0, rim=0.0, fill=1.0)


@pytest.fixture(scope="module")
def ctx():
    try:
        c = moderngl.create_standalone_context(require=330)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"no OpenGL 3.3 context: {e}")
    yield c
    c.release()


def halves(w=64, h=32):
    """Left half red, right half blue."""
    a = np.zeros((h, w, 3))
    a[:, : w // 2] = (1, 0, 0)
    a[:, w // 2:] = (0, 0, 1)
    return rgba(a)


@pytest.fixture()
def env(ctx, tmp_path):
    (tmp_path / "cube.glb").write_bytes(cube_glb())
    cache = FakeCache(ctx)
    cache.add("halves", halves())
    cache.add("green", flat((0, 1, 0), 32, 32))
    g = np.zeros((32, 64, 3))
    g[..., 0] = np.linspace(0, 1, 64)[None, :]                     # red grows to the right, green in bands down it
    g[..., 1] = ((np.arange(32) // 4) % 2)[:, None]
    cache.add("grad", rgba(g))
    cache.add("two", np.stack([flat((1, 0, 0), 32, 32), flat((0, 0, 1), 32, 32)]))
    comp = Compositor(ctx, cache, size=(W, H), flash_limit=False, models_dir=tmp_path, **EXACT)
    tex = ctx.texture((W, H), 4)
    fbo = ctx.framebuffer([tex])
    yield dict(ctx=ctx, comp=comp, fbo=fbo, dir=tmp_path, cache=cache)
    comp.release()
    fbo.release()
    tex.release()


def shot(env, d, blend="add", beat=0.0, dt=1 / 60):
    env["comp"].render(plan(layer([d], blend=blend), beat=beat, dt=dt), env["fbo"])
    return read4(env["fbo"])


def settle(env, d, **kw):
    """The picture once THIS model is loaded (another one may be there already), or cannot be."""
    t0 = time.monotonic()
    while True:
        shot(env, d, **kw)
        mods = env["comp"]._models
        there = mods._gpu.get(d["clip_id"], {}).get("vao") is not None or d["clip_id"] in mods.issues
        if there or time.monotonic() - t0 > 10.0:
            return shot(env, d, **kw)
        time.sleep(0.01)


def look(env, cid="model:cube", wrap=None, **gen):
    d = mdraw(cid, **dict(PLAIN, **gen))
    if wrap is not None:
        d["skin"] = wrap
    return d


def box(m):
    ys, xs = np.nonzero(m)
    return (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)


# ---------------------------------------------------------------- the bank

def test_the_new_controls_come_after_the_first_twelve_and_start_switched_off():
    names = [p.name for p in fx.MODEL["params"]]
    assert tuple(names[12:12 + len(LOOKS + SKIN)]) == LOOKS + SKIN        # the fly-through controls follow (test_stage_models_fly)
    by = {p.name: p for p in fx.MODEL["params"]}
    for n in LOOKS:
        assert by[n].default == (1 if n == "copies" else 0), n
    assert by["copies"].kind == "int" and (by["copies"].lo, by["copies"].hi) == (1, 12)
    assert (by["twist"].lo, by["twist"].hi) == (-1, 1)
    assert (by["skin"].default, by["mapping"].default, by["skin_scale"].default, by["skin_scroll"].default) == (1.0, 0, 1.0, 0.0)
    assert by["mapping"].kind == "int" and (by["mapping"].lo, by["mapping"].hi) == (0, 4)
    assert (by["skin_scale"].lo, by["skin_scale"].hi) == (0.25, 8) and (by["skin_scroll"].lo, by["skin_scroll"].hi) == (-4, 4)


def test_every_new_control_has_a_meaning_for_the_assistant_and_the_manual_lists_them():
    from stage import assistant as sa
    manual = sa.build_manual()
    for n in LOOKS + SKIN:
        assert sa.meaning(n, "model"), n
        assert n in manual, n


def test_the_new_controls_at_their_defaults_draw_what_no_controls_draw(env):
    a = settle(env, look(env))
    b = shot(env, look(env, **{p.name: p.default for p in fx.MODEL["params"] if p.name in LOOKS + SKIN}))
    assert np.array_equal(a, b)


# ---------------------------------------------------------------- shapes

def test_explode_throws_the_faces_apart_and_zero_puts_them_back(env):
    whole = lit(settle(env, look(env, size=0.5)))
    burst = lit(shot(env, look(env, size=0.5, explode=0.8)))
    assert box(burst) > box(whole) * 1.6
    assert np.array_equal(lit(shot(env, look(env, size=0.5, explode=0.0))), whole)
    part = lit(shot(env, look(env, size=0.5, explode=0.3)))
    assert box(whole) < box(part) < box(burst)                    # it grows smoothly with the control


def test_shrink_pulls_every_face_towards_its_middle(env):
    whole = lit(settle(env, look(env))).mean()
    gaps = lit(shot(env, look(env, shrink=0.6))).mean()
    assert 0.02 < gaps < whole * 0.7


def test_twist_turns_the_top_against_the_bottom(env):
    (env["dir"] / "tall.glb").write_bytes(glb([(CUBE_V * np.array([1, 4, 1], np.float32), CUBE_T, 4)]))
    a = settle(env, look(env, "model:tall"))
    b = shot(env, look(env, "model:tall", twist=0.7))
    assert np.abs(a - b).mean() > 0.004
    assert np.array_equal(shot(env, look(env, "model:tall", twist=0.0)), a)


def test_ripple_moves_with_the_beat_and_without_it_the_model_holds_still(env):
    a = settle(env, look(env, ripple=1.0), beat=0.0)
    b = shot(env, look(env, ripple=1.0), beat=0.5, dt=0.25)
    assert np.abs(a - b).mean() > 0.002
    c = shot(env, look(env), beat=1.0, dt=0.25)
    e = shot(env, look(env), beat=1.5, dt=0.25)
    assert np.array_equal(c, e)


def test_copies_stand_in_a_ring_round_the_upright_axis(env):
    one = lit(settle(env, look(env, size=0.4)))
    ring = lit(shot(env, look(env, size=0.4, copies=4, spread=1.0)))
    xs1, xsr = np.nonzero(one)[1], np.nonzero(ring)[1]
    assert xsr.max() - xsr.min() > (xs1.max() - xs1.min()) * 1.15  # wider than one
    assert abs(xsr.mean() - W / 2) < W * 0.08                      # and still centred
    star = lit(shot(env, look(env, size=0.4, copies=3)))           # no spread: the copies turned into each other
    assert star.sum() > one.sum() * 1.1


# ---------------------------------------------------------------- light

def test_xray_shows_a_see_through_model_with_nothing_else_drawn(env):
    nothing = settle(env, look(env, fill=0.0))
    assert not lit(nothing).any()
    x = shot(env, look(env, fill=0.0, xray=1.0))
    solid = lit(shot(env, look(env)))
    assert lit(x).any() and not (lit(x) & ~solid).any()            # light only where the model is


def test_echo_sends_shells_out_past_the_model_and_they_travel_with_the_beat(env):
    solid = lit(settle(env, look(env, size=0.4)))
    a = shot(env, look(env, size=0.4, fill=0.0, echo=1.0), beat=0.0)
    assert (lit(a) & ~solid).sum() > solid.sum() * 0.2
    b = shot(env, look(env, size=0.4, fill=0.0, echo=1.0), beat=0.5, dt=0.25)
    assert np.abs(a - b).mean() > 0.001


def test_glow_spreads_light_past_the_lines_fading_with_distance_and_leaves_the_far_corners_dark(env):
    kw = dict(size=0.4, fill=0.0, edges=1.0)
    lines = settle(env, look(env, **kw))
    glow = shot(env, look(env, glow=1.0, **kw))
    m = lit(lines)
    ys, xs = np.nonzero(m)
    y = int(round(ys.mean()))
    x_out = xs.max()
    near, far = glow[y, x_out + 4, :3].max(), glow[y, min(x_out + 12, W - 1), :3].max()
    assert lines[y, x_out + 4, :3].max() == 0.0
    assert near > 0.03 and near > far                              # a halo that falls away
    assert glow[:3, :3, :3].max() < 0.02                           # no lift of the whole frame
    assert glow[..., :3].mean() < 0.25


def test_glow_is_part_of_the_models_alpha_so_it_shows_over_another_layer(env):
    env["cache"].add("dim", flat((0.2, 0.0, 0.0), W, H))
    from test_stage_render import draw
    d = look(env, size=0.4, fill=0.0, edges=1.0, glow=1.0, hue=0.33, saturation=1.0)
    settle(env, d)
    env["comp"].render(plan(layer([draw("dim")], uid="A"), layer([d], blend="alpha", uid="B")), env["fbo"])
    img = read4(env["fbo"])
    assert np.allclose(img[2, 2, :3], [0.2, 0, 0], atol=0.02)
    assert (img[..., 1] > 0.05).mean() > lit(shot(env, look(env, size=0.4, fill=0.0, edges=1.0))).mean() * 1.5


def test_iridescence_gives_the_faces_different_colours_that_change_as_the_model_turns(env):
    plain = settle(env, look(env, saturation=1.0, hue=0.0))
    film = shot(env, look(env, saturation=1.0, hue=0.0, iridescence=1.0))
    m = lit(plain)
    assert np.array_equal(lit(film) | m, m)                        # nothing outside the model
    assert film[m][:, 1:].mean() > plain[m][:, 1:].mean() + 0.05   # more than red now
    turned = shot(env, look(env, saturation=1.0, hue=0.0, iridescence=1.0, tilt=0.6))
    mt = lit(turned)
    assert np.abs(film[m].mean(0) - turned[mt].mean(0)).max() > 0.02


def test_scan_draws_bands_by_distance_that_move_with_the_beat(env):
    dark = settle(env, look(env, fill=0.0))
    a = shot(env, look(env, fill=0.0, scan=1.0), beat=0.0)
    solid = lit(shot(env, look(env)))
    assert not lit(dark).any() and lit(a).any() and not (lit(a) & ~solid).any()
    assert lit(a).sum() < solid.sum() * 0.9                        # bands, not the whole surface
    b = shot(env, look(env, fill=0.0, scan=1.0), beat=0.5, dt=0.25)
    assert np.abs(a - b).mean() > 0.002


def test_everything_at_once_stays_finite_bounded_and_makes_no_new_gl_objects_after_the_first_frames(env):
    full = dict(explode=0.5, shrink=0.2, twist=0.5, ripple=0.6, copies=5, spread=0.7, xray=0.8, echo=0.9, glow=1.0,
                iridescence=1.0, scan=1.0, edges=1.0, rim=1.0)
    d = look(env, wrap=dict(clip_id="halves", frame=0.0), **full)
    settle(env, d)
    for i in range(3):
        img = shot(env, d, beat=i * 0.25, dt=0.125)
    n0 = env["comp"].stats()["gl_objects_created"]
    means = []
    for i in range(16):
        img = shot(env, d, beat=1.0 + i / 8.0, dt=1 / 16)
        means.append(img[..., :3].mean())
        assert np.isfinite(img).all()
    assert env["comp"].stats()["gl_objects_created"] == n0
    assert max(means) < 0.6 and max(abs(a - b) for a, b in zip(means, means[1:])) < 0.1      # no jump in brightness


def test_the_looks_draw_in_the_preview_too(env, ctx):
    d = look(env, glow=1.0, echo=1.0, xray=1.0, edges=1.0)
    settle(env, d)
    tex = ctx.texture((64, 48), 4)
    fbo = ctx.framebuffer([tex])
    try:
        p = plan(layer([d]))
        p["preview"] = [layer([d])]
        env["comp"].render_preview(p, fbo)
        assert lit(read4(fbo)).any() and lit(shot(env, d)).any()
    finally:
        fbo.release()
        tex.release()


# ---------------------------------------------------------------- skins

def redblue(img, m=None):
    m = lit(img) if m is None else m
    px = img[m][:, :3]
    return (px[:, 0] > px[:, 2] * 3).mean(), (px[:, 2] > px[:, 0] * 3).mean(), px[:, 1].mean()


def test_a_skin_colours_the_model_from_the_clip(env):
    plain = settle(env, look(env, hue=0.33, saturation=1.0))
    assert plain[lit(plain)][:, 1].mean() > 0.2                    # green without a skin
    img = shot(env, look(env, hue=0.33, saturation=1.0, wrap=dict(clip_id="halves", frame=0.0)))
    red, blue, green = redblue(img)
    assert red > 0.15 and blue > 0.15 and green < 0.03, (red, blue, green)
    assert np.array_equal(lit(img), lit(plain)) or abs(lit(img).mean() - lit(plain).mean()) < 0.02


def test_skin_gain_comes_last_and_is_1_until_turned():
    names = [p.name for p in fx.MODEL["params"]]
    i = names.index("skin_gain")                                   # the bank is append-only (the morph controls came after)
    assert names[i:i + 2] == ["skin_gain", "skin_floor"] and names[i - 1] == "along"
    by = {q.name: q for q in fx.MODEL["params"]}
    assert (by["skin_gain"].lo, by["skin_gain"].hi, by["skin_gain"].default) == (0, 4, 1.0)
    assert (by["skin_floor"].lo, by["skin_floor"].hi, by["skin_floor"].default) == (0, 1, 0.0)


def test_skin_gain_brightens_a_dark_skin_and_1_changes_nothing(env):
    sk = dict(clip_id="green", frame=0.0)
    base = settle(env, look(env, wrap=sk))
    assert np.array_equal(shot(env, look(env, wrap=sk, skin_gain=1.0)), base)
    m = lit(base)
    up = shot(env, look(env, wrap=sk, skin_gain=2.0))
    down = shot(env, look(env, wrap=sk, skin_gain=0.5))
    assert up[m][:, 1].mean() > base[m][:, 1].mean() * 1.25 and down[m][:, 1].mean() < base[m][:, 1].mean() * 0.8
    plain = shot(env, look(env))
    assert np.array_equal(shot(env, look(env, skin_gain=3.0)), plain)          # no skin: nothing to brighten
    for bad in (float("nan"), float("inf"), -5.0, 1e9):
        img = shot(env, look(env, wrap=sk, skin_gain=bad))                     # never a crash, never not-a-number
        assert np.isfinite(img).all()


def test_skin_floor_keeps_the_models_own_colour_under_a_dark_skin(env):
    sk = dict(clip_id="green", frame=0.0)
    kw = dict(hue=0.0, saturation=1.0)                             # a red model
    base = settle(env, look(env, wrap=sk, **kw))
    assert np.array_equal(shot(env, look(env, wrap=sk, skin_floor=0.0, **kw)), base)
    m = lit(base)
    black = shot(env, look(env, wrap=sk, skin_gain=0.0, **kw))     # a skin with nothing in it: the surface goes black
    assert black[m][:, :3].max() < 0.02
    kept = shot(env, look(env, wrap=sk, skin_gain=0.0, skin_floor=0.5, **kw))
    plain = shot(env, look(env, **kw))
    r = kept[m][:, 0].mean() / plain[m][:, 0].mean()
    assert 0.35 < r < 0.65, r                                      # half its own colour, lit as ever
    full = shot(env, look(env, wrap=sk, skin_floor=1.0, **kw))     # a bright skin is not dimmed: the floor only lifts
    assert (full[m][:, 1] >= base[m][:, 1] - 0.01).all()
    assert np.array_equal(shot(env, look(env, skin_floor=1.0, **kw)), plain)   # no skin: nothing to do
    for bad in (float("nan"), float("inf"), -5.0, 1e9):
        assert np.isfinite(shot(env, look(env, wrap=sk, skin_floor=bad, **kw))).all()


def test_the_skin_is_lit_like_the_surface(env):
    img = settle(env, look(env, wrap=dict(clip_id="green", frame=0.0)))
    g = img[lit(img)][:, 1]
    assert g.max() - g.min() > 0.15                                # faces towards the light are brighter


def test_mapping_changes_how_the_clip_is_wrapped(env):
    shots = []
    settle(env, look(env))
    for mp in (0, 1, 2):
        shots.append(shot(env, look(env, mapping=mp, wrap=dict(clip_id="grad", frame=0.0))))
    for i in range(3):
        for j in range(i + 1, 3):
            assert np.abs(shots[i] - shots[j]).mean() > 0.002, (i, j)


def test_the_files_own_coordinates_are_mapping_3_and_a_file_without_them_falls_back_to_the_box(env):
    uv = np.zeros((8, 2), np.float32)
    uv[:, 0] = 0.9                                                  # every corner in the blue half
    (env["dir"] / "uvcube.glb").write_bytes(glb([(CUBE_V, CUBE_T, 4)], uvs=[uv]))
    sk = dict(clip_id="halves", frame=0.0)
    settle(env, look(env, "model:uvcube"))
    red, blue, _ = redblue(shot(env, look(env, "model:uvcube", mapping=3, wrap=sk)))
    assert blue > 0.95 and red == 0.0
    settle(env, look(env))
    assert np.array_equal(shot(env, look(env, mapping=3, wrap=sk)), shot(env, look(env, mapping=0, wrap=sk)))


def test_no_skin_a_missing_clip_skin_zero_and_a_clip_still_loading_all_draw_the_plain_model(env):
    plain = settle(env, look(env, hue=0.33, saturation=1.0))
    assert lit(plain).any()
    kw = dict(hue=0.33, saturation=1.0)
    assert np.array_equal(shot(env, look(env, wrap=None, **kw)), plain)
    assert np.array_equal(shot(env, look(env, wrap=dict(clip_id="not_loaded", frame=0.0), **kw)), plain)
    assert np.array_equal(shot(env, look(env, wrap=dict(clip_id="halves", frame=0.0), **dict(kw, skin=0.0))), plain)
    h = env["cache"].add("loading", halves())
    h.frames_ready = 0
    assert np.array_equal(shot(env, look(env, wrap=dict(clip_id="loading", frame=0.0), **kw)), plain)
    for bad in ("x", dict(), dict(clip_id=7, frame=0.0), dict(clip_id="halves", frame="soon"), dict(clip_id="halves")):
        img = shot(env, look(env, wrap=bad, **kw))                  # a malformed skin is never a crash
        assert lit(img).any()


def test_half_a_skin_mixes_the_clip_with_the_models_colour(env):
    settle(env, look(env))
    half = shot(env, look(env, hue=0.33, saturation=1.0, wrap=dict(clip_id="halves", frame=0.0), **{"skin": 0.5}))
    px = half[lit(half)][:, :3]
    assert px[:, 1].mean() > 0.08 and (px[:, 0] + px[:, 2]).mean() > 0.08


def test_the_skin_frame_is_held_to_the_frames_that_are_ready(env):
    settle(env, look(env))
    first = redblue(shot(env, look(env, wrap=dict(clip_id="two", frame=0.0))))
    last = redblue(shot(env, look(env, wrap=dict(clip_id="two", frame=99.0))))
    assert first[0] > 0.9 and last[1] > 0.9
    env["cache"].get("two").frames_ready = 1
    assert redblue(shot(env, look(env, wrap=dict(clip_id="two", frame=1.0))))[0] > 0.9
    assert redblue(shot(env, look(env, wrap=dict(clip_id="two", frame=-3.0))))[0] > 0.9


def test_skin_scale_repeats_the_clip_and_skin_scroll_slides_it_with_the_beat(env):
    sk = dict(clip_id="halves", frame=0.0)
    a = settle(env, look(env, mapping=2, wrap=sk))
    b = shot(env, look(env, mapping=2, skin_scale=4.0, wrap=sk))
    assert np.abs(a - b).mean() > 0.003
    still = [shot(env, look(env, mapping=2, wrap=sk), beat=bt, dt=0.25) for bt in (1.0, 1.5)]
    assert np.array_equal(still[0], still[1])
    moved = shot(env, look(env, mapping=2, skin_scroll=2.0, wrap=sk), beat=2.0, dt=0.25)
    assert np.abs(moved - still[1]).mean() > 0.003


def test_the_skin_stays_on_its_faces_when_they_fly_apart(env):
    sk = dict(clip_id="halves", frame=0.0)
    whole = redblue(settle(env, look(env, size=0.5, wrap=sk)))
    burst = redblue(shot(env, look(env, size=0.5, explode=0.4, wrap=sk)))
    assert burst[0] > 0.1 and burst[1] > 0.1 and burst[2] < 0.03
    assert whole[0] > 0.1


def test_a_clip_with_its_own_alpha_lets_the_models_colour_through(env):
    a = np.zeros((8, 8, 4))
    a[..., 0] = 1.0                                                 # red, fully see-through
    h = env["cache"].add("clear", rgba(a))
    h.has_alpha = True
    plain = settle(env, look(env, hue=0.33, saturation=1.0))
    img = shot(env, look(env, hue=0.33, saturation=1.0, wrap=dict(clip_id="clear", frame=0.0)))
    assert np.abs(img - plain).max() < 0.02


def test_the_surface_shader_builds_with_the_real_caches_sampling_code(ctx):
    cache = pytest.importorskip("stage.sources.cache")
    from collections import Counter
    from stage.render.models import Models
    for glsl in (cache.SAMPLE_GLSL, cache._CLIP_SAMPLE_GLSL):
        m = Models(ctx, Counter(), None, sample_glsl=glsl)
        try:
            assert m._program().get("skin_tex", None) is not None
        finally:
            m.release()
