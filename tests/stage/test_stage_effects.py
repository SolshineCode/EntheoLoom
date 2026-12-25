"""stage.render, the additions of 2026-12-06: the new blend modes and luma keys, per-effect mix and bypass, the
composition effect chain, the new effects, generators as sources and the depth selection. Pixels on a hidden GL
context, with the same small fake clip cache as test_stage_render (whose helpers are reused).

Every new thing has a neutral test (it returns its input exactly where that applies), a behaviour test, and a row
in the contact sheets (stage/render/sheet.py).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
moderngl = pytest.importorskip("moderngl")
from stage import effects as fx  # noqa: E402
from stage.render import Compositor  # noqa: E402
from stage.render import compositor as cm  # noqa: E402
from stage.render import flashlimit as fl  # noqa: E402
from test_stage_render import (EXACT, FPS, TOL, H, W, FakeCache, draw, flat, fxe, layer, pattern, plan,  # noqa: E402
                               read, ref_blend, ref_transitions, rgba, square, src, worst_window)


@pytest.fixture(scope="module")
def ctx():
    try:
        c = moderngl.create_standalone_context(require=330)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"no OpenGL 3.3 context: {e}")
    yield c
    c.release()


def marker(cx, cy, r=3, w=W, h=H):
    a = np.zeros((h, w, 3))
    a[cy - r:cy + r, cx - r:cx + r] = 1.0
    return rgba(a)


@pytest.fixture(scope="module")
def env(ctx):
    cache = FakeCache(ctx)
    cache.add("pat", pattern())
    cache.add("red", flat((1, 0, 0)))
    cache.add("blue", flat((0, 0, 1)))
    cache.add("grey3", flat((0.3, 0.3, 0.3)))
    cache.add("white", flat((1, 1, 1)))
    cache.add("black", flat((0, 0, 0)))
    cache.add("mark", marker(100, 45))
    cache.add("centre", marker(80, 45))
    cache.add("halves", rgba(np.concatenate([np.full((H, W // 2, 3), 0.1), np.full((H, W // 2, 3), 0.9)], 1)))
    a = np.zeros((H, W, 3))
    a[:, :W // 2] = (1, 0, 0)
    a[:, W // 2:] = (0, 1, 0)
    cache.add("rg", rgba(a))
    cache.add("ramp", rgba(np.repeat(np.linspace(0, 1, W)[None, :, None], H, 0).repeat(3, 2)))
    stripes = np.zeros((H, W, 3))
    stripes[:, 78:82] = 1.0                                        # one vertical line at x = 80
    cache.add("vline", rgba(stripes))
    comp = Compositor(ctx, cache, size=(W, H), flash_limit=False, **EXACT)
    comp.monitor.period = math.inf                                  # pass counts are exact
    fbo = ctx.framebuffer([ctx.texture((W, H), 4)])
    yield dict(ctx=ctx, cache=cache, comp=comp, fbo=fbo)
    comp.release()


def shot(env, p, comp=None):
    (comp or env["comp"]).render(p, env["fbo"])
    return read(env["fbo"])


def one(env, cid, effects, uid="u", comp=None, **dv):
    return shot(env, plan(layer([draw(cid, effects=effects, **dv)], uid=uid)), comp)


def passes(env, comp=None):
    return (comp or env["comp"]).stats()["passes_last"]


# ================================================================ 1. blend modes
C1, C2, OP = np.array([0.6, 0.3, 0.2]), np.array([0.5, 0.8, 0.1]), 0.7
NEW_BLENDS = ("darken", "subtract", "overlay", "soft_light", "hard_light", "color_dodge", "color_burn", "exclusion",
              "linear_burn", "luma_key", "luma_key_inv")


def test_the_new_blends_are_registered_and_compiled(env):
    for b in NEW_BLENDS:
        assert b in fx.BLENDS and "comp_" + b in env["comp"].progs
    assert fx.meta()["key_blends"] == ["luma_key", "luma_key_inv"]


@pytest.fixture(scope="module")
def flats(env):
    env["cache"].add("c1", flat(C1))
    env["cache"].add("c2", flat(C2))
    lo = np.array([0.2, 0.9, 0.55])
    env["cache"].add("c3", flat(lo))


@pytest.mark.parametrize("mode", NEW_BLENDS)
@pytest.mark.parametrize("pair", [("c1", "c2"), ("c2", "c1"), ("c3", "c1")])
def test_new_blends_match_the_w3c_formulas(env, flats, mode, pair):
    cols = dict(c1=C1, c2=C2, c3=np.array([0.2, 0.9, 0.55]))
    out = shot(env, plan(layer([draw(pair[0])], uid="a"), layer([draw(pair[1])], blend=mode, opacity=OP, uid="b")))
    assert out[45, 80] == pytest.approx(ref_blend(mode, cols[pair[0]], cols[pair[1]], OP), abs=TOL), mode


def straight_alpha_clip(cache, cid, rgb, alpha):
    a = np.zeros((H, W, 4))
    a[..., :3] = rgb
    a[..., 3] = alpha
    h = cache.add(cid, rgba(a))
    h.format, h.has_alpha = "hap_alpha", True
    return h


@pytest.mark.parametrize("mode", NEW_BLENDS[:9])
def test_new_blends_honour_a_premultiplied_source_and_the_layer_key(env, flats, mode):
    """Coverage a: result = (1 - a) * below + a * B(below, colour) (W3C source-over with a separable blend), mixed in
    by the layer's opacity; outside the layer's key (a radial selection) the picture below is untouched."""
    straight_alpha_clip(env["cache"], "half_c2", C2, 0.5)
    out = shot(env, plan(layer([draw("c1")], uid="a"), layer([draw("half_c2")], blend=mode, opacity=OP, uid="b")))
    b = ref_blend(mode, C1, C2, 1.0)
    want = C1 + ((0.5 * C1 + 0.5 * b) - C1) * OP
    assert out[45, 80] == pytest.approx(want, abs=2.5 * TOL), mode
    disc = dict(kind="radial", values=dict(radius=0.4, width=2.0, soft=0.0))
    out = shot(env, plan(layer([draw("c1")], uid="a"), layer([draw("c2")], blend=mode, opacity=OP, selection=disc, uid="k")))
    assert out[45, 80] == pytest.approx(ref_blend(mode, C1, C2, OP), abs=TOL)
    assert out[3, 3] == pytest.approx(C1, abs=TOL)


@pytest.mark.parametrize("mode", NEW_BLENDS)
def test_new_blends_at_opacity_zero_are_the_layer_absent(env, flats, mode):
    base = shot(env, plan(layer([draw("pat")], uid="a")))
    out = shot(env, plan(layer([draw("pat")], uid="a"), layer([draw("c2")], blend=mode, opacity=0.0, uid="z")))
    assert np.abs(out - base).max() <= TOL


def key_layer(cid, mode, th=None, soft=None, op=1.0, uid="k"):
    lay = layer([draw(cid)], blend=mode, opacity=op, uid=uid)
    vals = {}
    if th is not None:
        vals["key_threshold"] = th
    if soft is not None:
        vals["key_soft"] = soft
    if vals:
        lay["values"] = vals
    return lay


def test_luma_key_makes_dark_parts_transparent_and_the_inverse_bright_parts(env):
    out = shot(env, plan(layer([draw("red")], uid="u"), key_layer("halves", "luma_key", 0.5, 0.0)))
    assert out[45, 20] == pytest.approx([1, 0, 0], abs=TOL)                  # 0.1 is under the threshold: gone
    assert out[45, 140] == pytest.approx([0.9, 0.9, 0.9], abs=TOL)            # 0.9 covers
    out = shot(env, plan(layer([draw("red")], uid="u"), key_layer("halves", "luma_key_inv", 0.5, 0.0)))
    assert out[45, 20] == pytest.approx([0.1, 0.1, 0.1], abs=TOL)
    assert out[45, 140] == pytest.approx([1, 0, 0], abs=TOL)


def test_luma_key_softness_and_opacity(env):
    """Softness spreads the key over a band around the threshold (a smoothstep); opacity scales the coverage."""
    out = shot(env, plan(layer([draw("red")], uid="u"), key_layer("ramp", "luma_key", 0.5, 0.4)))
    xs = (np.arange(W) + 0.5) / W
    k = np.clip((xs - 0.3) / 0.4, 0, 1)
    k = k * k * (3 - 2 * k)
    want_r = (1 - k) * 1.0 + k * xs
    assert np.abs(out[45, :, 0] - want_r).max() <= 2.5 * TOL
    half = shot(env, plan(layer([draw("red")], uid="u"), key_layer("halves", "luma_key", 0.5, 0.0, op=0.5)))
    assert half[45, 140] == pytest.approx([0.5 + 0.45, 0.45, 0.45], abs=TOL)


def test_luma_key_defaults_when_the_plan_has_no_layer_values(env):
    """A plan from a transport that does not send the layer's values yet: threshold 0.15, softness 0.1."""
    out = shot(env, plan(layer([draw("red")], uid="u"), key_layer("halves", "luma_key")))
    assert out[45, 20] == pytest.approx([1, 0, 0], abs=TOL) and out[45, 140] == pytest.approx([0.9] * 3, abs=TOL)


def test_darken_and_lighten_mean_the_same_in_linear_light(ctx, env, flats):
    lin = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False, linear_light=True, **EXACT)
    try:
        for mode, f in (("darken", np.minimum), ("lighten", np.maximum)):
            out = shot(env, plan(layer([draw("c1")], uid="a"), layer([draw("c2")], blend=mode, uid="b")), lin)
            assert out[45, 80] == pytest.approx(f(C1, C2), abs=2 * TOL), mode
    finally:
        lin.release()


# ================================================================ 2. per-effect mix and bypass
def test_every_effect_has_a_mix_control_defaulting_to_one():
    for name, e in fx.EFFECTS.items():
        m = [p for p in e["params"] if p.name == "mix"]
        assert len(m) == 1 and (m[0].lo, m[0].hi, m[0].default) == (0, 1, 1.0), name


def test_mix_is_wet_dry_and_mix_zero_costs_no_pass(env):
    base = one(env, "pat", [])
    n0 = passes(env)
    full = one(env, "pat", [fxe("invert", amount=1.0)])
    half = one(env, "pat", [fxe("invert", amount=1.0, mix=0.5)])
    assert np.abs(half - 0.5 * (base + full)).max() <= 1.5 * TOL
    for typ in fx.EFFECTS:
        out = one(env, "pat", [fxe(typ, mix=0.0)], uid="m0_" + typ)
        assert passes(env) == n0, typ
        assert np.abs(out - base).max() <= TOL, typ


def test_a_bypassed_effect_runs_no_pass(env):
    base = one(env, "pat", [])
    n0 = passes(env)
    off = dict(fxe("invert", amount=1.0), enabled=False)
    out = one(env, "pat", [off])
    assert passes(env) == n0 and np.abs(out - base).max() <= TOL


# ================================================================ 3. the composition effect chain
def comp_plan(*layers, comp_fx=None, master=1.0, beat=0.0):
    p = plan(*layers, master=master, beat=beat)
    if comp_fx is not None:
        p["comp_fx"] = comp_fx
    return p


def test_comp_chain_acts_on_the_final_mix_before_the_master(env):
    base = shot(env, comp_plan(layer([draw("pat")])))
    out = shot(env, comp_plan(layer([draw("pat")]), comp_fx=[fxe("invert", amount=1.0)], master=0.5))
    assert np.abs(out - 0.5 * (1.0 - base)).max() <= 1.5 * TOL        # inverted, THEN the master: before the output stage


def test_comp_chain_neutral_and_bypassed_cost_nothing(env):
    base = shot(env, comp_plan(layer([draw("pat")])))
    n0 = passes(env)
    for cfx in ([], [fxe("invert", amount=0.0)], [dict(fxe("invert", amount=1.0), enabled=False)], None):
        out = shot(env, comp_plan(layer([draw("pat")]), comp_fx=cfx))
        assert passes(env) == n0 and np.abs(out - base).max() <= TOL


def test_comp_chain_selections_and_order(env):
    s = dict(kind="radial", values=dict(radius=0.4, width=2.0, soft=0.0))
    out = shot(env, comp_plan(layer([draw("red")]), comp_fx=[fxe("invert", amount=1.0, sel=s)]))
    assert out[45, 80] == pytest.approx([0, 1, 1], abs=TOL) and out[2, 2] == pytest.approx([1, 0, 0], abs=TOL)
    two = shot(env, comp_plan(layer([draw("grey3")]), comp_fx=[fxe("color", brightness=0.2), fxe("invert", amount=1.0)]))
    assert two[45, 80] == pytest.approx([0.5] * 3, abs=TOL)                   # 0.3 + 0.2, then inverted
    rev = shot(env, comp_plan(layer([draw("grey3")]), comp_fx=[fxe("invert", amount=1.0), fxe("color", brightness=0.2)]))
    assert rev[45, 80] == pytest.approx([0.9] * 3, abs=TOL)


def test_comp_chain_runs_on_the_preview_too(env):
    p = comp_plan(comp_fx=[fxe("invert", amount=1.0)])
    p["preview"] = [layer([draw("red")], uid="pv")]
    env["comp"].render_preview(p, env["fbo"])
    assert read(env["fbo"])[45, 80] == pytest.approx([0, 1, 1], abs=TOL)


def test_comp_chain_with_malformed_entries_never_raises(env):
    for bad in ("x", [None, 3, {"type": "nope"}], [{"type": "invert", "values": "x"}], {"a": 1}):
        shot(env, comp_plan(layer([draw("pat")]), comp_fx=bad))
    assert env["comp"].stats()["skipped_total"] > 0


# ---------------------------------------------------------------- flashing behind the limiter
LW, LH = 96, 54


@pytest.fixture(scope="module")
def lenv(ctx):
    cache = FakeCache(ctx)
    cache.add("grey", flat((0.5, 0.5, 0.5), LW, LH))
    cache.add("white", flat((1, 1, 1), LW, LH))
    return dict(ctx=ctx, cache=cache, fbo=ctx.framebuffer([ctx.texture((LW, LH), 4)]))


def lp(layers, comp_fx=None):
    p = dict(beat=0.0, bpm=120.0, dt=1 / FPS, master=1.0, layers=layers, preview=[])
    if comp_fx is not None:
        p["comp_fx"] = comp_fx
    return p


def lsequence(lenv, plan_fn, seconds=2.0, limit=True):
    comp = Compositor(lenv["ctx"], lenv["cache"], size=(LW, LH), flash_limit=limit, **EXACT)
    out = []
    try:
        for i in range(int(seconds * FPS)):
            comp.render(plan_fn(i, i / FPS), lenv["fbo"], dt=1 / FPS)
            out.append(read(lenv["fbo"]))
        return np.stack(out), comp.stats()
    finally:
        comp.release()


def lflashes_ok(frames):
    lum = fl.luminance(frames).reshape(len(frames), -1).mean(1)
    red = fl.red_energy(frames).reshape(len(frames), -1).mean(1)
    return (worst_window(ref_transitions(lum, fl.DELTA_Y, fl.DARK_MAX)) <= 6
            and worst_window(ref_transitions(red, fl.DELTA_RED, np.inf)) <= 6)


FLASHERS = dict(
    # the worst new cases: a threshold whose level jumps across a mid grey flips the whole picture black / white, a
    # solarize does the same to white, and an invert on the COMPOSITION chain flips everything at once
    threshold=lambda hz: lambda i, t: lp([layer([draw("grey", effects=[fxe("threshold", level=0.25 + 0.5 * square(t, hz), soft=0.0)])])]),
    solarize=lambda hz: lambda i, t: lp([layer([draw("white", effects=[fxe("solarize", level=square(t, hz))])])]),
    comp_invert=lambda hz: lambda i, t: lp([layer([draw("white")])], comp_fx=[fxe("invert", amount=square(t, hz))]),
)


@pytest.mark.parametrize("hz", [5.0, 12.0])
@pytest.mark.parametrize("way", sorted(FLASHERS))
def test_new_flashing_effects_stay_behind_the_output_flash_limiter(lenv, way, hz):
    ref, _ = lsequence(lenv, FLASHERS[way](hz), limit=False)
    assert not lflashes_ok(ref), way                                   # the unlimited picture really flashes
    frames, st = lsequence(lenv, FLASHERS[way](hz))
    assert lflashes_ok(frames), (way, hz)
    assert st["flash_limit"]["engaged_s"] > 1.0


# ================================================================ 4. the new effects
NEW_EFFECTS = ("blur", "blur_dir", "blur_radial", "posterize", "threshold", "solarize", "color", "wave", "tile",
               "infinite_zoom", "kaleido_polar", "vignette", "duotone", "chroma_key", "palette")


def test_new_effects_are_registered_with_shaders():
    from stage.render import shaders as sh
    for e in NEW_EFFECTS:
        assert e in fx.EFFECTS and e in sh.EFFECTS, e


# neutral settings of the new effects that are neutral at a value other than mix 0 (mix 0 is tested for all above)
NEUTRAL_NEW = dict(blur=dict(radius=0.0), blur_dir=dict(amount=0.0), blur_radial=dict(amount=0.0),
                   color=dict(hue=0.0, saturation=1.0, brightness=0.0, contrast=1.0), wave=dict(amp_x=0.0, amp_y=0.0),
                   tile=dict(count_x=1, count_y=1, mirror=0), infinite_zoom=dict(amount=0.0), vignette=dict(amount=0.0))


@pytest.mark.parametrize("typ", sorted(NEUTRAL_NEW))
def test_new_effect_neutral_settings_return_the_input_and_cost_no_pass(env, typ):
    base = one(env, "pat", [])
    n0 = passes(env)
    out = one(env, "pat", [fxe(typ, **NEUTRAL_NEW[typ])], uid="nn_" + typ)
    assert np.abs(out - base).max() <= TOL and passes(env) == n0, typ


def energy(img):
    return img.sum()


def spread(img, axis):
    w = img.sum(-1).sum(1 - axis)
    x = np.arange(len(w)) + 0.5
    m = (w * x).sum() / w.sum()
    return math.sqrt((w * (x - m) ** 2).sum() / w.sum())


@pytest.mark.parametrize("radius", [0.15, 0.4, 0.9])
def test_blur_spreads_a_dot_evenly_and_keeps_its_light(env, radius):
    base = one(env, "centre", [])
    out = one(env, "centre", [fxe("blur", radius=radius)], uid=f"b{radius}")
    if radius >= 0.4:                                               # (a sigma under a pixel keeps the 6 px dot's core)
        assert out.max() < base.max() - 0.05
    assert energy(out) == pytest.approx(energy(base), rel=0.08)
    sx, sy = spread(out, 1), spread(out, 0)
    assert sx > spread(base, 1) + 0.1 and abs(sx - sy) < 0.25 * max(sx, sy) + 0.5     # round, not streaked


def test_large_blurs_use_the_half_resolution_path(env):
    one(env, "centre", [fxe("blur", radius=0.15)], uid="bs")
    small = passes(env)
    one(env, "centre", [fxe("blur", radius=0.9)], uid="bl")
    assert passes(env) == small + 2               # halve (one level here) + 2 blurs + upsample vs 1 blur + blur and mix


def test_directional_blur_streaks_along_its_angle(env):
    out = one(env, "centre", [fxe("blur_dir", amount=1.0, angle=0.0)])
    assert spread(out, 1) > 2.5 * spread(out, 0)
    up = one(env, "centre", [fxe("blur_dir", amount=1.0, angle=0.25)])
    assert spread(up, 0) > 2.5 * spread(up, 1)


def test_zoom_blur_streaks_toward_its_centre(env):
    out = one(env, "mark", [fxe("blur_radial", amount=0.8, x=0.0, y=0.0)])      # dot at (100, 45), centre (80, 45)
    assert spread(out, 1) > 1.6 * spread(out, 0)
    assert out[45, 106:115].max() > 0.02                              # streaked outward, away from the centre
    assert out[45, 84:94].max() == 0.0


def test_posterize_quantises_to_its_levels(env):
    out = one(env, "ramp", [fxe("posterize", levels=3)])
    vals = np.unique(np.round(out[45, :, 0] * 255))                 # the output's own 8-bit values, not rounded to 1/2
    level = np.round(vals / 127.5)                                  # (the middle one is 127.5: 127 and 128 are both right)
    assert set(level) == {0, 1, 2} and np.abs(vals - 127.5 * level).max() <= 1.0, vals


def test_threshold_and_solarize(env):
    out = one(env, "halves", [fxe("threshold", level=0.5, soft=0.0)])
    assert out[45, 20] == pytest.approx([0, 0, 0], abs=TOL) and out[45, 140] == pytest.approx([1, 1, 1], abs=TOL)
    sol = one(env, "halves", [fxe("solarize", level=0.5)])
    assert sol[45, 20] == pytest.approx([0.1] * 3, abs=TOL) and sol[45, 140] == pytest.approx([0.1] * 3, abs=TOL)


def test_colour_brightness_contrast_saturation_and_hue(env):
    assert one(env, "grey3", [fxe("color", brightness=0.2)])[45, 80] == pytest.approx([0.5] * 3, abs=TOL)
    assert one(env, "grey3", [fxe("color", contrast=2.0)])[45, 80] == pytest.approx([0.1] * 3, abs=TOL)
    grey = one(env, "red", [fxe("color", saturation=0.0)])[45, 80]
    assert grey == pytest.approx([0.2126] * 3, abs=TOL)               # Rec. 709 luma of red
    assert one(env, "red", [fxe("color", hue=1 / 3)])[45, 80] == pytest.approx([0, 1, 0], abs=2 * TOL)


def column_x(img):
    out = []
    for y in range(0, H, 6):
        w = img[y, :, 0]
        out.append((w * (np.arange(W) + 0.5)).sum() / max(w.sum(), 1e-9))
    return np.array(out)


def test_wave_warp_bends_a_line_and_its_phase_moves_and_wraps(env):
    xs = column_x(one(env, "vline", [fxe("wave", amp_x=0.5, freq_x=2.0, phase=0.0)]))
    assert xs.max() - xs.min() > 4.0
    xs2 = column_x(one(env, "vline", [fxe("wave", amp_x=0.5, freq_x=2.0, phase=0.25)]))
    assert np.abs(xs2 - xs).max() > 2.0
    wrap = column_x(one(env, "vline", [fxe("wave", amp_x=0.5, freq_x=2.0, phase=0.9999)]))
    assert np.abs(wrap - xs).max() < 0.3


def test_tile_repeats_and_mirrors(env):
    t = one(env, "pat", [fxe("tile", count_x=2, count_y=1, mirror=0)])
    assert t[4, 3] == pytest.approx([1, 0, 0], abs=TOL) and t[4, 83] == pytest.approx([1, 0, 0], abs=TOL)
    m = one(env, "pat", [fxe("tile", count_x=2, count_y=1, mirror=1)])
    assert m[4, 3] == pytest.approx([1, 0, 0], abs=TOL) and m[4, 156] == pytest.approx([1, 0, 0], abs=TOL)
    assert m[4, 83] == pytest.approx([0, 1, 0], abs=TOL)                # the second tile is mirrored


def test_infinite_zoom_draws_shrinking_copies_toward_its_centre(env, ctx):
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False, **EXACT)
    try:
        for i in range(12):
            out = one(env, "mark", [fxe("infinite_zoom", amount=0.9, zoom=0.15)], uid="iz", comp=comp)
        assert out[45, 100].max() > 0.99                               # the picture itself stays
        assert out[45, 84:94].max() > 0.2                               # copies between it and the centre
        assert np.isfinite(out).all()
    finally:
        comp.release()


def test_polar_kaleidoscope_is_mirror_symmetric(env):
    out = one(env, "pat", [fxe("kaleido_polar", rings=2, parts=2, angle=0.0)])
    base = one(env, "pat", [])
    assert np.abs(out - base).mean() > 0.02
    assert np.abs(out[10:44] - out[::-1][10:44]).mean() < 0.02            # angle folds mirror top and bottom


def test_vignette_darkens_the_corners_only(env):
    out = one(env, "white", [fxe("vignette", amount=1.0, size=0.5, soft=0.3)])
    assert out[45, 80] == pytest.approx([1, 1, 1], abs=TOL) and out[1, 1].max() < 0.2


def test_duotone_maps_black_and_white_to_its_two_colours(env):
    e = [fxe("duotone", dark_r=0.2, dark_g=0.0, dark_b=0.5, light_r=1.0, light_g=0.8, light_b=0.0)]
    assert one(env, "black", e)[45, 80] == pytest.approx([0.2, 0.0, 0.5], abs=TOL)   # an opaque black: the dark colour
    assert one(env, "white", e)[45, 80] == pytest.approx([1.0, 0.8, 0.0], abs=TOL)
    mid = one(env, "grey3", e)[45, 80]
    assert mid == pytest.approx(np.array([0.2, 0, 0.5]) * 0.7 + np.array([1.0, 0.8, 0.0]) * 0.3, abs=2 * TOL)


def test_chroma_key_makes_the_key_colour_transparent(env):
    e = [fxe("chroma_key", hue=1 / 3, width=0.1, soft=0.0, spill=0.0)]
    out = shot(env, plan(layer([draw("blue")], uid="u"), layer([draw("rg", effects=e)], blend="alpha", uid="k")))
    assert out[45, 20] == pytest.approx([1, 0, 0], abs=TOL)            # red stays
    assert out[45, 140] == pytest.approx([0, 0, 1], abs=TOL)           # green keyed out: blue below shows


def test_palette_maps_luma_to_its_colours(env):
    e = [fxe("palette", count=3, r1=0.1, g1=0.2, b1=0.3, r2=0.9, g2=0.0, b2=0.1, r3=0.0, g3=1.0, b3=0.5)]
    assert one(env, "white", e)[45, 80] == pytest.approx([0.0, 1.0, 0.5], abs=TOL)
    ramp = one(env, "ramp", e)
    assert ramp[45, 80] == pytest.approx([0.9, 0.0, 0.1], abs=0.03)      # the middle of the ramp: colour 2


# ================================================================ 5. generators
def gdraw(name, values=None, **dv):
    d = draw(fx.GEN_PREFIX + name, **dv)
    if values is not None:
        d["gen"] = values
    return d


def test_generators_are_listed_in_meta_with_ids():
    m = fx.meta()["generators"]
    assert set(m) == set(fx.GENERATORS) and len(m) >= 10
    assert m["noise"]["id"] == "gen:noise" and {p["name"] for p in m["noise"]["params"]} >= {"scale", "octaves"}
    assert fx.gen_name("gen:rings") == "rings" and fx.gen_name("gen:nope") is None and fx.gen_name("rings") is None


@pytest.mark.parametrize("name", sorted(set(fx.GENERATORS) - {"text", "room_scene", "room_neon", "room_blocks", "room_hands", "room_shadows", "room_sanctuary", "room_lamps"}))          # these draw nothing until something is typed or a scene is in the cell: test_stage_text_gl, test_stage_play_gl, test_stage_room_cells
def test_every_generator_draws_without_the_clip_cache(env, name):
    cache = env["cache"]
    n_want = len(cache.wanted)
    p = plan(layer([gdraw(name)], uid="g_" + name))
    p["audio"] = dict(level=0.8, bands=[0.9, 0.7, 0.5, 0.6, 0.4, 0.3, 0.2, 0.1])
    out = shot(env, p)
    assert len(cache.wanted) == n_want and "gen:" + name not in cache.h
    assert np.isfinite(out).all() and out.max() > 0.05, name
    if name != "solid":
        assert out.std() > 0.01, name                                  # a pattern, not a flat colour


def test_solid_generator_is_its_colour_and_follows_the_clip_controls(env):
    out = shot(env, plan(layer([gdraw("solid", dict(r=0.2, g=0.4, b=0.6))])))
    assert out[45, 80] == pytest.approx([0.2, 0.4, 0.6], abs=TOL)
    half = shot(env, plan(layer([gdraw("solid", dict(r=1, g=1, b=1), opacity=0.5)])))
    assert half[45, 80] == pytest.approx([0.5] * 3, abs=TOL)
    small = shot(env, plan(layer([gdraw("solid", dict(r=1, g=1, b=1), scale=0.5)])))
    assert small[45, 80].min() > 0.99 and small[2, 2].max() == 0.0          # scaled: the frame is not covered


def test_generator_effects_and_transform_apply(env):
    g = shot(env, plan(layer([gdraw("gradient", dict(angle=0.0, speed=0.0))])))
    inv = shot(env, plan(layer([gdraw("gradient", dict(angle=0.0, speed=0.0), effects=[fxe("invert", amount=1.0)])])))
    assert np.abs(inv - (1 - g)).max() <= 1.5 * TOL
    moved = shot(env, plan(layer([gdraw("gradient", dict(angle=0.0, speed=0.0), x=0.25)])))
    assert np.abs(moved[45, 40:120] - g[45, 20:100]).max() <= 3 * TOL         # 20 px right


def test_generator_speed_advances_with_the_beat(env, ctx):
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False, **EXACT)
    try:
        vals = dict(count=8, speed=1.0)
        a = shot(env, plan(layer([gdraw("rings", vals)], uid="r"), beat=0.0), comp)
        a2 = shot(env, plan(layer([gdraw("rings", vals)], uid="r"), beat=0.0), comp)
        b = shot(env, plan(layer([gdraw("rings", vals)], uid="r"), beat=0.5), comp)
        assert np.abs(a - a2).max() <= TOL and np.abs(a - b).mean() > 0.01
        still = dict(count=8, speed=0.0)
        c = shot(env, plan(layer([gdraw("rings", still)], uid="s"), beat=1.0), comp)
        d = shot(env, plan(layer([gdraw("rings", still)], uid="s"), beat=2.0), comp)
        assert np.abs(c - d).max() <= TOL
    finally:
        comp.release()


def test_spectrum_follows_the_audio_in_the_plan(env):
    def s(audio):
        p = plan(layer([gdraw("spectrum", dict(mode=0, mirror=0))], uid="sp"))
        if audio is not None:
            p["audio"] = audio
        return shot(env, p)
    quiet = s(None)
    loud = s(dict(level=1.0, bands=[1.0] * 8))
    low = s(dict(level=0.5, bands=[1.0, 1.0, 0, 0, 0, 0, 0, 0]))
    assert quiet.mean() < 0.02 and loud.mean() > 0.15
    assert low[:, :W // 4].mean() > 3 * low[:, W // 2:].mean() + 0.01         # low bands on the left
    bad = s(dict(level="x", bands=[float("nan"), None]))
    assert np.isfinite(bad).all()


def test_unknown_generators_and_bad_values_never_raise(env):
    shot(env, plan(layer([draw("gen:nope")]), layer([gdraw("noise", "x")], uid="v"), layer([gdraw("rings", dict(count=1e9))], uid="w")))
    assert env["comp"].stats()["skipped"].get("unknown_generator", 0) >= 1


# ================================================================ 6. the depth selection
@pytest.fixture(scope="module")
def denv(ctx):
    cache = FakeCache(ctx)
    cache.add("dc", flat((1, 1, 1)))
    cache.add("nodepth", flat((1, 1, 1)))
    d0 = np.zeros((H // 2, W // 2, 3))                                 # a smaller map than the clip, like loopkit's
    d0[:, :W // 4] = 1.0                                               # left half near
    d1 = np.zeros((H // 2, W // 2, 3))
    d1[:H // 4] = 1.0                                                  # frame 1: top half near
    cache.add("dc" + cm.DEPTH_SUFFIX, np.stack([rgba(d0), rgba(d1)]))
    cache.add("dc2", np.stack([flat((1, 1, 1)), flat((1, 1, 1))]))
    asked = []

    def resolve(cid):
        asked.append(cid)
        return "maps/dc.depth.mov" if cid in ("dc", "dc2") else None
    cache.h["dc2" + cm.DEPTH_SUFFIX] = cache.h["dc" + cm.DEPTH_SUFFIX]
    comp = Compositor(ctx, cache, size=(W, H), flash_limit=False, resolve_depth=resolve, **EXACT)
    fbo = ctx.framebuffer([ctx.texture((W, H), 4)])
    yield dict(ctx=ctx, cache=cache, comp=comp, fbo=fbo, asked=asked)
    comp.release()


DSEL = dict(kind="depth", values=dict(near=1.0, far=0.5, soft=0.0))


def test_depth_is_a_registered_selection():
    assert "depth" in fx.SELECTIONS and [p.name for p in fx.SELECTIONS["depth"]["params"]] == ["near", "far", "soft", "invert"]


def test_depth_selection_masks_an_effect_by_the_clip_depth_map(denv):
    out = shot(denv, plan(layer([draw("dc", effects=[fxe("invert", amount=1.0, sel=DSEL)])], uid="d")))
    assert out[45, 20] == pytest.approx([0, 0, 0], abs=TOL)            # near: inverted
    assert out[45, 140] == pytest.approx([1, 1, 1], abs=TOL)           # far: untouched
    assert ("dc" + cm.DEPTH_SUFFIX, "maps/dc.depth.mov") in denv["cache"].wanted
    flip = dict(DSEL, values=dict(DSEL["values"], invert=1))
    out = shot(denv, plan(layer([draw("dc", effects=[fxe("invert", amount=1.0, sel=flip)])], uid="d")))
    assert out[45, 20] == pytest.approx([1, 1, 1], abs=TOL) and out[45, 140] == pytest.approx([0, 0, 0], abs=TOL)


def test_depth_selection_is_frame_locked_and_follows_the_clip_transform(denv):
    out = shot(denv, plan(layer([draw("dc2", frame=1, effects=[fxe("invert", amount=1.0, sel=DSEL)])], uid="d")))
    assert out[10, 80] == pytest.approx([0, 0, 0], abs=TOL) and out[80, 80] == pytest.approx([1, 1, 1], abs=TOL)
    moved = shot(denv, plan(layer([draw("dc", x=0.5, effects=[fxe("invert", amount=1.0, sel=DSEL)])], uid="d")))
    assert moved[45, 60] == pytest.approx([0, 0, 0], abs=TOL)          # the clip moved 40 px right: so did its near half
    assert moved[45, 125] == pytest.approx([1, 1, 1], abs=TOL)


def test_depth_selection_on_layer_effects_and_as_a_layer_key(denv):
    out = shot(denv, plan(layer([draw("dc")], effects=[fxe("invert", amount=1.0, sel=DSEL)], uid="L")))
    assert out[45, 20] == pytest.approx([0, 0, 0], abs=TOL) and out[45, 140] == pytest.approx([1, 1, 1], abs=TOL)
    keyed = shot(denv, plan(layer([draw("dc")], selection=DSEL, uid="K")))
    assert keyed[45, 20] == pytest.approx([1, 1, 1], abs=TOL) and keyed[45, 140] == pytest.approx([0, 0, 0], abs=TOL)


def test_a_clip_without_a_depth_map_acts_as_all_with_an_issue(denv):
    out = shot(denv, plan(layer([draw("nodepth", effects=[fxe("invert", amount=1.0, sel=DSEL)])], uid="n")))
    assert out[45, 20] == pytest.approx([0, 0, 0], abs=TOL) and out[45, 140] == pytest.approx([0, 0, 0], abs=TOL)
    st = denv["comp"].stats()
    assert any(i["clip_id"] == "nodepth" for i in st["depth_issues"])
    comp_only = shot(denv, dict(plan(layer([draw("dc")])), comp_fx=[fxe("invert", amount=1.0, sel=DSEL)]))
    assert comp_only[45, 140] == pytest.approx([0, 0, 0], abs=TOL)      # no clip on the comp chain: all


def test_depth_ids_of_a_plan_pin_the_maps(denv):
    p = plan(layer([draw("dc", effects=[fxe("invert", sel=DSEL)])], uid="a"), layer([draw("red")], uid="b"))
    assert cm.depth_ids(p) == {"dc" + cm.DEPTH_SUFFIX}
    assert cm.depth_ids(dict(layers="x")) == set()


def test_default_depth_resolver_reads_the_sidecar_through_the_library_helper(tmp_path):
    d = tmp_path / "clips" / "x-4b"
    d.mkdir(parents=True)
    (d / "x-4b.mov").write_bytes(b"")
    (d / "x-4b.depth.mov").write_bytes(b"")
    (d / "x-4b.loop.json").write_text(json.dumps(dict(id="abc", control_maps=dict(depth="x-4b.depth.mov"))))
    r = cm.SidecarDepth(lambda cid: str(d / "x-4b.mov") if cid == "abc" else None)
    assert Path(r("abc")) == d / "x-4b.depth.mov"
    assert r("other") is None
    (tmp_path / "clips" / "y").mkdir()
    (tmp_path / "clips" / "y" / "y.mov").write_bytes(b"")
    r2 = cm.SidecarDepth(lambda cid: str(tmp_path / "clips" / "y" / "y.mov"))
    assert r2("y") is None                                             # no sidecar, no map: no error


def test_depth_selection_on_the_real_bead_city_clip(ctx):
    lib = ROOT / "library"
    vid = lib / "clips" / "bead-city-flight-4b" / "bead-city-flight-4b.mov"
    if not vid.exists():
        pytest.skip("bead-city-flight-4b is not in library/clips")
    from stage.decode.cache import ClipCache
    from stage.decode.loader import LoopLoader
    import time
    loader = LoopLoader(max_workers=2)
    cache = ClipCache(ctx, loader)
    comp = Compositor(ctx, cache, size=(320, 180), resolve_path=lambda cid: str(vid), flash_limit=False, **EXACT)
    fbo = ctx.framebuffer([ctx.texture((320, 180), 4)])
    try:
        def frame(sel):
            p = plan(layer([dict(draw("bead", frame=5, effects=[fxe("invert", amount=1.0, sel=sel)] if sel else []),
                                 frames=48)], uid="b"))
            t0 = time.time()
            while time.time() - t0 < 60.0:                               # the real loader: a few seconds per clip
                cache.service()
                comp.render(p, fbo)
                hd = cache.get("bead" + cm.DEPTH_SUFFIX)
                hc = cache.get("bead")
                if hc is not None and hc.frames_ready > 6 and (sel is None or (hd is not None and hd.frames_ready > 6)):
                    break
                time.sleep(0.01)
            comp.render(p, fbo)
            return read(fbo)
        base = frame(None)
        near = frame(dict(kind="depth", values=dict(near=1.0, far=0.5, soft=0.05)))
        far = frame(dict(kind="depth", values=dict(near=0.5, far=0.0, soft=0.05)))
        cn = np.abs(near - base).max(-1) > 0.1
        cf = np.abs(far - base).max(-1) > 0.1
        assert 0.02 < cn.mean() < 0.98 and 0.02 < cf.mean() < 0.98          # a real slice, not all or nothing
        assert (cn & cf).mean() < 0.1                                      # near and far barely overlap
        assert not comp.stats()["depth_issues"]
    finally:
        comp.release()
        cache.release()
        loader.close()


# ================================================================ 7. review findings (round 3), renderer
def _gen_shot(env, name, vals, beat=0.0, comp=None, uid=None, **dv):
    p = plan(layer([gdraw(name, vals, **dv)], uid=uid or ("rv_" + name)), beat=beat)
    return shot(env, p, comp)


def test_rings_have_no_phantom_line_in_the_middle_of_a_gap(env):
    """H1: aa_line took fwidth of x - round(x), which jumps by 1 halfway between lines: a ghost line in every gap."""
    out = _gen_shot(env, "rings", dict(count=6, width=0.3, speed=0.0))
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.hypot(xx + 0.5 - W / 2, yy + 0.5 - H / 2) / (H / 2) * 6 * 0.5          # ring index units
    far = np.abs(d - np.round(d)) > 0.15 + 2.0 * 6 * 0.5 / (H / 2)                # 2 px clear of every ring
    assert out[far].max() <= 0.02, np.sort(out[far].max(-1))[-8:]


def test_grid_has_no_phantom_line_in_the_middle_of_a_cell(env):
    out = _gen_shot(env, "grid", dict(cells_x=8, cells_y=4, width=0.1, speed=0.0))
    # lines every 20 px across and 22.5 px down, 1 and 1.1 px either side: everything 3 px clear must be dark
    xx = (np.arange(W) + 0.5) / 20.0
    yy = (np.arange(H) + 0.5) / 22.5
    fx_ = np.abs(xx - np.round(xx)) * 20.0 > 3.0
    fy_ = np.abs(yy - np.round(yy)) * 22.5 > 3.0
    assert out[np.ix_(fy_, fx_)].max() <= 0.02


def test_tunnel_lines_have_no_seam_along_the_angle_cut_or_ghost_rings(env):
    out = _gen_shot(env, "tunnel_lines", dict(count=7, width=0.1, speed=0.0))
    # 7 spokes (none along the negative x axis, where atan's cut is): the row left of the centre is dark except
    # where a ring crosses it; a ring is thin, so most of that row stays dark
    row = out[45, 2:70].max(-1)
    assert (row <= 0.02).mean() > 0.6, row.round(2)


def test_vignette_darkens_and_keeps_the_layer_opaque(env):
    """H2: vignette scaled alpha too, so an alpha layer over red showed red in its corners instead of darkness."""
    e = [fxe("vignette", amount=1.0, size=0.5, soft=0.3)]
    straight_alpha_clip(env["cache"], "white_a", (1.0, 1.0, 1.0), 1.0)     # a clip WITH alpha (fully covered)
    for blend, cid in (("alpha", "white_a"), ("darken", "white"), ("multiply", "white")):
        out = shot(env, plan(layer([draw("red")], uid="u"), layer([draw(cid, effects=e)], blend=blend, uid="v")))
        assert out[1, 1, 0] < 0.2, blend


@pytest.mark.parametrize("y0", [270, 271, 272, 273])
def test_a_large_blur_keeps_a_thin_line_wherever_it_sits(ctx, y0):
    """H3: a large blur ran its gaussian at 1/4 or 1/8 size straight off the full-size picture, sampling only some
    rows: a thin line doubled or vanished as it moved by a pixel. Its light must stay the same anywhere."""
    w, h = 960, 540
    cache = FakeCache(ctx)
    a = np.zeros((h, w, 3))
    a[y0:y0 + 2, :] = 1.0
    cache.add("line", rgba(a))
    comp = Compositor(ctx, cache, size=(w, h), flash_limit=False, **EXACT)
    fbo = ctx.framebuffer([ctx.texture((w, h), 4)])
    try:
        comp.render(plan(layer([draw("line", effects=[fxe("blur", radius=1.0)])])), fbo)
        out = read(fbo)[:, 100:-100]                    # away from the side edges
        ref = 2.0 * out.shape[1] * 3
        assert out.sum() == pytest.approx(ref, rel=0.08)
        prof = out[:, :, 0].mean(1)
        assert abs((prof * np.arange(h)).sum() / prof.sum() - (y0 + 1.0)) < 2.0          # centred on the line
    finally:
        fbo.release()
        comp.release()


def test_no_shader_calls_smoothstep_with_reversed_literal_edges():
    """H4: GLSL 3.30 leaves smoothstep(e0, e1, x) undefined for e0 >= e1 (NVIDIA happens to give the intended
    result, so this is checked in the source)."""
    import re
    from stage.render import shaders as sh
    bad = []
    for name, src in sh.all_fragments("vec4 stage_sample(sampler2DArray t, vec2 u, float f, int m) { return vec4(0.0); }").items():
        for m in re.finditer(r"smoothstep\(\s*(-?\d+(?:\.\d*)?)\s*,\s*(-?\d+(?:\.\d*)?)\s*,", src):
            if float(m.group(1)) >= float(m.group(2)):
                bad.append((name, m.group(0)))
    assert not bad, sorted(set(bad))


@pytest.mark.parametrize("speed", [-1.0, 8.0])
def test_noise_has_no_cut_when_its_phase_wraps(env, ctx, speed):
    """H5: the phase wraps (at motion.MOTION_PERIOD cycles); noise drifted by the raw phase, so a negative speed cut on
    its first step and a positive one every 1024 cycles. Across the wrap the picture must move as little as anywhere."""
    from stage.render import motion as mo
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False, **EXACT)
    try:
        vals = dict(speed=speed, scale=4.0)
        wrap = mo.MOTION_PERIOD * 4.0 / abs(speed)      # beats to the wrap (beats advance at most 8 a frame)
        beat = 0.0
        if speed > 0:
            while beat + 8.0 < wrap - 0.02:
                beat += 7.5
                _gen_shot(env, "noise", vals, beat=beat, comp=comp, uid="nz")
            beat = wrap - 0.02
        a = _gen_shot(env, "noise", vals, beat=beat, comp=comp, uid="nz")
        b = _gen_shot(env, "noise", vals, beat=beat + 0.01, comp=comp, uid="nz")    # just before the wrap
        c = _gen_shot(env, "noise", vals, beat=beat + 0.03, comp=comp, uid="nz")    # just after it (or the 1st step)
        d_ref, d_wrap = np.abs(b - a).mean(), np.abs(c - b).mean()
        assert d_wrap < 0.03 and d_ref < 0.03, (d_ref, d_wrap)
    finally:
        comp.release()


def test_noise_period_matches_the_phase_wrap():
    from stage.render import motion as mo
    from stage.render import shaders as sh
    assert "NOISE_PERIOD = %r;" % float(mo.MOTION_PERIOD) in sh.GENERATORS["noise"]


def _fine_checker(w=W, h=H):
    yy, xx = np.mgrid[0:h, 0:w]
    m = ((xx + yy) % 2).astype(float)
    return rgba(np.repeat(m[..., None], 3, -1))


@pytest.mark.parametrize("typ,vals", [("tile", dict(count_x=7, count_y=7, mirror=1)),
                                      ("tile", dict(count_x=7, count_y=7, mirror=0)),
                                      ("kaleido_polar", dict(rings=8, parts=8))])
def test_minifying_tile_and_polar_kaleidoscope_average_instead_of_aliasing(env, typ, vals):
    """M1: tile and kaleido_polar shrink their source, but were not given mipmaps: a fine checker came out as
    moire (black and white pixels) instead of its average grey."""
    env["cache"].add("fine", _fine_checker())
    out = one(env, "fine", [fxe(typ, **vals)], uid="m1_" + typ + str(vals.get("mirror")))
    core = out[10:-10, 20:-20, 0]
    assert core.mean() == pytest.approx(0.5, abs=0.1) and core.std() < 0.15, (core.mean(), core.std())


def test_trails_bypassed_and_re_enabled_start_clean(env, ctx):
    """M2: trails switched off (enabled False) kept their history; switched on again they showed the old picture."""
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False, **EXACT)
    try:
        def go(x, enabled):
            e = [dict(fxe("trails", amount=0.95), enabled=enabled)]
            return shot(env, plan(layer([draw("mark", effects=e, x=x)], uid="t")), comp)
        for _ in range(10):
            go(0.0, True)                               # history: the marker at (100, 45)
        for _ in range(3):
            go(-0.5, False)                             # bypassed while the marker moves 40 px left
        out = go(-0.5, True)
        assert out[45, 60].min() > 0.99 and out[45, 100].max() <= 0.02, out[45, 100]
    finally:
        comp.release()


def test_chroma_key_with_no_saturation_floor_keeps_greys(env):
    """M3: min_saturation 0 still took a grey (no hue at all; rgb2hsv calls it red) half out under a red key."""
    e = [fxe("chroma_key", hue=0.0, width=0.1, soft=0.0, min_saturation=0.0, spill=0.0)]
    out = shot(env, plan(layer([draw("blue")], uid="u"), layer([draw("grey3", effects=e)], blend="alpha", uid="k")))
    assert out[45, 80] == pytest.approx([0.3, 0.3, 0.3], abs=2 * TOL)   # kept, opaque (a chroma key owns the alpha)


def test_a_generator_dims_like_a_clip_in_a_dive_out(env):
    """M3: a generator's dive_out dimmed its colour but not its alpha, so on an alpha layer it stayed opaque."""
    env["cache"].add("white2", flat((1, 1, 1)))
    rv = dict(kind="dive_out", progress=1.0, soft=0.05, x=0.0, y=0.0)
    clip = shot(env, plan(layer([draw("red")], uid="u"), layer([draw("white2", reveal=rv)], blend="alpha", uid="c")))
    gen = shot(env, plan(layer([draw("red")], uid="u"),
                         layer([gdraw("solid", dict(r=1, g=1, b=1), reveal=rv)], blend="alpha", uid="g")))
    assert np.abs(gen[45, 80] - clip[45, 80]).max() <= 2 * TOL, (gen[45, 80], clip[45, 80])


def test_a_draw_whose_frame_count_is_not_finite_still_draws(env):
    """M3: frames = NaN raised inside frame blending and the whole layer was lost."""
    env["cache"].add("two", np.stack([flat((1, 1, 1)), flat((1, 1, 1))]))
    d = draw("two", frame=0)
    d["frames"] = float("nan")
    out = shot(env, plan(layer([d], uid="nanf")))
    assert out[45, 80].min() > 0.99


# ================================================================ 8. visual review (contact sheets, 2026-12-06)
def test_trails_keep_the_colour_of_the_picture_without_hue_drift(env, ctx):
    """The sheet's trails rows turn copies green: that is the hue_drift control (0.3 x strength there), not a channel
    fault. With hue_drift 0 a red marker's copies stay pure red."""
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False, **EXACT)
    env["cache"].add("redmark", rgba(np.concatenate([marker(40, 45)[..., :1] / 255.0,
                                                      np.zeros((H, W, 2))], -1)))
    try:
        for i in range(10):
            out = shot(env, plan(layer([draw("redmark", x=0.05 * i, effects=[fxe("trails", amount=0.9)])], uid="tr")), comp)
        assert out[..., 0].sum() > 3 * 36 and out[..., 1:].max() == 0.0
        for i in range(10):
            out = shot(env, plan(layer([draw("redmark", x=0.05 * i, effects=[fxe("trails", amount=0.9, hue_drift=0.5)])],
                                       uid="tr2")), comp)
        assert out[..., 1:].max() > 0.1                # with drift the copies turn
    finally:
        comp.release()


def test_glow_blooms_a_thin_line_and_leaves_a_uniform_field_as_it_was(ctx):
    """A 1 px bright line (line art) lost most of its light in the glow's averaging pyramid: the halo was invisible.
    The pyramid's power mean keeps the line's peak; a uniform field is its own average, so it glows exactly as the
    formula says (no blow-out of full-frame pictures)."""
    w, h = 640, 360
    cache = FakeCache(ctx)
    a = np.zeros((h, w, 3))
    a[:, w // 2] = 1.0
    cache.add("line1", rgba(a))
    cache.add("grey6", flat((0.6, 0.6, 0.6), w, h))
    comp = Compositor(ctx, cache, size=(w, h), flash_limit=False, **EXACT)
    fbo = ctx.framebuffer([ctx.texture((w, h), 4)])
    try:
        comp.render(plan(layer([draw("line1", effects=[fxe("glow")])])), fbo)       # the defaults
        out = read(fbo)
        halo = out[:, w // 2 + 3:w // 2 + 12].mean()
        print("halo 3..12 px from a 1 px line at the defaults:", halo)
        assert halo > 0.04                              # (the averaging pyramid gave 0.015)
        comp.render(plan(layer([draw("grey6", effects=[fxe("glow", amount=1.0, threshold=0.4)])])), fbo)
        g = read(fbo)[h // 2, w // 2, 0]
        # luma 0.6, threshold 0.4, knee 0.15: 0.6 * 0.2 / 0.6 = 0.2 of light, times GLOW_GAIN 1.5, screened onto 0.6
        assert g == pytest.approx(0.6 + 0.3 * 0.4, abs=0.01)
    finally:
        fbo.release()
        comp.release()


def test_diagonal_mirror_reflects_without_stretching(env):
    """mirror mode 3 swapped x and y in screen units (-1..1 both ways), not aspect-corrected: the reflected half was
    stretched 16:9 into a point. A true reflection across the 45 degree line keeps a square square."""
    env["cache"].add("ulmark", marker(60, 25))                     # upper left: on the kept side of the diagonal
    out = one(env, "ulmark", [fxe("mirror", mode=3, offset=0.0)], uid="m3")
    assert out[22:28, 57:63].min() > 0.99                          # the kept side is untouched
    m = out[:, 80:130].sum(-1) > 1.5                               # the reflection (beyond it the picture mirrors on)
    ys, xs = np.nonzero(m)
    xs = xs + 80
    # q = (-0.434, 0.433) reflects to (0.433, -0.434): pixel (99.5, 64.5); 6 x 6 pixels, square
    assert abs(xs.mean() + 0.5 - 99.5) < 1.0 and abs(ys.mean() + 0.5 - 64.5) < 1.0, (xs.mean(), ys.mean())
    assert abs((xs.max() - xs.min()) - (ys.max() - ys.min())) <= 1, (xs.max() - xs.min(), ys.max() - ys.min())


def test_an_opaque_clip_on_an_alpha_layer_is_keyed_after_its_effects(env):
    """An opaque clip on an alpha layer is keyed by its brightness ("black is clear"). The key was taken at the draw,
    BEFORE the clip's effects, so effects that change brightness left the old key behind: threshold gave a grey
    haze, a strobe or vignette painted opaque black, solarize and posterize fringes appeared in faint areas. The key
    follows the picture the effects produce."""
    e = [fxe("threshold", level=0.5, soft=0.0)]
    out = shot(env, plan(layer([draw("red")], uid="u"), layer([draw("halves", effects=e)], blend="alpha", uid="k")))
    assert out[45, 20] == pytest.approx([1, 0, 0], abs=TOL)            # 0.1 -> black -> clear: red below
    assert out[45, 140] == pytest.approx([1, 1, 1], abs=TOL)           # 0.9 -> white, opaque
    v = [fxe("vignette", amount=1.0, size=0.5, soft=0.3)]
    out = shot(env, plan(layer([draw("red")], uid="u"), layer([draw("white", effects=v)], blend="alpha", uid="v")))
    assert out[1, 1] == pytest.approx([1, 0, 0], abs=0.05) and out[45, 80] == pytest.approx([1, 1, 1], abs=TOL)
    g = shot(env, plan(layer([draw("red")], uid="u"),
                       layer([gdraw("solid", dict(r=0.9, g=0.9, b=0.9), effects=e)], blend="alpha", uid="g")))
    assert g[45, 80] == pytest.approx([1, 1, 1], abs=TOL)              # a generator: keyed after its effects too
    plain = shot(env, plan(layer([draw("red")], uid="u"), layer([draw("halves")], blend="alpha", uid="p")))
    assert plain[45, 20] == pytest.approx([0.1 + 0.9, 0.1, 0.1], abs=TOL)   # no effects: keyed as before


def test_strobe_dark_phase_fades_the_layer_out_on_an_alpha_layer(env, ctx):
    """The strobe's dark phase darkened the colour but kept the alpha: a cut-out became an opaque black silhouette
    over the layers below. It is an opacity strobe: the dark phase lets the picture below through."""
    straight_alpha_clip(env["cache"], "white_a2", (1.0, 1.0, 1.0), 1.0)
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False, **EXACT)
    try:
        e = [fxe("strobe", amount=1.0, rate_beats=4.0, duty=0.05)]
        out = shot(env, plan(layer([draw("red")], uid="u"), layer([draw("white_a2", effects=e)], blend="alpha", uid="s"),
                             beat=1.0), comp)
        assert out[45, 80] == pytest.approx([1, 0, 0], abs=TOL)
    finally:
        comp.release()


def test_solarize_is_continuous_and_level_one_is_the_picture(env):
    """Solarize jumped from `level` to 1 - level at the level: every soft gradient in a clip got a hard, garish contour
    there. The curve now folds AT the level: unchanged up to it, reflected above it (2 level - x, folding again at
    black), so it is continuous with slope 1 or -1 and highlights darken without their hue flipping."""
    ramp = one(env, "ramp", [])
    out = one(env, "ramp", [fxe("solarize", level=0.7)], uid="sol7")
    assert np.abs(np.diff(out[45, :, 0])).max() < 0.03                 # no step anywhere along the ramp
    assert out[45, 80, 0] == pytest.approx(ramp[45, 80, 0], abs=TOL)   # below the level: untouched
    x = ramp[45, 136, 0]                                               # above it: reflected at the level
    assert out[45, 136, 0] == pytest.approx(1.4 - x, abs=0.02) and out[45, -1, 0] == pytest.approx(0.4, abs=0.02)
    low = one(env, "ramp", [fxe("solarize", level=0.3)], uid="sol3")
    assert np.abs(np.diff(low[45, :, 0])).max() < 0.03 and low[45, -1, 0] <= TOL     # held at black past 2 level
    same = one(env, "ramp", [fxe("solarize", level=1.0)], uid="sol1")
    assert np.abs(same - ramp).max() <= TOL


@pytest.mark.parametrize("typ,vals", [("blur_dir", dict(amount=1.0, angle=0.0)), ("blur_radial", dict(amount=1.0))])
def test_long_streak_blurs_are_smooth_not_a_comb_of_copies(ctx, typ, vals):
    """Directional and zoom blur took at most 48 taps along a streak that is hundreds of pixels long at 1080p, so a
    thin line became a ladder of separate copies (seen on the sheets as stepped ghosts). Each tap now reads a level
    of detail as wide as the gap between taps: a smooth streak."""
    w, h = 960, 540
    cache = FakeCache(ctx)
    a = np.zeros((h, w, 3))
    if typ == "blur_dir":
        a[:, w // 2:w // 2 + 4] = 1.0                        # a vertical line, streaked sideways
    else:
        a[:, w // 2 + 200:w // 2 + 204] = 1.0                # a line right of the centre, streaked toward it
    cache.add("ln", rgba(a))
    comp = Compositor(ctx, cache, size=(w, h), flash_limit=False, **EXACT)
    fbo = ctx.framebuffer([ctx.texture((w, h), 4)])
    try:
        comp.render(plan(layer([draw("ln", effects=[fxe(typ, **vals)])])), fbo)
        row = read(fbo)[h // 2, :, 0]
        lit = np.nonzero(row > 0.2 * row.max())[0]
        core = row[lit.min() + (lit.max() - lit.min()) // 5:lit.max() - (lit.max() - lit.min()) // 5]
        print(typ, "streak", lit.min(), lit.max(), "core min / max", core.min(), core.max())
        assert lit.max() - lit.min() > 60 and core.min() > 0.5 * core.max()
    finally:
        fbo.release()
        comp.release()


def test_pixelate_keeps_a_thin_line_and_its_block_average(env):
    """pixelate read ONE texel per block (its centre): a thin neon line that missed the centres vanished (sparse line art
    went nearly black, and shimmered as it moved). A block is now the average of its pixels mixed toward its brightest
    colour by `peak` (default 0.5): peak 0 the average, peak 1 a neon line stays neon."""
    a = np.zeros((H, W, 3))
    a[:, 83] = (0.2, 1.0, 0.6)                                      # one pixel wide, off every block centre (size 8)
    env["cache"].add("thin", rgba(a))
    avg = one(env, "thin", [fxe("pixelate", size=8, peak=0.0)], uid="px0")
    top = one(env, "thin", [fxe("pixelate", size=8, peak=1.0)], uid="px1")
    dflt = one(env, "thin", [fxe("pixelate", size=8)], uid="pxd")
    assert avg[45, 80:88, 1] == pytest.approx([1.0 / 8] * 8, abs=0.02)            # the block's mean, all 8 px
    assert top[45, 80:88] == pytest.approx(np.tile([0.2, 1.0, 0.6], (8, 1)), abs=0.02)
    assert dflt[45, 84, 1] == pytest.approx((1.0 / 8 + 1.0) / 2, abs=0.03)
    assert avg[45, 70:78].max() == 0.0 and avg[45, 88:96].max() == 0.0             # other blocks untouched (black)


def test_tunnel_lines_fade_to_their_average_where_they_converge(env):
    """Near the vanishing point the spokes (and the rings flying in) get closer than a pixel: they aliased into moire.
    Where lines are finer than about a pixel they now fade to their average cover."""
    out = _gen_shot(env, "tunnel_lines", dict(count=48, width=0.3, speed=0.0))
    yy, xx = np.mgrid[0:H, 0:W]
    near = np.hypot(xx + 0.5 - 80, yy + 0.5 - 45) < 7
    v = out[near].mean(-1)
    print("centre mean", v.mean(), "std", v.std())
    assert v.std() < 0.12


def test_wide_tunnel_lines_have_soft_edges(env):
    """At large widths the lines were flat wedges with one-pixel edges (crude): their edges soften with their width."""
    out = _gen_shot(env, "tunnel_lines", dict(count=6, width=0.8, speed=0.0, r=1.0, g=1.0, b=1.0))
    ang = np.linspace(0, 2 * np.pi, 1440, endpoint=False)
    ring = out[(45 + 35 * np.sin(ang)).astype(int), (80 + 35 * np.cos(ang)).astype(int), 0]
    mid = ((ring > 0.1) & (ring < 0.9)).mean()
    print("share of the circle in a soft edge:", mid)
    assert mid > 0.15


def test_a_chroma_keyed_opaque_clip_keeps_its_dark_parts_on_an_alpha_layer(env):
    """An opaque clip on an alpha layer is keyed by its brightness, but one with a chroma key gets its alpha from the
    key: the green goes, and the dark parts of the subject stay (they vanished too, as if black were green)."""
    a = np.zeros((H, W, 3))
    a[:, :W // 2] = (0.05, 0.05, 0.08)                              # a dark subject
    a[:, W // 2:] = (0.1, 0.85, 0.1)                                # green screen
    env["cache"].add("gs_dark", rgba(a))
    e = [fxe("chroma_key", hue=1 / 3, width=0.1, soft=0.0, spill=0.0)]
    out = shot(env, plan(layer([draw("red")], uid="u"), layer([draw("gs_dark", effects=e)], blend="alpha", uid="ck")))
    assert out[45, 20] == pytest.approx([0.05, 0.05, 0.08], abs=2 * TOL)    # the dark subject, opaque
    assert out[45, 140] == pytest.approx([1, 0, 0], abs=TOL)                # the green keyed out
