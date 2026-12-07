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
    assert passes(env) == small + 1                                   # downsample + 2 blurs + upsample vs 2 + mix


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
    vals = np.unique(np.round(out[45, :, 0] * 2) / 2)
    assert set(vals) <= {0.0, 0.5, 1.0} and len(vals) == 3
    assert np.abs(out[45, :, 0] - np.round(out[45, :, 0] * 2) / 2).max() <= TOL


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


@pytest.mark.parametrize("name", sorted(fx.GENERATORS))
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
