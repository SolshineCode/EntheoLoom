"""3D morphs drawn by the compositor (stage/render/morphs.py, shaders.MORPH_*). Needs an OpenGL 3.3 context."""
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
from stage.render import morphs  # noqa: E402
from test_stage_meshes import CUBE_T, CUBE_V, glb  # noqa: E402
from test_stage_render import EXACT, FakeCache, draw, flat, layer, plan  # noqa: E402

W, H = 192, 108
DEFAULTS = {q.name: q.default for q in fx.MODEL["params"]}
PLAIN = dict(speed=0.0, tilt=0.0, fill=1.0, edges=0.0, rim=0.0, hue=0.33, saturation=1.0, size=0.8, morph_lines=0.0,
             morph_color=0.0, morph_dive=0.0, morph_flow=0.0, morph_snap=0.0, morph_wave=0.0, morph_shiver=0.0)


def shape(scale):
    return glb([((CUBE_V - 0.5) * np.array(scale, np.float32), CUBE_T, 4)])


@pytest.fixture(scope="module")
def ctx():
    try:
        c = moderngl.create_standalone_context(require=330)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"no OpenGL 3.3 context: {e}")
    yield c
    c.release()


@pytest.fixture()
def env(ctx, tmp_path):
    (tmp_path / "slab.glb").write_bytes(shape((2.0, 0.5, 2.0)))        # wide and flat
    (tmp_path / "pillar.glb").write_bytes(shape((0.5, 2.0, 0.5)))      # tall and thin
    (tmp_path / "cube.glb").write_bytes(shape((1.0, 1.0, 1.0)))
    cache = FakeCache(ctx)
    comp = Compositor(ctx, cache, size=(W, H), flash_limit=False, models_dir=tmp_path, **EXACT)
    comp._models.morphs.res = 32                                       # small fields: the tests stay quick
    tex = ctx.texture((W, H), 4)
    fbo = ctx.framebuffer([tex])
    yield dict(ctx=ctx, comp=comp, fbo=fbo, dir=tmp_path, cache=cache)
    comp.release()
    fbo.release()
    tex.release()


def mdraw(cid="model:slab", m=None, skin_clip=None, warm=None, **gen):
    d = draw(cid)
    d["gen"] = dict(PLAIN, **gen)
    if m is not None:
        d["morph"] = m
    if skin_clip is not None:
        d["skin"] = skin_clip
    if warm is not None:
        d["morph_warm"] = warm
    return d


def read4(fbo):
    w, h = fbo.size
    return np.frombuffer(fbo.read(components=4), np.uint8).reshape(h, w, 4)[::-1].astype(np.float64) / 255.0


def shot(env, d, beat=0.0, dt=1 / 60, audio=None):
    p = plan(layer([d], blend="add"), beat=beat, dt=dt)
    if audio is not None:
        p["audio"] = audio
    env["comp"].render(p, env["fbo"])
    return read4(env["fbo"])


def ready(env, *ids):
    """Draw until the fields of these models are on the GPU (they are made on a worker thread)."""
    m = env["comp"]._models.morphs
    d = mdraw(warm=["model:" + i for i in ids])
    t0 = time.monotonic()
    while time.monotonic() - t0 < 30.0:
        shot(env, d)
        if all(m._fields.get("model:" + i, {}).get("dist") is not None for i in ids):
            return
        time.sleep(0.02)
    raise AssertionError(env["comp"].stats()["models"])


def lit(img):
    return img[..., :3].max(-1) > 0.03


def box(img):
    ys, xs = np.nonzero(lit(img))
    return (xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) if len(xs) else (0, 0)


def tr(pos, a="slab", b="pillar", mode=None):
    return dict(models=["model:" + a, "model:" + b], pos=pos, mode=mode, back=dict(clip_id="model:" + a))


def test_the_ends_of_a_morph_are_the_two_models_and_the_middle_is_a_form_between(env):
    ready(env, "slab", "pillar")
    a, mid, b = (shot(env, mdraw("model:pillar", tr(p))) for p in (0.0, 0.5, 1.0))
    (wa, ha), (wm, hm), (wb, hb) = box(a), box(mid), box(b)
    assert wa > 2.5 * ha and hb > 2.5 * wb                         # the flat slab, the tall pillar
    assert wb < wm < wa and ha < hm < hb                           # between: narrower than the slab, lower than the pillar
    mesh_a, mesh_b = shot(env, mdraw("model:slab")), shot(env, mdraw("model:pillar"))
    for field_pic, mesh_pic in ((a, mesh_a), (b, mesh_b)):         # each end stands where the triangles of that model do
        both = (lit(field_pic) & lit(mesh_pic)).sum() / max((lit(field_pic) | lit(mesh_pic)).sum(), 1)
        assert both > 0.7, both                                    # (32 cubed fields here: a voxel is 4 pixels)


def test_it_is_a_new_form_not_two_pictures_over_each_other(env):
    ready(env, "slab", "pillar")
    a, mid, b = (lit(shot(env, mdraw("model:pillar", tr(p)))) for p in (0.0, 0.5, 1.0))
    union = a | b
    assert mid.sum() < 0.8 * union.sum()                           # a cross-fade would light the whole union
    assert (union & ~mid).sum() > 0.2 * union.sum()                # the slab's ends and the pillar's ends are both gone
    img = shot(env, mdraw("model:pillar", tr(0.5)))
    assert img[..., :3].max(-1)[mid].min() > 0.02 and img[..., 3][mid].min() > 0.9     # and what is there is solid, not see-through


def test_a_model_morphing_into_itself_stands_still(env):
    ready(env, "cube")
    pics = [shot(env, mdraw("model:cube", tr(p, "cube", "cube"))) for p in (0.0, 0.3, 0.7, 1.0)]
    for p in pics[1:]:
        assert np.abs(p - pics[0]).max() < 0.03


def test_without_a_morph_nothing_changes_and_no_field_is_made(env):
    plain = mdraw("model:slab")
    t0 = time.monotonic()
    img = shot(env, plain)
    while not lit(img).any() and time.monotonic() - t0 < 5.0:
        time.sleep(0.01)
        img = shot(env, plain)
    with_controls = shot(env, mdraw("model:slab", None, morph_mode=3, morph_lines=1.0, morph_color=1.0, morph_dive=1.0,
                                    morph_wave=1.0, morph_shiver=1.0, morph_flow=1.0, morph=0.5, morph_speed=2.0),
                         audio=dict(level=1.0, bands=[1.0] * 8))
    assert np.array_equal(img, with_controls)                      # the morph controls do nothing without a morph
    st = env["comp"].stats()["models"]["morph"]
    assert st["fields"] == 0 and st["making"] == 0 and st["bytes"] == 0


def test_while_the_fields_are_being_made_the_model_is_drawn_as_triangles(env):
    mesh = shot(env, mdraw("model:slab"))
    t0 = time.monotonic()
    while not lit(mesh).any() and time.monotonic() - t0 < 5.0:
        time.sleep(0.01)
        mesh = shot(env, mdraw("model:slab"))
    first = shot(env, mdraw("model:slab", dict(models=["model:slab", "model:pillar"])))
    assert lit(first).any()                                        # never a blank frame


@pytest.mark.parametrize("mode", [0, 1, 2, 3])
def test_every_mode_starts_on_the_old_form_ends_on_the_new_and_differs_between(env, mode):
    ready(env, "slab", "pillar")
    ref_a, ref_b = (shot(env, mdraw("model:pillar", tr(p, mode=0))) for p in (0.0, 1.0))
    a, mid, b = (shot(env, mdraw("model:pillar", tr(p, mode=mode), morph_flow=0.6)) for p in (0.0, 0.5, 1.0))
    assert (lit(a) != lit(ref_a)).mean() < 0.01 and (lit(b) != lit(ref_b)).mean() < 0.01
    assert (lit(mid) != lit(a)).mean() > 0.03 and (lit(mid) != lit(b)).mean() > 0.03
    assert lit(mid).any()


def test_the_modes_look_different_halfway(env):
    ready(env, "slab", "pillar")
    mids = [lit(shot(env, mdraw("model:pillar", tr(0.5, mode=m), morph_flow=0.6))) for m in range(4)]
    for i in range(4):
        for j in range(i + 1, 4):
            assert (mids[i] != mids[j]).mean() > 0.01, (i, j)


def test_a_chain_goes_round_with_the_morph_control_and_by_itself_with_morph_speed(env):
    ready(env, "slab", "pillar", "cube")
    chain = dict(models=["model:slab", "model:pillar", "model:cube"])
    at = {m: box(shot(env, mdraw("model:slab", chain, morph=m))) for m in (0.0, 1 / 3, 2 / 3, 0.999)}
    assert at[0.0][0] > 2.5 * at[0.0][1]                           # the slab
    assert at[1 / 3][1] > 2.5 * at[1 / 3][0]                       # the pillar
    assert 0.6 < at[2 / 3][0] / at[2 / 3][1] < 1.9                 # the cube
    assert at[0.999][0] > 2.0 * at[0.999][1]                       # and round to the slab again
    seen = set()
    for i in range(40):                                            # morph_speed 4: a form a beat; 40 frames of 0.1 beat
        seen.add(box(shot(env, mdraw("model:slab", chain, morph_speed=4.0), beat=i * 0.1, dt=0.05))[0] > 1.5 * box(
            shot(env, mdraw("model:slab", chain, morph_speed=0.0), beat=i * 0.1, dt=0.0))[1])
    assert len(seen) == 2                                          # it left the slab and came back to something wide


def test_the_skin_and_its_amount_show_on_a_morph(env):
    ready(env, "slab", "pillar")
    env["cache"].add("red", flat((1, 0, 0), 16, 16))
    skin = dict(clip_id="red", frame=0)
    base = shot(env, mdraw("model:pillar", tr(0.5)))
    full = shot(env, mdraw("model:pillar", tr(0.5), skin_clip=skin, skin=1.0))
    half = shot(env, mdraw("model:pillar", tr(0.5), skin_clip=skin, skin=0.5))
    none = shot(env, mdraw("model:pillar", tr(0.5), skin_clip=skin, skin=0.0))
    m = lit(base)
    assert base[m][:, 1].mean() > 2 * base[m][:, 0].mean()         # green without a skin
    assert full[m][:, 0].mean() > 4 * full[m][:, 1].mean()         # the red clip all over it
    assert full[m][:, 0].mean() > half[m][:, 0].mean() > base[m][:, 0].mean() and half[m][:, 1].mean() > full[m][:, 1].mean()
    assert np.array_equal(none, base)
    for mapping in (1, 2, 3):                                      # every mapping draws (3 falls back to the box)
        assert lit(shot(env, mdraw("model:pillar", tr(0.5), skin_clip=skin, skin=1.0, mapping=mapping)))[m].mean() > 0.95


def test_the_skin_gain_and_floor_work_on_a_morph(env):
    """`skin_gain` and `skin_floor` (the skin's brightness, and never darker than a share of the model's own colour)
    do on a changing form what they do on the triangles; at their defaults (1 and 0) nothing changes."""
    ready(env, "slab", "pillar")
    env["cache"].add("dim", flat((0.2, 0.0, 0.0), 16, 16))
    skin = dict(clip_id="dim", frame=0)
    one = shot(env, mdraw("model:pillar", tr(0.5), skin_clip=skin, skin=1.0))
    same = shot(env, mdraw("model:pillar", tr(0.5), skin_clip=skin, skin=1.0, skin_gain=1.0, skin_floor=0.0))
    up = shot(env, mdraw("model:pillar", tr(0.5), skin_clip=skin, skin=1.0, skin_gain=3.0))
    off = shot(env, mdraw("model:pillar", tr(0.5), skin_clip=skin, skin=1.0, skin_gain=0.0))
    floor = shot(env, mdraw("model:pillar", tr(0.5), skin_clip=skin, skin=1.0, skin_floor=0.8))
    m = lit(shot(env, mdraw("model:pillar", tr(0.5))))
    assert np.array_equal(one, same)
    assert up[m][:, 0].mean() > 2.0 * one[m][:, 0].mean() > 0.0
    assert off[m][:, 0].mean() < 0.02
    assert floor[m][:, 1].mean() > one[m][:, 1].mean() + 0.2       # the model's own green comes back under the dark skin


def test_own_colours_come_from_the_two_models(env):
    red = glb([((CUBE_V - 0.5) * 1.6, CUBE_T, 4)], materials=[(1, 0, 0)])
    blue = glb([((CUBE_V - 0.5) * 1.6, CUBE_T, 4)], materials=[(0, 0, 1)])
    (env["dir"] / "red.glb").write_bytes(red)
    (env["dir"] / "blue.glb").write_bytes(blue)
    ready(env, "red", "blue")
    a, mid, b = (shot(env, mdraw("model:blue", tr(p, "red", "blue"), own_colors=1)) for p in (0.0, 0.5, 1.0))
    m = lit(a)
    assert a[m][:, 0].mean() > 5 * a[m][:, 2].mean() and b[m][:, 2].mean() > 5 * b[m][:, 0].mean()
    assert mid[m][:, 0].mean() > 0.1 and mid[m][:, 2].mean() > 0.1


def test_guide_lines_colour_drift_and_the_dive_only_act_during_the_change(env):
    ready(env, "slab", "pillar")
    for p in (0.0, 1.0):
        quiet = shot(env, mdraw("model:pillar", tr(p)))
        loud = shot(env, mdraw("model:pillar", tr(p), morph_lines=1.0, morph_color=1.0, morph_dive=1.0, morph_flow=1.0,
                               morph_wave=1.0, morph_shiver=1.0), audio=dict(level=1.0, bands=[1.0] * 8))
        assert np.abs(quiet - loud).max() < 0.02                   # on a form: the model, nothing added
    quiet = shot(env, mdraw("model:pillar", tr(0.5)))
    lines = shot(env, mdraw("model:pillar", tr(0.5), morph_lines=1.0))
    colour = shot(env, mdraw("model:pillar", tr(0.5), morph_color=1.0))
    dive = shot(env, mdraw("model:pillar", tr(0.5), morph_dive=1.0))
    assert np.abs(lines - quiet).max() > 0.2 and np.abs(colour - quiet).max() > 0.2
    assert lit(dive).sum() > 1.2 * lit(quiet).sum()                # the view has moved in: the form is bigger


def test_copies_make_a_symmetric_form_that_changes_as_one(env):
    ready(env, "slab", "pillar")
    img = shot(env, mdraw("model:pillar", tr(0.5), copies=4, spread=1.0, tilt=1.0))       # seen from above
    m = lit(img)
    assert m.any()
    assert (m != m[:, ::-1]).mean() < 0.03 and (m != m[::-1, :]).mean() < 0.03


def test_bass_makes_slow_waves_and_highs_a_fine_tremble_of_a_chain(env):
    ready(env, "slab", "pillar")
    chain = dict(models=["model:slab", "model:pillar"])
    silent = shot(env, mdraw("model:slab", chain, morph=0.25, morph_wave=1.0, morph_shiver=1.0))
    comp = env["comp"]
    for _ in range(40):                                            # the followers take a moment to rise
        bass = shot(env, mdraw("model:slab", chain, morph=0.25, morph_wave=1.0), audio=dict(level=1.0, bands=[1, 1, 0, 0, 0, 0, 0, 0]))
    assert (lit(bass) != lit(silent)).mean() > 0.004
    comp._state.clear()
    for _ in range(40):
        high = shot(env, mdraw("model:slab", chain, morph=0.25, morph_shiver=1.0), audio=dict(level=1.0, bands=[0, 0, 0, 0, 0, 1, 1, 1]))
    d = np.abs(high - silent)
    assert d.max() > 0.01 and (lit(high) != lit(silent)).mean() < 0.02          # the surface trembles, the outline hardly moves


def _flashes(series):
    """Flashes per cell in a (frames, cells) series of luminance, by the rule the output limiter protects
    (stage/render/flashlimit.py): a transition is a change of 0.10 or more; a flash is two opposing transitions."""
    ref = series[0].copy()
    last = np.zeros(series.shape[1])
    n = np.zeros(series.shape[1])
    for y in series[1:]:
        d = y - ref
        up, down = d >= 0.10, d <= -0.10
        n += (up & (last < 0)) | (down & (last > 0))
        last = np.where(up, 1.0, np.where(down, -1.0, last))
        ref = np.where(up | down, y, np.where(last > 0, np.maximum(ref, y), np.where(last < 0, np.minimum(ref, y), ref)))
    return n


def test_a_fast_morph_with_everything_up_stays_far_inside_the_flash_rule(env):
    """A regression guard, not the protection (that is the output flash limiter, tested in test_stage_render.py).
    A 2 second change at 60 frames a second, in every mode, with every morph control at 1, glow on and full-scale
    sound, measured by the rule the output limiter protects (no more than 3 flashes in any second over a quarter of
    the picture): hardly a cell (under 5 %; and these cells are 6 pixels wide, a real one is 40) flashes more than 3
    times in a second, and the whole frame's brightness never steps by half a transition between two frames. What moves
    is contours and colour bands crossing the picture, as a turning model's edges do; the limiter still runs after it."""
    ready(env, "slab", "pillar")
    for mode in range(4):
        env["comp"]._state.clear()
        cells, means = [], []
        for i in range(121):
            p = i / 120.0
            img = shot(env, mdraw("model:pillar", tr(p, mode=mode), morph_lines=1.0, morph_color=1.0, morph_dive=1.0,
                                  morph_flow=1.0, morph_snap=1.0, morph_wave=1.0, morph_shiver=1.0, glow=0.6, edges=0.7,
                                  rim=0.5), beat=i / 30.0, audio=dict(level=1.0, bands=[1.0] * 8))
            lum = img[..., :3] ** 2.2 @ np.array([0.2126, 0.7152, 0.0722])
            cells.append(lum.reshape(18, H // 18, 32, W // 32).mean((1, 3)).ravel())
            means.append(float(lum.mean()))
        series = np.array(cells)
        hot = np.zeros(series.shape[1], bool)
        for start in (0, 30, 60):                                  # any one second
            hot |= _flashes(series[start:start + 61]) > 3
        assert hot.mean() < 0.05, (mode, float(hot.mean()))        # the rule allows a quarter of the picture
        assert max(abs(b - a) for a, b in zip(means, means[1:])) < 0.05, mode


def test_stats_count_the_fields_and_release_lets_them_go(env):
    ready(env, "slab", "pillar")
    st = env["comp"].stats()["models"]["morph"]
    assert st["fields"] == 2 and st["bytes"] == 2 * 32 ** 3 * 5 and st["res"] == 32
    assert env["comp"]._models.texture_bytes() >= st["bytes"]


def test_a_broken_model_in_a_chain_draws_the_good_one_and_says_why(env):
    (env["dir"] / "bad.glb").write_bytes(b"not a model")
    d = mdraw("model:slab", dict(models=["model:slab", "model:bad"]))
    t0 = time.monotonic()
    img = shot(env, d)
    while time.monotonic() - t0 < 10.0 and not any("bad" in i["clip_id"] for i in env["comp"].stats()["models"]["issues"]):
        time.sleep(0.02)
        img = shot(env, d)
    assert lit(img).any()
    assert any(i["clip_id"] == "model:bad" for i in env["comp"].stats()["models"]["issues"])


def test_the_models_to_keep_ready_have_their_triangles_loaded_too(env):
    """A morph transition hands back to the arriving model's triangles at its end. Loading them when the morph starts
    froze the picture for half a second in the middle of it (a 150k triangle scan: measured in a recording), so the
    models a draw lists in `morph_warm` are loaded as triangles as well as fields, before any of them is launched."""
    mods = env["comp"]._models
    d = mdraw("model:slab", warm=["model:pillar", "model:cube"])
    t0 = time.monotonic()
    while time.monotonic() - t0 < 30.0:
        shot(env, d)
        if all(mods._gpu.get("model:" + i, {}).get("vao") is not None for i in ("pillar", "cube")):
            break
        time.sleep(0.02)
    assert all(mods._gpu.get("model:" + i, {}).get("vao") is not None for i in ("pillar", "cube")), mods.stats()
    shot(env, mdraw("model:slab", warm=["model:not-there", 7]))        # a bad name in the list is no error
    assert lit(shot(env, mdraw("model:slab"))).any()


# ---------------------------------------------------------------- mercury (mode 9) and the mirror finish
def test_mercury_is_one_body_that_differs_from_a_plain_re_form_and_meets_both_ends(env):
    ready(env, "slab", "pillar")
    slab, pillar = shot(env, mdraw("model:slab")), shot(env, mdraw("model:pillar"))
    mid = shot(env, mdraw("model:pillar", tr(0.5, mode=9), morph_fluid=1.0, morph_snap=0.0))
    plain = shot(env, mdraw("model:pillar", tr(0.5, mode=0), morph_snap=0.0))
    assert lit(mid).sum() > 40 and np.abs(mid - plain).mean() > 0.004
    assert np.abs(mid - slab).mean() > 0.004 and np.abs(mid - pillar).mean() > 0.004
    for pos, end in ((0.0, slab), (1.0, pillar)):
        img = shot(env, mdraw("model:pillar", tr(pos, mode=9), morph_fluid=1.0))
        assert (lit(img) ^ lit(end)).mean() < 0.03
    prev = None
    for i in range(0, 101):                                         # no jump on the way (drops come and go smoothly)
        img = shot(env, mdraw("model:pillar", tr(i / 100.0, mode=9), morph_fluid=1.0))
        assert lit(img).sum() > 40
        if prev is not None:
            assert np.abs(img - prev)[..., :3].mean() < 0.05, i
        prev = img


def test_the_mirror_finish_changes_the_surface_only_when_asked(env):
    ready(env, "slab", "pillar")
    d = dict(models=["model:slab", "model:pillar"])
    off = shot(env, mdraw("model:slab", d, morph=0.25, morph_mode=9.0))
    on = shot(env, mdraw("model:slab", d, morph=0.25, morph_mode=9.0, morph_chrome=1.0))
    assert np.array_equal(lit(off), lit(on)) and np.abs(on - off)[lit(on)][:, :3].mean() > 0.03
    assert on[lit(on)][:, :3].max() <= 1.0 and on[lit(on)][:, :3].mean() < 0.75      # bright, not a white-out
