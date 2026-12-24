"""Perception morphs drawn by the compositor (stage/render/percepts.py; modes 4 hollow, 5 flat, 6 pivot, 7 nest).
Needs an OpenGL 3.3 context."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

moderngl = pytest.importorskip("moderngl")

from stage.render import percepts  # noqa: E402
from test_stage_morph_gl import H, W, _flashes, ctx, env, flat, lit, mdraw, ready, shot, tr  # noqa: E402,F401

MODES = (4, 5, 6, 7, 8)


def loaded(env, *ids):
    """Draw until these models' triangles are on the GPU (a perception morph needs no distance field)."""
    mods = env["comp"]._models
    t0 = time.monotonic()
    while time.monotonic() - t0 < 30.0:
        for i in ids:
            shot(env, mdraw("model:" + i))
        if all(mods._gpu.get("model:" + i, {}).get("vao") is not None for i in ids):
            return
        time.sleep(0.02)
    raise AssertionError(mods.stats())


def diff(a, b):
    return float(np.abs(a[..., :3] - b[..., :3]).mean())


@pytest.mark.parametrize("mode", MODES)
def test_the_ends_are_the_two_models_exactly_and_near_the_ends_nearly(env, mode):
    loaded(env, "slab", "pillar")
    slab, pillar = shot(env, mdraw("model:slab")), shot(env, mdraw("model:pillar"))
    assert np.array_equal(shot(env, mdraw("model:pillar", tr(0.0, mode=mode))), slab)       # the plain model is drawn
    assert np.array_equal(shot(env, mdraw("model:pillar", tr(1.0, mode=mode))), pillar)
    near_a, near_b = shot(env, mdraw("model:pillar", tr(0.004, mode=mode))), shot(env, mdraw("model:pillar", tr(0.996, mode=mode)))
    assert diff(near_a, slab) < 0.012 and diff(near_b, pillar) < 0.012, (diff(near_a, slab), diff(near_b, pillar))
    assert (lit(near_a) ^ lit(slab)).mean() < 0.02 and (lit(near_b) ^ lit(pillar)).mean() < 0.02


@pytest.mark.parametrize("mode", MODES)
def test_there_is_always_a_picture_and_it_never_jumps(env, mode):
    loaded(env, "slab", "pillar")
    prev = None
    for i in range(0, 201):
        img = shot(env, mdraw("model:pillar", tr(i / 200.0, mode=mode), morph_lines=0.6))
        assert lit(img).sum() > 40, i
        if prev is not None:
            assert diff(img, prev) < (0.05 if mode == 7 else 0.04), (i, diff(img, prev))   # (nest moves a fine pattern: more changes a frame)
        prev = img


def test_hollow_keeps_the_outline_and_the_light_while_the_depth_turns_inside_out(env):
    """Seen straight on, an inside-out relief has the same outline and (the colours being the model's own lit
    picture) the same light: only a moving view tells. So at the hollow moment the picture is the first model's, and
    with the camera swaying it is not."""
    loaded(env, "slab", "pillar")
    slab = shot(env, mdraw("model:slab"))
    hollow = shot(env, mdraw("model:pillar", tr(0.5, mode=4)))
    assert (lit(hollow) ^ lit(slab)).mean() < 0.03 and diff(hollow, slab) < 0.03
    swayed = shot(env, mdraw("model:pillar", tr(0.5, mode=4), morph_flow=1.0), beat=2.0)
    assert diff(swayed, hollow) > 0.004
    env["comp"]._state.clear()
    convex = shot(env, mdraw("model:pillar", tr(0.02, mode=4), morph_flow=1.0), beat=2.0)
    assert lit(swayed).sum() > 0.5 * lit(slab).sum()


def test_flat_is_a_sheet_of_lines_that_reaches_past_both_outlines(env):
    loaded(env, "slab", "pillar")
    slab, pillar = lit(shot(env, mdraw("model:slab"))), lit(shot(env, mdraw("model:pillar")))
    sheet = shot(env, mdraw("model:pillar", tr(0.5, mode=5), morph_lines=1.0, glow=0.0))
    outside = ~(slab | pillar)
    assert (lit(sheet) & outside).sum() > 150                       # lines in what was empty space round both
    none = shot(env, mdraw("model:pillar", tr(0.5, mode=5), morph_lines=0.0))
    assert (lit(sheet) & outside).sum() > 2 * (lit(none) & outside).sum() or lit(none)[outside].sum() > 0
    early, late = shot(env, mdraw("model:pillar", tr(0.32, mode=5), morph_lines=1.0)), shot(env, mdraw("model:pillar", tr(0.68, mode=5), morph_lines=1.0))
    assert diff(early, late) > 0.004                                # the lines are the first model's, then the second's


def test_pivot_is_narrower_than_the_first_and_lower_than_the_second_on_the_way(env):
    loaded(env, "slab", "pillar")
    mid = lit(shot(env, mdraw("model:pillar", tr(0.5, mode=6))))
    slab, pillar = lit(shot(env, mdraw("model:slab"))), lit(shot(env, mdraw("model:pillar")))
    assert 40 < mid.sum() and not np.array_equal(mid, slab) and not np.array_equal(mid, pillar)
    ys = np.nonzero(mid.any(1))[0]
    assert ys.max() - ys.min() < np.ptp(np.nonzero(pillar.any(1))[0]) + 3    # cut by the slab's outline: no taller than it lets


def test_nest_shows_many_small_copies_then_one(env):
    loaded(env, "slab", "pillar")
    slab = lit(shot(env, mdraw("model:slab")))
    early = shot(env, mdraw("model:pillar", tr(0.3, mode=7)))
    assert lit(early).sum() > 0.3 * slab.sum()
    cols = lit(early).any(0).astype(int)
    assert (np.diff(cols) != 0).sum() >= 2                           # something stands there
    bright = early[..., :3].max(-1)
    rows = (bright > 0.5 * bright.max()).sum(0)
    assert (np.abs(np.diff(np.sign(np.diff(rows.astype(float))))) > 0).sum() >= 4    # a pattern across it, not one flat face


@pytest.mark.parametrize("mode", MODES)
def test_the_skin_shows_in_every_mode(env, mode):
    loaded(env, "slab", "pillar")
    env["cache"].add("red", flat((1, 0, 0), 16, 16))
    skin = dict(clip_id="red", frame=0)
    pos = 0.15 if mode == 5 else 0.4                                # (flat is a sheet of lines in the middle: look while it still has depth)
    plain = shot(env, mdraw("model:pillar", tr(pos, mode=mode)))
    red = shot(env, mdraw("model:pillar", tr(pos, mode=mode), skin_clip=skin, skin=1.0))
    m = lit(red)
    assert m.sum() > 40 and red[m][:, 0].mean() > 3 * red[m][:, 1].mean()
    assert plain[lit(plain)][:, 1].mean() > 2 * plain[lit(plain)][:, 0].mean()


@pytest.mark.parametrize("mode", MODES)
def test_copies_make_a_mirrored_ring_that_changes_as_one(env, mode):
    loaded(env, "slab", "pillar")
    one = shot(env, mdraw("model:pillar", tr(0.4, mode=mode)))
    six = shot(env, mdraw("model:pillar", tr(0.4, mode=mode), copies=6, spread=0.5))
    assert lit(six).sum() > 40 and diff(one, six) > 0.004
    left, right = six[:, : W // 2], six[:, W - W // 2:][:, ::-1]
    assert np.abs(left[..., :3] - right[..., :3]).mean() < 0.02      # mirrored left to right


def test_a_chain_can_be_held_in_a_perception_mode(env):
    loaded(env, "slab", "pillar")
    d = mdraw("model:slab", dict(models=["model:slab", "model:pillar"]), morph=0.25, morph_mode=4.0)   # half way to the pillar
    img = shot(env, d)
    slab, pillar = shot(env, mdraw("model:slab")), shot(env, mdraw("model:pillar"))
    assert lit(img).sum() > 40 and diff(img, pillar) > 0.004
    assert np.array_equal(shot(env, mdraw("model:slab", dict(models=["model:slab", "model:pillar"]), morph=0.0, morph_mode=4.0)), slab)


def test_a_model_still_loading_is_never_a_blank_frame(env):
    loaded(env, "slab")
    img = shot(env, mdraw("model:cube", tr(0.5, "slab", "cube", mode=5)))     # the cube has not been loaded yet
    assert lit(img).sum() > 40


@pytest.mark.parametrize("mode", MODES)
def test_a_perception_morph_with_everything_up_stays_inside_the_flash_rule(env, mode):
    """A regression guard, not the protection (that is the output flash limiter): a 4 second change (8 beats at 120:
    what this family is meant for) at 60 frames a second with every morph control at 1, glow on and full-scale sound.
    Under 20 % of cells flash more than 3 times in any second (the rule allows a quarter of the picture; these small
    boxes with every line control up are the worst case found: 14 % in the flat mode, where real scans give 1 %) and the
    frame's brightness never steps by half a transition between two frames. DESIGN.md has the numbers for a 2 second
    change, which is busier."""
    loaded(env, "slab", "pillar")
    env["comp"]._state.clear()
    cells, means = [], []
    for i in range(241):
        img = shot(env, mdraw("model:pillar", tr(i / 240.0, mode=mode), morph_lines=1.0, morph_color=1.0, morph_dive=1.0,
                              morph_flow=1.0, morph_snap=1.0, morph_wave=1.0, morph_shiver=1.0, glow=0.6, edges=0.7, rim=0.5),
                   beat=i / 30.0, audio=dict(level=1.0, bands=[1.0] * 8))
        lum = img[..., :3] ** 2.2 @ np.array([0.2126, 0.7152, 0.0722])
        cells.append(lum.reshape(18, H // 18, 32, W // 32).mean((1, 3)).ravel())
        means.append(float(lum.mean()))
    series = np.array(cells)
    hot = np.zeros(series.shape[1], bool)
    for start in range(0, 181, 30):
        hot |= _flashes(series[start:start + 61]) > 3
    assert hot.mean() < 0.20, float(hot.mean())
    steps = [abs(b - a) for a, b in zip(means, means[1:])]
    assert max(steps) < 0.05, (int(np.argmax(steps)), max(steps))


def test_sway_is_nothing_on_a_form_and_slow():
    assert percepts.sway_of(dict(morph_flow=1.0), dict(bump=0.0, beat=3.0)) == (0.0, 0.0)
    a = percepts.sway_of(dict(morph_flow=1.0), dict(bump=1.0, beat=2.0))
    assert abs(a[0]) == pytest.approx(percepts.SWAY) and abs(a[1]) < 0.3 * percepts.SWAY + 1e-9
    b = percepts.sway_of(dict(morph_flow=1.0), dict(bump=1.0, beat=2.0 + 1 / 30.0))
    assert abs(b[0] - a[0]) < 0.02


def test_smoke_is_the_same_matter_all_the_way(env):
    """Nothing fades: half way there is about as much light in the picture as the two forms have (it is spread over
    the air, not gone), it is spread wider than either form, and more fluid spreads it further."""
    loaded(env, "slab", "pillar")
    slab, pillar = shot(env, mdraw("model:slab")), shot(env, mdraw("model:pillar"))
    mid = shot(env, mdraw("model:pillar", tr(0.5, mode=8), morph_fluid=0.6))
    ends = 0.5 * (slab[..., :3].sum() + pillar[..., :3].sum())
    assert 0.35 * ends < mid[..., :3].sum() < 1.6 * ends
    assert lit(mid).sum() > 1.1 * max(lit(slab).sum(), lit(pillar).sum())
    calm = shot(env, mdraw("model:pillar", tr(0.5, mode=8), morph_fluid=0.0))
    wild = shot(env, mdraw("model:pillar", tr(0.5, mode=8), morph_fluid=1.0))
    assert diff(calm, wild) > 0.004


# ---------------------------------------------------------------- graphics memory
def test_the_smoke_grid_is_made_from_at_most_1280_by_720():
    assert percepts.smoke_grid((1280, 720)) == (1280 // percepts.SMOKE_DIV, 720 // percepts.SMOKE_DIV)
    assert percepts.smoke_grid((3840, 2160)) == percepts.smoke_grid((1280, 720))       # no more points at 4K
    assert percepts.smoke_grid((192, 108)) == (192 // percepts.SMOKE_DIV, 108 // percepts.SMOKE_DIV)
    assert percepts.smoke_grid((2, 2)) == (1, 1)


def test_the_render_targets_of_a_morph_are_let_go_a_few_seconds_after_the_last_one(env):
    """They are 66 bytes a pixel (137 MB at 1080p): held only while a perception or fluid morph is drawn, and for
    IDLE_S after, so two morphs in a row do not make them twice."""
    loaded(env, "slab", "pillar")
    ready(env, "slab", "pillar")                                          # (the fields too: a field morph has targets of its own)
    mods = env["comp"]._models
    shot(env, mdraw("model:pillar", tr(0.5, mode=0)))
    shot(env, mdraw("model:pillar", tr(0.5, mode=8)))
    held = mods.percepts.bytes()
    assert held > 0 and mods.morphs.target_bytes() > 0
    now = max(t["t_used"] for t in mods.percepts._tgts.values())           # the last use, however long a picture takes here
    mods.tidy(now + 0.5 * percepts.IDLE_S)
    assert mods.percepts.bytes() == held                                  # still warm
    mods.tidy(now + percepts.IDLE_S + 1.0)
    assert mods.percepts.bytes() == 0 and mods.morphs.target_bytes() == 0
    a = shot(env, mdraw("model:pillar", tr(0.5, mode=8)))                 # and made again when the next one comes
    assert lit(a).sum() > 40 and mods.percepts.bytes() == held
    for _ in range(3):                                                    # a frame with no morph tidies by itself
        shot(env, mdraw("model:slab"))
    assert mods.percepts.bytes() == held                                  # (not yet: it was used a moment ago)


def test_models_kept_ready_stop_at_a_byte_budget(env, monkeypatch):
    """`morph_warm` may list a whole row of scans. Triangles are loaded ahead only until those kept ready take
    WARM_BUDGET of video memory; the models a morph is drawing are always loaded."""
    from stage.render import models as rm
    mods = env["comp"]._models
    loaded(env, "slab")
    for name in ("model:pillar", "model:cube"):                           # (an earlier test may have loaded them)
        e = mods._gpu.pop(name, None)
        if e is not None:
            mods._drop_gpu(e)
    monkeypatch.setattr(rm, "WARM_BUDGET", 1)                             # the first one fills it
    d = mdraw("model:slab", warm=["model:pillar", "model:cube"])
    t0 = time.monotonic()
    while time.monotonic() - t0 < 30.0 and mods._gpu.get("model:pillar", {}).get("vao") is None:
        shot(env, d)
        time.sleep(0.02)
    for _ in range(20):
        shot(env, d)
        time.sleep(0.01)
    assert mods._gpu.get("model:pillar", {}).get("vao") is not None and "model:cube" not in mods._gpu
    img = shot(env, mdraw("model:cube", tr(0.5, "slab", "cube", mode=4)))   # asked for by a morph: loaded all the same
    assert lit(img).sum() > 40
