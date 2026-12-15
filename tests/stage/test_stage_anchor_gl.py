"""Anchor-aligned morphs drawn by the compositor (stage/anchors.py, stage/render/models.py). Needs OpenGL 3.3."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

moderngl = pytest.importorskip("moderngl")

from stage import anchors as an  # noqa: E402
from stage.render import Compositor  # noqa: E402
from test_stage_morph_gl import H, W, ctx, lit, mdraw, read4, shape, shot  # noqa: E402,F401
from test_stage_render import EXACT, FakeCache  # noqa: E402

WIDE = dict(a=[-0.8, 0.0, 0.2], b=[0.8, 0.0, 0.2], c=[0.0, -0.2, 0.2])
TALL = dict(a=[0.0, -0.8, 0.2], b=[0.0, 0.8, 0.2], c=[0.2, 0.0, 0.2])       # the same bar a quarter turn round: the same places on it


@pytest.fixture()
def env(ctx, tmp_path):  # noqa: F811
    (tmp_path / "wide.glb").write_bytes(shape((2.0, 0.5, 0.5)))
    (tmp_path / "tall.glb").write_bytes(shape((0.5, 2.0, 0.5)))
    an.save(tmp_path, "wide", WIDE)
    an.save(tmp_path, "tall", TALL)
    cache = FakeCache(ctx)
    comp = Compositor(ctx, cache, size=(W, H), flash_limit=False, models_dir=tmp_path, **EXACT)
    comp._models.morphs.res = 96                                       # the real size: the ends are compared closely
    tex = ctx.texture((W, H), 4)
    fbo = ctx.framebuffer([tex])
    yield dict(ctx=ctx, comp=comp, fbo=fbo, dir=tmp_path, cache=cache)
    comp.release()
    fbo.release()
    tex.release()


def ready(env):
    models = env["comp"]._models
    d = mdraw("model:wide", warm=["model:wide", "model:tall"])
    t0 = time.monotonic()
    while time.monotonic() - t0 < 30.0:
        shot(env, d)
        got = [models.anchors("model:wide"), models.anchors("model:tall")]
        if all(g is not None for g in got) and all(models.morphs._fields.get(m, {}).get("dist") is not None
                                                   for m in ("model:wide", "model:tall")) \
                and models._entry("model:tall") is not None:
            return
        time.sleep(0.02)
    raise AssertionError("not ready")


def tr(pos, mode=None):
    return dict(models=["model:wide", "model:tall"], pos=pos, mode=mode, back=dict(clip_id="model:wide"))


def area(img):
    return int(lit(img).sum())


def test_an_aligned_change_keeps_the_form_whole_and_ends_on_the_plain_models(env):
    ready(env)
    on, off = {}, {}
    for p in (0.0, 0.5, 1.0):                                         # (each place twice: the first draw after a jump still settles)
        for _ in range(2):
            on[p] = shot(env, mdraw("model:tall", tr(p)))
        for _ in range(2):
            off[p] = shot(env, mdraw("model:tall", tr(p), morph_anchor=0.0))
    for p in (0.0, 1.0):
        # the ends are the models in their own pose, anchors or not: the same outline, the same faces (only the box's sharp
        # edges are lit a little differently: there the surface's direction is estimated from a turned field)
        d = np.abs(on[p] - off[p])[..., :3].max(-1)
        assert (lit(on[p]) != lit(off[p])).sum() <= 4 and (d > 0.1).sum() < 0.15 * area(on[p]) and d.mean() < 0.004, p
        assert d[H // 2 - 3:H // 2 + 3, W // 2 - 3:W // 2 + 3].max() < 0.02
    assert np.abs(on[0.5] - off[0.5]).mean() > 0.01                   # the middle is not
    # the two bars are the same form a quarter turn apart: lined up they are ONE bar all the way (turning), not a cross melting
    assert abs(area(on[0.5]) - area(on[0.0])) < 0.2 * area(on[0.0])
    assert abs(area(off[0.5]) - area(off[0.0])) > abs(area(on[0.5]) - area(on[0.0]))
    ys, xs = np.nonzero(lit(on[0.5]))
    assert abs(np.corrcoef(xs, ys)[0, 1]) > 0.6                       # half way it lies slanted: the pair glides from one pose to the other


@pytest.mark.parametrize("mode", [4, 6, 8, 9])
def test_the_perception_and_fluid_styles_take_the_alignment_too(env, mode):
    ready(env)
    on = shot(env, mdraw("model:tall", tr(0.5, mode=mode)))
    off = shot(env, mdraw("model:tall", tr(0.5, mode=mode), morph_anchor=0.0))
    assert area(on) > 50 and np.abs(on - off).mean() > 0.004, mode


def test_anchors_on_one_model_only_or_with_other_names_change_nothing(env):
    ready(env)
    base = shot(env, mdraw("model:tall", tr(0.5), morph_anchor=0.0))
    an.save(env["dir"], "tall", dict(eye_l=TALL["a"], eye_r=TALL["b"], mouth=TALL["c"]))     # other names than wide's
    models = env["comp"]._models
    t0 = time.monotonic()
    while models.anchors("model:tall")["names"] != an.FACE:
        assert time.monotonic() - t0 < 10.0
        models._anch["tall"]["t_check"] = -1e9                        # (look at the file now, not in two seconds)
        time.sleep(0.02)
    assert np.abs(shot(env, mdraw("model:tall", tr(0.5))) - base).max() < 0.02
    an.save(env["dir"], "tall", None)
    t0 = time.monotonic()
    while models.anchors("model:tall") is not None:
        assert time.monotonic() - t0 < 10.0
        models._anch["tall"]["t_check"] = -1e9
        time.sleep(0.02)
    assert np.abs(shot(env, mdraw("model:tall", tr(0.5))) - base).max() < 0.02


def test_a_form_the_alignment_moves_far_and_makes_large_is_not_cut_off(env, monkeypatch):
    """Anchors in a corner of a small model against anchors across a wide one: the largest scale and a long move. The
    marched ball must hold all of it (the first build capped the ball at 2.5 times and cut such a form silently)."""
    from stage.render import morphs
    (env["dir"] / "far.glb").write_bytes(shape((1.0, 1.0, 1.0)))
    an.save(env["dir"], "far", dict(a=[0.40, 0.52, 0.5], b=[0.56, 0.52, 0.5], c=[0.48, 0.44, 0.5]))
    models = env["comp"]._models
    d = mdraw("model:wide", warm=["model:wide", "model:far"])
    t0 = time.monotonic()
    while time.monotonic() - t0 < 30.0:
        shot(env, d)
        if models.anchors("model:far") is not None and models.anchors("model:wide") is not None and models._entry("model:far") is not None and \
                all(models.morphs._fields.get(m, {}).get("dist") is not None for m in ("model:wide", "model:far")):
            break
        time.sleep(0.02)
    else:
        raise AssertionError("not ready")
    al = an.align(models.anchors("model:far")["points"], models.anchors("model:wide")["points"])
    assert al["s"] == an.SCALE_RANGE[1] and np.linalg.norm(al["t"]) > 2.0          # the case: as large as allowed, moved far
    go = dict(models=["model:wide", "model:far"], pos=0.9, mode=None, back=dict(clip_id="model:wide"))

    def draw():
        for _ in range(2):
            img = shot(env, mdraw("model:far", go))
        return img
    now = draw()
    monkeypatch.setattr(morphs, "REACH_MAX", 1000.0)                  # a ball with no cap at all: the same picture
    free = draw()
    assert np.abs(now - free).max() < 0.02
    monkeypatch.setattr(morphs, "REACH_MAX", 2.5)                     # the first build's cap: part of the form is gone
    cut = draw()
    assert area(now) - area(cut) >= 10 and (lit(cut) & ~lit(now)).sum() == 0      # (a corner of it: pixels that were lit are dark)
