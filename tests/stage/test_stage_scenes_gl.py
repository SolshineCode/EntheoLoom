"""3D scenes on the GPU: several models drawn into the one model picture with a shared depth buffer, each at the place
the plan gives (stage/render/models.py `Models.draw` with `scene`). Needs an OpenGL 3.3 context."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

moderngl = pytest.importorskip("moderngl")

from stage.render import Compositor  # noqa: E402
from stage.render import models as _models  # noqa: E402
from test_stage_meshes import cube_glb  # noqa: E402
from test_stage_models_gl import mdraw, read4  # noqa: E402
from test_stage_render import EXACT, FakeCache, layer, plan  # noqa: E402

W, H = 160, 90
PLAIN = dict(speed=0.0, tilt=0.3, edges=0.0, rim=0.0, fill=1.0, own_colors=1)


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
    (tmp_path / "cube.glb").write_bytes(cube_glb())
    (tmp_path / "red.glb").write_bytes(cube_glb(materials=[(1.0, 0.0, 0.0)]))
    (tmp_path / "blue.glb").write_bytes(cube_glb(materials=[(0.0, 0.0, 1.0)]))
    comp = Compositor(ctx, FakeCache(ctx), size=(W, H), flash_limit=False, models_dir=tmp_path, **EXACT)
    tex = ctx.texture((W, H), 4)
    fbo = ctx.framebuffer([tex])
    yield dict(ctx=ctx, comp=comp, fbo=fbo, dir=tmp_path)
    comp.release()
    fbo.release()
    tex.release()


def shot(env, d, beat=0.0):
    env["comp"].render(plan(layer([d], blend="add"), beat=beat), env["fbo"])
    return read4(env["fbo"])


def settle(env, d, need=None):
    """Draw until the models the draw names are loaded (or 3 s), then once more."""
    sc = d.get("scene") if isinstance(d.get("scene"), dict) else {}
    ms = sc.get("models")
    names = set(ms if isinstance(ms, list) and ms and all(isinstance(m, str) for m in ms) else [d["clip_id"]])
    need = len(names) if need is None else need
    t0 = time.monotonic()
    while True:
        shot(env, d)
        if env["comp"].stats()["models"]["loaded"] >= need or time.monotonic() - t0 > 3.0:
            return shot(env, d)
        time.sleep(0.01)


def scene(models, at, cid=None, **gen):
    d = mdraw(cid or models[0], **dict(PLAIN, **gen))
    d["scene"] = dict(models=list(models), at=[list(p) for p in at])
    return d


def red(img):
    return (img[..., 0] > 0.1) & (img[..., 0] > 2 * img[..., 2])


def blue(img):
    return (img[..., 2] > 0.1) & (img[..., 2] > 2 * img[..., 0])


def test_a_scene_of_one_at_the_middle_draws_exactly_the_plain_model(env):
    plain = settle(env, mdraw("model:cube", **dict(PLAIN, size=0.7)))
    one = settle(env, scene(["model:cube"], [(0, 0, 0, 0.7)]))
    assert np.array_equal(plain, one)


def test_the_members_share_depth_the_nearer_one_hides_the_farther(env):
    m = ["model:red", "model:blue"]
    a = settle(env, scene(m, [(0, 0, -0.4, 0.8), (0, 0, 0.4, 0.3)]))
    b = settle(env, scene(m, [(0, 0, 0.4, 0.8), (0, 0, -0.4, 0.3)]))
    cy, cx = H // 2, W // 2
    assert blue(a)[cy, cx] and red(b)[cy, cx]                   # the small blue cube in front, then hidden behind the red


def test_two_members_in_the_same_place_cut_through_each_other(env):
    img = settle(env, scene(["model:red", "model:blue"], [(0, 0, 0, 0.6), (0, 0, 0, 0.6)]))
    n = lit = (img[..., :3].max(-1) > 0.02).sum()
    assert red(img).sum() > 0.1 * n and blue(img).sum() > 0.1 * n, (red(img).sum(), blue(img).sum(), lit)


def test_x_reaches_the_sides_of_the_frame(env):
    from stage import scene_physics as sp
    r = 0.25
    img = settle(env, scene(["model:red", "model:blue"], [(-(sp.ASPECT - r), 0, 0, r), (sp.ASPECT - r, 0, 0, r)]))
    cols = np.nonzero(img[..., :3].max(-1).max(0) > 0.02)[0]
    assert cols.min() < 0.12 * W and cols.max() > 0.88 * W
    assert red(img)[:, : W // 2].sum() > 0 and blue(img)[:, W // 2:].sum() > 0


def test_a_member_that_is_missing_is_left_out_and_listed_and_the_others_draw(env):
    img = settle(env, scene(["model:red", "model:gone", "model:blue"], [(-1, 0, 0, 0.4), (0, 0, 0, 0.4), (1, 0, 0, 0.4)]),
                 need=2)
    assert red(img).sum() > 0 and blue(img).sum() > 0
    assert any(i["clip_id"] == "model:gone" for i in env["comp"].stats()["models"]["issues"])


def test_members_past_the_triangle_budget_are_left_out_with_a_note(env, monkeypatch):
    monkeypatch.setattr(_models, "SCENE_TRIANGLES", 20)            # a cube is 12: only the first fits
    img = settle(env, scene(["model:red", "model:blue"], [(-1, 0, 0, 0.4), (1, 0, 0, 0.4)]))
    assert red(img).sum() > 0 and blue(img).sum() == 0
    assert any("scene" in i["reason"] and "model:blue" in i["reason"] for i in env["comp"].stats()["models"]["issues"])


def test_xray_shows_every_member(env):
    img = settle(env, scene(["model:cube", "model:cube"], [(-1, 0, 0, 0.4), (1, 0, 0, 0.4)], fill=0.0, xray=1.0))
    lit = img[..., :3].max(-1) > 0.05
    assert lit[:, : W // 2].sum() > 20 and lit[:, W // 2:].sum() > 20


def test_copies_and_fly_do_nothing_in_a_scene(env):
    base = settle(env, scene(["model:cube", "model:cube"], [(-1, 0, 0, 0.4), (1, 0, 0, 0.4)]))
    for g in (dict(copies=4, spread=1.0), dict(fly=1)):
        assert np.array_equal(base, settle(env, scene(["model:cube", "model:cube"], [(-1, 0, 0, 0.4), (1, 0, 0, 0.4)], **g))), g


def test_a_malformed_scene_draws_the_plain_model(env):
    plain = settle(env, mdraw("model:cube", **PLAIN))
    for bad in (dict(models="x", at=[]), dict(models=["model:cube"], at="x"), dict(models=["model:cube"], at=[[0, 0]]),
                dict(models=["model:cube"], at=[[float("nan"), 0, 0, 0.4]]), dict(models=[], at=[]), "x"):
        d = mdraw("model:cube", **PLAIN)
        d["scene"] = bad
        assert np.array_equal(plain, settle(env, d)), bad


def test_no_new_gl_objects_after_the_first_frames(env):
    d = scene(["model:red", "model:blue", "model:cube"], [(-1, 0, 0, 0.4), (0, 0, 0, 0.4), (1, 0, 0, 0.4)], xray=0.5, glow=0.5)
    settle(env, d)
    for i in range(3):
        shot(env, d, beat=0.1 * i)
    n0 = env["comp"].stats()["gl_objects_created"]
    for i in range(20):
        assert np.isfinite(shot(env, d, beat=0.1 * i)).all()
    assert env["comp"].stats()["gl_objects_created"] == n0


# ---------------------------------------------------------------- the crossing glow (scene_glow, off by default)
def test_scene_glow_is_appended_last_and_off_by_default():
    from stage import effects as fx
    from stage import assistant as a
    names = [p.name for p in fx.MODEL["params"]]
    assert names[names.index("scene_drift") + 1] == "scene_glow"
    p = {q.name: q for q in fx.MODEL["params"]}["scene_glow"]
    assert (p.lo, p.hi, p.default) == (0, 1, 0)
    assert a.meaning("scene_glow", "model") and "scene_glow" in a.build_manual()


def test_where_two_members_cross_a_line_of_light_shows_and_only_there(env):
    m, at = ["model:red", "model:blue"], [(0, 0, 0, 0.6), (0.35, 0.05, 0.1, 0.6)]
    off = settle(env, scene(m, at))
    on = settle(env, scene(m, at, scene_glow=1.0))
    more = (on[..., :3] - off[..., :3]).max(-1) > 0.05
    lit = off[..., :3].max(-1) > 0.02
    assert more.sum() > 10                                      # light where they cross
    assert more.sum() < 0.35 * lit.sum()                        # a line, not the whole of them


def test_members_that_do_not_touch_get_no_glow(env):
    m, at = ["model:red", "model:blue"], [(-1, 0, 0, 0.4), (1, 0, 0, 0.4)]
    off = settle(env, scene(m, at))
    on = settle(env, scene(m, at, scene_glow=1.0))
    assert np.abs(on - off).max() <= 1.5 / 255


def test_the_glow_fades_in_as_they_meet_with_no_flash(env):
    m = ["model:red", "model:blue"]
    settle(env, scene(m, [(-1.2, 0, 0, 0.5), (1.2, 0, 0, 0.5)], scene_glow=1.0))
    means = []
    for i in range(41):                                        # the blue one slides through the red one
        x = 1.2 - 2.4 * i / 40
        means.append(shot(env, scene(m, [(-0.0, 0, 0, 0.5), (x, 0, 0, 0.5)], scene_glow=1.0), beat=0.05 * i)[..., :3].mean())
    assert max(abs(a - b) for a, b in zip(means, means[1:])) < 0.03


def test_the_glow_makes_no_new_gl_objects_after_the_first_frames(env):
    d = scene(["model:red", "model:blue", "model:cube", "model:red"], [(-1, 0, 0, 0.5), (-0.5, 0, 0, 0.5), (0.2, 0, 0, 0.5),
                                                                         (0.8, 0, 0, 0.5)], scene_glow=0.8, xray=0.3)
    settle(env, d)
    for i in range(3):
        shot(env, d, beat=0.1 * i)
    n0 = env["comp"].stats()["gl_objects_created"]
    for i in range(10):
        assert np.isfinite(shot(env, d, beat=0.1 * i)).all()
    assert env["comp"].stats()["gl_objects_created"] == n0


# ---------------------------------------------------------------- scene_phase: members dissolve in turn (no blending)
def test_a_fifth_number_of_zero_is_the_same_as_four(env):
    four = settle(env, scene(["model:red", "model:blue"], [(-1, 0, 0, 0.5), (1, 0, 0, 0.5)]))
    five = settle(env, scene(["model:red", "model:blue"], [(-1, 0, 0, 0.5, 0.0), (1, 0, 0, 0.5, 0.0)]))
    assert np.array_equal(four, five)


def test_a_member_faded_all_the_way_is_gone_and_half_way_is_cut_into(env):
    m = ["model:red", "model:blue"]
    whole = settle(env, scene(m, [(-1, 0, 0, 0.5, 0.0), (1, 0, 0, 0.5, 0.0)]))
    half = settle(env, scene(m, [(-1, 0, 0, 0.5, 0.0), (1, 0, 0, 0.5, 0.5)]))
    gone = settle(env, scene(m, [(-1, 0, 0, 0.5, 0.0), (1, 0, 0, 0.5, 1.0)]))
    assert blue(gone).sum() == 0 and red(gone).sum() == red(whole).sum()        # the other member is untouched
    assert 0.1 * blue(whole).sum() < blue(half).sum() < 0.9 * blue(whole).sum()


def test_through_a_dissolved_member_the_one_behind_shows(env):
    m = ["model:red", "model:blue"]
    behind = settle(env, scene(m, [(0, 0, -0.4, 0.8, 0.0), (0, 0, 0.4, 0.8, 1.0)]))   # blue in front, but gone
    assert red(behind).sum() > 0 and blue(behind).sum() == 0


def test_after_a_dissolving_scene_a_plain_model_is_whole_again(env):
    plain = settle(env, mdraw("model:cube", **dict(PLAIN, size=0.7)))
    settle(env, scene(["model:cube", "model:cube"], [(-1, 0, 0, 0.4, 0.7), (1, 0, 0, 0.4, 0.7)], xray=0.5, scene_glow=0.5))
    assert np.array_equal(plain, settle(env, mdraw("model:cube", **dict(PLAIN, size=0.7))))


def test_scene_phase_is_appended_after_scene_glow_and_off_by_default():
    from stage import effects as fx
    names = [p.name for p in fx.MODEL["params"]]
    assert names[names.index("scene_glow") + 1] == "scene_phase"
    p = {q.name: q for q in fx.MODEL["params"]}["scene_phase"]
    assert (p.lo, p.hi, p.default) == (0, 1, 0)
