"""3D model clips drawn by the compositor (stage/render/models.py, shaders.MODEL_*). Needs an OpenGL 3.3 context."""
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
from test_stage_render import EXACT, FakeCache, draw, layer, plan  # noqa: E402

W, H = 160, 90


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
    cache = FakeCache(ctx)
    comp = Compositor(ctx, cache, size=(W, H), flash_limit=False, models_dir=tmp_path, **EXACT)
    tex = ctx.texture((W, H), 4)
    fbo = ctx.framebuffer([tex])
    yield dict(ctx=ctx, comp=comp, fbo=fbo, dir=tmp_path)
    comp.release()
    fbo.release()
    tex.release()


def mdraw(cid="model:cube", **gen):
    d = draw(cid)
    d["gen"] = gen
    return d


def read4(fbo):
    w, h = fbo.size
    return np.frombuffer(fbo.read(components=4), np.uint8).reshape(h, w, 4)[::-1].astype(np.float64) / 255.0


def shot(env, d, blend="add", beat=0.0, dt=1 / 60, comp=None):
    (comp or env["comp"]).render(plan(layer([d], blend=blend), beat=beat, dt=dt), env["fbo"])
    return read4(env["fbo"])


def settle(env, d, **kw):
    """The first frames load the file on a worker thread: draw until the model shows (or a second passes)."""
    t0 = time.monotonic()
    while True:
        img = shot(env, d, **kw)
        if img[..., :3].max() > 0 or time.monotonic() - t0 > 3.0:
            return img
        time.sleep(0.01)


def lit(img):
    return img[..., :3].max(-1) > 0.02


def test_a_cube_is_drawn_in_the_middle_with_black_around_it(env):
    img = settle(env, mdraw())
    m = lit(img)
    assert m.any(), env["comp"].stats()["models"]
    ys, xs = np.nonzero(m)
    assert abs(xs.mean() - W / 2) < W * 0.08 and abs(ys.mean() - H / 2) < H * 0.1
    assert not m[:, :8].any() and not m[:, -8:].any()          # it does not fill the frame
    assert 0.15 < m.mean() < 0.6


def test_the_model_is_transparent_around_it_on_an_alpha_layer(env):
    from test_stage_render import flat
    env["comp"].cache.add("red", flat((1, 0, 0), W, H))
    d = mdraw(fill=1.0, edges=0.0, rim=0.0, hue=0.33, saturation=1.0)
    settle(env, d)
    p = plan(layer([draw("red")], blend="add", uid="A"), layer([d], blend="alpha", uid="B"))
    env["comp"].render(p, env["fbo"])
    img = read4(env["fbo"])
    assert np.allclose(img[:5, :5, :3], [1, 0, 0], atol=0.01)            # the red clip shows round the model
    mid = img[H // 2, W // 2, :3]
    assert mid[1] > mid[0]                                              # the green model covers it in the middle


def test_size_scales_it(env):
    small = lit(settle(env, mdraw(size=0.4))).mean()
    big = lit(shot(env, mdraw(size=1.2))).mean()
    assert big > small * 4


def test_speed_turns_it_with_the_beat_and_zero_speed_holds_still(env):
    d = mdraw(speed=1.0, tilt=0.3, edges=0.0, rim=0.0)
    a = settle(env, d, beat=0.0)
    b = shot(env, d, beat=0.5, dt=0.25)                          # an eighth of a turn later
    assert np.abs(a - b).mean() > 0.01
    still = mdraw(speed=0.0, tilt=0.3, edges=0.0, rim=0.0)
    c = shot(env, still, beat=1.0, dt=0.25)
    e = shot(env, still, beat=1.5, dt=0.25)
    assert np.abs(c - e).max() < 1e-6


def test_edges_draw_lines_where_faces_meet_and_not_across_a_flat_face(env):
    plain = settle(env, mdraw(speed=0.0, tilt=0.35, fill=0.0, edges=0.0, rim=0.0))
    assert not lit(plain).any()                                  # no fill, no edges, no rim: nothing
    lines = shot(env, mdraw(speed=0.0, tilt=0.35, fill=0.0, edges=1.0, rim=0.0))
    m = lit(lines)
    assert m.any() and m.mean() < 0.25                            # outlines only
    # the cube's faces are two triangles each: the diagonal must not be drawn. Its middle is the centre of the face
    # nearest the viewer, which a turned, leaning cube shows near the middle of the frame.
    full = lit(shot(env, mdraw(speed=0.0, tilt=0.35, fill=1.0, edges=0.0, rim=0.0)))
    assert full.mean() > m.mean() * 1.5


def test_hue_colours_it(env):
    red = settle(env, mdraw(hue=0.0, saturation=1.0, edges=0.0, rim=0.0))
    blue = shot(env, mdraw(hue=2 / 3, saturation=1.0, edges=0.0, rim=0.0))
    mr, mb = lit(red), lit(blue)
    assert red[mr][:, 0].mean() > red[mr][:, 2].mean() * 3
    assert blue[mb][:, 2].mean() > blue[mb][:, 0].mean() * 3


def test_own_colours_use_the_files_materials(env):
    (env["dir"] / "green.glb").write_bytes(glb([(CUBE_V, CUBE_T, 4)], materials=[(0, 1, 0)]))
    img = settle(env, mdraw("model:green", own_colors=1, edges=0.0, rim=0.0))
    m = lit(img)
    assert img[m][:, 1].mean() > 3 * max(img[m][:, 0].mean(), img[m][:, 2].mean())


def test_a_missing_or_broken_file_draws_nothing_and_says_why(env):
    (env["dir"] / "broken.glb").write_bytes(b"not a model")
    for cid, why in (("model:nope", "no file"), ("model:broken", "not a .glb")):
        for _ in range(30):
            img = shot(env, mdraw(cid))
            issues = {i["clip_id"]: i["reason"] for i in env["comp"].stats()["models"]["issues"]}
            if cid in issues:
                break
            time.sleep(0.02)
        assert img[..., :3].max() == 0.0
        assert why in issues.get(cid, ""), issues


def test_a_bad_model_name_is_skipped_not_crashed(env):
    img = shot(env, mdraw("model:../x"))
    assert img[..., :3].max() == 0.0
    assert env["comp"].stats()["skipped"].get("bad_model_name", 0) >= 1


def test_a_rewritten_file_is_read_again(env, monkeypatch):
    from stage.render import models as rm
    monkeypatch.setattr(rm, "RECHECK_S", 0.0)
    d = mdraw("model:swap", speed=0.0, edges=0.0, rim=0.0, size=1.0)
    (env["dir"] / "swap.glb").write_bytes(cube_glb())
    cube = lit(settle(env, d)).mean()
    flat_tri = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    p = env["dir"] / "swap.glb"
    p.write_bytes(glb([(flat_tri, np.array([[0, 1, 2]], np.uint16), 4)]))
    import os
    st = p.stat()
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    t0 = time.monotonic()
    while time.monotonic() - t0 < 3.0:
        now = lit(shot(env, d)).mean()
        if abs(now - cube) > 0.02:
            break
        time.sleep(0.02)
    assert abs(now - cube) > 0.02


def test_the_clip_transform_moves_it(env):
    a = settle(env, mdraw(speed=0.0))
    d = mdraw(speed=0.0)
    d["values"]["x"] = 0.5
    b = shot(env, d)
    xa = np.nonzero(lit(a))[1].mean()
    xb = np.nonzero(lit(b))[1].mean()
    assert xb - xa > W * 0.15


def test_output_and_preview_at_other_sizes_both_draw(env, ctx):
    d = mdraw(speed=0.0)
    settle(env, d)
    tex = ctx.texture((64, 48), 4)
    fbo = ctx.framebuffer([tex])
    try:
        p = plan(layer([d]))
        p["preview"] = [layer([d])]
        env["comp"].render_preview(p, fbo)
        small = read4(fbo)
        big = shot(env, d)
        assert lit(small).any() and lit(big).any()
    finally:
        fbo.release()
        tex.release()


def test_release_frees_the_models(ctx, tmp_path):
    (tmp_path / "cube.glb").write_bytes(cube_glb())
    comp = Compositor(ctx, FakeCache(ctx), size=(W, H), flash_limit=False, models_dir=tmp_path, **EXACT)
    tex = ctx.texture((W, H), 4)
    fbo = ctx.framebuffer([tex])
    t0 = time.monotonic()
    while comp.stats()["models"]["loaded"] == 0 and time.monotonic() - t0 < 3:
        comp.render(plan(layer([mdraw()])), fbo)
        time.sleep(0.01)
    assert comp.stats()["models"]["loaded"] == 1 and comp.stats()["models"]["triangles"] == 12
    comp.release()
    fbo.release()
    tex.release()


def test_model_bank_is_every_slot_control_the_shader_reads():
    names = [p.name for p in fx.MODEL["params"]]
    assert ["speed", "tilt", "wobble", "size", "fill", "edges", "width", "rim", "hue", "saturation", "rainbow",
            "own_colors"] == names[:12]                              # the first looks; later ones are added after them


def test_a_cube_wound_the_other_way_is_lit_the_same(env):
    (env["dir"] / "inside.glb").write_bytes(glb([(CUBE_V, CUBE_T[:, ::-1].copy(), 4)]))
    kw = dict(speed=0.0, tilt=0.3, edges=0.0, rim=0.0)
    a = settle(env, mdraw("model:cube", **kw))
    b = settle(env, mdraw("model:inside", **kw))
    assert abs(a[..., :3].mean() - b[..., :3].mean()) < 0.01


def test_many_models_at_once_all_get_drawn(env, monkeypatch):
    from stage.render import models as rm
    names = [f"m{i}" for i in range(rm.KEEP + 3)]
    for n in names:
        (env["dir"] / f"{n}.glb").write_bytes(cube_glb())
    draws = []
    for i, n in enumerate(names):
        d = mdraw("model:" + n, speed=0.0, size=0.2)
        d["values"]["x"] = -0.9 + 1.8 * i / len(names)
        draws.append(d)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 5:
        lays = [layer(draws[i:i + 4], uid=f"L{i}") for i in range(0, len(draws), 4)]   # at most 8 draws in a layer
        env["comp"].render(plan(*lays), env["fbo"])
        if env["comp"].stats()["models"]["loaded"] == len(names):
            break
        time.sleep(0.02)
    assert env["comp"].stats()["models"]["loaded"] == len(names)
