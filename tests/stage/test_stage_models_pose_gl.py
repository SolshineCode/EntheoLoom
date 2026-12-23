"""The model camera standing at the projector (Models.draw(pose=), the compositor's gen_model, the mapping output):
a point of the model must light the projector pixel the calibrated matrix says. This file is gate G2 of
docs/plans/2026-12-14-mapping-onto-3d-objects.md: it settles the signs and the row order of models.pose_view, so
when it fails the formulas change, never these tests. Needs an OpenGL 3.3 context."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

moderngl = pytest.importorskip("moderngl")

from stage import meshes  # noqa: E402
from stage.mapping import outputs as O  # noqa: E402
from stage.mapping.output_pass import MappingOutput  # noqa: E402
from stage.render import Compositor  # noqa: E402
from stage.render import models as M  # noqa: E402
from test_stage_meshes import cube_glb, glb  # noqa: E402
from test_stage_pose import K_TRUE, project, projector  # noqa: E402
from test_stage_render import EXACT, FakeCache, draw, flat, iris, layer, plan, read  # noqa: E402

CAL = (1280, 800)                                   # the size the pose was calibrated at
DIRECTION = np.array([0.62, 0.48, 0.66]) / np.linalg.norm([0.62, 0.48, 0.66])
SPOTS = [(0.0, 0.0, 0.0), (0.8, 0.7, 0.6), (-0.8, 0.7, -0.6), (0.8, -0.7, -0.6), (-0.8, -0.7, 0.6),
         (-0.75, 0.2, 0.7), (0.7, -0.1, -0.8), (0.1, 0.8, -0.3), (-0.2, -0.8, 0.2)]
PLAIN = dict(fill=1.0, edges=0.0, rim=0.0, speed=0.0, tilt=0.0, wobble=0.0, inset=0.0)      # drawn right up to the outline: these test the camera


def dots_glb(side=0.11):
    """A model of small triangles facing the projector, one at each of SPOTS."""
    a = np.cross(DIRECTION, [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(DIRECTION, a)
    pos = []
    for s in SPOTS:
        c = np.array(s)
        for ang in (90.0, 210.0, 330.0):
            t = np.radians(ang)
            pos.append(c + side / np.sqrt(3.0) * (np.cos(t) * a + np.sin(t) * b))
    tris = np.arange(len(pos), dtype=np.uint16).reshape(-1, 3)
    return glb([(np.array(pos, np.float32), tris, 4)])


def the_pose(dist=4.0, centre=(600.0, 420.0)):
    p, _, _ = projector(DIRECTION, dist, centre)
    return dict(p=p.ravel().tolist(), size=list(CAL), rev=1), p


@pytest.fixture(scope="module")
def ctx():
    try:
        c = moderngl.create_standalone_context(require=330)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"no OpenGL 3.3 context: {e}")
    yield c
    c.release()


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    d = tmp_path_factory.mktemp("models")
    (d / "dots.glb").write_bytes(dots_glb())
    (d / "cube.glb").write_bytes(cube_glb())
    return d


@pytest.fixture(scope="module")
def spots(folder):
    """Where each triangle's corners are in the model's own (normalised) space: n x 3 x 3."""
    m = meshes.load_glb(folder / "dots.glb")
    return np.asarray(m.positions, np.float64).reshape(-1, 3, 3)


def expected(p, spots, size):
    """The middle of each projected triangle, in pixels of a target of `size` (origin top left, y down)."""
    px = project(p, spots.reshape(-1, 3)).reshape(-1, 3, 2).mean(1)
    return px * [size[0] / CAL[0], size[1] / CAL[1]]


def centroids(mask, want, reach):
    """For each wanted place: the middle of the lit pixels within `reach` of it (None: none lit), and how many."""
    ys, xs = np.nonzero(mask)
    out = []
    for ex, ey in want:
        near = (np.abs(xs + 0.5 - ex) <= reach) & (np.abs(ys + 0.5 - ey) <= reach)
        out.append(((xs[near] + 0.5).mean(), (ys[near] + 0.5).mean(), int(near.sum())) if near.any() else None)
    return out


def assert_lands(mask, want, tol=0.5, reach=None):
    size = mask.shape[1], mask.shape[0]
    reach = reach or 22.0 * size[0] / CAL[0] + 2.0     # a dot is up to 30 px across at 1280
    inside = [(x, y) for x, y in want if reach < x < size[0] - reach and reach < y < size[1] - reach]
    assert len(inside) >= 7, "the test's projector must see most of the dots"
    got = centroids(mask, inside, reach)
    assert all(g is not None for g in got), "a dot is not where the pose puts it (nothing lit there)"
    err = [float(np.hypot(g[0] - x, g[1] - y)) for g, (x, y) in zip(got, inside)]
    assert max(err) <= tol, (err, got, inside)
    assert mask.sum() == sum(g[2] for g in got) or len(inside) < len(want), "light away from every dot"
    quads = {(x > size[0] / 2, y > size[1] / 2) for x, y in inside}
    assert len(quads) == 4, "a dot in every quarter of the picture, so a flipped axis cannot pass"
    return max(err)


# ---------------------------------------------------------------- Models.draw

class Counter(dict):
    def __missing__(self, k):
        return 0


def ready(models, cid, vals, size, **kw):
    t0 = time.monotonic()
    while True:
        pics = models.draw(cid, vals, 0.0, 0.0, size, **kw)
        if pics is not None or time.monotonic() - t0 > 5.0:
            return pics
        time.sleep(0.01)


def geo_mask(pics, size):
    g = np.frombuffer(pics.geo.read(), np.float16).reshape(size[1], size[0], 4)[::-1]
    return g[..., 3] > 0


@pytest.fixture()
def models(ctx, folder):
    m = M.Models(ctx, Counter(), folder)
    yield m
    m.release()


@pytest.mark.parametrize("size", [(1280, 800), (640, 400), (1280, 720)])
def test_a_point_of_the_model_lights_its_projector_pixel(models, spots, size):
    pose, p = the_pose()
    pics = ready(models, "model:dots", dict(PLAIN, size=1.0), size, pose=pose)
    assert pics is not None and pics.pose is not None, models.stats()
    worst = assert_lands(geo_mask(pics, size), expected(p, spots, size))
    print("G2 Models.draw", size, "worst centroid error %.3f px" % worst)


def test_another_projector_lands_as_well(models, spots):
    """Off to the other side, further away, the principal point elsewhere: nothing in the path assumes the first."""
    k = np.array([[1500.0, 0.0, 500.0], [0.0, 1500.0, 300.0], [0.0, 0.0, 1.0]])
    p, _, _ = projector((-0.5, 0.3, 0.8), 6.5, (660.0, 380.0), k)
    pose = dict(p=p.ravel().tolist(), size=list(CAL))
    pics = ready(models, "model:dots", dict(PLAIN), CAL, pose=pose)
    got = centroids(geo_mask(pics, CAL), expected(p, spots, CAL), 16.0)
    err = [np.hypot(g[0] - x, g[1] - y) for g, (x, y) in zip(got, expected(p, spots, CAL)) if g is not None]
    assert len(err) >= 7 and max(err) <= 0.6, err    # these triangles are seen at a slant: slivers, a little coarser


def test_the_camera_controls_do_nothing_with_a_pose(models, spots):
    pose, p = the_pose()
    vals = dict(PLAIN, size=0.4, turn=0.3, tilt=0.5, roll=0.2, close=0.6, aim_x=0.3, aim_y=-0.2, graze=0.4, orbit=0.3,
                glide=0.5, spread=0.7)
    pics = ready(models, "model:dots", vals, CAL, pose=pose, cruise=0.3)
    assert_lands(geo_mask(pics, CAL), expected(p, spots, CAL))
    pics = models.draw("model:dots", vals, 1.3, 0.2, CAL, pose=pose)          # the spin and the wobble as well
    assert_lands(geo_mask(pics, CAL), expected(p, spots, CAL))


def test_without_a_pose_the_picture_is_what_it_always_was(models):
    vals = dict(PLAIN, size=0.8, tilt=0.3, edges=1.0)
    a = ready(models, "model:cube", vals, (320, 200))
    ref = a.surf.read(), a.geo.read()
    assert a.pose is None
    for bad in (None, {}, dict(p=[1.0] * 5, size=[1280, 800]), dict(p=[float("nan")] * 12, size=[1280, 800]), "x"):
        b = models.draw("model:cube", vals, 0.0, 0.0, (320, 200), pose=bad)
        assert b.pose is None and (b.surf.read(), b.geo.read()) == ref


def test_a_pose_that_cannot_be_drawn_falls_back_with_a_note(models):
    inside, _, _ = projector(DIRECTION, 0.3)                                    # the projector inside the model
    vals = dict(PLAIN)
    a = ready(models, "model:cube", vals, (320, 200))
    ref = a.geo.read()
    b = models.draw("model:cube", vals, 0.0, 0.0, (320, 200), pose=dict(p=inside.ravel().tolist(), size=[1280, 800]),
                    cell=("out", "L"))
    assert b.pose is None and b.geo.read() == ref
    assert any("projector" in i["reason"] for i in models.stats()["issues"])
    models.draw("model:cube", vals, 0.0, 0.0, (320, 200), cell=("out", "L"))
    assert not any("projector" in i["reason"] for i in models.stats()["issues"])


def test_fly_and_scene_ignore_the_pose_and_say_so(models):
    pose, _ = the_pose()
    vals = dict(PLAIN, fly=1.0)
    a = ready(models, "model:cube", vals, (320, 200), cell=("out", "L"))
    ref = a.geo.read()
    b = models.draw("model:cube", vals, 0.0, 0.0, (320, 200), pose=pose, cell=("out", "L"))
    assert b.pose is None and b.geo.read() == ref
    assert any("projector" in i["reason"] and "fly" in i["reason"] for i in models.stats()["issues"])
    scene = dict(models=["model:cube", "model:dots"], at=[[-0.5, 0, 0, 0.5], [0.5, 0, 0, 0.5]])
    ready(models, "model:dots", dict(PLAIN), (320, 200))
    a = models.draw("model:cube", dict(PLAIN), 0.0, 0.0, (320, 200), scene=scene, cell=("out", "S"))
    ref = a.geo.read()
    b = models.draw("model:cube", dict(PLAIN), 0.0, 0.0, (320, 200), scene=scene, pose=pose, cell=("out", "S"))
    assert b.pose is None and b.geo.read() == ref
    assert any("projector" in i["reason"] and "scene" in i["reason"] for i in models.stats()["issues"])


def test_copies_draw_and_the_first_stays_on_the_object(models, spots):
    pose, p = the_pose()
    one = geo_mask(ready(models, "model:dots", dict(PLAIN), CAL, pose=pose), CAL)
    three = geo_mask(models.draw("model:dots", dict(PLAIN, copies=3, spread=0.8), 0.0, 0.0, CAL, pose=pose), CAL)
    assert three.sum() > one.sum() * 1.2                       # the other copies are somewhere in the picture
    assert (three & one).sum() >= one.sum() * 0.97             # and the first is where the single model was


# ---------------------------------------------------------------- through the compositor

def comp_env(ctx, folder, size):
    cache = FakeCache(ctx)
    cache.add("green", flat((0, 1, 0), 64, 36))
    half = np.zeros((36, 64, 4), np.uint8)
    half[..., 3] = 255
    half[:, :32, 0] = 255
    half[:, 32:, 2] = 255
    cache.add("halves", half)
    comp = Compositor(ctx, cache, size=size, flash_limit=False, models_dir=folder, **EXACT)
    tex = ctx.texture(size, 4)
    return comp, ctx.framebuffer([tex]), tex


@pytest.fixture()
def big(ctx, folder):
    comp, fbo, tex = comp_env(ctx, folder, CAL)
    yield dict(comp=comp, fbo=fbo)
    comp.release()
    fbo.release()
    tex.release()


def mdraw(cid="model:dots", pose=None, reveal=None, wrap=None, values=None, **gen):
    d = draw(cid, reveal=reveal, **(values or {}))
    d["gen"] = dict(PLAIN, **gen)
    if pose is not None:
        d["pose"] = pose
    if wrap is not None:
        d["skin"] = wrap
    return d


def frame(env, d, beat=0.0, dt=1 / 60, blend="add"):
    env["comp"].render(plan(layer([d], blend=blend), beat=beat, dt=dt), env["fbo"])
    return read(env["fbo"])


def settled(env, d, **kw):
    t0 = time.monotonic()
    while True:
        img = frame(env, d, **kw)
        if env["comp"].stats()["models"]["loaded"] >= 1 or time.monotonic() - t0 > 5.0:
            return frame(env, d, **kw)
        time.sleep(0.01)


def lit(img):
    return img[..., :3].max(-1) > 0.02


def test_the_compositor_puts_the_model_on_its_pixels(big, spots):
    pose, p = the_pose()
    img = settled(big, mdraw(pose=pose))
    worst = assert_lands(lit(img), expected(p, spots, CAL))
    print("G2 compositor worst centroid error %.3f px" % worst)


def test_the_clips_own_placement_and_a_dive_are_held_at_rest(big, spots):
    pose, p = the_pose()
    want = expected(p, spots, CAL)
    moved = mdraw(pose=pose, values=dict(x=0.2, y=-0.15, scale=0.7, rotate=0.1), size=0.5, turn=0.4)
    assert_lands(lit(settled(big, moved)), want)
    placed = dict(x=0.2, y=-0.15, scale=0.7, rotate=0.1)
    plain = mdraw(values=placed)
    at_rest = lit(frame(big, mdraw()))
    assert not np.array_equal(lit(frame(big, plain)), at_rest)                # (without a pose the placement moves it)

    def diving(d):                                             # over an old clip that shows nothing: the opening circle
        old = mdraw("model:cube", fill=0.0)                    # shows the new one, zoomed while the dive lasts
        big["comp"].render(plan(layer([old, d])), big["fbo"])
        return lit(read(big["fbo"]))
    settled(big, mdraw("model:cube"))
    whole = centroids(lit(frame(big, mdraw(pose=pose))), want, 24.0)
    for progress in (0.5, 0.12):
        dive = iris(progress, 0.0, 0.1, 0.1, kind="dive")
        got = centroids(diving(mdraw(pose=pose, values=placed, reveal=dive)), want, 24.0)
        err = [np.hypot(g[0] - x, g[1] - y) for g, w, (x, y) in zip(got, whole, want) if g is not None and g[2] == w[2]]
        assert len(err) >= 2 and max(err) <= 0.5, (progress, err)            # the dots inside the circle: on their pixels
    assert sum(g is None for g in got) + sum(g is not None and g[2] < w[2] for g, w in zip(got, whole)) >= 1, "the circle hides some"
    zoomed = diving(mdraw(reveal=iris(0.12, 0.0, 0.1, 0.1, kind="dive")))
    assert zoomed.any() and not (zoomed & ~at_rest).sum() == 0               # (without a pose the dive zooms it)


def test_looks_still_work_at_the_projector(big):
    """A cube ten radii away, as a 39 cm box at 2 m: edges, scan bands, glow and a skin all draw."""
    p, _, _ = projector(DIRECTION, 10.24, (640.0, 400.0))
    pose = dict(p=p.ravel().tolist(), size=list(CAL))
    cube = np.asarray(meshes.load_glb(big["comp"].models_dir / "cube.glb").positions, np.float64)
    corner = cube[np.argmax(cube @ DIRECTION)]                  # the corner towards the projector: three edges meet
    cx, cy = project(p, corner[None])[0]
    solid = lit(settled(big, mdraw("model:cube", pose=pose)))
    assert 5000 < solid.sum() < 80000 and solid[int(cy), int(cx)]
    edges = frame(big, mdraw("model:cube", pose=pose, fill=0.0, edges=1.0, width=1.5))
    e = lit(edges)
    assert 300 < e.sum() < solid.sum() * 0.5
    assert e[int(cy) - 2:int(cy) + 3, int(cx) - 2:int(cx) + 3].any(), "the inner edges meet at the near corner"
    ys, xs = np.nonzero(solid)
    assert e[ys.min():ys.min() + 3].any() and e[ys.max() - 2:ys.max() + 1].any()         # and the outline
    a = frame(big, mdraw("model:cube", pose=pose, fill=0.0, scan=1.0), beat=0.0)
    b = frame(big, mdraw("model:cube", pose=pose, fill=0.0, scan=1.0), beat=0.5, dt=0.25)
    assert lit(a).sum() > 200 and lit(b).sum() > 200 and np.abs(a - b).mean() > 1e-4, "scan bands, moving with the beat"
    assert not (lit(a) & ~solid).any()
    glow = frame(big, mdraw("model:cube", pose=pose, fill=0.0, edges=1.0, glow=1.0))
    assert (glow[..., :3].max(-1) > 0.004).sum() > e.sum() * 1.3, "the bloom spreads the edges' light"
    skin = frame(big, mdraw("model:cube", pose=pose, skin=1.0, mapping=0, wrap=dict(clip_id="halves", frame=0.0)))
    px = skin[solid][:, :3]
    assert (px[:, 0] > px[:, 2] * 3).mean() > 0.1 and (px[:, 2] > px[:, 0] * 3).mean() > 0.1
    film = frame(big, mdraw("model:cube", pose=pose, iridescence=1.0))
    assert lit(film).sum() > solid.sum() * 0.9 and np.abs(film[solid][:, 0] - film[solid][:, 2]).max() > 0.1


def usual_camera_as_a_pose(size, tilt):
    """The model camera's usual place (35 degrees, DIST away, tilted) written as a calibrated pose."""
    w, h = size
    f = h / 2.0 / np.tan(M.FOV_Y / 2.0)
    k = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]])
    mv = M.model_view(0.0, tilt * M.TILT_MAX, 1.0).astype(np.float64)
    flip = np.diag([1.0, -1.0, -1.0])
    p = k @ np.hstack([flip @ mv[:3, :3], (flip @ mv[:3, 3])[:, None]])
    return dict(p=p.ravel().tolist(), size=[w, h])


LOOKS = dict(plain=dict(), edges=dict(fill=0.0, edges=1.0), scan=dict(scan=1.0), film=dict(iridescence=1.0),
             glow=dict(edges=1.0, glow=1.0, scan=0.5, iridescence=0.5), rim=dict(rim=1.0, edges=0.6, width=3.0),
             shells=dict(xray=0.6, echo=0.5), skin=dict(skin=1.0, mapping=1))


@pytest.mark.parametrize("name", list(LOOKS))
def test_a_pose_at_the_usual_place_is_the_usual_picture(ctx, folder, name):
    """Every look through the pose path equals the plain draw when the pose IS the usual camera: the projection, the
    lighting's axes, the distance the looks measure against, all agree. (That the plain draw itself is what it was
    before the looks took the distance as a uniform was checked once, byte for byte, against the code before.)"""
    size = (320, 200)
    comp, fbo, tex = comp_env(ctx, folder, size)
    env = dict(comp=comp, fbo=fbo)
    try:
        gen = dict(LOOKS[name], size=1.0, tilt=0.3)
        wrap = dict(clip_id="halves", frame=0.0) if name == "skin" else None
        settled(env, mdraw("model:cube"))
        a = frame(env, mdraw("model:cube", wrap=wrap, **gen), beat=0.25)
        b = frame(env, mdraw("model:cube", wrap=wrap, pose=usual_camera_as_a_pose(size, 0.3), **gen), beat=0.25)
        assert lit(a).sum() > 500
        diff = np.abs(a - b).max(-1)
        assert (diff > 2 / 255).mean() < 0.002 and diff.mean() < 0.001, (name, float(diff.max()), float((diff > 2 / 255).mean()))
    finally:
        comp.release()
        fbo.release()
        tex.release()


# ---------------------------------------------------------------- through the mapping output

def out_store(program, size):
    st = O.MappingStore(None, program_size=program)
    st.attach_output(None, size)
    return st


@pytest.mark.parametrize("path", ["direct", "mapped"])
def test_the_window_shows_the_model_on_its_pixels(ctx, folder, spots, path):
    """The unmapped window, and one full-frame surface showing the whole program picture (drawn at another size and
    shape, then stretched back over the window)."""
    pose, p = the_pose()
    program = (1280, 720)
    st = out_store(program, CAL)
    if path == "mapped":
        st.command({"cmd": "surf", "op": "add"})
        st.command({"cmd": "surf", "op": "reset", "id": 1})
    cache = FakeCache(ctx)
    comp = Compositor(ctx, cache, size=CAL, flash_limit=False, models_dir=folder, **EXACT)
    mo = MappingOutput(ctx, st, program_size=program)
    tex = ctx.texture(CAL, 4)
    f = ctx.framebuffer([tex])
    try:
        pl = plan(layer([mdraw(pose=pose)]))
        t0 = time.monotonic()
        while True:
            assert mo.render(comp, pl, f, CAL[0], CAL[1], 1 / 60) == path
            if comp.stats()["models"]["loaded"] >= 1 or time.monotonic() - t0 > 5.0:
                break
            time.sleep(0.01)
        mo.render(comp, pl, f, CAL[0], CAL[1], 1 / 60)
        img = read(f)
        worst = assert_lands(img[..., :3].max(-1) > 0.25, expected(p, spots, CAL), tol=1.0)
        print("G2 window", path, "worst centroid error %.3f px" % worst)
    finally:
        for o in (comp, mo, f, tex):
            o.release()
