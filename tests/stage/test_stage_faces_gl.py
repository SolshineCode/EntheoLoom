"""Each face of a model shows what it is told to, drawn from the projector's place: checked pixel by pixel against the face's own
geometry. And the lights that know the shape: soft, bounded, and nothing at all while they are off. Needs OpenGL 3.3."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
moderngl = pytest.importorskip("moderngl")
from stage import faces as F, meshes, shapes  # noqa: E402
from stage.render import Compositor  # noqa: E402
from test_stage_pose import projector  # noqa: E402
from test_stage_render import EXACT, FakeCache, draw, layer, plan, read, rgba  # noqa: E402

W, H = 640, 400
KINDS = dict(box={}, cylinder={}, stairs={}, corner=dict(left=600, right=800, height=700))


def ramp(w=256, h=144):
    """A picture that says where one is in it: red grows to the right, green downwards, blue is on everywhere."""
    a = np.zeros((h, w, 3), np.uint8)
    a[..., 0], a[..., 1], a[..., 2] = np.linspace(0, 255, w)[None], np.linspace(0, 255, h)[:, None], 128
    return a


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    try:
        ctx = moderngl.create_standalone_context(require=330)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"no OpenGL 3.3 context: {e}")
    d = tmp_path_factory.mktemp("models")
    for k, dims in KINDS.items():
        (d / f"{k}.glb").write_bytes(shapes.glb(k, dims))
    cache = FakeCache(ctx)
    cache.add("ramp", rgba(ramp() / 255.0))
    comp = Compositor(ctx, cache, size=(W, H), flash_limit=False, models_dir=d, **EXACT)
    fbo = ctx.framebuffer([ctx.texture((W, H), 4)])
    yield dict(ctx=ctx, comp=comp, fbo=fbo, dir=d)
    comp.release()
    ctx.release()


def pose(eye=(0.55, 0.45, 0.7)):
    eye = np.array(eye) / np.linalg.norm(eye)
    p, _, _ = projector(eye, 4.0, (W, H))                                # for a picture twice this size
    return np.diag([0.5, 0.5, 1.0]) @ p


def shot(env, kind, wrap=None, beat=0.0, p=None, frames=1, **gen):
    g = dict(dict(speed=0.0, fill=1.0, edges=0.0, rim=0.0, skin=1.0, mapping=4, unlit=1.0, projector=1, inset=0.0), **gen)
    d = dict(draw(f"model:{kind}"), gen=g, wrap=wrap or {}, skin=dict(clip_id="ramp", frame=0.0))
    if p is not None:
        d["pose"] = dict(p=p.ravel().tolist(), size=[W, H], rev=1)
    for _ in range(400):
        env["comp"].render(plan(layer([d], blend="add"), beat=beat, dt=1 / 60), env["fbo"])
        st = env["comp"].stats()["models"]
        e = env["comp"]._models._gpu.get(f"model:{kind}") or {}
        if e.get("state") == "ready" and (g["mapping"] != 4 or isinstance(e.get("faces"), dict)):
            break
        time.sleep(0.005)
    else:
        raise AssertionError(st)
    for _ in range(frames):
        env["comp"].render(plan(layer([d], blend="add"), beat=beat, dt=1 / 60), env["fbo"])
    return read(env["fbo"]) * 255


def truth(env, kind, p):
    """For every pixel: which face is there (-1 none), and where on it. Ray against every triangle, no GL."""
    m = meshes.load_glb(env["dir"] / f"{kind}.glb")
    f = F.read(m, meshes.glb_extras(env["dir"] / f"{kind}.glb"))
    t = np.asarray(m.positions, float).reshape(-1, 3, 3)
    face, near, uv = np.full((H, W), -1), np.full((H, W), np.inf), np.zeros((H, W, 2))
    yy, xx = np.mgrid[0:H, 0:W] + 0.5
    for k, q in enumerate(t):
        h = np.hstack([q, np.ones((3, 1))]) @ p.T
        s = h[:, :2] / h[:, 2:]
        area = (s[1, 0] - s[0, 0]) * (s[2, 1] - s[0, 1]) - (s[2, 0] - s[0, 0]) * (s[1, 1] - s[0, 1])
        if abs(area) < 1e-9:
            continue
        b = np.stack([((s[(i + 1) % 3, 0] - xx) * (s[(i + 2) % 3, 1] - yy) - (s[(i + 2) % 3, 0] - xx) * (s[(i + 1) % 3, 1] - yy)) / area for i in range(3)], -1)
        w = b / h[:, 2]
        z = 1 / w.sum(-1)
        on = (b >= 0).all(-1) & (z < near)
        near[on], face[on] = z[on], f["ids"][k]
        uv[on] = ((w @ f["uv"][3 * k:3 * k + 3]) * z[..., None])[on]
    return f["faces"], face, uv


@pytest.mark.parametrize("kind", list(KINDS))
def test_every_face_shows_its_part_of_the_picture_upright(env, kind, capsys):
    p = pose((0.2, 0.3, 0.9) if kind == "corner" else (0.55, 0.45, 0.7))
    faces, face, uv = truth(env, kind, p)
    seen = [k for k in range(len(faces)) if (face == k).sum() > 300]
    wrap = {str(k): dict(turn=i % 4, fit=("fill", "stretch", "fit")[i % 3], flip=i % 2 == 1, rect=[0.1, 0.2, 0.6, 0.5] if i % 2 else [0, 0, 1, 1])
            for i, k in enumerate(seen)}
    img = shot(env, kind, wrap, p=p)
    bad = []
    for k in seen:
        m, bars = F.matrix(faces[k], wrap[str(k)], 256 / 144)
        on = face == k
        inner = np.ones((H, W), bool)
        for dy, dx in ((0, 2), (0, -2), (2, 0), (-2, 0)):
            inner &= np.roll(on, (dy, dx), (0, 1))
        at = uv[on & inner] @ m[:, :2].T + m[:, 2]
        inside = (np.abs(at - 0.5) < 0.49).all(1)
        want = at * 255
        got = img[on & inner]
        assert inside.sum() > 100
        err = np.abs(got[inside][:, :2] - want[inside])
        bad.append(np.percentile(err, 99))
        out = (np.abs(at - 0.5) > 0.52).any(1)
        if bars and out.sum() > 20:
            assert got[out].max() < 6, "what the picture leaves free stays dark"
    with capsys.disabled():
        print(f"\n  {kind}: {len(seen)} faces seen, colour off by at most {max(bad):.1f} of 255 (99 %)")
    assert max(bad) < 6
    assert img[face < 0].max() < 3 or (img[face < 0].max(1) > 3).mean() < 0.01


def test_a_face_can_be_a_colour_or_off_or_dimmer(env):
    p = pose()
    faces, face, _ = truth(env, "box", p)
    k = {f["name"]: i for i, f in enumerate(faces)}
    img = shot(env, "box", {str(k["front"]): dict(show="colour", color=[1, 0, 0]), str(k["right"]): dict(show="off"), str(k["top"]): dict(show="colour", color=[0, 1, 0], bright=0.5)}, p=p)
    med = lambda n: np.median(img[face == k[n]], axis=0)                 # noqa: E731
    assert np.allclose(med("front"), (255, 0, 0), atol=2) and med("right").max() < 2 and np.allclose(med("top"), (0, 128, 0), atol=3)


def test_without_a_skin_the_faces_still_have_their_colours(env):
    p = pose()
    faces, face, _ = truth(env, "box", p)
    img = shot(env, "box", {"0": dict(show="off")}, p=p, skin=0.0, saturation=0.0)
    assert np.median(img[face == 0]) < 2 and np.median(img[face == 1]) > 200


def test_even_light_makes_up_for_slant(env):
    p = pose((0.25, 0.3, 0.9))
    faces, face, _ = truth(env, "box", p)
    img = shot(env, "box", {str(k): dict(show="colour") for k in range(6)}, p=p, even_light=1.0)[..., 0] / 255
    plain = shot(env, "box", {str(k): dict(show="colour") for k in range(6)}, p=p)[..., 0]
    assert np.median(plain[face >= 0]) > 253
    eye = np.linalg.solve(p[:, :3], -p[:, 3])
    light = []
    for k in range(6):
        if (face == k).sum() > 500:
            to = eye - np.array(faces[k]["at"])
            got = np.array(faces[k]["normal"]) @ to / np.linalg.norm(to) ** 3 * np.linalg.norm(eye) ** 2
            light.append((got, np.median(img[face == k]) * got))
    bright = [b for g, b in light if g > 0.5]
    assert len(bright) >= 1 and np.ptp(bright) < 0.05 and max(g for g, _ in light) > 0.8, light


@pytest.mark.parametrize("name", ["edge_glow", "sweep", "face_beat"])
def test_the_lights_move_softly_and_change_nothing_while_off(env, name):
    p = pose()
    wrap = {str(k): dict(show="colour", color=[0.5, 0.5, 0.5]) for k in range(6)}
    base = shot(env, "box", wrap, p=p)
    assert np.array_equal(shot(env, "box", wrap, p=p, **{name: 0.0}), base)
    beats = np.arange(0, 16, 0.05)                                      # 0.05 beats is a frame and a half at 120 BPM
    pics = np.stack([shot(env, "box", wrap, beat=b, p=p, frames=0, **{name: 1.0}).mean(-1)[::4, ::4] for b in beats])
    assert np.abs(pics - base.mean(-1)[None, ::4, ::4]).max() > 20, "it does something"
    whole = pics.mean((1, 2))
    step = np.abs(np.diff(pics, axis=0)).max()
    assert step < 40, "no place jumps by more than a sixth of full light from one frame and a half to the next"
    turns = np.diff(np.sign(np.diff(whole)))
    flashes = sum(1 for a in range(1, len(whole) - 1) if turns[a - 1] < 0 and whole[a] - whole[max(0, a - 20):a].min() > 25)
    assert flashes <= 16 and np.isfinite(pics).all()
    outside = truth(env, "box", p)[1][::4, ::4] < 0
    assert pics[:, outside].max() < 3 + base.mean(-1)[::4, ::4][outside].max(), "no light beside the object"


def off_outline(on):
    """Distance of every pixel inside `on` to the nearest one outside it."""
    cv2 = pytest.importorskip("cv2")
    return cv2.distanceTransform(on.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


@pytest.mark.parametrize("kind", ["box", "stairs", "corner"])
def test_the_inset_pulls_in_the_outline_softly_and_leaves_inner_edges_whole(env, kind):
    p = pose((0.2, 0.3, 0.9) if kind == "corner" else (0.55, 0.45, 0.7))
    _, face, _ = truth(env, kind, p)
    wrap = {str(k): dict(show="colour") for k in range(64)}
    whole = shot(env, kind, wrap, p=p)[..., 0]
    on = whole > 128
    d = off_outline(on)
    for px in (1.0, 2.0, 5.0):
        img = shot(env, kind, wrap, p=p, inset=px)[..., 0]
        assert img[~on].max() < 1 and img[on & (d <= px)].max() < 90 and np.abs(img - whole)[d > px + 3.0].max() < 2
        rim = [img[on & (np.abs(d - r) < 0.5)].mean() for r in np.arange(1, px + 4)]
        assert (np.diff(rim) > -3).all() and any(20 < v < 235 for v in rim), "it fades in"
    inner = np.zeros_like(on)
    for dy, dx in ((0, 1), (1, 0)):
        inner |= (face != np.roll(face, (dy, dx), (0, 1))) & (face >= 0) & (np.roll(face, (dy, dx), (0, 1)) >= 0)
    inner &= d > 9
    assert inner.sum() > 50 and img[inner].min() > 250, "the edges between faces keep all their light"
    assert np.array_equal(shot(env, kind, wrap, p=p, inset=0.0)[..., 0], whole)


def test_with_an_inset_the_lines_and_the_glow_along_the_outline_are_still_there(env):
    p = pose()
    kw = dict(p=p, skin=0.0, fill=0.0, saturation=0.0)
    on = truth(env, "box", p)[1] >= 0
    d = off_outline(on)
    for name in ("edges", "edge_glow"):
        a, b = (shot(env, "box", {}, inset=i, **{name: 1.0}, **kw)[..., 0] for i in (0.0, 2.0))
        band = on & (d < 8)
        assert b[~on].max() < 1 and b[band].sum() > 0.4 * a[band].sum() and b[band].max() > 150, name


def test_the_inset_does_nothing_without_a_calibrated_object(env):
    a, b = (shot(env, "box", {}, inset=i, edges=0.7, glow=0.5) for i in (0.0, 6.0))
    assert np.array_equal(a, b)


def test_what_the_faces_cost(env, capsys):
    p = pose()
    q = env["ctx"].query(time=True)
    out = []
    for label, kw in (("box mapping", dict(mapping=0)), ("faces", {}), ("faces and every light", dict(edge_glow=1.0, sweep=1.0, face_beat=1.0, even_light=1.0))):
        shot(env, "stairs", p=p, frames=5, **kw)
        g = []
        for _ in range(12):
            with q:
                shot(env, "stairs", p=p, frames=0, **kw)
            g.append(q.elapsed / 1e6)
        out.append(f"{label} {np.median(g):.2f}")
    with capsys.disabled():
        print("\n  GPU ms at 640 x 400: " + ", ".join(out))
