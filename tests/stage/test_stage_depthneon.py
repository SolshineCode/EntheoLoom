"""Neon that knows depth, drawn (stage.mapping.depthneon), on the made-up scene of test_stage_relief."""
import numpy as np
import pytest

moderngl = pytest.importorskip("moderngl")
pytest.importorskip("cv2")
from stage.mapping import depthneon as D, relief as L, room as R, strokes as S
from test_stage_relief import H, STEP, W, inner, scene


@pytest.fixture(scope="module")
def made():
    try:
        ctx = moderngl.create_standalone_context()
    except Exception as ex:                                                 # noqa: BLE001
        pytest.skip(f"no graphics here: {ex}")
    form, truth = scene(0.0008)
    r = L.relief(form, [truth["wall"]])
    d = D.DepthNeon(ctx)
    d.use(D.DepthNeon.prepared(form, r, S.strokes(form, r)))
    yield d, form, truth, r
    d.release()
    ctx.release()


def shot(d, size=(W, H), t=3.0, bar=1.0, **k):
    tex = d.draw(size, D.settings(dict(R.DEFAULTS, **k), t, bar / 4))
    return np.frombuffer(tex.read(), np.uint8).reshape(size[1], size[0], 4)[::-1, :, :3].astype(float) / 255


def big(mask):
    return np.kron(mask, np.ones((STEP, STEP), bool))


def test_it_shines_on_black(made):
    d, form, truth, r = made
    v = shot(d)
    top = v.max(2)
    assert d.ctx.error == "GL_NO_ERROR" and top.max() > 0.6 and np.median(top) < 0.12 and (v.min(2) > 0.97).mean() < 0.002
    assert shot(d, room_strength=0.0).max() == 0.0, "turned down it is black, without noise"


def test_the_leaf_is_drawn_where_it_is(made):
    d, form, truth, r = made
    v = shot(d).max(2)
    leaf = truth["what"] == 2
    rim = big(leaf & ~inner(leaf, 1))
    far = big(inner(truth["what"] == 0, 14))
    assert v[rim].mean() > 4 * np.median(v[far]) and v[rim].mean() > 0.3


def test_the_wave_goes_from_near_to_far(made):
    d, form, truth, r = made
    leaf, pot, cloth = (big(inner(truth["what"] == k, 2)) for k in (2, 1, 3))      # 0.8, 0.86 and 1.02 away
    bars = np.linspace(0, 4, 33)[:-1]
    seen = np.array([[v[m].mean() for m in (leaf, pot, cloth)] for v in (shot(d, bar=b).max(2) for b in bars)])
    when = bars[seen.argmax(0)]
    assert when[0] <= when[1] < when[2], when


def test_it_moves_evenly_and_the_clocks_close(made):
    d, form, truth, r = made
    v = [shot(d, t=5 + k / 30, bar=k / 60) for k in range(12)]
    step = [np.abs(a - b).mean() for a, b in zip(v, v[1:])]
    assert max(step) < 2.5 * min(step) and max(step) < 0.02
    a, b = shot(d, t=5, bar=0.0), shot(d, t=5, bar=4.0)
    assert np.abs(a - b).max() < 0.01


def test_the_picture_as_a_whole_does_not_flash(made):
    d, form, truth, r = made
    whole = np.array([shot(d, t=k / 8, bar=k / 16).max(2).mean() for k in range(64)])
    assert np.abs(np.diff(whole)).max() < 0.06 * whole.mean()


def test_twice_the_size_is_the_same_picture(made):
    d, form, truth, r = made
    import cv2
    a, b = shot(d), shot(d, size=(2 * W, 2 * H))
    b = cv2.resize(b, (W, H), interpolation=cv2.INTER_AREA)
    assert a.max() > 0.5 and np.abs(cv2.GaussianBlur(a, (0, 0), 4) - cv2.GaussianBlur(b, (0, 0), 4)).mean() < 0.02


def test_a_scan_without_lines_and_a_new_scan(made):
    d, form, truth, r = made
    d.use(D.DepthNeon.prepared(form, r, np.zeros((0, len(S.COLUMNS)), np.float32)))
    few = shot(d).max(2).mean()
    d.use(D.DepthNeon.prepared(form, r, S.strokes(form, r)))
    assert few < 0.5 * shot(d).max(2).mean() and d.ctx.error == "GL_NO_ERROR"


def test_near_and_far_have_their_own_brightness(made):
    d, form, truth, r = made
    leaf, cloth = big(truth["what"] == 2), big(truth["what"] == 3)
    a = shot(d, room_pass=0.0).max(2)
    near, far = shot(d, room_pass=0.0, room_near=0.0).max(2), shot(d, room_pass=0.0, room_far=0.0).max(2)
    assert near[leaf].mean() < 0.35 * a[leaf].mean() and near[cloth].mean() > 0.55 * a[cloth].mean(), "(this cloth hangs only half way back)"
    assert far[cloth].mean() < 0.45 * a[cloth].mean() and far[leaf].mean() > 0.7 * a[leaf].mean()


def test_without_the_wave_nothing_travels(made):
    d, form, truth, r = made
    a, b = shot(d, bar=0.0, room_pass=0.0), shot(d, bar=2.0, room_pass=0.0)
    assert a.max() > 0.3 and np.abs(a - b).max() < 0.01 < 0.05 < np.abs(shot(d, bar=0.0) - shot(d, bar=2.0)).max()


def test_a_colour_that_was_chosen_is_used(made):
    from stage.mapping.blocks import _colour
    d, form, truth, r = made
    for h in (0.2, 0.5, 0.8):
        v = shot(d, room_hue=h, room_range=0.0)
        lit = v[v.max(2) > 0.25].mean(0)
        want = _colour(h) - np.mean(_colour(h))
        assert np.corrcoef(lit - lit.mean(), want)[0, 1] > 0.95, (h, lit, _colour(h))
        assert (lit.max() - lit.min()) > 0.45 * (_colour(h).max() - _colour(h).min()) * lit.max(), "and not washed out"


def test_it_leaves_the_card_as_it_found_it(made):
    d, form, truth, r = made
    ctx = d.ctx
    fbo = ctx.simple_framebuffer((32, 32))
    fbo.use()
    fbo.clear(0.2, 0.2, 0.2, 1.0)
    shot(d)
    ctx.enable(moderngl.BLEND)
    prog = ctx.program(vertex_shader="#version 330\nvoid main(){ vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }",
                       fragment_shader="#version 330\nout vec4 o; void main(){ o = vec4(1.0, 1.0, 1.0, 0.5); }")
    ctx.viewport = (0, 0, 32, 32)
    ctx.vertex_array(prog, []).render(moderngl.TRIANGLES, vertices=3)
    got = np.frombuffer(fbo.read(components=3), np.uint8)
    ctx.disable(moderngl.BLEND)
    assert abs(int(got[0]) - 153) <= 2, "into the same frame, and blended in the usual way"
    fbo.release()
