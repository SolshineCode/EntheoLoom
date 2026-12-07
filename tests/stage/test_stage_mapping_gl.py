"""stage.mapping on a standalone GL context (no window): the surface pass (ported from tests/test_surface_render.py),
the output stage (direct path bit for bit, program target, edge blend, calibration aids, fallback), the flash limiter
through the mapped path, and the cost of the mapping pass. Skips cleanly when no OpenGL 3.3 context can be made."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
moderngl = pytest.importorskip("moderngl")
from stage.mapping import outputs as O  # noqa: E402
from stage.mapping import surfaces as S  # noqa: E402
from stage.mapping import surface_render as SR  # noqa: E402
from stage.mapping.output_pass import MappingOutput  # noqa: E402
from stage.render import Compositor  # noqa: E402
from stage.render import flashlimit as fl  # noqa: E402
import test_stage_render as R  # noqa: E402  (its fake clip cache, plan builders and flash reference)

W, H = 640, 400


def cmd(op, **kw):
    return S.validate_cmd(dict(kw, cmd="surf", op=op))


@pytest.fixture(scope="module")
def ctx():
    try:
        c = moderngl.create_standalone_context(require=330)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"no OpenGL 3.3 context: {e}")
    yield c
    c.release()


@pytest.fixture(scope="module")
def gl(ctx):
    # a scene with no flat areas: smooth gradients (so any shift or flip shows) under a coarse checker
    y, x = np.mgrid[0:H, 0:W]
    img = np.zeros((H, W, 4), dtype="f4")
    img[..., 0] = 0.15 + 0.8 * x / (W - 1)
    img[..., 1] = 0.15 + 0.8 * y / (H - 1)                # row 0 = bottom (GL): green grows upward
    img[..., 2] = 0.25 + 0.5 * (((x // 16) + (y // 16)) % 2)
    img[..., 3] = 1.0
    scene = ctx.texture((W, H), 4, img.astype("f2").tobytes(), dtype="f2")
    scene.filter = (moderngl.LINEAR, moderngl.LINEAR)
    scene.repeat_x = scene.repeat_y = False
    fbo = ctx.simple_framebuffer((W, H))
    r = SR.SurfaceRenderer(ctx)
    ref = np.clip(np.rint(img[..., :3].astype("f2").astype("f4") * 255), 0, 255).astype(np.int16)
    yield dict(ctx=ctx, scene=scene, fbo=fbo, r=r, ref=ref)
    r.release()


def draw(gl, sset, t=0.0, overlay=0.0, surface_grid=False):
    """-> int16 array [row from the BOTTOM, x, rgb], as GL reads it."""
    gl["r"].render(sset, gl["scene"], gl["fbo"], (W, H), t)
    if overlay:
        gl["r"].render_overlay(sset, gl["fbo"], (W, H), overlay, surface_grid)
    return np.frombuffer(gl["fbo"].read(components=3), dtype=np.uint8).reshape(H, W, 3).astype(np.int16)


def px(a, x, y):
    """Pixel at projector position (x, y) in the 1280x800 output frame (y down)."""
    return a[H - 1 - int(y * H / 800), int(x * W / 1280)]


def one():
    return S.SurfaceSet((1280, 800), [S.new_surface(1)])


def faces():
    st = one()
    st.apply(cmd("corners", id=1, pts=[[200, 300], [500, 300], [500, 600], [200, 600]]))
    st.apply(cmd("add")); st.apply(cmd("corners", id=2, pts=[[500, 300], [700, 200], [700, 500], [500, 600]]))
    st.apply(cmd("add")); st.apply(cmd("corners", id=3, pts=[[200, 300], [500, 300], [700, 200], [400, 200]]))
    return st


# ------------------------------------------------------------------ the surface pass (ported)

def test_one_full_frame_surface_is_the_frame_itself(gl):
    assert np.abs(draw(gl, one()) - gl["ref"]).max() <= 1


def test_no_surfaces_draw_black(gl):
    assert draw(gl, S.SurfaceSet()).max() == 0


def test_everything_outside_the_surfaces_is_pure_black(gl):
    st = faces()
    out = draw(gl, st)
    mask = np.zeros((H, W), dtype=bool)
    for yy in range(H):
        for xx in range(0, W, 3):
            p = ((xx + 0.5) * 1280 / W, (H - 1 - yy + 0.5) * 800 / H)
            mask[yy, xx] = any(S.point_in_poly(p, s["corners"]) for s in st.surfaces)
    lit = out.sum(axis=2) > 0
    cols = np.zeros((H, W), dtype=bool)
    cols[:, ::3] = True
    grow = np.zeros_like(mask)
    for dy in (-1, 0, 1):
        for dx in (-3, 0, 3):
            grow |= np.roll(np.roll(mask, dy, 0), dx, 1)
    assert not (lit & cols & ~grow).any(), "light leaked outside a surface"
    assert (lit & mask).sum() > 0.9 * mask.sum()


def test_each_quad_shows_the_whole_frame_warped(gl):
    out = draw(gl, faces())
    tl, br = px(out, 206, 306), px(out, 494, 594)
    assert tl[0] < 60 and tl[1] > 200 and br[0] > 200 and br[1] < 60
    c1 = px(out, 350, 450)
    assert abs(c1[0] - 140) <= 6 and abs(c1[1] - 140) <= 6
    c2 = px(out, 600, 400)
    assert abs(c2[0] - 140) <= 8 and abs(c2[1] - 140) <= 8


def test_sub_rect_source_shows_only_that_part(gl):
    st = one()
    st.apply(cmd("set", id=1, src="rect", rect=[0.5, 0.0, 0.5, 0.5]))
    out = draw(gl, st)
    assert out[..., 0].min() >= 135 and out[..., 1].min() >= 135
    assert out[..., 0].max() >= 235 and out[..., 1].max() >= 235


def test_spanned_surfaces_show_one_continuous_unwarped_picture(gl):
    st = faces()
    for i in (1, 2, 3):
        st.apply(cmd("set", id=i, src="span"))
    out = draw(gl, st)
    x0, y0, cw, ch = st.span_box()
    for (x, y) in [(350, 450), (600, 400), (450, 250), (496, 450), (504, 450)]:
        u, v = (x - x0) / cw, 1 - (y - y0) / ch
        want = gl["ref"][min(H - 1, int(v * H)), min(W - 1, int(u * W))]
        assert np.abs(px(out, x, y)[:2] - want[:2]).max() <= 4, (x, y)


def test_content_modes_opacity_brightness(gl):
    st = one()
    st.apply(cmd("set", id=1, content="solid", color=[1, 0.5, 0], brightness=0.5))
    got = draw(gl, st)[H // 2, W // 2]
    assert abs(got[0] - 128) <= 1 and abs(got[1] - 64) <= 1 and got[2] == 0
    st.apply(cmd("set", id=1, content="black", brightness=1))
    assert draw(gl, st).max() == 0
    st.apply(cmd("set", id=1, content="main", opacity=0.5))
    assert np.abs(draw(gl, st) * 2 - gl["ref"]).max() <= 3
    st.apply(cmd("set", id=1, enabled=False))
    assert draw(gl, st).max() == 0


def test_later_surfaces_cover_earlier_ones(gl):
    st = one()
    st.apply(cmd("set", id=1, content="solid", color=[1, 0, 0]))
    st.apply(cmd("add"))
    st.apply(cmd("set", id=2, content="solid", color=[0, 0, 1]))
    out = draw(gl, st)
    c = st.get(2)["corners"]
    mid = ((c[0][0] + c[2][0]) / 2, (c[0][1] + c[2][1]) / 2)
    assert tuple(px(out, *mid)) == (0, 0, 255) and tuple(px(out, 20, 20)) == (255, 0, 0)
    st.apply(cmd("move", id=2, to=0))
    assert tuple(px(draw(gl, st), *mid)) == (255, 0, 0)


def test_feather_fades_the_edge_inward_only(gl):
    st = one()
    st.apply(cmd("corners", id=1, pts=[[320, 200], [960, 200], [960, 600], [320, 600]]))
    st.apply(cmd("set", id=1, content="solid", color=[1, 1, 1], feather=80))
    out = draw(gl, st)
    row = [int(px(out, x, 400)[0]) for x in (300, 324, 340, 360, 380, 420, 640)]
    assert row[0] == 0 and row[1] < 20 and row == sorted(row) and row[-2] == 255 and row[-1] == 255
    assert 90 < row[3] < 170


def test_poly_mask_cuts_the_quad(gl):
    st = one()
    st.apply(cmd("set", id=1, content="solid", color=[1, 1, 1]))
    st.apply(cmd("mask", id=1, pts=[[640, 40], [1240, 760], [40, 760]]))
    out = draw(gl, st)
    assert tuple(px(out, 640, 500)) == (255, 255, 255) and tuple(px(out, 100, 100)) == (0, 0, 0)
    assert tuple(px(out, 1180, 100)) == (0, 0, 0)


def test_edge_glow_is_a_steady_frame_that_ignores_the_picture(gl, ctx):
    st = one()
    st.apply(cmd("corners", id=1, pts=[[320, 200], [960, 200], [960, 600], [320, 600]]))
    st.apply(cmd("set", id=1, content="glow"))
    out = draw(gl, st, t=1.0)
    lum = out.max(axis=2)
    top = H - 1 - 100
    assert lum[top - 4:top + 1, 200:440].max(axis=0).min() > 150, "a bright line runs along the whole top edge"
    assert lum[H // 2, W // 2] < 12 and tuple(px(out, 300, 400)) == (0, 0, 0)
    a, b = draw(gl, st, t=0.0), draw(gl, st, t=2.5)
    assert np.abs(a - b).max() > 30, "the light chases slowly round the frame"
    other = ctx.texture((W, H), 4, bytes(W * H * 4))                   # a black picture: the glow does not change
    gl["r"].render(st, other, gl["fbo"], (W, H), 1.0)
    blk = np.frombuffer(gl["fbo"].read(components=3), np.uint8).reshape(H, W, 3).astype(np.int16)
    other.release()
    assert np.abs(blk - out).max() == 0, "Stage: the glow never follows the picture"


def test_overlay_marks_each_surface_in_its_colour_with_a_number(gl):
    st = faces()
    plain = draw(gl, st)
    out = draw(gl, st, overlay=1.0, surface_grid=True)
    assert np.abs(out - plain).mean() > 5
    for s in st.surfaces:
        c = np.array(s["color"]) * 255
        x, y = (s["corners"][0][0] + s["corners"][1][0]) / 2, (s["corners"][0][1] + s["corners"][1][1]) / 2
        cx, cy = S.centroid(s["corners"])
        d = max(1.0, ((cx - x) ** 2 + (cy - y) ** 2) ** 0.5)
        near = px(out, x + (cx - x) / d * 3, y + (cy - y) / d * 3)
        assert np.abs(near - c).max() < 90 or near.min() > 160, (s["id"], near, c)
    assert tuple(px(out, 60, 60)) == (0, 0, 0)
    cx, cy = S.centroid(st.get(1)["corners"])
    r0, c0 = H - 1 - int(cy * H / 800), int(cx * W / 1280)
    lab = draw(gl, st, overlay=1.0)                                      # the number plate (no surface grid under it)
    box = lab[r0 - 6:r0 + 6, c0 - 20:c0 + 20]
    assert (box.max(axis=2) < 60).mean() > 0.2, "a dark plate over the picture"
    assert (box.max(axis=2) > 150).mean() > 0.03, "with the number and name written on it"
    assert np.abs(draw(gl, st, overlay=0.0) - plain).max() == 0
    half = draw(gl, st, overlay=0.5)
    full = draw(gl, st, overlay=1.0)
    d_half, d_full = np.abs(half - plain).sum(), np.abs(full - plain).sum()
    assert 0.3 * d_full < d_half < 0.7 * d_full, "the overlay fades with its level"


def test_the_selected_surface_is_highlighted_and_steady(gl):
    st = faces()
    st.apply(cmd("select", id=1))
    a = draw(gl, st, overlay=1.0)
    st.apply(cmd("select", id=2))
    b = draw(gl, st, overlay=1.0)
    assert np.abs(px(a, 350, 450) - px(b, 350, 450)).max() > 10, "the selected face carries a tint"
    assert np.abs(draw(gl, st, t=0.0, overlay=1.0) - draw(gl, st, t=3.0, overlay=1.0)).max() == 0, "no marching outline"


# ------------------------------------------------------------------ the output stage

OW, OH = 320, 200          # the window
PW, PH = 192, 108          # the program size


@pytest.fixture(scope="module")
def cache(ctx):
    c = R.FakeCache(ctx)
    c.add("pat", R.pattern(PW, PH))
    c.add("patw", R.pattern(OW, OH))
    c.add("white", R.flat((1, 1, 1), PW, PH))
    c.add("grey", R.flat((0.5, 0.5, 0.5), PW, PH))
    return c


def window(ctx, size=(OW, OH)):
    return ctx.framebuffer([ctx.texture(size, 4)])


def rd(fbo):
    """[row from the TOP, x, rgb] 0..1"""
    return R.read(fbo)


def mstore(program=(PW, PH), size=(OW, OH)):
    st = O.MappingStore(None, program_size=program)
    st.attach_output(None, size)
    return st


def plan_pat(cid="pat"):
    return R.lp(R.plain(cid))


def test_no_surfaces_is_bit_for_bit_the_unmapped_output(ctx, cache):
    """The direct path must be exactly what the program drew before mapping existed, with the default output stage
    (soft highlights, dither, limiter) and over many frames."""
    a = Compositor(ctx, cache, size=(OW, OH))
    b = Compositor(ctx, cache, size=(OW, OH))
    mo = MappingOutput(ctx, mstore())
    fa, fb = window(ctx), window(ctx)
    try:
        for i in range(12):
            p = R.lp(R.layer([R.draw("patw", x=0.01 * i)]), beat=0.1 * i)
            fa.use()
            ctx.viewport = (0, 0, OW, OH)
            a.render(p, fa, dt=1 / 60)
            assert mo.render(b, p, fb, OW, OH, 1 / 60) == "direct"
            assert fa.read(components=4) == fb.read(components=4), i
        assert b._lim.weights is None
    finally:
        for o in (a, b, mo, fa, fb):
            o.release()


def test_mapped_renders_the_program_at_its_own_size_and_the_window_at_its_size(ctx, cache):
    st = mstore()
    st.command({"cmd": "surf", "op": "add"})
    st.command({"cmd": "surf", "op": "reset", "id": 1})                 # one full-frame surface
    comp = Compositor(ctx, cache, size=(OW, OH), flash_limit=False, **R.EXACT)
    mo = MappingOutput(ctx, st, program_size=(PW, PH))
    f = window(ctx)
    try:
        assert mo.render(comp, plan_pat(), f, OW, OH, 1 / 60) == "mapped"
        assert comp.stats()["size_last"] == (PW, PH) and mo.program_tex.size == (PW, PH)
        prog = np.frombuffer(mo.program_tex.read(), np.uint8).reshape(PH, PW, 4)[::-1, :, :3] / 255.0
        assert np.abs(prog - R.src(R.pattern(PW, PH))).max() <= 1 / 255
        out = rd(f)
        assert out.shape == (OH, OW, 3)
        assert np.allclose(out[2, 2], (1, 0, 0), atol=0.02) and np.allclose(out[-3, -3], (1, 1, 1), atol=0.02)
        assert np.allclose(out[2, -3], (0, 1, 0), atol=0.02) and np.allclose(out[-3, 2], (0, 0, 1), atol=0.02)
        assert st.packet()["path"] == "mapped"
    finally:
        for o in (comp, mo, f):
            o.release()


def test_preview_monitor_and_recorder_keep_the_program_picture(ctx, cache):
    """final_output (what the recorder draws) and the monitor see the program, never the mapping or the aids."""
    st = mstore()
    st.command({"cmd": "surf", "op": "add"})                            # a small quad in the middle
    st.command({"cmd": "surf", "op": "grid", "on": True})
    st.command({"cmd": "surf", "op": "outline", "on": True})
    comp = Compositor(ctx, cache, size=(OW, OH), flash_limit=False, **R.EXACT)
    mo = MappingOutput(ctx, st, program_size=(PW, PH))
    f, rec = window(ctx), window(ctx, (PW, PH))
    try:
        for _ in range(30):
            mo.render(comp, plan_pat(), f, OW, OH, 1 / 60)
        draw_fn, size = comp.final_output
        assert size == (PW, PH)
        draw_fn(rec, (PW, PH))
        assert np.abs(rd(rec) - R.src(R.pattern(PW, PH))).max() <= 1 / 255, "the recording is the program picture"
        out = rd(f)
        assert out[0:2, :].max() > 0.5, "the window shows the grid's border"
    finally:
        for o in (comp, mo, f, rec):
            o.release()


def test_edge_blend_ramp_and_gamma_on_one_projector(ctx, cache):
    st = mstore()
    st.command({"cmd": "surf", "op": "blend", "edge": "right", "width": 100, "gamma": 1.0})
    comp = Compositor(ctx, cache, size=(OW, OH), flash_limit=False, **R.EXACT)
    mo = MappingOutput(ctx, st, program_size=(PW, PH))
    f = window(ctx)
    try:
        assert mo.render(comp, R.lp(R.plain("white")), f, OW, OH, 1 / 60) == "mapped", "blend alone maps"
        row = rd(f)[OH // 2, :, 0]
        assert np.all(row[:OW - 100] >= 254 / 255), "untouched outside the band"
        for k in (0, 25, 50, 75, 99):
            x = OW - 1 - k                                              # pixel centre at distance k + 0.5 from the edge
            want = O.blend_factor(k + 0.5, 100, 1.0)
            assert abs(row[x] - want) <= 1.5 / 255, (k, row[x], want)
        st.command({"cmd": "surf", "op": "blend", "edge": "right", "gamma": 2.2})
        mo.render(comp, R.lp(R.plain("white")), f, OW, OH, 1 / 60)
        row = rd(f)[OH // 2, :, 0]
        x = OW - 1 - 49
        assert abs(row[x] - O.blend_factor(49.5, 100, 2.2)) <= 1.5 / 255
        assert row[x] > 0.6, "gamma 2.2 lifts the encoded ramp (0.5 light = 0.73 encoded)"
    finally:
        for o in (comp, mo, f):
            o.release()


def test_black_level_lift_is_outside_the_band_only(ctx, cache):
    st = mstore()
    st.command({"cmd": "surf", "op": "blend", "edge": "left", "width": 80, "lift": 0.1})
    comp = Compositor(ctx, cache, size=(OW, OH), flash_limit=False, **R.EXACT)
    mo = MappingOutput(ctx, st, program_size=(PW, PH))
    f = window(ctx)
    try:
        mo.render(comp, R.lp(), f, OW, OH, 1 / 60)                     # black program
        row = rd(f)[OH // 2, :, 0]
        assert np.all(row[:79] <= 1 / 255) and np.all(np.abs(row[81:] - 0.1) <= 1.5 / 255)
    finally:
        for o in (comp, mo, f):
            o.release()


def run_aids(ctx, cache, switches, frames=90, plan=None, surfaces=False):
    st = mstore()
    if surfaces:
        st.command({"cmd": "surf", "op": "add"})
    for k, v in switches.items():
        st.command(dict(dict(cmd="surf", op=k), **v))
    comp = Compositor(ctx, cache, size=(OW, OH), flash_limit=False, **R.EXACT)
    mo = MappingOutput(ctx, st, program_size=(PW, PH))
    f = window(ctx)
    try:
        for _ in range(frames):
            mo.render(comp, plan or R.lp(), f, OW, OH, 1 / 60)
        return rd(f), mo
    finally:
        for o in (comp, mo, f):
            o.release()


def test_grid_has_a_border_a_centre_cross_and_lines(ctx, cache):
    out, mo = run_aids(ctx, cache, {"grid": {"on": True}})
    assert mo.last["mode"] == "direct", "aids need no mapping"
    assert np.allclose(out[0, OW // 3], (1.0, 0.8, 0.1), atol=0.02) and np.allclose(out[OH // 3, OW - 1], (1.0, 0.8, 0.1), atol=0.02)
    assert np.allclose(out[OH // 2, OW // 3], (1, 1, 1), atol=0.02) and np.allclose(out[OH // 3, OW // 2], (1, 1, 1), atol=0.02)
    cell = round(OH / 10)
    assert out[OH // 2 + 5, OW // 2 + cell].max() > 0.3, "a grid line one cell from the centre"
    assert out[OH // 2 + 5, OW // 2 + cell // 2].max() < 0.05, "black between lines"


def test_black_level_pattern_steps_near_black_and_across_the_range(ctx, cache):
    out, _ = run_aids(ctx, cache, {"pattern": {"kind": "black"}}, plan=R.lp(R.plain("white")))
    bar = OW / 16
    top = [out[OH // 4, int((k + 0.5) * bar), 0] * 255 for k in range(16)]
    bottom = [out[3 * OH // 4, int((k + 0.5) * bar), 0] * 255 for k in range(16)]
    assert np.allclose(top, range(16), atol=0.6) and np.allclose(bottom, [17 * k for k in range(16)], atol=0.6)


def test_white_frame_comes_up_slowly_and_is_full_white(ctx, cache):
    half, _ = run_aids(ctx, cache, {"pattern": {"kind": "white"}}, frames=30)
    full, _ = run_aids(ctx, cache, {"pattern": {"kind": "white"}}, frames=80)
    assert 0.2 < half.mean() < 0.8 and full.min() >= 254 / 255


def test_outlines_and_numbers_are_drawn_over_the_mapped_picture(ctx, cache):
    out, _ = run_aids(ctx, cache, {"outline": {"on": True}}, surfaces=True, plan=R.lp(R.plain("grey")))
    plain, _ = run_aids(ctx, cache, {}, surfaces=True, plan=R.lp(R.plain("grey")))
    assert np.abs(out - plain).max() > 0.3 and np.abs(out - plain)[:, :20].max() == 0, "only on the surface"


def test_a_failing_mapping_pass_falls_back_to_the_unmapped_picture(ctx, cache):
    st = mstore()
    st.command({"cmd": "surf", "op": "add"})
    comp = Compositor(ctx, cache, size=(OW, OH), flash_limit=False, **R.EXACT)
    lines = []
    mo = MappingOutput(ctx, st, program_size=(PW, PH), log=lines.append)
    f = window(ctx)

    def boom(*a, **k):
        raise RuntimeError("driver lost")
    try:
        real = mo.surf.render
        mo.surf.render = boom
        modes = [mo.render(comp, plan_pat(), f, OW, OH, 1 / 60) for _ in range(8)]
        assert set(modes) == {"fallback"} and any("driver lost" in l for l in lines)
        assert mo.gate.mode == "fallback" and len(lines) == S.OutputGate.MAX_FAILS, "after 5 failures it waits to retry"
        out = rd(f)
        assert np.allclose(out[2, 2], (1, 0, 0), atol=0.05), "the program picture is on the wall"
        mo.surf.render = real
        mo.gate.retry_at = 0.0
        assert mo.render(comp, plan_pat(), f, OW, OH, 1 / 60) == "mapped"
    finally:
        for o in (comp, mo, f):
            o.release()


# ------------------------------------------------------------------ the flash limiter through the mapped path

FPS = 60.0
LW, LH = 96, 54            # program
MW, MH = 96, 60            # window


@pytest.fixture(scope="module")
def lcache(ctx):
    c = R.FakeCache(ctx)
    c.add("white", R.flat((1, 1, 1), LW, LH))
    c.add("pat", R.pattern(LW, LH))
    c.add("grey", R.flat((0.3, 0.3, 0.3), LW, LH))
    a = np.zeros((LH, LW, 3))
    a[:, :int(round(0.1 * LW))] = 1.0
    c.add("box10", R.rgba(a))
    return c


def mapped_sequence(ctx, cache, plan_fn, surfaces, seconds=2.0, limit=True, weights=True):
    st = O.MappingStore(None, program_size=(LW, LH))
    st.attach_output(None, (MW, MH))
    for c in surfaces:
        st.command(dict(c, cmd="surf"))
    comp = Compositor(ctx, cache, size=(LW, LH), flash_limit=limit, **R.EXACT)
    if not weights:
        comp.set_limiter_weights = None                               # the limiter is told nothing about the mapping
    mo = MappingOutput(ctx, st, program_size=(LW, LH))
    f = window(ctx, (MW, MH))
    out = []
    try:
        for i in range(int(seconds * FPS)):
            mo.render(comp, plan_fn(i, i / FPS), f, MW, MH, 1 / FPS)
            out.append(rd(f))
        return np.stack(out), comp.stats()
    finally:
        for o in (comp, mo, f):
            o.release()


FULLSURF = [dict(op="add"), dict(op="reset", id=1)]
WARPED = [dict(op="add"), dict(op="corners", id=1, pts=[[5, 3], [90, 8], [80, 57], [10, 50]]), dict(op="set", id=1, feather=6)]


@pytest.mark.parametrize("layout", ["full", "warped"])
@pytest.mark.parametrize("hz", [5.0, 10.0])
def test_limiter_holds_full_screen_flashing_through_the_mapping(ctx, lcache, layout, hz):
    surf = FULLSURF if layout == "full" else WARPED
    p = lambda i, t: R.lp(R.plain("white")) if R.square(t, hz) else R.lp()          # noqa: E731
    frames, st = mapped_sequence(ctx, lcache, p, surf)
    assert R.flashes_ok(frames) and st["flash_limit"]["engaged_s"] > 1.0
    raw, _ = mapped_sequence(ctx, lcache, p, surf, limit=False)
    assert not R.flashes_ok(raw), "without the limiter the mapped output really breaks the rule"


@pytest.mark.parametrize("name", ["fade", "pulse_2hz", "cut_every_2s"])
def test_calm_content_passes_the_mapping_untouched_by_the_limiter(ctx, lcache, name):
    calm = dict(fade=lambda i, t: R.lp(R.plain("white", opacity=min(t / 3.0, 1.0))),
                pulse_2hz=lambda i, t: R.lp(R.plain("white")) if R.square(t, 2.0) else R.lp(),
                cut_every_2s=lambda i, t: R.lp(R.plain("pat" if int(t / 2.0) % 2 else "grey")))[name]
    frames, st = mapped_sequence(ctx, lcache, calm, WARPED, seconds=4.0)
    ref, _ = mapped_sequence(ctx, lcache, calm, WARPED, seconds=4.0, limit=False)
    assert st["flash_limit"]["engaged_s"] == 0.0 and np.abs(frames - ref).max() <= 1 / 255


def test_a_small_flash_magnified_onto_the_whole_wall_is_held(ctx, lcache):
    """10 % of the program flashes (the area rule alone would let it be); a surface whose source is that strip fills
    the wall. With the coverage weights the limiter engages and the wall stays within the rule."""
    p = lambda i, t: R.lp(R.plain("box10")) if R.square(t, 10.0) else R.lp()          # noqa: E731
    zoom = [dict(op="add"), dict(op="reset", id=1), dict(op="set", id=1, src="rect", rect=[0.0, 0.0, 0.1, 1.0])]
    blind, st0 = mapped_sequence(ctx, lcache, p, zoom, weights=False)
    assert st0["flash_limit"]["engaged_s"] == 0.0 and not R.flashes_ok(blind), "the hole the weights close"
    held, st = mapped_sequence(ctx, lcache, p, zoom)
    assert st["flash_limit"]["engaged_s"] > 1.0 and R.flashes_ok(held)


def test_the_aids_themselves_cannot_flash_however_fast_they_are_switched(ctx, lcache):
    st = O.MappingStore(None, program_size=(LW, LH))
    st.attach_output(None, (MW, MH))
    comp = Compositor(ctx, lcache, size=(LW, LH), **R.EXACT)
    mo = MappingOutput(ctx, st, program_size=(LW, LH))
    f = window(ctx, (MW, MH))
    out = []
    try:
        for i in range(int(4 * FPS)):
            st.command({"cmd": "surf", "op": "pattern", "kind": "white" if i % 2 else "none"})
            st.command({"cmd": "surf", "op": "grid", "on": bool(i % 3)})
            mo.render(comp, R.lp(), f, MW, MH, 1 / FPS)
            out.append(rd(f))
    finally:
        for o in (comp, mo, f):
            o.release()
    assert R.flashes_ok(np.stack(out))


# ------------------------------------------------------------------ cost

def test_cost_of_the_mapping_pass_at_1280x800(ctx, cache, capsys):
    """The mapping pass alone (surfaces from the program target onto a 1280 x 800 window), GPU time per frame."""
    st = O.MappingStore(None, program_size=(1280, 720))
    st.attach_output(None, (1280, 800))
    big = window(ctx, (1280, 800))
    mo = MappingOutput(ctx, st, program_size=(1280, 720))
    results = {}
    try:
        for n in (1, 4, 16):
            st.command({"cmd": "surf", "op": "clear"}) if st.output().set.surfaces else None
            side = int(np.ceil(np.sqrt(n)))
            cw, ch = 1280 / side, 800 / side
            for k in range(n):
                st.command({"cmd": "surf", "op": "add"})
                x, y = (k % side) * cw, (k // side) * ch
                sid = st.output().set.surfaces[-1]["id"]
                st.command({"cmd": "surf", "op": "corners", "id": sid,
                            "pts": [[x + 4, y + 2], [x + cw - 2, y + 6], [x + cw - 6, y + ch - 2], [x + 2, y + ch - 5]]})
                st.command({"cmd": "surf", "op": "set", "id": sid, "feather": 8})
            sset = st.output().set
            for _ in range(5):
                mo.surf.render(sset, mo.program_tex, big, (1280, 800), 0.0)
            ctx.finish()
            t0 = time.perf_counter()
            reps = 60
            for i in range(reps):
                mo.surf.render(sset, mo.program_tex, big, (1280, 800), i / 60)
            ctx.finish()
            results[n] = (time.perf_counter() - t0) / reps * 1000
        with capsys.disabled():
            print("\n[mapping pass 1280x800] " + ", ".join(f"{n} surface(s): {ms:.3f} ms" for n, ms in results.items()))
        assert results[16] < 8.0
    finally:
        mo.release()
        big.release()
