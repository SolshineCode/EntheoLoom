"""Curved surfaces on a standalone GL context: the picture, its edges, masks, folds, the aids, two outputs, the limiter,
the ground-truth accuracy and the cost. Skips cleanly without OpenGL 3.3."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
moderngl = pytest.importorskip("moderngl")
from stage.mapping import surface_render as SR  # noqa: E402
from stage.mapping import surfaces as S  # noqa: E402
from stage.mapping import warp as WP  # noqa: E402
from stage.mapping.output_pass import MappingOutput, OutputView  # noqa: E402
from stage.render import Compositor  # noqa: E402
import test_stage_mapping_gl as G  # noqa: E402
from test_stage_mapping_gl import H, W, cache, cmd, ctx, draw, gl, lcache, one, px  # noqa: E402,F401

QUAD = [[200, 120], [1000, 60], [1100, 700], [150, 640]]


def curved(corners=None, n=4, **kw):
    st = one()
    if corners:
        assert st.apply(cmd("corners", id=1, pts=corners))
    assert st.apply(cmd("warp", id=1, mode="grid", cols=n, rows=n, **kw))
    return st


def places(gl, st):
    """What the GPU shows, as positions: a picture of pure coordinates read back as floats -> [row from the bottom, x, (u, v down, 0, how lit)].
    The frame is cleared opaque, so how lit a pixel is comes from the picture's blue, which is 1 everywhere."""
    c = gl["ctx"]
    n = 2048                                               # texel centres hold their own coordinate, so LINEAR is exact inside
    y, x = np.mgrid[0:n, 0:n]
    ramp = np.stack([(x + 0.5) / n, 1.0 - (y + 0.5) / n, np.ones((n, n)), np.ones((n, n))], axis=2).astype("f4")
    tex = c.texture((n, n), 4, ramp.tobytes(), dtype="f4")
    tex.repeat_x = tex.repeat_y = False
    out = c.texture((W, H), 4, dtype="f4")
    fbo = c.framebuffer([out])
    try:
        gl["r"].render(st, tex, fbo, (W, H))
        a = np.frombuffer(fbo.read(components=4, dtype="f4"), "f4").reshape(H, W, 4).copy()
        a[..., 3], a[..., 2] = a[..., 2], 0.0
        return a
    finally:
        for o in (fbo, out, tex):
            o.release()


# ------------------------------------------------------------------ the default, and a flat grid

@pytest.mark.parametrize("corners", [None, QUAD])
def test_a_flat_grid_shows_the_quads_own_picture(gl, corners):
    st = one()
    if corners:
        st.apply(cmd("corners", id=1, pts=corners))
    ref = draw(gl, st)
    st.apply(cmd("warp", id=1, mode="grid", cols=5, rows=3))
    d = np.abs(draw(gl, st) - ref)
    print("\n  flat grid against the quad:", d.max(), "worst of 255,", (d > 0).any(axis=2).mean(), "of pixels differ at all,", (d > 2).any(axis=2).mean(), "by more than 2")
    assert (d > 2).any(axis=2).mean() < 0.002 and d.max() <= 24, (d.max(), (d > 2).any(axis=2).mean())
    st.apply(cmd("warp", id=1, mode="corners"))
    assert (draw(gl, st) == ref).all(), "corners only is the old picture, bit for bit"


# ------------------------------------------------------------------ accuracy against the maths

@pytest.mark.parametrize("kind", ["column", "dome", "arch", "wave"])
def test_every_pixel_shows_the_place_the_curve_puts_there(gl, kind, capsys):
    """All lit pixels: the exact curve at the place the lookup picture names, against the pixel that names it."""
    st = curved(QUAD)
    st.apply(cmd("warp_shape", id=1, shape=kind, amount=1.0))
    a = places(gl, st)
    s = st.get(1)
    geo = gl["r"].maps.get(s, (1280, 800), (W, H))
    x0, y0, x1, y1 = geo["box"]
    w, h = geo["place"].size
    place = np.frombuffer(geo["place"].read(), "f4").reshape(h, w, 2)[:y1 - y0, :x1 - x0].astype(float)
    a = a[y0:y1, x0:x1]
    j, i = np.nonzero(a[..., 3] > 1.0 - 1e-6)              # fully covered: a soft edge pixel carries a dimmed value
    uv = place[j, i]
    cols, rows = s["warp"]["cols"], s["warp"]["rows"]
    pts = np.array(s["warp"]["pts"]).reshape(rows + 1, cols + 1, 2)
    p = np.einsum("nj,jkc,nk->nc", WP.basis(rows, uv[:, 1], "smooth"), pts, WP.basis(cols, uv[:, 0], "smooth"))
    q = np.hstack([p, np.ones((len(p), 1))]) @ np.array(WP.to_px_matrix(s)).T
    err = np.hypot(q[:, 0] / q[:, 2] * W / 1280 - (i + x0 + 0.5), (800 - q[:, 1] / q[:, 2]) * H / 800 - (j + y0 + 0.5))
    with capsys.disabled():
        print(f"\n  {kind}: {len(err)} pixels off by median {np.median(err):.4f} px, worst {err.max():.4f} px of {W}x{H}")
    assert len(err) > 100000 and err.max() < 0.1
    # and the picture is read at that place (the ramp's outermost half texel is flat)
    assert np.abs(a[j, i, :2] - uv).max() < 0.75 / 2048


def test_smooth_shapes_have_no_seams_or_kinks(gl):
    """Second differences of the shown place, along a row through many cells: a crack or a triangle kink is a spike."""
    st = curved()
    st.apply(cmd("warp_shape", id=1, shape="dome", amount=1.0))
    a = places(gl, st)
    d2 = np.abs(np.diff(a[H // 3, 20:-20, 0].astype(float), n=2)) * W
    assert (a[..., 3] > 0.99)[20:-20, 20:-20].all(), "no hole inside"
    assert d2.max() < 0.03, d2.max()


# ------------------------------------------------------------------ edges, masks, looks

def test_the_curved_edge_is_soft_and_nothing_is_lit_outside(gl):
    st = curved([[200, 200], [1080, 200], [1080, 700], [200, 700]])
    st.apply(cmd("warp_shape", id=1, shape="arch", amount=0.8))
    a = places(gl, st)[..., 3]
    col = a[:, W // 2]
    top = int(np.nonzero(col > 0.5)[0].max())
    assert col[top - 3] == 1.0 and (col[top + 3:] == 0).all()
    want = 800 - WP.surface_at(st.get(1)["warp"], [0.5], [0.0])[0, 0, 1] * 500 - 200
    assert abs((top + 1) - want * H / 800) < 1.0
    assert ((a > 0.02) & (a < 0.98)).sum() > 100, "the slanted parts of the edge are anti-aliased"


def test_feather_follows_the_curve(gl):
    st = curved([[200, 200], [1080, 200], [1080, 700], [200, 700]])
    st.apply(cmd("warp_shape", id=1, shape="dome", amount=1.0))
    hard = places(gl, st)[..., 3]
    st.apply(cmd("set", id=1, feather=80))
    soft = places(gl, st)[..., 3]
    assert ((soft > 0) <= (hard > 0)).all() and soft[H // 2, W // 2] == 1.0
    row = soft[H // 2]
    lit = np.nonzero(hard[H // 2] > 0.5)[0]
    assert row[lit[0]] < 0.02 and 0.4 < row[lit[0] + 20] < 0.6 and row[lit[0] + 42] > 0.99


def test_a_mask_cuts_the_curved_picture_where_it_was_put(gl):
    st = curved([[200, 200], [1080, 200], [1080, 700], [200, 700]])
    st.apply(cmd("warp_shape", id=1, shape="dome", amount=0.8))
    whole = places(gl, st)
    st.apply(cmd("mask", id=1, pts=[[500, 100], [800, 400], [500, 650]]))
    cut = places(gl, st)
    yy, xx = np.mgrid[0:H, 0:W]
    px_, py_ = (xx + 0.5) * 1280 / W, 800 - (yy + 0.5) * 800 / H
    inside = np.vectorize(lambda x, y: S.point_in_poly((x, y), [(500, 100), (800, 400), (500, 650)]))(px_[::4, ::4], py_[::4, ::4])
    want = inside & (whole[::4, ::4, 3] > 0.999)
    got = cut[::4, ::4, 3] > 0.5
    assert (want != got).mean() < 0.01
    m = cut[..., 3] > 0.999
    assert np.abs(cut[m] - whole[m]).max() < 1e-4, "the mask moves nothing"


@pytest.mark.parametrize("src", ["rect", "span"])
def test_the_other_sources_bend_too(gl, src):
    st = curved()
    st.apply(cmd("set", id=1, src=src, rect=[0.25, 0.25, 0.5, 0.5]))
    flat_ = places(gl, st)
    st.apply(cmd("warp_nudge", id=1, sel=[[2, 2]], dx=64, dy=0))
    bent = places(gl, st)
    want = (0.5, 0.5)
    y, x = H // 2, W // 2 + 32
    assert np.abs(bent[y, x, :2] - want).max() < 0.01 and flat_[y, x, 0] > 0.51


def test_the_tiled_edge_picture_is_the_distance_to_the_whole_outline(ctx):
    """Each tile looks at a few segments only: the answer must be that of looking at all, also for a folded outline."""
    from stage.mapping import warp_render as WR
    maps = WR.WarpMaps(ctx)
    try:
        for edits in ([], [dict(op="warp_points", pts=[[2, 0, 900, 500], [4, 2, 500, 300]])]):
            st = curved([[200, 200], [1080, 260], [1000, 700], [260, 640]])
            st.apply(cmd("warp_shape", id=1, shape="dome", amount=0.9))
            for c in edits:
                assert st.apply(cmd(id=1, **c))
            geo = maps.get(st.get(1), (1280, 800), (1280, 800))
            seg = WR.geometry(st.get(1), (1280, 800), (1280, 800))["seg"]
            w, h = geo["edge"].size
            got = np.frombuffer(geo["edge"].read(), "f2").reshape(h, w, 4)[..., 0].astype(float)
            x0, y0, x1, y1 = geo["box"]
            rng = np.random.default_rng(5)
            x, y = rng.integers(0, x1 - x0, 3000), rng.integers(0, y1 - y0, 3000)
            p = np.stack([x + x0 + 0.5, y + y0 + 0.5], axis=1)[:, None]
            a, e = seg[None, :, :2], (seg[:, 2:] - seg[:, :2])[None]
            t = np.clip(((p - a) * e).sum(2) / (e * e).sum(2), 0, 1)
            d = np.sqrt(((p - a - t[..., None] * e) ** 2).sum(2)).min(axis=1)
            ang = np.arctan2(*np.moveaxis(seg[None, :, 2:] - p, 2, 0)[::-1]) - np.arctan2(*np.moveaxis(a - p, 2, 0)[::-1])
            turns = np.rint(((ang + np.pi) % (2 * np.pi) - np.pi).sum(1) / (2 * np.pi))
            want = np.where(turns != 0, d, -d)
            assert np.abs(got[y, x] - want).max() < 0.3, np.abs(got[y, x] - want).max()
    finally:
        maps.release()


def test_a_folded_grid_leaves_no_hole_and_blends_once(gl):
    st = curved([[200, 200], [1080, 200], [1080, 700], [200, 700]])
    st.apply(cmd("set", id=1, opacity=0.5))
    st.apply(cmd("warp_points", id=1, pts=[[1, 2, 900, 450], [3, 2, 400, 450]]))
    assert WP.folded(st.get(1)["warp"])
    a = places(gl, st)
    assert np.isfinite(a).all()
    box = a[int(H * 110 / 800):int(H * 590 / 800), int(W * 210 / 1280):int(W * 1070 / 1280), 3]
    assert np.allclose(box, 0.5, atol=1e-3), "every pixel inside is lit once, at the surface's opacity"
    # an inner point far outside: still the outline's shape, nothing lit elsewhere
    st.apply(cmd("warp_points", id=1, pts=[[2, 2, 1800, 1100]]))
    a = places(gl, st)
    assert np.isfinite(a).all() and a[:, : int(W * 190 / 1280), 3].max() == 0 and a[:, int(W * 1095 / 1280):, 3].max() == 0


def test_a_refused_lookup_picture_draws_the_plain_quad_and_says_so(gl, monkeypatch):
    st = curved(QUAD)
    st.apply(cmd("warp_shape", id=1, shape="dome", amount=1.0))
    plain = one()
    plain.apply(cmd("corners", id=1, pts=QUAD))
    ref = draw(gl, plain)
    draw(gl, st)
    monkeypatch.setattr(gl["r"].maps, "get", lambda *a: (_ for _ in ()).throw(MemoryError("no room")))
    st.rev += 1
    assert np.abs(draw(gl, st) - ref).max() <= 1 and "no room" in gl["r"].warp_error
    monkeypatch.undo()
    st.rev += 1
    assert np.abs(draw(gl, st) - ref).max() > 20 and gl["r"].warp_error == ""


def test_pictures_are_made_once_per_edit_and_go_with_their_surface(gl):
    st = curved(QUAD)
    draw(gl, st)
    m = gl["r"].maps
    n = m.builds
    for _ in range(5):
        draw(gl, st, overlay=1.0)
    st.apply(cmd("set", id=1, opacity=0.8))
    draw(gl, st)
    assert m.builds == n
    st.apply(cmd("warp_nudge", id=1, sel=[[1, 1]], dx=3, dy=0))
    draw(gl, st)
    assert m.builds == n + 1
    st.apply(cmd("clear"))
    st.apply(cmd("add"))
    draw(gl, st)
    assert not m.have


def test_a_new_set_at_a_freed_sets_address_is_not_taken_for_it(gl):
    """The prepared draw was once remembered under id(set): a new set can get a freed one's id, and its revision."""
    for corners in (QUAD, [[300, 300], [600, 300], [600, 600], [300, 600]]) * 4:
        st = one()
        st.apply(cmd("corners", id=1, pts=corners))
        draw(gl, st)
        assert gl["r"]._key[0] is st, "the set itself is held, so its address cannot be given away"
        assert gl["r"]._items[0]["poly"][0][0] == corners[0][0] * W / 1280
        del st


# ------------------------------------------------------------------ the output stage

def shape_cmds(kind="dome", amount=1.0):
    return [dict(op="add"), dict(op="reset", id=1), dict(op="warp_shape", id=1, shape=kind, amount=amount)]


def run(ctx, cache, cmds, frames=60, plan=None):
    st = G.mstore()
    for c in cmds:
        st.command(dict(c, cmd="surf"))
    comp = Compositor(ctx, cache, size=(G.PW, G.PH), resolve_path=lambda cid: None, flash_limit=False)
    mo = MappingOutput(ctx, st, program_size=(G.PW, G.PH))
    win = G.window(ctx)
    try:
        for _ in range(frames):
            mode = mo.render(comp, plan or G.plan_pat(), win, G.OW, G.OH, 1 / 60)
        assert mode == "mapped"
        return np.rint(G.rd(win) * 255).astype(int)            # [row from the top, x, rgb], 320 x 200
    finally:
        mo.release()
        comp.release()


def test_the_test_grid_and_the_surface_grid_bend_with_the_surface(ctx, cache):
    corners = dict(op="corners", id=1, pts=[[50, 60], [270, 60], [270, 150], [50, 150]])
    for aid in (dict(op="grid", on=True), dict(op="outline", on=True, surface_grid=True)):
        flat_ = run(ctx, cache, [dict(op="add"), corners, dict(op="warp", id=1, mode="grid"), aid])
        bent = run(ctx, cache, [dict(op="add"), corners, dict(op="warp_shape", id=1, shape="arch", amount=1.0), aid])
        assert np.abs(flat_ - bent).max(axis=2).mean() > 5, aid
        if aid["op"] == "grid":                            # outside the surface: the projector's own straight grid, as before
            none = run(ctx, cache, [dict(op="add"), corners, aid])
            assert np.abs(bent[155:] - none[155:]).max() <= 1 and none[155:].max() > 150


def test_edge_blend_works_over_a_curved_surface(ctx, cache):
    a = run(ctx, cache, shape_cmds("dome", 0.5))
    b = run(ctx, cache, shape_cmds("dome", 0.5) + [dict(op="blend", edge="left", width=80, gamma=1.0)])
    assert np.abs(a[:, G.OW // 2:] - b[:, G.OW // 2:]).max() <= 1 and b[:, 2].max() < 12 <= a[:, 2].max()


def test_a_second_output_has_its_own_curved_surface(ctx, cache):
    st = G.mstore()
    st.attach_window(1, (G.OW, G.OH))
    for c in shape_cmds("arch"):
        st.command(dict(c, cmd="surf", output=1))
    comp = Compositor(ctx, cache, size=(G.PW, G.PH), resolve_path=lambda cid: None, flash_limit=False)
    mo = MappingOutput(ctx, st, program_size=(G.PW, G.PH))
    mo.extra_outputs = [1]
    view = OutputView(ctx, st, mo.program_tex, (G.PW, G.PH), index=1)
    main, second = G.window(ctx), G.window(ctx)
    try:
        mo.render(comp, G.plan_pat(), main, G.OW, G.OH, 1 / 60)
        assert view.draw(second, G.OW, G.OH, 1 / 60) == "mapped"
        assert np.abs(G.rd(main) - G.rd(second)).max() > 0.2
        assert view.surf.maps is not None and mo.surf.maps is None
    finally:
        view.release()
        mo.release()
        comp.release()


def test_the_flash_limiter_holds_flashing_through_a_curved_surface(ctx, lcache):
    R = G.R
    p = lambda i, t: R.lp(R.plain("white")) if R.square(t, 10.0) else R.lp()          # noqa: E731
    held, st = G.mapped_sequence(ctx, lcache, p, shape_cmds())
    assert R.flashes_ok(held) and st["flash_limit"]["engaged_s"] > 1.0
    # a tenth of the picture flashes; bending the grid spreads that tenth over half the wall: the weights see it
    p = lambda i, t: R.lp(R.plain("box10")) if R.square(t, 10.0) else R.lp()          # noqa: E731
    wide = [dict(op="add"), dict(op="reset", id=1), dict(op="warp", id=1, mode="grid", cols=10, rows=1, curve="straight"),
            dict(op="warp_points", id=1, pts=[[i, j, 48 + 5 * i, 60 * j] for i in range(1, 10) for j in (0, 1)])]
    held, st = G.mapped_sequence(ctx, lcache, p, wide)
    assert st["flash_limit"]["engaged_s"] > 1.0 and R.flashes_ok(held)


# ------------------------------------------------------------------ the cost

@pytest.mark.real_card("a limit of milliseconds a frame")
@pytest.mark.parametrize("size", [(1280, 720), (1920, 1080)])
def test_cost_of_a_curved_surface(ctx, cache, capsys, size):
    scene = ctx.texture((1280, 720), 4, np.random.default_rng(0).integers(0, 255, 1280 * 720 * 4, np.uint8).tobytes())
    fbo = ctx.framebuffer([ctx.texture(size, 4)])
    r = SR.SurfaceRenderer(ctx)
    q = ctx.query(time=True)

    def gpu(st, edit=None, n=60):
        gpu_, cpu = [], []
        for k in range(n):
            t0 = time.perf_counter()
            if edit:
                edit(k)
            with q:
                r.render(st, scene, fbo, size)
            cpu.append((time.perf_counter() - t0) * 1e3)        # the edit's own cost included
            gpu_.append(q.elapsed / 1e6)
        return float(np.median(gpu_[5:])), float(np.median(cpu[5:]))
    flat_ = gpu(one())
    st = curved()
    st.apply(cmd("warp_shape", id=1, shape="dome", amount=0.7))
    still = gpu(st)
    drag = gpu(st, lambda k: st.apply(cmd("warp_points", id=1, pts=[[2, 2, 640 + k % 7, 400]], g="d")))
    with capsys.disabled():
        print(f"\n  {size[0]}x{size[1]} full-frame surface, GPU / CPU ms: quad {flat_[0]:.2f} / {flat_[1]:.2f}, "
              f"curved {still[0]:.2f} / {still[1]:.2f}, curved while dragged {drag[0]:.2f} / {drag[1]:.2f}")
    r.release()
    assert still[0] < 8.0
