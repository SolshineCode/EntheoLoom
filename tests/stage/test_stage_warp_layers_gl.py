"""The layers of a curved surface on the graphics card: what is drawn is what stage.mapping.warp_layers says, to a small part of a
pixel; the free outline, the bent input side, the stretch map; and what it costs."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
moderngl = pytest.importorskip("moderngl")
from stage.mapping import surface_render as SR, surfaces as S, warp as WP, warp_layers as L  # noqa: E402
from test_stage_mapping_gl import H, W, cache, cmd, ctx, draw, gl, one  # noqa: E402,F401
from test_stage_warp_gl import places, run  # noqa: E402

QUAD = [[200, 120], [1000, 60], [1100, 700], [150, 640]]


def layered(*ops, corners=QUAD):
    st = one()
    st.apply(cmd("corners", id=1, pts=corners))
    st.apply(cmd("warp_shape", id=1, shape="dome", amount=0.5))
    for op, kw in ops:
        assert st.apply(cmd(op, id=1, **kw)), (op, kw)
    return st


# "all" is applied in this order; the handles are pulled first, while column 2 is still the middle one
LAYERS = {
    "handles": [("warp_handle", dict(i=2, j=2, axis="h", side="out", x=760, y=250)), ("warp_handle", dict(i=2, j=0, axis="h", side="in", x=500, y=20))],
    "lines": [("warp_line", dict(do="add", axis="col", at=0.12)), ("warp_line", dict(do="add", axis="row", at=0.61)), ("warp_nudge", dict(sel=[[1, 1]], dx=20, dy=15))],
    "fine": [("warp_fine", dict(cols=10, rows=10)), ("warp_nudge", dict(layer="fine", sel=[[4, 5], [7, 3]], dx=12, dy=-9))],
    "pins": [("warp_pin", dict(do="add", x=500, y=350)), ("warp_pin", dict(do="add", x=800, y=450)), ("warp_pin", dict(do="nudge", i=0, dx=40, dy=20))],
}


@pytest.mark.parametrize("name", list(LAYERS) + ["all"])
def test_every_pixel_shows_the_place_the_layers_put_there(gl, name, capsys):
    st = layered(*(LAYERS[name] if name != "all" else [o for v in LAYERS.values() for o in v]))
    assert not WP.folded(st.get(1)["warp"]), "a folded surface has no one place for each pixel"
    a = places(gl, st)
    s = st.get(1)
    geo = gl["r"].maps.get(s, (1280, 800), (W, H))
    x0, y0, x1, y1 = geo["box"]
    w, h = geo["place"].size
    place = np.frombuffer(geo["place"].read(), "f4").reshape(h, w, -1)[:y1 - y0, :x1 - x0, :2].astype(float)
    j, i = np.nonzero(a[y0:y1, x0:x1, 3] > 1 - 1e-6)
    k = np.random.default_rng(0).choice(len(j), 20000, replace=False)
    j, i = j[k], i[k]
    q = np.hstack([WP.at_points(s["warp"], place[j, i]), np.ones((len(j), 1))]) @ np.array(WP.to_px_matrix(s)).T
    err = np.hypot(q[:, 0] / q[:, 2] * W / 1280 - (i + x0 + 0.5), (800 - q[:, 1] / q[:, 2]) * H / 800 - (j + y0 + 0.5))
    with capsys.disabled():
        print(f"\n  {name}: median {np.median(err):.4f} px, worst {err.max():.4f} px")
    assert err.max() < 0.12


def test_the_free_outline_is_cut_out_softly_and_nothing_else_is_lit(gl):
    pts = [[400, 200], [760, 160], [900, 420], [620, 360], [420, 560]]
    st = layered(*LAYERS["pins"], ("warp_cut", dict(pts=pts)))
    a = places(gl, st)[..., 3]
    path = np.array(L.describe(st.get(1))["cut"])
    yy, xx = np.mgrid[0:H, 0:W]
    want = np.zeros((H, W), bool)
    p = [(x * W / 1280, H - y * H / 800) for x, y in path]
    for y in range(0, H, 3):
        for x in range(0, W, 3):
            want[y, x] = S.point_in_poly((x + 0.5, y + 0.5), p)
    got = a > 0.5
    assert (got[::3, ::3] != want[::3, ::3]).mean() < 0.004 and 0.1 < want[::3, ::3].mean() < 0.6
    assert ((a > 0.02) & (a < 0.98)).sum() > 150 and np.isfinite(a).all()
    st.apply(cmd("set", id=1, feather=60))
    soft = places(gl, st)[..., 3]
    assert ((soft > 0.001) <= (a > 0.0)).all() and soft.max() == 1.0
    del yy, xx


def test_the_input_side_decides_which_part_is_shown(gl):
    st = one()
    st.apply(cmd("warp_input", id=1, cols=2, rows=2))
    flat = places(gl, st)
    ref = places(gl, one())
    assert np.abs(flat[5:-5, 5:-5] - ref[5:-5, 5:-5]).max() < 2e-3, "unbent, it shows what it showed"
    pts = [[i, j, 0.3 + 0.2 * i, 0.5 + 0.2 * j] for j in range(3) for i in range(3)]
    st.apply(cmd("warp_points", id=1, layer="input", pts=pts))
    a = places(gl, st)
    x = (np.arange(W) + 0.5) / W
    assert np.abs(a[H // 2, :, 0] - (0.3 + 0.4 * x)).max() < 1e-3 and abs(a[H // 2, W // 2, 1] - 0.7) < 2e-3
    st.apply(cmd("warp_points", id=1, layer="input", pts=[[1, 1, 0.9, 0.6]]))
    st.apply(cmd("warp_nudge", id=1, sel=[[0, 0]], dx=0, dy=0))
    b = places(gl, st)
    assert abs(b[H // 2, W // 2, 0] - 0.9) < 2e-3


def test_the_stretch_map_is_green_at_one_to_one_and_red_when_enlarged(ctx, cache):
    full = [dict(op="add"), dict(op="reset", id=1), dict(op="warp", id=1, mode="grid"), dict(op="heat", on=True)]
    import test_stage_mapping_gl as G
    mid = (G.OH // 2, G.OW // 2)
    calm = run(ctx, cache, full, plan=G.R.lp())[mid]                            # program 192 x 108 on 320 x 200: 1.75 times
    big = run(ctx, cache, full + [dict(op="set", id=1, src="rect", rect=[0.4, 0.4, 0.2, 0.2])], plan=G.R.lp())[mid]
    small = run(ctx, cache, full + [dict(op="corners", id=1, pts=[[130, 80], [190, 80], [190, 120], [130, 120]])], plan=G.R.lp())[mid]
    assert big[0] > 150 and big[1] < 80 and small[2] > 120 and small[0] < 60 and calm[1] > 120, (calm, big, small)


@pytest.mark.parametrize("size", [(1280, 720), (1920, 1080)])
def test_what_the_layers_cost(ctx, capsys, size):
    scene = ctx.texture((1280, 720), 4, np.random.default_rng(0).integers(0, 255, 1280 * 720 * 4, np.uint8).tobytes())
    fbo = ctx.framebuffer([ctx.texture(size, 4)])
    r, q = SR.SurfaceRenderer(ctx), ctx.query(time=True)
    st = layered(corners=[[0, 0], [1280, 0], [1280, 800], [0, 800]])
    out = []
    for label, more in (("plain grid", []), ("all layers", [o for v in LAYERS.values() for o in v] + [("warp_cut", dict(pts=[[100, 100], [1200, 120], [1100, 700], [600, 500], [120, 690]])), ("warp_input", dict(cols=4, rows=4))])):
        for op, kw in more:
            assert st.apply(cmd(op, id=1, **kw))
        for how in ("still", "edited"):
            g, c = [], []
            for k in range(30):
                t0 = time.perf_counter()
                if how == "edited":
                    st.apply(cmd("warp_nudge", id=1, sel=[[2, 2]], dx=1 if k % 2 else -1, dy=0, g="d"))
                with q:
                    r.render(st, scene, fbo, size)
                c.append((time.perf_counter() - t0) * 1e3)
                g.append(q.elapsed / 1e6)
            out.append(f"{label} {how} {np.median(g[4:]):.2f} / {np.median(c[4:]):.2f}")
    with capsys.disabled():
        print(f"\n  {size[0]}x{size[1]}, GPU / CPU ms: " + ", ".join(out))
    r.release()
