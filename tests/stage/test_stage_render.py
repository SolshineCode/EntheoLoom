"""stage.render: the GL compositor, checked as pixels with a small fake clip cache (raw RGBA8 texture arrays).

One test also runs a real tiny Hap clip through the real stage.decode cache. GL tests skip when no OpenGL 3.3
context can be created.
"""
import io
import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
moderngl = pytest.importorskip("moderngl")
from stage import effects as fx  # noqa: E402
from stage.render import Compositor  # noqa: E402
from stage.render import shaders as sh  # noqa: E402

W, H = 160, 90
TOL = 1.6 / 255.0
EXACT = dict(soft_highlights=False, dither=False, preview_rate=None)   # the output stage before the quality pass


@pytest.fixture(scope="module")
def ctx():
    try:
        c = moderngl.create_standalone_context(require=330)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"no OpenGL 3.3 context: {e}")
    yield c
    c.release()


class FakeHandle:
    def __init__(self, tex, n, w, h):
        self.tex, self.frames, self.frames_ready, self.width, self.height = tex, n, n, w, h
        self.format, self.format_id = "raw", 0

    def bind(self, unit=0):
        self.tex.use(unit)


class FakeCache:
    """Uncompressed stand-in for stage.decode.cache: frames are (n, h, w, 4) uint8, row 0 = top."""
    SAMPLE_GLSL = ("vec4 stage_sample(sampler2DArray tex, vec2 uv, float frame, int format) {"
                   " return texture(tex, vec3(uv, floor(frame))); }")

    def __init__(self, ctx):
        self.ctx, self.h, self.wanted = ctx, {}, []

    def add(self, cid, frames):
        frames = np.ascontiguousarray(frames, np.uint8)
        if frames.ndim == 3:
            frames = frames[None]
        n, h, w, _ = frames.shape
        tex = self.ctx.texture_array((w, h, n), 4, frames.tobytes())
        tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        tex.repeat_x = tex.repeat_y = False
        self.h[cid] = FakeHandle(tex, n, w, h)
        return self.h[cid]

    def want(self, cid, path):
        self.wanted.append((cid, path))

    def get(self, cid):
        return self.h.get(cid)

    def service(self):
        pass


def rgba(img):
    a = np.asarray(img, np.float64)
    if a.shape[-1] == 3:
        a = np.concatenate([a, np.full(a.shape[:-1] + (1,), 1.0)], -1)
    return np.clip(np.round(a * 255), 0, 255).astype(np.uint8)


def flat(c, w=W, h=H):
    return rgba(np.broadcast_to(np.asarray(c, float), (h, w, len(c))))


def pattern(w=W, h=H):
    """Dark grey with a red top-left, green top-right, blue bottom-left, white bottom-right 16x16 corner, and a
    horizontal gradient band across the middle."""
    a = np.full((h, w, 3), 0.15)
    a[h // 3:2 * h // 3, :, 0] = np.linspace(0, 1, w)[None, :]
    a[h // 3:2 * h // 3, :, 1] = np.linspace(1, 0, w)[None, :]
    a[:16, :16] = (1, 0, 0)
    a[:16, -16:] = (0, 1, 0)
    a[-16:, :16] = (0, 0, 1)
    a[-16:, -16:] = (1, 1, 1)
    return rgba(a)


def marker(cx, cy, w=W, h=H, r=4):
    a = np.zeros((h, w, 3))
    a[cy - r:cy + r, cx - r:cx + r] = 1.0
    return rgba(a)


@pytest.fixture(scope="module")
def env(ctx):
    cache = FakeCache(ctx)
    cache.add("pat", pattern())
    cache.add("red", flat((1, 0, 0)))
    cache.add("blue", flat((0, 0, 1)))
    cache.add("mark", marker(100, 45))
    cache.add("frames", np.stack([flat((v, v, v)) for v in (0.1, 0.3, 0.5, 0.7)]))
    # pixel tests: no output limiter, and the exact output stage (hard clip, no dither, a preview on every call); the
    # soft highlights, the dither and the preview rate have their own tests below
    comp = Compositor(ctx, cache, size=(W, H), flash_limit=False, **EXACT)
    tex = ctx.texture((W, H), 4)
    fbo = ctx.framebuffer([tex])
    yield dict(ctx=ctx, cache=cache, comp=comp, fbo=fbo)
    comp.release()


def read(fbo):
    w, h = fbo.size
    a = np.frombuffer(fbo.read(components=4), np.uint8).reshape(h, w, 4)[::-1]
    return a[..., :3].astype(np.float64) / 255.0


def draw(cid, opacity=1.0, frame=0, reveal=None, effects=None, **values):
    v = dict(scale=1.0, x=0.0, y=0.0, rotate=0.0)
    v.update(values)
    return dict(clip_id=cid, name=cid, position=0.0, frame=frame, frames=1, opacity=opacity, reveal=reveal,
                values=v, effects=effects or [])


def layer(draws, blend="add", opacity=1.0, effects=None, selection=None, uid="L"):
    return dict(layer=0, uid=uid, blend=blend, opacity=opacity, selection=selection or dict(kind="all", values={}),
                effects=effects or [], draws=draws)


def plan(*layers, master=1.0, beat=0.0, bpm=120.0, dt=1 / 60):
    return dict(beat=beat, bpm=bpm, dt=dt, master=master, layers=list(layers), preview=[])


def shot(env, p, comp=None):
    (comp or env["comp"]).render(p, env["fbo"])
    return read(env["fbo"])


def src(img):
    return img[..., :3].astype(np.float64) / 255.0


def centroid(img):
    m = img.sum(-1) > 1.5
    ys, xs = np.nonzero(m)
    return xs.mean() + 0.5, ys.mean() + 0.5


# ---------------------------------------------------------------- basics
def test_empty_plan_is_black(env):
    assert shot(env, plan()).max() == 0.0


def test_one_opaque_clip_matches_the_source_and_keeps_orientation(env):
    out = shot(env, plan(layer([draw("pat")])))
    assert np.abs(out - src(pattern())).max() <= TOL
    assert out[2, 2, 0] > 0.95 and out[2, 2, 1] < 0.05           # red marker stays top-left
    assert out[-3, -3].min() > 0.95                                # white bottom-right


def test_transform_x_y_scale_rotate_move_a_marker(env):
    base = centroid(shot(env, plan(layer([draw("mark")]))))
    assert base == pytest.approx((100, 45), abs=0.6)
    cx, cy = centroid(shot(env, plan(layer([draw("mark", x=0.5)]))))
    assert (cx, cy) == pytest.approx((140, 45), abs=0.6)          # half a half-screen right = 40 px
    cx, cy = centroid(shot(env, plan(layer([draw("mark", y=0.5)]))))
    assert (cx, cy) == pytest.approx((100, 22.5), abs=0.6)        # y up
    cx, cy = centroid(shot(env, plan(layer([draw("mark", scale=2.0)]))))
    assert (cx, cy) == pytest.approx((120, 45), abs=0.6)          # about the centre
    cx, cy = centroid(shot(env, plan(layer([draw("mark", rotate=0.25)]))))
    assert (cx, cy) == pytest.approx((80, 25), abs=0.8)           # a quarter turn counter-clockwise


def test_outside_the_picture_is_transparent_black(env):
    out = shot(env, plan(layer([draw("pat", scale=0.5)])))
    assert out[:20].max() == 0.0 and out[:, :35].max() == 0.0


def test_cover_fit_for_other_aspects(env):
    cache = env["cache"]
    sq = np.zeros((90, 90, 3))
    sq[40:50, :] = 1.0                                           # a centre stripe
    sq[:, :9] = (1, 0, 0)                                        # left edge
    cache.add("square", rgba(sq))
    out = shot(env, plan(layer([draw("square")])))
    rows = np.nonzero(out[:, 80].sum(-1) > 1.5)[0]
    assert rows.min() == pytest.approx(36, abs=1) and rows.max() == pytest.approx(53, abs=1)   # x1.78, cropped
    assert out[45, :15, 0].min() > 0.9 and out[45, 17:30, 1].min() > 0.9                       # left edge 16 px
    wide = np.zeros((90, 320, 3))
    wide[:, 155:165] = 1.0
    wide[:, :80] = (1, 0, 0)                                     # cropped away
    cache.add("wide", rgba(wide))
    out = shot(env, plan(layer([draw("wide")])))
    assert out[:, :, 0].max() - out[:, :, 1].max() < 0.01        # no red left
    cols = np.nonzero(out[45].sum(-1) > 1.5)[0]
    assert cols.min() == pytest.approx(75, abs=1) and cols.max() == pytest.approx(84, abs=1)


def test_frame_index_and_frames_ready_clamp(env):
    out = shot(env, plan(layer([draw("frames", frame=2)])))
    assert out.mean() == pytest.approx(0.5, abs=0.005)
    h = env["cache"].h["frames"]
    h.frames_ready = 2
    try:
        out = shot(env, plan(layer([draw("frames", frame=3)])))
        assert out.mean() == pytest.approx(0.3, abs=0.005)
    finally:
        h.frames_ready = 4


def test_fade_halves_sum_to_the_single_picture(env):
    one = shot(env, plan(layer([draw("pat")])))
    two = shot(env, plan(layer([draw("pat", opacity=0.3), draw("pat", opacity=0.7)])))
    assert np.abs(one - two).max() <= TOL


# ---------------------------------------------------------------- blends
C1, C2, OP = np.array([0.6, 0.3, 0.2]), np.array([0.5, 0.8, 0.1]), 0.7


def _soft_light(cb, cs):                       # W3C Compositing and Blending Level 1, soft-light
    d = np.where(cb <= 0.25, ((16 * cb - 12) * cb + 4) * cb, np.sqrt(cb))
    return np.where(cs <= 0.5, cb - (1 - 2 * cs) * cb * (1 - cb), cb + (2 * cs - 1) * (d - cb))


def _hard_light(cb, cs):
    return np.where(cs <= 0.5, cb * 2 * cs, cb + (2 * cs - 1) - cb * (2 * cs - 1))


def ref_blend(mode, o, l, op, key=(0.15, 0.1)):
    """The reference formulas: o the composite below, l the opaque layer colour (W3C Compositing and Blending Level
    1 for the separable modes; luma keys: smoothstep of the layer's Rec. 709 luma around the threshold)."""
    if mode in ("luma_key", "luma_key_inv"):
        th, s = key
        y = float(np.dot(l, [0.2126, 0.7152, 0.0722]))
        k = float(np.clip((y - (th - s / 2)) / max(s, 1e-5), 0, 1)) if s > 0 else float(y >= th)
        k = k * k * (3 - 2 * k)
        if mode == "luma_key_inv":
            k = 1 - k
        return np.clip(o * (1 - k * op) + l * k * op, 0, 1)
    if mode == "add":
        b = o + l
    elif mode == "screen":
        b = o + l - o * l
    elif mode == "alpha":
        a = l.max()
        return o * (1 - a * op) + l * op
    elif mode == "multiply":
        b = o * l
    elif mode == "lighten":
        b = np.maximum(o, l)
    elif mode == "difference":
        b = np.abs(o - l)
    elif mode == "darken":
        b = np.minimum(o, l)
    elif mode == "subtract":
        b = np.maximum(o - l, 0)
    elif mode == "overlay":
        b = _hard_light(l, o)
    elif mode == "soft_light":
        b = _soft_light(o, l)
    elif mode == "hard_light":
        b = _hard_light(o, l)
    elif mode == "color_dodge":
        b = np.where(o <= 0, 0, np.where(l >= 1, 1, np.minimum(1, o / np.maximum(1 - l, 1e-9))))
    elif mode == "color_burn":
        b = np.where(o >= 1, 1, np.where(l <= 0, 0, 1 - np.minimum(1, (1 - o) / np.maximum(l, 1e-9))))
    elif mode == "exclusion":
        b = o + l - 2 * o * l
    elif mode == "linear_burn":
        b = np.maximum(o + l - 1, 0)
    else:
        raise AssertionError(f"no reference for blend {mode}")
    return np.clip(o + (b - o) * op, 0, 1)


@pytest.fixture(scope="module")
def flats(env):
    env["cache"].add("c1", flat(C1))
    env["cache"].add("c2", flat(C2))


@pytest.mark.parametrize("mode", fx.BLENDS)
def test_blend_modes_match_numpy(env, flats, mode):
    out = shot(env, plan(layer([draw("c1")], uid="a"), layer([draw("c2")], blend=mode, opacity=OP, uid="b")))
    assert out[45, 80] == pytest.approx(np.clip(ref_blend(mode, C1, C2, OP), 0, 1), abs=TOL)


@pytest.mark.parametrize("mode", fx.BLENDS)
def test_layer_opacity_zero_is_layer_absent(env, mode):
    alone = shot(env, plan(layer([draw("pat")], uid="a")))
    out = shot(env, plan(layer([draw("pat")], uid="a"), layer([draw("blue")], blend=mode, opacity=0.0, uid="b")))
    assert np.array_equal(out, alone)


def test_master_scales(env):
    out = shot(env, plan(layer([draw("pat")]), master=0.5))
    assert np.abs(out - src(pattern()) * 0.5).max() <= TOL


# ---------------------------------------------------------------- transitions
def iris(progress, soft=0.0, x=0.0, y=0.0, kind="iris"):
    return dict(kind=kind, progress=progress, soft=soft, x=x, y=y)


def two(env, rv_new, rv_old=None, op_new=1.0, old="red", new="blue"):
    return shot(env, plan(layer([draw(old, reveal=rv_old), draw(new, opacity=op_new, reveal=rv_new)])))


def test_iris_ends_and_middle(env):
    red, blue = np.array([1, 0, 0]), np.array([0, 0, 1])
    assert np.abs(two(env, iris(0.0)) - red).max() <= TOL
    assert np.abs(two(env, iris(1.0)) - blue).max() <= TOL
    mid = two(env, iris(0.5))
    assert mid[45, 80] == pytest.approx(blue, abs=TOL)
    for y, x in ((0, 0), (0, W - 1), (H - 1, 0), (H - 1, W - 1)):
        assert mid[y, x] == pytest.approx(red, abs=TOL)


def test_iris_is_a_true_circle(env):
    out = two(env, iris(0.15))
    blue = out[..., 2] > 0.5
    cols = np.nonzero(blue[45])[0]
    rows = np.nonzero(blue[:, 80])[0]
    assert len(cols) == pytest.approx(len(rows), abs=2) and len(rows) > 20


def test_iris_hard_and_soft_edges(env):
    hard = two(env, iris(0.3, soft=0.0))[45, :, 2]
    soft = two(env, iris(0.3, soft=0.3))[45, :, 2]
    assert ((hard > 0.02) & (hard < 0.98)).sum() <= 2
    assert ((soft > 0.02) & (soft < 0.98)).sum() > 20


def test_iris_off_centre_origin_fully_opens(env):
    out = two(env, iris(1.0, soft=0.4, x=0.9, y=-0.9))
    assert np.abs(out - np.array([0, 0, 1])).max() <= TOL
    assert two(env, iris(0.5, x=0.9, y=-0.9))[H - 3, W - 3] == pytest.approx([0, 0, 1], abs=TOL)


def test_aperture_opacity(env):
    out = two(env, iris(0.5, soft=0.0), op_new=0.5)       # aperture = iris whose opacity follows progress
    assert out[45, 80] == pytest.approx([0, 0, 0.5], abs=TOL)
    assert out[0, 0] == pytest.approx([1, 0, 0], abs=TOL)


def test_dive_in_and_out_at_the_ends(env):
    out0 = shot(env, plan(layer([draw("pat", reveal=iris(0.0, kind="dive_out")),
                                 draw("blue", reveal=iris(0.0, kind="dive"))])))
    assert np.abs(out0 - src(pattern())).max() <= TOL
    out1 = shot(env, plan(layer([draw("red", reveal=iris(1.0, kind="dive_out")),
                                 draw("pat", reveal=iris(1.0, kind="dive"))])))
    assert np.abs(out1 - src(pattern())).max() <= TOL
    gone = shot(env, plan(layer([draw("red", reveal=iris(1.0, kind="dive_out"))])))
    assert gone[45, 80] == pytest.approx([0.6, 0, 0], abs=TOL)        # flown into, dimmed to 60 %
    mid = shot(env, plan(layer([draw("mark", reveal=iris(0.5, kind="dive_out"))])))
    assert centroid(mid)[0] > 105                                       # zoomed about the centre


def test_morph_ends_exact_and_middle_mixed(env):
    old, new = src(pattern()), src(marker(100, 45))
    out0 = shot(env, plan(layer([draw("pat"), draw("mark", reveal=iris(0.0, kind="morph"))])))
    out1 = shot(env, plan(layer([draw("pat"), draw("mark", reveal=iris(1.0, kind="morph"))])))
    assert np.abs(out0 - old).max() <= TOL and np.abs(out1 - new).max() <= TOL
    mid = shot(env, plan(layer([draw("pat"), draw("mark", reveal=iris(0.5, kind="morph"))])))
    assert np.abs(mid - old).mean() > 0.02 and np.abs(mid - new).mean() > 0.02


def iris_mask(progress, soft, x, y, w=W, h=H):
    """The iris mask the compositor uses, evaluated at pixel centres (row 0 = top)."""
    r, width = Compositor._iris(dict(progress=progress, soft=soft, x=x, y=y), dict(w=w, h=h))
    a = w / h
    px = ((np.arange(w) + 0.5) / w * 2 - 1) * a
    py = 1 - (np.arange(h) + 0.5) / h * 2
    d = np.hypot(px[None, :] - x * a, py[:, None] - y)
    e0, e1 = r - 0.5 * width, r + 0.5 * width
    t = np.clip((d - e0) / (e1 - e0), 0, 1)
    return 1 - t * t * (3 - 2 * t)


@pytest.mark.parametrize("origin", [(0.0, 0.0), (0.6, 0.5), (-0.9, -0.3)])
@pytest.mark.parametrize("soft", [0.0, 0.2])
def test_dive_incoming_picture_always_covers_the_opening(env, origin, soft):
    x, y = origin
    for p in (0.1, 0.25, 0.4, 0.6):
        out = shot(env, plan(layer([draw("pat", reveal=iris(p, soft, x, y, kind="dive_out")),
                                    draw("blue", reveal=iris(p, soft, x, y, kind="dive"))])))
        inside = iris_mask(p, soft, x, y) > 0.99
        assert inside.sum() > 10, (p, origin)
        # mask > 0.99 lets at most 1 % of the old picture through; a hole or the old picture would be ~1.0 off
        assert np.abs(out[inside] - np.array([0, 0, 1])).max() <= 0.01 + TOL, (p, origin, soft)


def test_dive_still_rushes_toward_the_viewer(env):
    """Early in a dive the incoming picture is drawn smaller than full size (the marker sits nearer the centre)."""
    full = centroid(shot(env, plan(layer([draw("mark")]))))
    early = shot(env, plan(layer([draw("mark", reveal=iris(0.1, 0.0, kind="dive"))])))
    m = early.sum(-1) > 0.5
    xs = np.nonzero(m)[1]
    assert xs.size and xs.mean() + 0.5 < full[0] - 3


# ---------------------------------------------------------------- effects
def glow_pattern(w=W, h=H):
    """A bright real-world-like frame: a horizontal ramp 0.05..0.85 with a few small saturated highlights."""
    a = np.repeat(np.linspace(0.05, 0.85, w)[None, :, None], h, 0).repeat(3, 2)
    a[..., 2] *= 0.8
    for cx, cy in ((30, 20), (90, 60), (130, 30)):
        a[cy - 3:cy + 3, cx - 3:cx + 3] = (1.0, 0.95, 0.9)
    return rgba(a)


def test_glow_at_defaults_keeps_detail(env):
    env["cache"].add("gp", glow_pattern())
    base = shot(env, plan(layer([draw("gp")])))
    d = {p.name: p.default for p in fx.EFFECTS["glow"]["params"]}
    out = shot(env, plan(layer([draw("gp", effects=[fxe("glow", **d)])])))
    strong = shot(env, plan(layer([draw("gp", effects=[fxe("glow", **dict(d, amount=1.0))])])))
    unclipped = base.max(-1) < 0.99
    newly = (out.max(-1) >= 0.99) & unclipped
    assert newly.sum() / unclipped.sum() < 0.02
    rise, rise_strong = out.mean() - base.mean(), strong.mean() - base.mean()
    assert 0.002 < rise < 0.06
    assert rise_strong > 1.5 * rise
    newly_s = (strong.max(-1) >= 0.99) & unclipped
    assert newly_s.sum() / unclipped.sum() < 0.10
    mid = strong[45, 40:120, 0]                                     # midtones still a ramp, not a flat plateau
    assert np.all(np.diff(mid) >= -1 / 255) and mid[-1] - mid[0] > 0.3


NEUTRAL = dict(glow=dict(amount=0.0), hue=dict(amount=0.0, saturation=1.0),
               levels=dict(brightness=1.0, contrast=1.0, gamma=1.0), kaleidoscope=dict(mix=0.0),
               displace=dict(amount=0.0), zoom=dict(amount=0.0), trails=dict(amount=0.0), rgb_split=dict(amount=0.0),
               edges=dict(amount=0.0), pixelate=dict(size=1), strobe=dict(amount=0.0), invert=dict(amount=0.0),
               tint=dict(amount=0.0), fly_tunnel=dict(mix=0.0), fly_plane=dict(mix=0.0), fly_sphere=dict(mix=0.0),
               fly_into=dict(mix=0.0), fly_torus=dict(mix=0.0))
STRONG = dict(glow=dict(amount=1.0, threshold=0.2, radius=0.8), hue=dict(amount=0.4, saturation=1.8),
              levels=dict(brightness=1.6, contrast=1.8, gamma=0.5), kaleidoscope=dict(folds=5, angle=0.1, mix=1.0),
              mirror=dict(mode=2, offset=0.1), displace=dict(amount=1.0, scale=8.0), zoom=dict(amount=0.8, x=0.3),
              trails=dict(amount=0.9, zoom=0.05, rotate=0.02, hue_drift=0.5), rgb_split=dict(amount=1.0, angle=0.1),
              edges=dict(amount=1.0, width=2.0), pixelate=dict(size=12), strobe=dict(amount=1.0, rate_beats=4, duty=0.05),
              invert=dict(amount=1.0), tint=dict(amount=1.0), fly_tunnel=dict(travel=1.0, twist=0.5, mix=1.0),
              fly_plane=dict(travel=1.0, heading=0.1, mix=1.0), fly_sphere=dict(yaw=0.3, pitch=0.2, fov=1.6, mix=1.0),
              fly_into=dict(travel=1.0, spin=0.3, x=0.2, mix=1.0),
              fly_torus=dict(travel=1.0, drift=0.3, relief=0.5, turn_x=0.2, mix=1.0))
# the effects added 2026-12-06 (their own tests are in test_stage_effects.py)
NEUTRAL.update(camera=dict(), blur=dict(radius=0.0), blur_dir=dict(amount=0.0), blur_radial=dict(amount=0.0), posterize=dict(mix=0.0),
               threshold=dict(mix=0.0), solarize=dict(mix=0.0), color=dict(), wave=dict(amp_x=0.0, amp_y=0.0),
               tile=dict(count_x=1, count_y=1), infinite_zoom=dict(amount=0.0), kaleido_polar=dict(mix=0.0),
               vignette=dict(amount=0.0), duotone=dict(mix=0.0), chroma_key=dict(mix=0.0), palette=dict(mix=0.0))
NEUTRAL.update(ripples=dict(), apart=dict())                         # at rest until something hits them (test_stage_flow_gl.py)
STRONG.update(ripples=dict(hit=1.0, strength=1.0, stream=1.0, stir=1.0, thickness=1.0), apart=dict(hit=1.0, strength=1.0, stir=1.0))
STRONG.update(camera=dict(amount=0.5, rotate=0.05, x=0.1), blur=dict(radius=0.8), blur_dir=dict(amount=1.0, angle=0.1), blur_radial=dict(amount=1.0, x=0.2),
              posterize=dict(levels=2), threshold=dict(level=0.4), solarize=dict(level=0.3),
              color=dict(hue=0.3, saturation=1.8, brightness=0.2, contrast=1.6), wave=dict(amp_x=1.0, amp_y=1.0, phase=0.3),
              tile=dict(count_x=3, count_y=2, mirror=1), infinite_zoom=dict(amount=0.9, zoom=0.15, rotate=0.5, x=0.2),
              kaleido_polar=dict(rings=3, parts=4, angle=0.1), vignette=dict(amount=1.0, size=0.2),
              duotone=dict(contrast=1.5), chroma_key=dict(hue=0.0, width=0.3), palette=dict(shift=0.3))


def fxe(typ, sel=None, **values):
    return dict(type=typ, values=values, selection=sel or dict(kind="all", values={}))


def test_every_registered_effect_has_a_shader_and_a_test_setting():
    assert set(fx.EFFECTS) == set(sh.EFFECTS) == set(STRONG)
    assert set(NEUTRAL) == set(fx.EFFECTS) - {"mirror"}          # mirror has no neutral setting


@pytest.mark.parametrize("typ", sorted(NEUTRAL))
def test_effect_neutral_returns_the_input(env, typ):
    base = shot(env, plan(layer([draw("pat")])))
    out = shot(env, plan(layer([draw("pat", effects=[fxe(typ, **NEUTRAL[typ])])], uid="n_" + typ)))
    assert np.abs(out - base).max() <= TOL


@pytest.mark.parametrize("typ", sorted(STRONG))
@pytest.mark.parametrize("where", ["clip", "layer"])
def test_effect_strong_changes_and_stays_in_range(env, typ, where):
    comp = env["comp"]
    e = [fxe(typ, **STRONG[typ])]
    for i in range(20 if typ == "ripples" else 3):                 # trails needs history; flights need motion; rings have to spread
        x = 0.1 * i
        p_fx = plan(layer([draw("pat", x=x, effects=e if where == "clip" else None)],
                          effects=e if where == "layer" else None, uid=f"s_{typ}_{where}"), beat=0.5 * i)
        out = shot(env, p_fx, comp)
    floats = internal_floats(comp)                                  # the RGBA16F buffers, not the 8-bit output
    base = shot(env, plan(layer([draw("pat", x=0.1 * i)]), beat=1.0))
    assert np.isfinite(floats).all() and floats.min() >= 0.0 and floats.max() <= 64.0, typ
    assert np.abs(out - base).mean() > 0.01, typ


def internal_floats(comp, size=(W, H)):
    """Every RGBA16F working buffer of the last frame at `size`, as float32 (for finiteness and range checks)."""
    tg = comp._targets[size]
    return np.concatenate([np.frombuffer(tg.tex[n].read(), np.float16).astype(np.float32)
                           for n in ("C0", "C1", "L0", "L1", "O0", "O1")])


def sel_invert(env, kind, cid="pat", **values):
    s = dict(kind=kind, values=values)
    return shot(env, plan(layer([draw(cid, effects=[fxe("invert", sel=s, amount=1.0)])])))


def test_luma_selection_restricts_invert(env):
    env["cache"].add("halves", rgba(np.concatenate([np.full((H, W // 2, 3), 0.1), np.full((H, W // 2, 3), 0.9)], 1)))
    out = sel_invert(env, "luma", "halves", lo=0.5, hi=1.0, soft=0.0)
    assert out[45, 20] == pytest.approx([0.1] * 3, abs=TOL) and out[45, 140] == pytest.approx([0.1] * 3, abs=TOL)
    out = sel_invert(env, "luma", "halves", lo=0.5, hi=1.0, soft=0.0, invert=1)
    assert out[45, 20] == pytest.approx([0.9] * 3, abs=TOL) and out[45, 140] == pytest.approx([0.9] * 3, abs=TOL)


def test_hue_selection_restricts_invert(env):
    a = np.zeros((H, W, 3))
    a[:, :W // 2] = (1, 0, 0)
    a[:, W // 2:] = (0, 1, 0)
    env["cache"].add("rg", rgba(a))
    out = sel_invert(env, "hue", "rg", center=0.0, width=0.1, soft=0.0, min_saturation=0.2)
    assert out[45, 20] == pytest.approx([0, 1, 1], abs=TOL) and out[45, 140] == pytest.approx([0, 1, 0], abs=TOL)
    out = sel_invert(env, "hue", "rg", center=0.0, width=0.1, soft=0.0, min_saturation=0.2, invert=1)
    assert out[45, 20] == pytest.approx([1, 0, 0], abs=TOL) and out[45, 140] == pytest.approx([1, 0, 1], abs=TOL)


def test_radial_selection_restricts_invert(env):
    ring = sel_invert(env, "radial", "red", radius=0.8, width=0.3, soft=0.0)
    assert ring[45, 80] == pytest.approx([1, 0, 0], abs=TOL)                  # inside the ring: untouched
    assert ring[45 - 29, 80] == pytest.approx([0, 1, 1], abs=TOL)             # on the ring (0.65 in r)
    disc = sel_invert(env, "radial", "red", radius=0.5, width=2.0, soft=0.0)
    assert disc[45, 80] == pytest.approx([0, 1, 1], abs=TOL) and disc[2, 2] == pytest.approx([1, 0, 0], abs=TOL)
    flip = sel_invert(env, "radial", "red", radius=0.5, width=2.0, soft=0.0, invert=1)
    assert flip[45, 80] == pytest.approx([1, 0, 0], abs=TOL) and flip[2, 2] == pytest.approx([0, 1, 1], abs=TOL)


def test_band_selection_restricts_invert(env):
    out = sel_invert(env, "band", "red", position=0.0, width=0.5, angle=0.0, soft=0.0)
    assert out[45, 80] == pytest.approx([0, 1, 1], abs=TOL) and out[45, 10] == pytest.approx([1, 0, 0], abs=TOL)
    cols = np.nonzero(out[45, :, 1] > 0.5)[0]
    assert cols.min() == pytest.approx(60, abs=1) and cols.max() == pytest.approx(99, abs=1)
    hor = sel_invert(env, "band", "red", position=0.0, width=0.5, angle=0.25, soft=0.0)
    assert hor[45, 10] == pytest.approx([0, 1, 1], abs=TOL) and hor[2, 80] == pytest.approx([1, 0, 0], abs=TOL)


def test_unknown_or_matte_selection_acts_as_whole_picture(env):
    out = sel_invert(env, "matte", "red", source_layer=1)
    assert out[45, 80] == pytest.approx([0, 1, 1], abs=TOL)
    assert env["comp"].stats()["notes"].get("matte_unavailable", 0) >= 1


def test_layer_selection_keys_out_dark_pixels(env):
    s = dict(kind="luma", values=dict(lo=0.5, hi=1.0, soft=0.0))
    out = shot(env, plan(layer([draw("red")], uid="under"),
                         layer([draw("halves")], blend="alpha", selection=s, uid="keyed")))
    assert out[45, 20] == pytest.approx([1, 0, 0], abs=TOL)                   # dark half keyed out: red shows
    assert out[45, 140] == pytest.approx([1.0, 0.9, 0.9], abs=TOL)                # alpha = max(rgb) = 0.9


# ---------------------------------------------------------------- stateful effects
def test_trails_persist_and_decay(env, ctx):
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False, **EXACT)
    try:
        e = [fxe("trails", amount=0.5)]
        shot(env, plan(layer([draw("mark", x=-0.5, effects=e)])), comp)              # marker at x=60
        out = shot(env, plan(layer([draw("mark", x=0.0, effects=e)])), comp)          # now at x=100
        assert out[45, 60] == pytest.approx([0.5] * 3, abs=TOL) and out[45, 100].min() > 0.99
        out = shot(env, plan(layer([draw("mark", x=0.0, effects=e)])), comp)
        assert out[45, 60] == pytest.approx([0.25] * 3, abs=TOL)
        assert comp.stats()["trails_pool"]["in_use"] == 1
        for _ in range(125):                                                       # unused: released to the pool
            comp.render(plan(), env["fbo"])
        assert comp.stats()["trails_pool"]["in_use"] == 0 and comp.stats()["states"] == 0
    finally:
        comp.release()


def test_trails_pool_cap(env, ctx):
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False)
    try:
        ls = [layer([draw("mark")], effects=[fxe("trails", amount=0.5)], uid=f"t{i}") for i in range(10)]
        shot(env, plan(*ls), comp)
        st = comp.stats()
        assert st["trails_pool"]["total"] == 8 and st["notes"]["trails_pool_full"] == 2
    finally:
        comp.release()


def flashes(env, comp, p_fn, frames=60):
    on, rises, prev = [], 0, None
    for i in range(frames):
        v = shot(env, p_fn(i), comp)[45, 80, 0] > 0.5
        if prev is not None and v and not prev:
            rises += 1
        prev = v
        on.append(v)
    return rises, on


@pytest.mark.parametrize("bpm", [120.0, 600.0, None])
def test_strobe_never_flashes_more_than_three_times_a_second(env, ctx, bpm):
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False)
    try:
        e = [fxe("strobe", amount=1.0, rate_beats=0.0625, duty=0.5)]
        b = (bpm or 300.0) / 60.0 / 60.0                                  # beats per frame at 60 fps

        def p_fn(i):
            p = plan(layer([draw("red", effects=e)]), beat=i * b, bpm=bpm, dt=1 / 60)
            if bpm is None:
                del p["bpm"]
            return p
        rises, on = flashes(env, comp, p_fn)
        assert 1 <= rises <= 3 and any(on) and not all(on)
        hostile, _ = flashes(env, comp, lambda i: plan(layer([draw("red", effects=e)]), beat=(i * 7.31) % 5,
                                                         bpm=bpm or 120.0, dt=1 / 60))
        assert hostile <= 3
    finally:
        comp.release()


def test_strobe_follows_the_beat_when_slow(env, ctx):
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False)
    try:
        e = [fxe("strobe", amount=1.0, rate_beats=1.0, duty=0.5)]
        rises, _ = flashes(env, comp, lambda i: plan(layer([draw("red", effects=e)]), beat=i * 2 / 60, bpm=120.0),
                           frames=120)
        assert rises in (3, 4)                                          # 4 beats in 2 s, one flash per beat
    finally:
        comp.release()


def test_fly_phase_advances_with_the_beat_and_is_deterministic(env, ctx):
    e = [fxe("fly_into", travel=0.37, mix=1.0)]
    outs = []
    for _ in range(2):
        comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False)
        try:
            for i in range(5):
                out = shot(env, plan(layer([draw("pat", effects=e)]), beat=i * 0.25), comp)
            outs.append(out)
        finally:
            comp.release()
    assert np.array_equal(outs[0], outs[1])
    first = shot(env, plan(layer([draw("pat", effects=e)], uid="fresh"), beat=0.0))
    assert np.abs(first - outs[0]).mean() > 0.005


def test_fly_into_is_seamless_when_the_phase_wraps(env, ctx):
    """travel 1 per beat: one beat later the picture is the same (one whole level deeper), and just before the
    wrap it is almost the same."""
    e = [fxe("fly_into", travel=1.0, ratio=4.0, spin=0.4, mix=1.0)]
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False)
    try:
        a = shot(env, plan(layer([draw("pat", effects=e)]), beat=10.0), comp)
        shot(env, plan(layer([draw("pat", effects=e)]), beat=10.5), comp)
        near = shot(env, plan(layer([draw("pat", effects=e)]), beat=10.995), comp)
        b = shot(env, plan(layer([draw("pat", effects=e)]), beat=11.0), comp)
        assert np.abs(a - b).max() <= 3 / 255
        assert np.abs(near - b).mean() <= 2 / 255
    finally:
        comp.release()


# ---------------------------------------------------------------- robustness
def test_malformed_plans_never_raise_and_are_counted(env):
    comp = env["comp"]
    nan = float("nan")
    bad = [None, 5, "x", {}, {"layers": "nope"}, {"layers": [None, 3, {}]},
           plan(dict(layer([draw("pat")]), opacity=nan)), plan(dict(layer([draw("pat")]), blend="glitter")),
           plan(dict(layer([draw("pat")]), draws="x")), plan(layer([None, {"clip_id": 7}, draw("pat", frame=nan)])),
           plan(layer([draw("pat", opacity="1")])), plan(layer([draw("pat", reveal={"kind": "warp"})])),
           plan(layer([draw("pat", effects=[{"type": "sparkle"}, None, {"type": "glow", "values": {"amount": nan}}])])),
           plan(layer([draw("pat", effects="x")], effects=[{"type": "zoom", "values": [1]}])),
           plan(layer([draw("pat", **{"x": nan, "scale": float("inf")})])),
           plan(layer([draw("pat")], selection={"kind": "spots"})), plan(layer([draw("pat")]), master=nan),
           plan(layer([draw("nope")])), plan(layer([draw("pat", reveal=dict(kind="iris", progress=nan))])),
           plan(*[layer([draw("pat")], uid=i) for i in range(200)])]
    before = comp.stats()["skipped_total"]
    for p in bad:
        comp.render(p, env["fbo"])
        comp.render_preview(p, env["fbo"])
    st = comp.stats()
    assert st["skipped_total"] - before >= 25
    for k in ("unknown_blend", "unknown_effect", "bad_value", "too_many_layers", "bad_layer_opacity", "bad_reveal"):
        assert st["skipped"].get(k, 0) > 0, k
    assert np.isfinite(shot(env, plan(layer([draw("pat")])))).all()


def test_shader_failure_raises_with_the_effect_name(ctx, env, monkeypatch):
    monkeypatch.setitem(sh.EFFECTS, "glow", "vec4 effect(vec4 c, vec2 t) { return oops; }")
    with pytest.raises(RuntimeError, match="fx_glow"):
        Compositor(ctx, env["cache"], size=(W, H), flash_limit=False)


def test_preview_renders_the_preview_list(env):
    p = plan()
    p["preview"] = [layer([draw("pat")])]
    env["comp"].render_preview(p, env["fbo"])
    assert np.abs(read(env["fbo"]) - src(pattern())).max() <= TOL


def test_resolve_path_feeds_cache_want(env, ctx):
    comp = Compositor(ctx, env["cache"], size=(W, H), resolve_path=lambda cid: f"/clips/{cid}.mov",
                      flash_limit=False)
    try:
        comp.render(plan(layer([draw("pat")])), env["fbo"])
        assert ("pat", "/clips/pat.mov") in env["cache"].wanted
    finally:
        comp.release()


def test_monitor_jpeg(env, ctx):
    from PIL import Image
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False)
    try:
        assert comp.monitor_jpeg("output") is None and comp.monitor_jpeg("preview") is None
        assert comp.monitor_jpeg("bogus") is None
        deadline = time.monotonic() + 3.0
        while comp.monitor_jpeg("output") is None and time.monotonic() < deadline:
            comp.render(plan(layer([draw("pat")])), env["fbo"])
            time.sleep(0.03)
        data = comp.monitor_jpeg("output")
        assert data is not None
        im = Image.open(io.BytesIO(data))
        assert im.format == "JPEG" and im.size[0] == 480
        a = np.asarray(im.convert("RGB"), float) / 255
        assert a[5, 5, 0] > 0.8 and a[5, 5, 1] < 0.25                   # red top-left: not flipped
    finally:
        comp.release()


def test_the_monitor_reads_nothing_back_while_nobody_watches(env, ctx):
    """Copying the picture back from the GPU costs the show frames: thumbnails are made only while a panel asks for them."""
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False)
    t = [100.0]
    comp.monitor.now = lambda: t[0]
    try:
        for _ in range(20):
            comp.render(plan(layer([draw("pat")])), env["fbo"])
            t[0] += 0.2
        assert comp.monitor.sizes() == {} and comp.monitor.encoded == 0          # never asked: no target, no readback
        comp.monitor_jpeg("output")                                               # a panel asks
        deadline = time.monotonic() + 3.0
        while comp.monitor_jpeg("output") is None and time.monotonic() < deadline:
            comp.render(plan(layer([draw("pat")])), env["fbo"])
            t[0] += 0.2
            time.sleep(0.03)
        assert comp.monitor_jpeg("output") is not None
        n = comp.monitor.encoded
        t[0] += 60.0                                                              # the panel went away a minute ago
        for _ in range(20):
            comp.render(plan(layer([draw("pat")])), env["fbo"])
            t[0] += 0.2
        time.sleep(0.3)
        assert comp.monitor.encoded <= n + 1                                      # at most the copy already in flight
    finally:
        comp.release()


def test_no_gl_allocation_after_warm_up(env, ctx):
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False)
    try:
        def p(i):
            ls = []
            for k, (a, b) in enumerate([("glow", "hue"), ("trails", "zoom"), ("fly_tunnel", "rgb_split"),
                                        ("strobe", "kaleidoscope")]):
                ls.append(layer([draw("pat", frame=0, effects=[fxe(a, **STRONG[a])]),
                                 draw("mark", opacity=0.5, reveal=iris((i % 60) / 60))],
                                effects=[fxe(b, **STRONG[b])], blend=fx.BLENDS[k], uid=k, opacity=0.8))
            return plan(*ls, beat=i / 30)
        for i in range(10):
            comp.render(p(i), env["fbo"])
            comp.render_preview(p(i), env["fbo"])
        n0 = comp.stats()["gl_objects_created"]
        for i in range(10, 600):
            comp.render(p(i), env["fbo"])
        assert comp.stats()["gl_objects_created"] == n0
        assert comp.stats()["skipped_total"] == 0
    finally:
        comp.release()


def test_stats_report_programs_and_vram(env):
    st = env["comp"].stats()
    assert st["programs"] == len(sh.all_fragments(FakeCache.SAMPLE_GLSL))
    assert st["vram_bytes"] >= 6 * W * H * 8


# ---------------------------------------------------------------- output flash limiter: the counting logic (no GL)
from stage.render import flashlimit as fl  # noqa: E402

FPS = 60.0


def square(t, hz):
    return 1.0 if math.floor(t * 2.0 * hz) % 2 == 0 else 0.0


def ref_transitions(series, th, dark=0.80):
    """Independent reference: opposing transitions of one series (running extreme, first one either way)."""
    out, lo, hi, direction, ext = [], None, None, 0, None
    for i, v in enumerate(series):
        if direction == 0:
            lo = v if lo is None else min(lo, v)
            hi = v if hi is None else max(hi, v)
            if v - lo >= th and lo < dark:
                direction, ext = 1, v
                out.append(i)
            elif hi - v >= th and v < dark:
                direction, ext = -1, v
                out.append(i)
            continue
        if direction == 1:
            ext = max(ext, v)
            if ext - v >= th and v < dark:
                direction, ext = -1, v
                out.append(i)
        else:
            ext = min(ext, v)
            if v - ext >= th and ext < dark:
                direction, ext = 1, v
                out.append(i)
    return out


def worst_window(frames_idx, start_s=0.35, fps=FPS):
    """Most transitions inside any one-second window that starts at or after start_s."""
    ts = np.asarray(frames_idx, float) / fps
    best = 0
    for t0 in ts[ts >= start_s - 1.0 / fps]:
        t0 = max(t0, start_s)
        best = max(best, int(((ts >= t0) & (ts < t0 + 1.0)).sum()))
    return best


def test_counter_matches_the_reference_and_the_definition():
    rng = np.random.default_rng(3)
    for _ in range(20):
        v = np.clip(np.cumsum(rng.normal(0, 0.08, 300)) * 0.3 + 0.4, 0, 1)
        assert fl.count_transitions(v, 0.1, 0.8) == ref_transitions(v, 0.1, 0.8)
    sq = [square(i / FPS, 5.0) for i in range(120)]
    assert len(fl.count_transitions(sq, 0.1, 0.8)) == 19                  # every flip after the first frame
    assert fl.count_transitions(np.linspace(0, 1, 120), 0.1, 0.8) == [12]  # a fade is one transition
    bright = [0.85 if square(i / FPS, 5.0) else 1.0 for i in range(120)]
    assert fl.count_transitions(bright, 0.1, 0.8) == []                   # darker state above 0.80: no flash
    tiny = [0.5 + 0.04 * square(i / FPS, 10.0) for i in range(120)]
    assert fl.count_transitions(tiny, 0.1, 0.8) == []


def run_logic(lum_fn, red_fn=None, seconds=3.0):
    lg = fl.LimiterLogic()
    hist = []
    for i in range(int(seconds * FPS)):
        t = i / FPS
        lum = lum_fn(t)
        lg.push(t, lum, red_fn(t) if red_fn else np.zeros(fl.CELLS))
        hist.append((t, lg.step(1 / FPS), lg.engaged))
    return lg, hist


def cells(frac, value):
    v = np.zeros(fl.CELLS)
    v[:int(round(frac * fl.CELLS))] = value
    return v


@pytest.mark.parametrize("hz", [5.0, 10.0, 30.0])
def test_logic_engages_within_the_detection_delay(hz):
    lg, hist = run_logic(lambda t: np.full(fl.CELLS, square(t, hz)), seconds=1.0)
    first = next(t for t, s, e in hist if e)
    assert first <= 0.32
    assert next(t for t, s, e in hist if s >= 1.0) <= first + 0.07


def test_logic_area_threshold_and_release():
    lg, hist = run_logic(lambda t: cells(0.4, square(t, 10.0)), seconds=1.0)
    assert hist[-1][2]
    lg, hist = run_logic(lambda t: cells(0.1, square(t, 10.0)), seconds=2.0)
    assert not any(e for _, _, e in hist)
    lg, hist = run_logic(lambda t: np.full(fl.CELLS, square(t, 10.0) if t < 1.0 else 1.0), seconds=4.0)
    assert hist[int(0.9 * FPS)][1] == 1.0
    assert hist[-1][1] == 0.0 and not hist[-1][2] and 0.6 < lg.engaged_s < 2.2
    assert next(t for t, s, e in hist if t > 1.0 and s == 0.0) <= 1.0 + 1.0 + fl.RELEASE_S + 0.05


def test_logic_leaves_allowed_content_alone():
    for fn in (lambda t: np.full(fl.CELLS, square(t, 2.0)),                     # 2 flashes a second: allowed
               lambda t: np.full(fl.CELLS, 1.0 if math.floor(t / 2.0) % 2 else 0.0),   # a cut every 2 s
               lambda t: np.full(fl.CELLS, min(t / 2.0, 1.0)),                  # a slow fade
               lambda t: np.full(fl.CELLS, 0.85 + 0.15 * square(t, 10.0))):     # bright flicker above 0.80
        _, hist = run_logic(fn, seconds=4.0)
        assert not any(e for _, _, e in hist)


def test_logic_limits_saturated_red():
    _, hist = run_logic(lambda t: np.zeros(fl.CELLS), lambda t: np.full(fl.CELLS, 0.3 * square(t, 10.0)), seconds=1.0)
    assert hist[-1][2]


# ---------------------------------------------------------------- review 2026-12-10 F-1: the limiter's onset (no GL)
def onset_sim(fps, lag, phase, pic, seconds=3.0, batch=2):
    """The full-field output luminance per frame, with the limiter's Python logic driven in the order of
    Compositor._limit: collect the measurements that have come back, step the strength and the envelope, measure this
    frame, start a readback every `batch` frames. lag: whole frames between the frame a readback starts and the frame
    whose poll returns it (0: the very next frame, the best a GPU can do). phase: which frame of a batch the strobe
    starts on. The held picture of a full field is the envelope itself (every pixel equals its cell mean)."""
    lg, env = fl.LimiterLogic(), fl.Envelope()
    dt, t = 1.0 / fps, 0.0
    tags, flying, out = [None] * phase, [], []
    for n in range(int(seconds * fps)):
        t += dt
        y = pic(n)
        for item in [x for x in flying if x[0] <= n]:
            flying.remove(item)
            for tag in item[1]:
                if tag is not None:
                    lg.push(tag[0], np.full(fl.CELLS, tag[1]), np.zeros(fl.CELLS))
                    env.push(tag[0], np.full(fl.CELLS, tag[1]))
        held_before = lg.strength > 0.0
        s = lg.step(dt)
        e = env.step(dt, holding=held_before and s > 0.0)
        tags.append((t, y))
        if len(tags) == batch:
            flying.append((n + 1 + lag, tags))
            tags = []
        out.append(y if s <= 0.0 else (1.0 - s) * y + s * float(e[0]))
    return out


def onset_worst(fps, lag, every=1):
    """Most output transitions inside any one-second window (from the very first frame: the onset counts), over both
    batch phases, both polarities of a black / white strobe that flips every `every` frames, and over what was shown
    before it started."""
    worst = 0
    for phase in (0, 1):
        for first in (0.0, 1.0):
            for before in (None, 0.0, 0.5, 1.0):           # a cold start, or a second of a still picture first
                n0 = int(fps) if before is not None else 0
                out = onset_sim(fps, lag, phase,
                                lambda n: before if n < n0 else (first if ((n - n0) // every) % 2 == 0 else 1.0 - first))
                worst = max(worst, worst_window(ref_transitions(out, fl.DELTA_Y, fl.DARK_MAX), start_s=0.0, fps=fps))
    return worst


@pytest.mark.parametrize("fps", [30, 60])
@pytest.mark.parametrize("lag", range(4))
def test_onset_passes_only_what_was_shown_before_the_measurement_came_back(fps, lag):
    """A strobe that flips on every frame (30 Hz at 60 fps). Three transitions must be measured before a cell counts as
    flashing; the third is read back with its batch (the same frame or, in the worse batch phase, one frame later)
    and arrives `lag` frames after that. What was shown until then cannot be taken back: 4 + lag transitions. From
    that frame on the hold is complete (no ramp) and starts at the strobe's own mean, so exactly ONE more transition
    follows (the step from the last strobe frame to the held picture) and none after it. Before this fix: 9, 9, 11, 11
    at 60 fps for lag 0..3 (the review's 4.5 flashes)."""
    assert onset_worst(fps, lag) <= 5 + lag


@pytest.mark.parametrize("fps", [30, 60])
@pytest.mark.parametrize("lag", [0, 1])
def test_onset_stays_within_three_flashes_a_second(fps, lag):
    assert onset_worst(fps, lag) <= 6                           # 6 transitions: 3 flashes, the most the rule allows


@pytest.mark.xfail(strict=True, reason="a readback 2 or 3 frames late: 6 or 7 transitions have been shown before the CPU can know, and "
                   "the hold adds one. Needs the hold decided on the GPU (compositor.py), see flashlimit's notes")
@pytest.mark.parametrize("fps", [30, 60])
@pytest.mark.parametrize("lag", [2, 3])
def test_onset_with_a_late_readback_is_still_over_three_flashes(fps, lag):
    assert onset_worst(fps, lag) <= 6


@pytest.mark.parametrize("fps, every", [(60, 2), (60, 3), (30, 2), (60, 6)])
@pytest.mark.parametrize("lag", range(4))
def test_onset_of_slower_strobes_stays_within_three_flashes_a_second(fps, every, lag):
    assert onset_worst(fps, lag, every) <= 6                    # 15, 10, 7.5 and 5 Hz


def test_a_hold_starts_at_full_strength():
    lg, hist = run_logic(lambda t: np.full(fl.CELLS, square(t, 30.0)), seconds=0.5)
    first = next(i for i, (t, s, e) in enumerate(hist) if e)
    assert hist[first][1] == 1.0 and all(s == 0.0 for _, s, _ in hist[:first])


def test_a_hold_starts_at_the_mean_of_the_flashing_not_at_what_was_shown_before():
    """One second of white, then a 30 Hz black / white strobe: the slow average still sits near white when the hold
    begins, and the envelope then crept down to the strobe's mean for seconds (one more transition on the way)."""
    ev = fl.Envelope(cells=3)
    duty = lambda i: 1.0 if i % 4 == 0 else 0.0                                 # noqa: E731  (a 25 % strobe)
    for i in range(60):
        ev.push(i / FPS, [1.0, 1.0, 0.3])
    for i in range(60, 68):
        ev.push(i / FPS, [float(i % 2), duty(i - 60), 0.3])
    e = ev.step(1 / FPS, holding=False).copy()
    assert e[0] == pytest.approx(0.5, abs=0.02) and e[1] == pytest.approx(0.25, abs=0.02)
    assert e[2] == pytest.approx(0.3)                                           # a cell that does not flash: as before
    for i in range(68, 128):                                                    # held for a second: it stays there
        ev.push(i / FPS, [float(i % 2), duty(i - 60), 0.3])
        h = ev.step(1 / FPS, holding=True)
        assert abs(h[0] - 0.5) < 0.05 and abs(h[1] - 0.25) < 0.05


# ---------------------------------------------------------------- output flash limiter: on the output pixels
LW, LH = 96, 54


@pytest.fixture(scope="module")
def lenv(ctx):
    cache = FakeCache(ctx)
    cache.add("white", flat((1, 1, 1), LW, LH))
    cache.add("red6", flat((0.6, 0, 0), LW, LH))
    cache.add("grey", flat((0.3, 0.3, 0.3), LW, LH))
    cache.add("pat", pattern(LW, LH))
    for name, frac in (("box40", 0.4), ("box10", 0.1)):
        a = np.zeros((LH, LW, 3))
        a[:, :int(round(frac * LW))] = 1.0
        cache.add(name, rgba(a))
    tex = ctx.texture((LW, LH), 4)
    return dict(ctx=ctx, cache=cache, fbo=ctx.framebuffer([tex]))


def sequence(lenv, plan_fn, seconds=2.0, limit=True, **opts):
    comp = Compositor(lenv["ctx"], lenv["cache"], size=(LW, LH), flash_limit=limit, **(opts or EXACT))
    out = []
    try:
        for i in range(int(seconds * FPS)):
            comp.render(plan_fn(i, i / FPS), lenv["fbo"], dt=1 / FPS)
            out.append(read(lenv["fbo"]))
        return np.stack(out), comp.stats()
    finally:
        comp.release()


def region_series(frames, cols=None):
    f = frames if cols is None else frames[:, :, cols]
    return fl.luminance(f).reshape(len(frames), -1).mean(1), fl.red_energy(f).reshape(len(frames), -1).mean(1)


def flashes_ok(frames, cols=None):
    lum, red = region_series(frames, cols)
    return (worst_window(ref_transitions(lum, fl.DELTA_Y, fl.DARK_MAX)) <= 6
            and worst_window(ref_transitions(red, fl.DELTA_RED, np.inf)) <= 6)


def lp(*layers, master=1.0, beat=0.0):
    return dict(beat=beat, bpm=120.0, dt=1 / FPS, master=master, layers=list(layers), preview=[])


def plain(cid, effects=None, uid="a", blend="add", opacity=1.0):
    return layer([draw(cid, effects=effects)], uid=uid, blend=blend, opacity=opacity)


WAYS = dict(
    plans=lambda hz: lambda i, t: lp(plain("white")) if square(t, hz) else lp(),
    invert=lambda hz: lambda i, t: lp(plain("white", [fxe("invert", amount=square(t, hz))])),
    master=lambda hz: lambda i, t: lp(plain("white"), master=square(t, hz)),
)


@pytest.mark.parametrize("hz", [5.0, 10.0, 30.0])
@pytest.mark.parametrize("way", sorted(WAYS))
def test_limiter_holds_full_screen_flashing_to_three_a_second(lenv, way, hz):
    frames, st = sequence(lenv, WAYS[way](hz))
    assert flashes_ok(frames), (way, hz)
    assert st["flash_limit"]["engaged_s"] > 1.0


def test_unlimited_flashing_really_breaks_the_rule(lenv):
    frames, _ = sequence(lenv, WAYS["plans"](10.0), limit=False)       # the measurement can fail
    assert not flashes_ok(frames)


def test_limiter_holds_two_staggered_strobes(lenv):
    e = [fxe("strobe", amount=1.0, rate_beats=0.0625, duty=0.5)]

    def p(i, t):
        ls = [plain("white", e, uid="s0")]
        if i >= 10:
            ls.append(plain("white", e, uid="s1"))
        return lp(*ls, beat=t * 2.0)
    frames, _ = sequence(lenv, p)
    assert flashes_ok(frames)


def test_limiter_area_rule(lenv):
    big, st = sequence(lenv, lambda i, t: lp(plain("box40")) if square(t, 10.0) else lp())
    assert flashes_ok(big, slice(0, int(0.4 * LW))) and st["flash_limit"]["engaged_s"] > 1.0
    p10 = lambda i, t: lp(plain("box10")) if square(t, 10.0) else lp()              # noqa: E731
    small, st = sequence(lenv, p10)
    ref, _ = sequence(lenv, p10, limit=False)
    assert st["flash_limit"]["engaged_s"] == 0.0 and np.abs(small - ref).max() <= 1 / 255


def test_limiter_holds_red_flashing(lenv):
    p = lambda i, t: lp(plain("red6")) if square(t, 10.0) else lp()                # noqa: E731
    ref, _ = sequence(lenv, p, limit=False)
    lum, red = region_series(ref)
    assert worst_window(ref_transitions(lum, 0.1)) == 0 and worst_window(ref_transitions(red, fl.DELTA_RED, np.inf)) > 6
    frames, st = sequence(lenv, p)
    assert flashes_ok(frames) and st["flash_limit"]["engaged_s"] > 1.0


CALM = dict(
    fade=lambda i, t: lp(plain("white", opacity=min(t / 3.0, 1.0))),
    pulse_2hz=lambda i, t: lp(plain("white")) if square(t, 2.0) else lp(),
    moving=lambda i, t: lp(layer([draw("pat", x=0.4 * math.sin(t * 2.0))])),
    cut_every_2s=lambda i, t: lp(plain("pat" if math.floor(t / 2.0) % 2 else "grey")),
)


@pytest.mark.parametrize("name", sorted(CALM))
def test_limiter_leaves_calm_content_untouched(lenv, name):
    frames, st = sequence(lenv, CALM[name], seconds=4.0)
    ref, _ = sequence(lenv, CALM[name], seconds=4.0, limit=False)
    assert st["flash_limit"]["engaged_s"] == 0.0
    assert np.abs(frames - ref).max() <= 1 / 255


def test_limiter_releases_after_the_flashing_stops(lenv):
    p = lambda i, t: (lp(plain("white")) if square(t, 10.0) else lp()) if t < 1.0 else lp(plain("pat"))   # noqa: E731
    frames, st = sequence(lenv, p, seconds=4.5)
    assert np.abs(frames[-1] - src(pattern(LW, LH))).max() <= 1 / 255
    assert not st["flash_limit"]["engaged"] and st["flash_limit"]["strength"] == 0.0
    assert 0.5 < st["flash_limit"]["engaged_s"] < 2.5


def test_limiter_allocates_nothing_after_warm_up(lenv):
    comp = Compositor(lenv["ctx"], lenv["cache"], size=(LW, LH))
    try:
        for i in range(600):
            t = i / FPS
            p = (lp(plain("white")) if square(t, 10.0) else lp()) if (i // 150) % 2 == 0 else lp(plain("pat"))
            comp.render(p, lenv["fbo"], dt=1 / FPS)
            if i == 20:
                n0 = comp.stats()["gl_objects_created"]
        st = comp.stats()
        assert st["gl_objects_created"] == n0 and st["flash_limit"]["engaged_s"] > 1.0
    finally:
        comp.release()


def test_limiter_is_not_applied_to_the_preview(lenv):
    comp = Compositor(lenv["ctx"], lenv["cache"], size=(LW, LH), **EXACT)
    try:
        for i in range(60):
            p = lp(plain("white")) if square(i / FPS, 10.0) else lp()
            p["preview"] = list(p["layers"])
            comp.render_preview(p, lenv["fbo"], dt=1 / FPS)
            if p["preview"]:
                assert read(lenv["fbo"]).min() > 0.99
        assert comp.stats()["flash_limit"]["engaged_s"] == 0.0
    finally:
        comp.release()


# ---------------------------------------------------------------- B1: the per-effect strobe cap's own bypasses
def test_strobe_cap_survives_the_same_clip_twice_in_a_transition(env, ctx):
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False)
    try:
        e = [fxe("strobe", amount=1.0, rate_beats=0.0625, duty=0.5)]
        rises, _ = flashes(env, comp, lambda i: plan(layer([draw("red", opacity=0.5, effects=e),
                                                            draw("red", opacity=0.5, effects=e)]), beat=i / 30))
        assert rises <= 3
    finally:
        comp.release()


def test_strobe_cap_is_shared_by_staggered_strobes(env, ctx):
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False)
    try:
        e = [fxe("strobe", amount=1.0, rate_beats=0.0625, duty=0.25)]

        def p(i):
            ls = [layer([draw("red", effects=e)], uid="a")]
            if i >= 10:
                ls.append(layer([draw("red", effects=e)], uid="b"))
            return plan(*ls, beat=i / 30)
        rises, _ = flashes(env, comp, p)
        assert rises <= 3
    finally:
        comp.release()


# ---------------------------------------------------------------- H5: no identifier shadows a GLSL built-in
GLSL_RESERVED = set("""
abs acos acosh all any asin asinh atan atanh ceil clamp cos cosh cross degrees determinant distance dot equal exp
exp2 faceforward floor fract greaterThan greaterThanEqual inverse inversesqrt isinf isnan length lessThan
lessThanEqual log log2 matrixCompMult max min mix mod modf noise normalize not notEqual outerProduct pow radians
reflect refract round roundEven sign sin sinh smoothstep sqrt step tan tanh texelFetch texture textureGrad
textureLod textureOffset textureProj textureSize transpose trunc dFdx dFdy fwidth emit EmitVertex
active asm cast class common double dvec2 dvec3 dvec4 enum extern external filter fixed fvec2 fvec3 fvec4 goto half
hvec2 hvec3 hvec4 inline input interface long namespace noinline output packed partition public sample
sampler3DRect short sizeof static superp template this typedef union unsigned using volatile patch subroutine
precise resource buffer shared coherent restrict readonly writeonly atomic_uint image1D image2D""".split())


def test_no_shader_identifier_shadows_a_builtin_or_reserved_word():
    import re
    decl = re.compile(r"\b(?:float|int|bool|vec[234]|ivec[234]|bvec[234]|mat[234]|sampler2D|sampler2DArray)\s+"
                      r"([A-Za-z_]\w*)")
    bad = []
    for name, src_ in sh.all_fragments(FakeCache.SAMPLE_GLSL).items():
        for m in decl.finditer(src_):
            if m.group(1) in GLSL_RESERVED:
                bad.append((name, m.group(1)))
    assert not bad


# ---------------------------------------------------------------- H6: fly_plane does not jump when its phase wraps
def test_fly_plane_is_continuous_across_the_phase_wrap(env, ctx):
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False)
    try:
        e = [fxe("fly_plane", travel=1.0, heading=0.125, fog=0.0, mix=1.0)]
        frames = [shot(env, plan(layer([draw("pat", effects=e)]), beat=k * 0.02), comp) for k in range(56)]
        steps = np.array([np.abs(frames[k + 1] - frames[k]).mean() for k in range(55)])
        assert steps.max() <= 3.0 * np.median(steps) + 2 / 255           # the phase wraps at beat 1.0: no jump
    finally:
        comp.release()


# ---------------------------------------------------------------- H7: glow is a smooth halo at 720p, not dots
def test_glow_at_720p_is_one_smooth_halo(ctx):
    """The review's case (a 4 x 4 dot, radius 0.8 at 1280 x 720) used to break into separate ghost dots with black
    gaps. Now the profile must fall away from the highlight with no second peak, for a dot and a larger star."""
    w, h = 1280, 720
    cache = FakeCache(ctx)
    for name, r in (("dot", 2), ("star", 8)):
        a = np.zeros((h, w, 3))
        a[h // 2 - r:h // 2 + r, w // 2 - r:w // 2 + r] = 1.0
        cache.add(name, rgba(a))
    comp = Compositor(ctx, cache, size=(w, h), flash_limit=False)
    fbo = ctx.framebuffer([ctx.texture((w, h), 4)])
    try:
        for name, r in (("dot", 2), ("star", 8)):
            comp.render(plan(layer([draw(name, effects=[fxe("glow", amount=1.0, radius=0.8, threshold=0.2)])])), fbo)
            row = read(fbo)[h // 2, :, 0]
            right = row[w // 2 + r:w // 2 + 200]
            assert np.all(np.diff(right) <= 1 / 255), name                    # no ghost peaks, no gaps
        assert right[8] > 0.04 and right[24] > 0.01 and right[40] > 0.0        # the star has a real halo
    finally:
        comp.release()


# ---------------------------------------------------------------- H8: an alpha layer does not pop at a transition
def test_alpha_blend_does_not_pop_when_a_transition_starts(env):
    """An opaque dark clip on an alpha layer, then the first frame of a fade to a clip WITH alpha: the picture must
    not jump (the layer-wide 'has alpha' switch used to flip every pixel's alpha at once)."""
    env["cache"].add("dim", flat((0.2, 0.2, 0.2)))
    hz = env["cache"].add("clear", np.zeros((H, W, 4), np.uint8))       # a fully transparent alpha clip
    hz.format, hz.has_alpha = "hap_alpha", True
    under = layer([draw("red")], uid="under")
    before = shot(env, plan(under, layer([draw("dim")], blend="alpha", uid="top")))
    start = shot(env, plan(under, layer([draw("dim", opacity=0.98), draw("clear", opacity=0.02)], blend="alpha",
                                        uid="top")))                     # the second frame of a fade
    assert np.abs(start - before).max() <= 0.02


# ---------------------------------------------------------------- M1: monitor and odd targets
def test_a_tall_narrow_target_never_raises_and_the_monitor_stays_small(env, ctx):
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False, **EXACT)
    try:
        tall = ctx.framebuffer([ctx.texture((8, 1000), 4)])
        comp.render(plan(layer([draw("pat")])), tall)
        comp.render(plan(layer([draw("pat")])), env["fbo"])
        assert all(max(s) <= 480 for s in comp.monitor.sizes().values())
        assert comp.timer.ok or comp.timer.ms is None
        assert np.abs(read(env["fbo"]) - src(pattern())).max() <= TOL
    finally:
        comp.release()


# ---------------------------------------------------------------- M2: readback never waits on the GPU
@pytest.mark.real_card("software OpenGL has finished before poll() is asked, so nothing is ever busy")
def test_readback_poll_never_waits_for_a_busy_gpu(ctx):
    from stage.render.readback import Readback
    from collections import Counter
    prog = ctx.program(vertex_shader=sh.VERTEX, fragment_shader="""#version 330
in vec2 uv; out vec4 f; uniform float n;
void main() { vec2 z = uv; for (int i = 0; i < int(n); i++) z = vec2(sin(z.x * 1.1 + z.y), cos(z.y * 0.9 - z.x));
f = vec4(z, 0.0, 1.0); }""")
    vao = ctx.vertex_array(prog, [])
    big = ctx.framebuffer([ctx.texture((1920, 1080), 4)])
    small = ctx.framebuffer([ctx.texture((64, 36), 4)])
    rb = Readback(ctx, Counter(), (64, 36))
    try:
        prog["n"].value = 2500
        big.use()
        vao.render(vertices=3)                                          # tens of milliseconds of GPU work
        small.use()
        vao.render(vertices=3)
        rb.start(small, "x")
        t0 = time.perf_counter()
        got = rb.poll()
        assert (time.perf_counter() - t0) < 0.005 and got == []         # not ready yet: nothing, at once
        ctx.finish()
        got = rb.poll()
        assert len(got) == 1 and got[0][0] == "x" and len(got[0][1]) == 64 * 36 * 4
    finally:
        rb.release()
        vao.release()
        prog.release()


# ---------------------------------------------------------------- M3: displace follows a driven speed smoothly
def test_displace_speed_changes_and_huge_beats_stay_smooth(env, ctx):
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False)
    try:
        def at(beat, speed):
            return shot(env, plan(layer([draw("pat", effects=[fxe("displace", amount=1.0, scale=4.0, speed=speed)])]),
                                  beat=beat), comp)
        a, b, c = at(1000.0, 1.0), at(1000.033, 1.0), at(1000.066, 1.05)
        steady, driven = np.abs(b - a).mean(), np.abs(c - b).mean()
        assert driven <= 3.0 * steady + 2 / 255
        x, y = at(3.0e6, 1.0), at(3.0e6 + 0.033, 1.0)
        assert 0.0 < np.abs(y - x).mean() <= 3.0 * steady + 2 / 255
    finally:
        comp.release()


# ---------------------------------------------------------------- M4: atan at the exact centre
def test_effects_are_defined_at_the_exact_centre_pixel(env, ctx):
    w, h = 161, 91
    cache = env["cache"]
    comp = Compositor(ctx, cache, size=(w, h), flash_limit=False)
    fbo = ctx.framebuffer([ctx.texture((w, h), 4)])
    try:
        comp.render(plan(layer([draw("pat", effects=[fxe("fly_tunnel", fog=1.0, radius=0.2, mix=1.0)])])), fbo)
        out = read(fbo)
        assert out[h // 2, w // 2].max() <= 0.05                       # the far end of a fogged tunnel is dark
        comp.render(plan(layer([draw("pat", effects=[fxe("kaleidoscope", folds=6, mix=1.0)])])), fbo)
        out = read(fbo)
        assert np.abs(out[h // 2, w // 2] - out[h // 2, w // 2 + 1]).max() <= 0.2
    finally:
        comp.release()


# ---------------------------------------------------------------- M5: no saturated or infinite values downstream
def test_stacked_levels_still_fade_with_the_master(env, ctx):
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False)
    try:
        hot = fxe("levels", brightness=2.0, contrast=2.0, gamma=0.2)
        out = shot(env, plan(layer([draw("pat", effects=[hot])], effects=[hot, hot]), master=0.001), comp)
        assert out.max() <= 0.02
        assert np.isfinite(internal_floats(comp)).all() and internal_floats(comp).max() <= 64.0
    finally:
        comp.release()


# ---------------------------------------------------------------- L5: morph displaces the same distance both ways
def test_morph_displacement_is_isotropic_on_screen(ctx):
    body = sh.BLEND_MORPH.replace("frag = mix(o, n * op, w);", "frag = vec4(off * res, 0.0, 1.0);")
    assert body != sh.BLEND_MORPH
    prog = ctx.program(vertex_shader=sh.VERTEX, fragment_shader=sh.fragment(body))
    vao = ctx.vertex_array(prog, [])
    w, h = 160, 90
    out = ctx.texture((w, h), 4, dtype="f4")
    fbo = ctx.framebuffer([out])
    xs, ys = np.meshgrid(np.arange(w) / w * (w / h), np.arange(h) / h)
    mags = []
    try:
        for ramp in (xs, ys):
            new = ctx.texture((w, h), 4, np.dstack([ramp, ramp, ramp, np.ones_like(ramp)]).astype("f4").tobytes(),
                              dtype="f4")
            old = ctx.texture((w, h), 4, np.zeros((h, w, 4), "f4").tobytes(), dtype="f4")
            new.use(0)
            old.use(1)
            for k, v in (("src", 0), ("lay", 1), ("op", 1.0), ("prog", 0.5), ("amp", 0.03), ("res", (w, h)),
                         ("aspect", w / h)):
                if k in prog:
                    prog[k].value = v
            fbo.use()
            vao.render(vertices=3)
            off = np.frombuffer(out.read(), "f4").reshape(h, w, 4)[h // 2, w // 2, :2]
            mags.append(np.hypot(*off))
            new.release()
            old.release()
        assert mags[0] == pytest.approx(mags[1], rel=0.05)
    finally:
        vao.release()
        prog.release()


# ---------------------------------------------------------------- L6: trails look the same at 30 and 60 fps
def test_trails_are_frame_rate_independent(env, ctx):
    res = []
    for fps in (30, 60):
        comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False)
        try:
            e = [fxe("trails", amount=0.98, rotate=0.02)]
            env["cache"].add("blink", np.stack([marker(100, 45), flat((0, 0, 0))]))   # frame 0 marker, 1 black
            for i in range(fps + 1):
                comp.render(plan(layer([draw("blink", frame=0 if i == 0 else 1, effects=e)])), env["fbo"],
                            dt=1.0 / fps)
            res.append(read(env["fbo"]))
        finally:
            comp.release()
    a, b = res
    assert a.max() > 0.1 and b.max() > 0.1
    assert abs(a.sum() - b.sum()) / b.sum() < 0.08                      # the same brightness left after 1 s
    ca, cb = centroid_w(a), centroid_w(b)
    assert np.hypot(ca[0] - cb[0], ca[1] - cb[1]) < 2.0                  # turned the same angle


def centroid_w(img):
    wgt = img.sum(-1)
    ys, xs = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    return (xs * wgt).sum() / wgt.sum(), (ys * wgt).sum() / wgt.sum()


# ---------------------------------------------------------------- L7: zero-size selections select nothing
def test_zero_size_radial_and_band_select_nothing(env):
    env["cache"].add("blackclip", flat((0, 0, 0)))
    for kind, vals in (("radial", dict(radius=0.0, width=2.0, soft=0.4)), ("radial", dict(radius=0.6, width=0.0, soft=0.4)),
                       ("band", dict(position=0.0, width=0.0, soft=0.4))):
        out = sel_invert(env, kind, "red", **vals)
        assert np.abs(out - np.array([1, 0, 0])).max() <= TOL, (kind, vals)
    near = sel_invert(env, "radial", "red", radius=0.01, width=2.0, soft=0.4)    # and no jump just above zero
    assert np.abs(near - np.array([1, 0, 0])).max() <= 0.06


# ---------------------------------------------------------------- M8: behaviours that had no test
def test_hue_selection_wraps_around_red(env):
    a = np.zeros((H, W, 3))
    a[:, :W // 2] = (1.0, 0.0, 0.06)                                    # hue ~0.99
    a[:, W // 2:] = (0.0, 1.0, 0.0)
    env["cache"].add("wrap", rgba(a))
    out = sel_invert(env, "hue", "wrap", center=0.02, width=0.05, soft=0.0, min_saturation=0.2)
    assert out[45, 20] == pytest.approx([0.0, 1.0, 1 - 0.06], abs=2 * TOL) and out[45, 140] == pytest.approx([0, 1, 0], abs=TOL)


def test_single_draw_transitions_degrade_cleanly(env):
    out = shot(env, plan(layer([draw("pat"), draw("not_loaded", reveal=iris(0.5))])))     # incoming not ready yet
    assert np.abs(out - src(pattern())).max() <= TOL
    out = shot(env, plan(layer([draw("red", reveal=iris(0.0))])))                          # a stop, fully closed
    assert out.max() == 0.0


def test_preview_monitor_jpeg_and_monitor_resize(env, ctx):
    from PIL import Image
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False)
    try:
        p = plan()
        p["preview"] = [layer([draw("pat")])]
        deadline = time.monotonic() + 3.0
        while comp.monitor_jpeg("preview") is None and time.monotonic() < deadline:
            comp.render_preview(p, env["fbo"])
            time.sleep(0.03)
        im = Image.open(io.BytesIO(comp.monitor_jpeg("preview")))
        assert im.size == (480, 270)
        square_fbo = ctx.framebuffer([ctx.texture((90, 90), 4)])
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            comp.render_preview(p, square_fbo)
            data = comp.monitor_jpeg("preview")
            if data and Image.open(io.BytesIO(data)).size == (480, 480):
                break
            time.sleep(0.03)
        assert Image.open(io.BytesIO(comp.monitor_jpeg("preview"))).size == (480, 480)
    finally:
        comp.release()


def test_trails_follow_a_target_resize_and_targets_are_recycled(env, ctx):
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False)
    try:
        e = [fxe("trails", amount=0.5)]
        for size in ((W, H), (80, 45), (120, 68), (100, 56), (W, H)):
            fbo = ctx.framebuffer([ctx.texture(size, 4)])
            comp.render(plan(layer([draw("mark", effects=e)])), fbo)
            assert np.isfinite(read(fbo)).all()
        st = comp.stats()
        assert len(comp._targets) <= 3 and st["trails_pool"]["total"] <= 2 and st["skipped_total"] == 0
    finally:
        comp.release()


def test_hap_alpha_and_hap_q_through_the_real_cache(ctx, tmp_path):
    from loopkit.encode import LoopWriter, find_ffmpeg
    from stage.decode.cache import ClipCache
    from stage.decode.loader import LoopLoader
    ff = find_ffmpeg()
    if not ff.hap:
        pytest.skip("no ffmpeg with a hap encoder")
    w, h = 64, 32
    fa = np.zeros((h, w, 4), np.uint8)
    fa[:, w // 2:] = (240, 240, 240, 255)                               # right half opaque white, left half clear
    fq = np.zeros((h, w, 3), np.uint8)
    fq[:h // 2] = (40, 200, 90)
    fq[h // 2:] = (210, 60, 160)
    paths = {}
    for name, codec, frame in (("alpha", "hap_alpha", fa), ("q", "hap_q", fq)):
        paths[name] = tmp_path / f"{name}.mov"
        with LoopWriter(ff.path, paths[name], (w, h), 24, codec, 2) as wr:
            for _ in range(2):
                wr.write(frame)
    loader = LoopLoader(max_workers=1)
    cache = ClipCache(ctx, loader)
    comp = Compositor(ctx, cache, size=(128, 64), resolve_path=lambda cid: paths.get(cid), flash_limit=False)
    fbo = ctx.framebuffer([ctx.texture((128, 64), 4)])
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            comp.render(plan(layer([draw("alpha")]), layer([draw("q")])), fbo)
            cache.service()
            if all(cache.get(c) is not None and cache.get(c).complete for c in ("alpha", "q")):
                break
            time.sleep(0.02)
        comp.render(plan(layer([draw("q")])), fbo)
        out = read(fbo)
        assert out[8, 64] == pytest.approx(np.array([40, 200, 90]) / 255, abs=0.08)
        assert out[56, 64] == pytest.approx(np.array([210, 60, 160]) / 255, abs=0.08)
        comp.render(plan(layer([draw("q")], uid="u"), layer([draw("alpha")], blend="alpha", uid="t")), fbo)
        out = read(fbo)
        assert out[8, 16] == pytest.approx(np.array([40, 200, 90]) / 255, abs=0.08)   # clear half: layer below
        assert out[8, 112].min() > 0.85                                               # opaque half: white
    finally:
        comp.release()
        cache.release()
        loader.close()


# ---------------------------------------------------------------- effect layers (no clip, only effects)
def fx_layer(effects, opacity=1.0, selection=None, uid="fx", blend="screen"):
    """A layer the transport marks as an effect layer: its effects act on everything composited below it."""
    return dict(layer=9, uid=uid, blend=blend, opacity=opacity, selection=selection or dict(kind="all", values={}),
                effects=effects, draws=[], fx_layer=True)


def test_a_stopped_clip_layer_with_effects_draws_nothing(env):
    """Only `fx_layer: true` makes an effect layer. A clip layer whose clip stopped (no draws) keeps its layer
    effects but must not start processing the layers below it."""
    base = shot(env, plan(*below_two()))
    stopped = dict(fx_layer([fxe("invert", amount=1.0)]))
    del stopped["fx_layer"]
    assert np.array_equal(shot(env, plan(*below_two(), stopped)), base)
    for flag in (False, 1, "true", None):
        assert np.array_equal(shot(env, plan(*below_two(), dict(stopped, fx_layer=flag))), base), flag
    marked = shot(env, plan(*below_two(), fx_layer([fxe("invert", amount=1.0)])))
    assert np.abs(marked - (1.0 - base)).max() <= TOL


def test_an_effect_layer_ignores_draws(env):
    base = shot(env, plan(*below_two()))
    fl_ = dict(fx_layer([fxe("invert", amount=1.0)]), draws=[draw("red")])
    out = shot(env, plan(*below_two(), fl_))
    assert np.abs(out - (1.0 - base)).max() <= TOL
    assert env["comp"].stats()["notes"].get("fx_layer_draws_ignored", 0) >= 1


def below_two():
    """Two layers whose sum stays within 0..1 (so the HDR composite equals what the screen shows)."""
    return [layer([draw("pat")], uid="a"), layer([draw("mark", opacity=0.3)], uid="b")]


def test_effect_layer_inverts_everything_below_it(env):
    base = shot(env, plan(*below_two()))
    out = shot(env, plan(*below_two(), fx_layer([fxe("invert", amount=1.0)])))
    assert np.abs(out - (1.0 - base)).max() <= TOL
    half = shot(env, plan(*below_two(), fx_layer([fxe("invert", amount=1.0)], opacity=0.5)))
    assert np.abs(half - 0.5).max() <= TOL                                   # the 50 % mix of a picture and its inverse
    tint = shot(env, plan(*below_two(), fx_layer([fxe("levels", brightness=0.5)], opacity=0.5)))
    assert np.abs(tint - 0.75 * base).max() <= TOL                            # a mix that is not degenerate
    none = shot(env, plan(*below_two(), fx_layer([fxe("invert", amount=1.0)], opacity=0.0)))
    assert np.array_equal(none, base)


def test_effect_layer_selections(env):
    base = shot(env, plan(*below_two()))
    disc = dict(kind="radial", values=dict(x=0.0, y=0.0, radius=0.5, width=2.0, soft=0.0))
    out = shot(env, plan(*below_two(), fx_layer([fxe("invert", amount=1.0)], selection=disc)))
    assert out[45, 80] == pytest.approx(1.0 - base[45, 80], abs=TOL) and np.array_equal(out[2, 2], base[2, 2])
    bright = dict(kind="luma", values=dict(lo=0.5, hi=1.0, soft=0.0))
    out = shot(env, plan(*below_two(), fx_layer([fxe("invert", sel=bright, amount=1.0)])))
    lum = base @ np.array([0.2126, 0.7152, 0.0722])
    hi, lo = lum > 0.55, lum < 0.45
    assert np.abs(out[hi] - (1.0 - base[hi])).max() <= TOL and np.abs(out[lo] - base[lo]).max() <= TOL


def test_effect_layer_in_the_middle_affects_only_layers_below(env):
    inv_pat = shot(env, plan(layer([draw("pat")], uid="a"), fx_layer([fxe("invert", amount=1.0)])))
    out = shot(env, plan(layer([draw("pat")], uid="a"), fx_layer([fxe("invert", amount=1.0)]),
                         layer([draw("mark")], uid="top")))
    expect = np.clip(inv_pat + src(marker(100, 45)), 0, 1)
    assert np.abs(out - expect).max() <= TOL


def test_empty_layer_without_enabled_effects_changes_nothing(env):
    base = shot(env, plan(*below_two()))
    assert np.array_equal(shot(env, plan(*below_two(), fx_layer([]))), base)
    off = dict(fxe("invert", amount=1.0), enabled=False)
    assert np.array_equal(shot(env, plan(*below_two(), fx_layer([off]))), base)


def test_trails_on_an_effect_layer_persist(env, ctx):
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False, **EXACT)
    try:
        t = fx_layer([fxe("trails", amount=0.5)])
        shot(env, plan(layer([draw("mark", x=-0.5)], uid="a"), t), comp)               # marker at x=60
        out = shot(env, plan(layer([draw("mark", x=0.0)], uid="a"), t), comp)          # now at x=100
        assert out[45, 60] == pytest.approx([0.5] * 3, abs=TOL) and out[45, 100].min() > 0.99
        assert any(k[2] == "below" for k in comp._state)
    finally:
        comp.release()


def test_preview_honours_effect_layers(env):
    p = plan()
    p["preview"] = [layer([draw("pat")], uid="a"), fx_layer([fxe("invert", amount=1.0)])]
    env["comp"].render_preview(p, env["fbo"])
    assert np.abs(read(env["fbo"]) - (1.0 - src(pattern()))).max() <= TOL


# ---------------------------------------------------------------- the real clip cache, end to end
def test_real_hap_clip_through_the_real_cache(ctx, tmp_path):
    from loopkit.encode import LoopWriter, find_ffmpeg
    from stage.decode.cache import ClipCache
    from stage.decode.loader import LoopLoader
    ff = find_ffmpeg()
    if not ff.hap:
        pytest.skip("no ffmpeg with a hap encoder")
    w, h, n = 64, 32, 3
    frames = []
    for i in range(n):
        f = np.zeros((h, w, 3), np.uint8)
        f[:h // 2] = (200, 40 + 60 * i, 30)
        f[h // 2:] = (30, 60, 220)
        frames.append(f)
    path = tmp_path / "tiny.mov"
    with LoopWriter(ff.path, path, (w, h), 24, "hap", n) as wr:
        for f in frames:
            wr.write(f)
    loader = LoopLoader(max_workers=1)
    cache = ClipCache(ctx, loader)
    comp = Compositor(ctx, cache, size=(128, 64), resolve_path=lambda cid: path)
    tex = ctx.texture((128, 64), 4)
    fbo = ctx.framebuffer([tex])
    try:
        p = plan(layer([draw("tiny", frame=2)]))
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            comp.render(p, fbo)
            cache.service()
            hd = cache.get("tiny")
            if hd is not None and hd.frames_ready == n:
                break
            time.sleep(0.02)
        comp.render(p, fbo)
        out = read(fbo)
        assert out[8, 64] == pytest.approx(np.array([200, 160, 30]) / 255, abs=0.06)    # top half, frame 2
        assert out[56, 64] == pytest.approx(np.array([30, 60, 220]) / 255, abs=0.06)
        assert comp.stats()["skipped_total"] == 0
    finally:
        comp.release()
        cache.release()
        loader.close()


# ---------------------------------------------------------------- motions: a clip drawn as travelling instances
from stage.render import motion as mo  # noqa: E402

QW = W / (2.0 * W / H)                  # pixels per q unit horizontally (= H / 2: q is square)
QH = H / 2.0


def q_to_px(x, y):
    return W / 2.0 + x * QH, H / 2.0 - y * QH


@pytest.fixture(scope="module")
def menv(env):
    cache = env["cache"]
    cache.add("sq", flat((1, 1, 1), 32, 32))                          # an opaque white square
    yy, xx = np.mgrid[0:32, 0:32]
    disc = np.hypot(xx - 15.5, yy - 15.5) < 13.0
    orb = np.zeros((32, 32, 4))
    orb[disc] = 1.0                                                   # straight alpha: white disc, clear corners
    ho = cache.add("orb", rgba(orb))
    ho.format, ho.has_alpha = "hap_alpha", True
    b = np.zeros((64, 64, 3))
    b[:] = (0, 0, 1)
    b[np.hypot(*np.mgrid[0:64, 0:64] - 31.5) < 9.6] = (1, 0, 0)       # a red centre (0.3 of the half) in blue
    cache.add("bull", rgba(b))
    cache.add("grey4", np.stack([flat((v, v, v), 32, 32) for v in (0.1, 0.3, 0.5, 0.7)]))
    return env


def mdraw(cid, kind, phase, opacity=1.0, reveal=None, effects=None, frame=0, tv=None, **mv):
    d = draw(cid, opacity, frame, reveal, effects, **(tv or {}))
    vals = {p.name: p.default for p in fx.MOTIONS.get(kind, dict(params=()))["params"]}
    vals.update(mv)
    d["motion"] = dict(kind=kind, values=vals, phase=phase)
    return d


def mshot(env, *draws, blend="add", under=None, comp=None, preview=False):
    ls = ([layer([draw(under)], uid="under")] if under else []) + [layer(list(draws), blend=blend, uid="m")]
    p = plan(*ls)
    c = comp or env["comp"]
    if preview:
        p["preview"] = p["layers"]
        c.render_preview(p, env["fbo"])
        return read(env["fbo"])
    return shot(env, p, c)


def lit(img, th=0.3):
    return img.sum(-1) > th


def blobs(mask):
    """Connected groups of lit pixels (4-neighbour): list of (pixel count, cx, cy)."""
    seen = np.zeros_like(mask, bool)
    out = []
    for y0, x0 in zip(*np.nonzero(mask)):
        if seen[y0, x0]:
            continue
        stack, pts = [(y0, x0)], []
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            pts.append((y, x))
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < mask.shape[0] and 0 <= xx < mask.shape[1] and mask[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True
                    stack.append((yy, xx))
        p = np.array(pts)
        out.append((len(pts), p[:, 1].mean() + 0.5, p[:, 0].mean() + 0.5))
    return out


PASS1 = dict(count=1, spread=0.0, size=0.2, bob=0.0, spin=0.0)


def test_motion_period_matches_the_transport():
    from stage import transport
    assert mo.MOTION_PERIOD == transport.MOTION_PERIOD


def test_motion_none_is_identical_to_no_motion(menv):
    base = shot(menv, plan(layer([draw("pat", x=0.2, scale=0.7)])))
    for m in (dict(kind="none", values={}, phase=0.0), dict(kind="none", values={"size": 9}, phase=float("nan")), None):
        d = draw("pat", x=0.2, scale=0.7)
        d["motion"] = m
        assert np.array_equal(shot(menv, plan(layer([d]))), base)


@pytest.mark.parametrize("angle,entry", [(0.0, "left"), (0.25, "bottom"), (0.5, "right"), (0.75, "top")])
def test_pass_enters_and_leaves_at_the_right_edges(menv, angle, entry):
    exit_ = dict(left="right", right="left", top="bottom", bottom="top")[entry]

    def band(img, side):
        m = lit(img)
        ys, xs = np.nonzero(m)
        assert len(xs), side
        return dict(left=xs.max() < 8, right=xs.min() >= W - 8, top=ys.max() < 8, bottom=ys.min() >= H - 8)[side]
    assert mshot(menv, mdraw("sq", "pass", 0.0, angle=angle, **PASS1)).max() == 0.0          # fully outside
    assert mshot(menv, mdraw("sq", "pass", 1.0 - 1e-4, angle=angle, **PASS1)).max() < 0.05
    assert band(mshot(menv, mdraw("sq", "pass", 0.03, angle=angle, **PASS1)), entry)
    assert band(mshot(menv, mdraw("sq", "pass", 0.97, angle=angle, **PASS1)), exit_)
    mid = mshot(menv, mdraw("sq", "pass", 0.5, angle=angle, **PASS1))
    assert centroid(mid) == pytest.approx((80, 45), abs=0.8)
    assert lit(mid).sum() == pytest.approx(18 * 18, rel=0.15)                  # size 0.2 = a fifth of the height


def test_pass_count_spreads_distinct_instances(menv):
    one = blobs(lit(mshot(menv, mdraw("sq", "pass", 0.5 + 1 / 16, **dict(PASS1, size=0.05)))))
    eight = blobs(lit(mshot(menv, mdraw("sq", "pass", 0.5 + 1 / 16, **dict(PASS1, size=0.05, count=8)))))
    assert len(one) == 1 and len(eight) == 8
    xs = sorted(b[1] for b in eight)
    assert np.ptp(np.diff(xs)) < 1.5                                           # evenly spaced
    assert all(abs(b[2] - 45) < 1 for b in eight)


def test_pass_spread_bob_spin_and_seed_change_the_picture(menv):
    base = mshot(menv, mdraw("sq", "pass", 0.4, **PASS1))
    for k, v in (("spread", 0.8), ("bob", 1.0), ("spin", 0.3)):
        assert np.abs(mshot(menv, mdraw("sq", "pass", 0.4, **dict(PASS1, **{k: v}))) - base).mean() > 0.002, k
    s1 = mshot(menv, mdraw("sq", "pass", 0.4, **dict(PASS1, spread=0.8, seed=1)))
    s2 = mshot(menv, mdraw("sq", "pass", 0.4, **dict(PASS1, spread=0.8, seed=2)))
    assert np.abs(s1 - s2).mean() > 0.002
    lap0 = centroid(mshot(menv, mdraw("sq", "pass", 0.4, **dict(PASS1, spread=0.8, seed=1))))
    lap1 = centroid(mshot(menv, mdraw("sq", "pass", 1.4, **dict(PASS1, spread=0.8, seed=1))))
    assert abs(lap0[1] - lap1[1]) > 1.0                                         # a new lane on the next lap


APP1 = dict(count=1, spread=0.0, far_fade=0.0, near_fade=0.0, spin=0.0)


def test_approach_grows_and_stays_on_axis(menv):
    areas = []
    for u in (0.1, 0.2, 0.3, 0.4, 0.5):
        img = mshot(menv, mdraw("sq", "approach", u, size=1.0, **APP1))
        areas.append(lit(img).sum())
        assert centroid(img) == pytest.approx((80, 45), abs=0.8), u
    assert all(b > a for a, b in zip(areas, areas[1:])), areas
    far = mshot(menv, mdraw("sq", "approach", 0.03, size=0.4, **dict(APP1, far_fade=0.02)))
    assert 0 < (far.sum(-1) > 0.05).sum() <= 4                                 # a few pixels far away
    _, _, hq, _, _, _ = mo.instances("approach", dict(APP1, x=0.0, y=0.0, size=0.4, count=1, seed=0), 0.999, W / H, 1.0)[0]
    assert hq > 3.0                                                            # several screens near the end


def test_approach_moves_out_along_its_lane_from_the_vanishing_point(menv):
    vals = dict(APP1, spread=1.0, seed=3, x=0.2, y=0.0)
    vp = q_to_px(0.2 * W / H, 0.0)
    dists, angles = [], []
    for u in (0.2, 0.3, 0.4, 0.45):
        cx, cy = centroid_w(mshot(menv, mdraw("sq", "approach", u, size=0.3, **vals)))
        dists.append(math.hypot(cx + 0.5 - vp[0], cy + 0.5 - vp[1]))
        angles.append(math.atan2(-(cy + 0.5 - vp[1]), cx + 0.5 - vp[0]))
    assert all(b > a for a, b in zip(dists, dists[1:])), dists
    x, y = mo.instances("approach", dict(vals, size=0.3, count=1), 0.45, W / H, 1.0)[0][:2]
    want = math.atan2(y, x - 0.2 * W / H)
    assert all(abs((a - want + math.pi) % (2 * math.pi) - math.pi) < 0.15 for a in angles[2:]), (angles, want)
    centred = mshot(menv, mdraw("sq", "approach", 0.45, size=0.3, **dict(vals, spread=0.0)))
    assert centroid(centred) == pytest.approx(vp, abs=0.8)


def test_approach_fades_hold_at_the_ends(menv):
    f = dict(APP1, far_fade=0.5, near_fade=0.5)
    assert mshot(menv, mdraw("sq", "approach", 0.02, size=2.0, **f)).max() <= 0.02
    assert 0.1 < mshot(menv, mdraw("sq", "approach", 0.15, size=2.0, **f)).max() < 0.35
    assert mshot(menv, mdraw("sq", "approach", 0.5, size=2.0, **f)).max() > 0.98
    assert mshot(menv, mdraw("sq", "approach", 0.995, size=2.0, **f)).max() <= 0.02
    for u in (0.0005, 0.9995):                                                  # fades at 0 still never pop
        assert mshot(menv, mdraw("sq", "approach", u, size=2.0, **APP1)).max() <= 0.03, u


def test_approach_nearer_covers_farther(menv):
    vals = dict(APP1, size=2.0)
    probe = (45, 80 + 22)                                       # in the far one's blue ring, the near one's red centre
    only_far = mshot(menv, mdraw("bull", "approach", 0.2, tv=dict(scale=4.0), **vals))
    assert only_far[probe] == pytest.approx([0, 0, 1], abs=0.05)
    both = mshot(menv, mdraw("bull", "approach", 0.2, tv=dict(scale=4.0), **dict(vals, count=2)))
    assert both[probe] == pytest.approx([1, 0, 0], abs=0.05)
    order = mo.instances("approach", dict(vals, count=6, x=0, y=0, seed=0), 0.3, W / H, 1.0)
    assert all(b[2] >= a[2] for a, b in zip(order, order[1:]))                  # drawn far to near


def test_recede_mirrors_approach(menv):
    for vals in (dict(APP1, count=3, size=0.6), dict(APP1, count=1, spread=0.6, seed=5, size=0.6)):
        for p in (0.15, 0.3, 0.55):
            a = mshot(menv, mdraw("sq", "approach", 1.0 - p, **vals))
            r = mshot(menv, mdraw("sq", "recede", p, **vals))
            assert np.abs(a - r).max() <= 2 * TOL, (vals, p)
    sizes = [lit(mshot(menv, mdraw("sq", "recede", p, **dict(APP1, size=1.0)))).sum() for p in (0.5, 0.6, 0.7, 0.8)]
    assert all(b < a for a, b in zip(sizes, sizes[1:])), sizes


ORB = dict(count=4, x=0.0, y=0.0, radius=0.5, tilt=0.0, size=0.08, spin=0.0, seed=0)


def test_orbit_is_evenly_spaced(menv):
    bs = blobs(lit(mshot(menv, mdraw("sq", "orbit", 0.0, **ORB))))
    assert len(bs) == 4
    ang = sorted(math.degrees(math.atan2(45 - b[2], b[1] - 80)) % 360 for b in bs)
    assert all(math.hypot(b[1] - 80, b[2] - 45) == pytest.approx(0.5 * QH, abs=1.0) for b in bs)
    assert np.diff(ang + [ang[0] + 360]) == pytest.approx([90] * 4, abs=3)
    moved = blobs(lit(mshot(menv, mdraw("sq", "orbit", 0.125, **ORB))))
    assert min(math.hypot(b[1] - 80 - 0.5 * QH, b[2] - 45) for b in moved) > 5   # the phase turns the ring


def test_orbit_front_is_larger_and_brighter_and_covers_the_back(menv):
    img = mshot(menv, mdraw("sq", "orbit", 0.75, **dict(ORB, count=2, tilt=0.8, size=0.15)))
    bs = sorted(blobs(lit(img, 0.3)), key=lambda b: b[2])
    assert len(bs) == 2
    back, front = bs                                                           # front is the lower one (tilt > 0)
    assert front[0] > 1.2 * back[0]
    assert img[int(front[2]), int(front[1])].max() > img[int(back[2]), int(back[1])].max() + 0.1
    over = mshot(menv, mdraw("sq", "orbit", 0.75, **dict(ORB, count=2, tilt=1.0, radius=0.15, size=0.2)))
    assert over[45, 80].min() > 0.95                                           # the bright front one is on top
    flip = mshot(menv, mdraw("sq", "orbit", 0.75, **dict(ORB, count=2, tilt=-0.8, size=0.15)))
    fb = sorted(blobs(lit(flip, 0.3)), key=lambda b: b[2])
    assert fb[0][0] > 1.2 * fb[1][0]                                           # negative tilt: the upper one is in front


def test_orbit_tilt_changes_the_ellipse(menv):
    def spans(tilt):
        bs = blobs(lit(mshot(menv, mdraw("sq", "orbit", 0.0, **dict(ORB, tilt=tilt)))))
        return np.ptp([b[1] for b in bs]), np.ptp([b[2] for b in bs])
    w0, h0 = spans(0.0)
    w1, h1 = spans(0.8)
    assert h0 == pytest.approx(w0, abs=1.5)
    assert h1 == pytest.approx(w0 * math.cos(0.8 * mo.TILT_MAX), abs=2.0) and w1 == pytest.approx(w0, abs=1.5)


DRIFT = dict(count=6, range=0.4, size=0.05, spin=0.0, seed=2)


def test_drift_stays_in_range_and_is_continuous(menv):
    reach = (0.4 + 0.05 * math.sqrt(2)) * QH + 1.0
    prev = None
    for p in np.linspace(0.0, 3.0, 31):
        img = mshot(menv, mdraw("sq", "drift", float(p), **DRIFT))
        ys, xs = np.nonzero(img.sum(-1) > 0.02)
        assert len(xs) and np.hypot(xs + 0.5 - 80, ys + 0.5 - 45).max() <= reach, p
    for p in (0.3, 0.9995, 1.4, 2.0 - 1 / 6):                                  # including instance wraps
        a = mshot(menv, mdraw("sq", "drift", p, **DRIFT))
        b = mshot(menv, mdraw("sq", "drift", p + 0.001, **DRIFT))
        assert np.abs(a - b).mean() < 0.004, p
    paths = [mo.instances("drift", dict(DRIFT, count=1), p, W / H, 1.0)[0][:2] for p in np.arange(0, 4, 0.0005)]
    steps = np.hypot(*np.diff(np.array(paths), axis=0).T)
    assert steps.max() < 0.01                                                  # no jump anywhere, laps included
    assert np.abs(np.array(paths[:2000]) - np.array(paths[2000:4000])).max() > 0.05   # a new path each lap


@pytest.mark.parametrize("kind", ["pass", "approach", "recede", "orbit", "drift"])
def test_no_pop_at_the_phase_wrap(menv, kind):
    vals = dict(count=5, size=0.3, spin=0.37)
    if kind == "orbit":
        vals["tilt"] = 0.6
    if kind == "pass":
        vals.update(bob=0.5, spread=0.5)
    pairs = [(mo.MOTION_PERIOD - 0.0005, 0.0005), (1.0 - 0.0005, 1.0 + 0.0005), (3.4 - 0.0005, 3.4 + 0.0005),
             (0.2 - 0.0005, 0.2 + 0.0005)]                                     # the wrap, instance wraps, and plain
    diffs = []
    for a, b in pairs:
        ia = mshot(menv, mdraw("orb", kind, a, **vals))
        ib = mshot(menv, mdraw("orb", kind, b, **vals))
        diffs.append((np.abs(ia - ib).mean(), np.abs(ia - ib).max()))
    assert max(d[0] for d in diffs) < 0.004, diffs
    assert max(d[1] for d in diffs) < 0.5, diffs


def test_motion_group_transform_reveal_and_blend(menv):
    mid = dict(PASS1)
    assert centroid(mshot(menv, mdraw("sq", "pass", 0.5, tv=dict(x=0.5), **mid))) == pytest.approx((120, 45), abs=0.8)
    assert centroid(mshot(menv, mdraw("sq", "pass", 0.5, tv=dict(y=0.5), **mid))) == pytest.approx((80, 22.5), abs=0.8)
    big = lit(mshot(menv, mdraw("sq", "pass", 0.5, tv=dict(scale=2.0), **mid))).sum()
    assert big == pytest.approx(4 * 18 * 18, rel=0.15)
    d = mo.instances("pass", dict(mid, angle=0.0, seed=0), 0.625, W / H, 1.0)[0][0] * QH
    turned = centroid(mshot(menv, mdraw("sq", "pass", 0.625, tv=dict(rotate=0.25), **mid)))
    assert turned == pytest.approx((80, 45 - d), abs=0.8)                      # a quarter turn: right becomes up
    full = mshot(menv, mdraw("sq", "pass", 0.5, **mid))
    assert mshot(menv, mdraw("sq", "pass", 0.5, reveal=iris(0.0), **mid)).max() == 0.0
    assert np.abs(mshot(menv, mdraw("sq", "pass", 0.5, reveal=iris(1.0), **mid)) - full).max() <= TOL
    assert np.abs(mshot(menv, mdraw("sq", "pass", 0.5, opacity=0.5, **mid)) - 0.5 * full).max() <= TOL
    big_orb = dict(mid, size=0.6)
    over = mshot(menv, mdraw("orb", "pass", 0.5, **big_orb), blend="alpha", under="red")
    assert over[45, 80] == pytest.approx([1, 1, 1], abs=TOL)                   # the object covers the layer below
    corner = (45 - 25, 80 - 25)                                                 # inside its square, outside the disc
    assert over[corner] == pytest.approx([1, 0, 0], abs=TOL) and over[2, 2] == pytest.approx([1, 0, 0], abs=TOL)
    ghost = mshot(menv, mdraw("orb", "pass", 0.5, opacity=0.5, **big_orb), blend="add", under="blue")
    assert ghost[45, 80] == pytest.approx([0.5, 0.5, 1.0], abs=TOL)
    keyed = mshot(menv, mdraw("sq", "pass", 0.5, **mid), blend="alpha", under="red")
    assert keyed[45, 80] == pytest.approx([1, 1, 1], abs=TOL) and keyed[2, 2] == pytest.approx([1, 0, 0], abs=TOL)


def test_motion_on_video_and_clip_effects_run_once(menv):
    out = mshot(menv, mdraw("grey4", "pass", 0.5, frame=2, **PASS1))
    assert out[45, 80] == pytest.approx([0.5] * 3, abs=TOL)
    inv = mshot(menv, mdraw("sq", "pass", 0.5, effects=[fxe("levels", brightness=0.5)], **dict(PASS1, count=3)))
    assert inv[lit(inv, 0.3)].max() == pytest.approx(0.5, abs=TOL)


def test_preview_draws_motions(menv):
    d = mdraw("orb", "approach", 0.37, **dict(count=6, spread=0.5, seed=4))
    live = mshot(menv, d, under="pat")
    prev = mshot(menv, d, under="pat", preview=True)
    assert np.array_equal(live, prev) and np.abs(live - mshot(menv, draw("pat"))).mean() > 0.002


def test_motion_with_bad_values_never_raises(menv):
    comp = menv["comp"]
    nan, inf = float("nan"), float("inf")
    before = comp.stats()["skipped_total"]
    bad = [mdraw("orb", "pass", nan, count=nan, size=inf, angle=-inf, spread=1e300),
           mdraw("orb", "approach", inf, x=nan, y=1e308, size=1e300, count=1e9, near_fade=-5),
           mdraw("orb", "orbit", 1e300, radius=inf, tilt=nan, spin=1e30),
           mdraw("orb", "drift", -1e-300, range=nan, count=-3),
           dict(draw("orb"), motion=dict(kind="warp", values={}, phase=0.0)),
           dict(draw("orb"), motion=dict(kind=["pass"], values={}, phase=0.0)),
           dict(draw("orb"), motion="pass"), dict(draw("orb"), motion=dict(kind="pass", values="x", phase="0"))]
    for d in bad:
        out = mshot(menv, d)
        assert np.isfinite(out).all()
    st = comp.stats()
    assert st["skipped_total"] - before >= 8
    assert st["skipped"].get("unknown_motion", 0) >= 2 and st["skipped"].get("motion_not_dict", 0) >= 1
    big = mshot(menv, mdraw("sq", "pass", 0.5, **dict(PASS1, count=500)))
    assert len(blobs(lit(big))) >= 1 and comp.stats()["instances_last"] <= 32


def test_motion_culls_instances_outside_and_allocates_nothing(menv, ctx):
    comp = Compositor(ctx, menv["cache"], size=(W, H), flash_limit=False)
    try:
        mshot(menv, mdraw("sq", "pass", 0.5, **dict(PASS1, count=32, size=0.05)), comp=comp)
        assert comp.stats()["instances_last"] == 32
        vals = dict(PASS1, count=32, size=0.05, spread=1.0, seed=7)
        mshot(menv, mdraw("sq", "pass", 0.5, tv=dict(scale=4.0), **vals), comp=comp)
        a, r = W / H, 4 * 0.05 * math.sqrt(2)
        want = sum(1 for x, y, *_ in mo.instances("pass", dict(vals, angle=0.0), 0.5, a, 1.0)
                   if abs(4 * x) - r < a and abs(4 * y) - r < 1.0)
        assert 0 < want < 24 and comp.stats()["instances_last"] == want         # lanes pushed off screen are culled
        for i in range(130):
            if i == 10:                                                         # after warm-up (monitors included)
                n0 = comp.stats()["gl_objects_created"]
            k = ("pass", "approach", "recede", "orbit", "drift")[i % 5]
            mshot(menv, mdraw("orb", k, i * 0.013, count=32), under="pat", comp=comp)
            p = plan()
            p["preview"] = [layer([mdraw("orb", k, i * 0.02, count=32)])]
            comp.render_preview(p, menv["fbo"])
        assert comp.stats()["gl_objects_created"] == n0 and comp.stats()["skipped_total"] == 0
    finally:
        comp.release()


def test_motion_on_a_one_frame_hap_alpha_image_through_the_real_cache(ctx, tmp_path):
    from PIL import Image
    from loopkit import ingest
    from loopkit.encode import LoopWriter, find_ffmpeg
    from stage.decode.cache import ClipCache
    from stage.decode.loader import LoopLoader
    ff = find_ffmpeg()
    if not ff.hap:
        pytest.skip("no ffmpeg with a hap encoder")
    img = np.zeros((64, 64, 4), np.uint8)
    img[np.hypot(*np.mgrid[0:64, 0:64] - 31.5) < 26] = (40, 230, 60, 255)    # an opaque green disc, clear corners
    Image.fromarray(img, "RGBA").save(tmp_path / "disc.png")
    clip = ingest.ingest_image(tmp_path / "disc.png", tmp_path / "lib", name="disc")
    paths = {"disc": clip.dir / clip.sidecar["video"], "bg": tmp_path / "bg.mov"}
    with LoopWriter(ff.path, paths["bg"], (64, 32), 24, "hap", 2) as wr:
        for _ in range(2):
            wr.write(np.full((32, 64, 3), (200, 30, 30), np.uint8))
    loader = LoopLoader(max_workers=1)
    cache = ClipCache(ctx, loader)
    comp = Compositor(ctx, cache, size=(W, H), resolve_path=lambda cid: paths.get(cid), flash_limit=False)
    fbo = ctx.framebuffer([ctx.texture((W, H), 4)])
    vals = dict(PASS1, size=0.6, count=1)
    p = plan(layer([draw("bg")], uid="bg"), layer([mdraw("disc", "pass", 0.5, frame=7.0, **vals)], blend="alpha", uid="m"))
    try:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            comp.render(p, fbo)
            cache.service()
            if all(cache.get(c) is not None and cache.get(c).complete for c in paths):
                break
            time.sleep(0.02)
        assert cache.get("disc").frames == 1 and cache.get("disc").format == "hap_alpha"
        comp.render(p, fbo)
        out = read(fbo)
        assert out[45, 80] == pytest.approx(np.array([40, 230, 60]) / 255, abs=0.06)    # the disc
        assert out[45 - 25, 80 - 25] == pytest.approx(np.array([200, 30, 30]) / 255, abs=0.06)   # clear corner
        assert out[2, 2] == pytest.approx(np.array([200, 30, 30]) / 255, abs=0.06)
        three = plan(layer([draw("bg")], uid="bg"),
                     layer([mdraw("disc", "orbit", 0.0, **dict(ORB, count=3, size=0.2))], blend="alpha", uid="m"))
        comp.render(three, fbo)
        green = (read(fbo)[..., 1] > 0.6) & (read(fbo)[..., 0] < 0.4)
        assert len(blobs(green)) == 3
        assert comp.stats()["skipped_total"] == 0
    finally:
        comp.release()
        cache.release()
        loader.close()


def measure_motion_cost(ctx, kind="approach", frames=120):
    """Mean and worst frame time (ms, ctx.finish() each frame) at 1280 x 720: a full-screen clip under 32 instances
    of a 256 x 256 alpha clip, against the same frame with the motion off."""
    w, h = 1280, 720
    cache = FakeCache(ctx)
    cache.add("bgp", pattern(w, h))
    yy, xx = np.mgrid[0:256, 0:256]
    o = np.zeros((256, 256, 4))
    o[np.hypot(xx - 127.5, yy - 127.5) < 110] = (1.0, 0.8, 0.4, 1.0)
    ho = cache.add("orb256", rgba(o))
    ho.format, ho.has_alpha = "hap_alpha", True
    comp = Compositor(ctx, cache, size=(w, h), flash_limit=False)
    fbo = ctx.framebuffer([ctx.texture((w, h), 4)])
    res = {}
    try:
        for name, on in (("off", False), ("on", True)):
            ts = []
            for i in range(frames + 10):
                d = mdraw("orb256", kind, i * 0.004, count=32, spread=0.6, size=0.4) if on else draw("orb256")
                p = plan(layer([draw("bgp")], uid="bg"), layer([d], blend="alpha", uid="m"))
                t0 = time.perf_counter()
                comp.render(p, fbo)
                ctx.finish()
                if i >= 10:
                    ts.append((time.perf_counter() - t0) * 1000.0)
            res[name] = (float(np.mean(ts)), float(np.max(ts)))
        res["instances"] = comp.stats()["instances_last"]
        return res
    finally:
        comp.release()


@pytest.mark.real_card("a limit of milliseconds a frame")
def test_32_instances_at_720p_are_cheap(ctx):
    r = measure_motion_cost(ctx)
    mean_on, worst_on = r["on"]
    mean_off, _ = r["off"]
    assert mean_on < 6.0 and worst_on < 30.0, r          # measured on a GTX 1650 Ti: about 2 ms mean, 5 ms worst
    assert mean_on - mean_off < 3.0, r


# ---------------------------------------------------------------- the screen (default framebuffer), last in the file
def test_render_to_the_screen_of_a_hidden_window(ctx):
    """target=None draws into the default framebuffer at its viewport size. The window is created hidden and
    unfocused and is never shown."""
    glfw = pytest.importorskip("glfw")
    if not glfw.init():
        pytest.skip("glfw cannot initialise")
    win = None
    try:
        glfw.default_window_hints()
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        glfw.window_hint(glfw.FOCUSED, glfw.FALSE)
        glfw.window_hint(glfw.FOCUS_ON_SHOW, glfw.FALSE)
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, glfw.TRUE)
        win = glfw.create_window(320, 180, "stage-render-test", None, None)
        if not win:
            pytest.skip("glfw cannot create a window")
        glfw.make_context_current(win)
        wctx = moderngl.create_context(require=330)
        cache = FakeCache(wctx)
        fw, fh = glfw.get_framebuffer_size(win)
        cache.add("pat", pattern(fw, fh))
        comp = Compositor(wctx, cache, size=(fw, fh), **EXACT)
        try:
            wctx.screen.viewport = (0, 0, fw, fh)
            comp.render(plan(layer([draw("pat")])), None)
            wctx.finish()
            a = np.frombuffer(wctx.screen.read(viewport=(0, 0, fw, fh), components=3), np.uint8)
            img = a.reshape(fh, fw, 3)[::-1].astype(float) / 255
            assert comp.stats()["skipped_total"] == 0
            assert img[3, 3] == pytest.approx([1, 0, 0], abs=TOL)            # red marker top-left
            assert img[fh - 4, fw - 4] == pytest.approx([1, 1, 1], abs=TOL)  # white bottom-right
            assert np.abs(img - src(pattern(fw, fh))).max() <= TOL
            w2, h2 = fw // 2, fh // 2                                         # a smaller viewport next frame
            wctx.screen.viewport = (0, 0, w2, h2)
            comp.render(plan(layer([draw("pat")])), None)
            wctx.finish()
            b = np.frombuffer(wctx.screen.read(viewport=(0, 0, w2, h2), components=3), np.uint8)
            img2 = b.reshape(h2, w2, 3)[::-1].astype(float) / 255
            assert img2[2, 2] == pytest.approx([1, 0, 0], abs=TOL)
            assert img2[h2 - 3, w2 - 3] == pytest.approx([1, 1, 1], abs=TOL)
            assert comp.stats()["size_last"] == (w2, h2)
            w3, h3 = fw // 2, fh                                              # another aspect: cover crops, no squeeze
            wctx.screen.viewport = (0, 0, w3, h3)
            comp.render(plan(layer([draw("pat")])), None)
            wctx.finish()
            c3 = np.frombuffer(wctx.screen.read(viewport=(0, 0, w3, h3), components=3), np.uint8)
            img3 = c3.reshape(h3, w3, 3)[::-1].astype(float) / 255
            assert comp.stats()["size_last"] == (w3, h3)
            assert img3[2, 2] == pytest.approx([0.15] * 3, abs=TOL)          # the red corner is cropped away
            if fw % 4 == 0:
                assert np.abs(img3 - src(pattern(fw, fh))[:, fw // 4:fw // 4 + w3]).max() <= TOL
            assert comp.stats()["skipped_total"] == 0
        finally:
            comp.release()
            wctx.release()
    finally:
        if win:
            glfw.destroy_window(win)
        glfw.terminate()
        try:
            ctx.__enter__()                       # make the shared standalone context current again
        except Exception:
            pass


# ---------------------------------------------------------------- recording hook (stage.recorder draws the final pass again)
def test_final_output_redraws_the_finished_screen_picture_into_another_target(ctx):
    cache = FakeCache(ctx)
    cache.add("pat", pattern())
    comp = Compositor(ctx, cache, size=(W, H))                       # the screen path: limiter on
    try:
        assert comp.final_output is None
        target = ctx.framebuffer([ctx.texture((W, H), 4)])
        comp.render(plan(layer([draw("pat")]), master=0.8), target)
        fn, size = comp.final_output
        assert size == (W, H)
        copy = ctx.framebuffer([ctx.texture((W, H), 4)])
        fn(copy, (W, H))
        assert np.array_equal(read(copy), read(target))              # the same picture: master and limiter included
        comp.render_preview(plan(layer([draw("pat")])), ctx.framebuffer([ctx.texture((W, H), 4)]))
        assert comp.final_output[0] is fn                            # the preview never replaces it
        wide = ctx.framebuffer([ctx.texture((2 * W, H), 4)])
        wide.clear(0.0, 0.0, 0.0, 1.0)
        wide.viewport = (W // 2, 0, W, H)
        fn(wide, (W, H))                                             # letterboxed into a wider frame
        wide.viewport = (0, 0, 2 * W, H)
        a = read(wide)
        assert np.array_equal(a[:, W // 2:W // 2 + W], read(target)) and a[:, :W // 2].max() == 0.0
    finally:
        comp.release()


# ================================================================ output quality pass (review of 2026-12-06, Part 2)
def hue_deg(rgb):
    import colorsys
    return np.array([colorsys.rgb_to_hsv(*p)[0] for p in np.asarray(rgb, float).reshape(-1, 3)]) * 360.0


def sat(c):
    c = np.asarray(c, float)
    return (c.max() - c.min()) / max(c.max(), 1e-9)


@pytest.fixture(scope="module")
def qenv(ctx):
    """Clips for the output-stage tests. These compositors use the DEFAULT output stage unless a test says not."""
    cache = FakeCache(ctx)
    cache.add("neon", flat((0.9, 0.25, 0.55)))
    cache.add("cyan", flat((0.05, 0.85, 0.95)))
    cache.add("calm", rgba(src(pattern()) * 0.8))                       # never above 0.8
    cache.add("dark_ramp", rgba(np.repeat(np.linspace(0, 24 / 255, W)[None, :, None], H, 0).repeat(3, 2)))
    cache.add("red", flat((1, 0, 0)))
    cache.add("blue", flat((0, 0, 1)))
    cache.add("pat", pattern())
    dot = np.zeros((H, W, 3))
    dot[42:48, 77:83] = 1.0
    cache.add("dot", rgba(dot))
    return dict(ctx=ctx, cache=cache, fbo=ctx.framebuffer([ctx.texture((W, H), 4)]))


class QComp:
    """A compositor for one test (released afterwards); the monitor is quietened so pass counts are exact."""

    def __init__(self, ctx, cache, size=(W, H), **opts):
        self.comp = Compositor(ctx, cache, size=size, **dict(dict(flash_limit=False), **opts))

    def __enter__(self):
        return self.comp

    def __exit__(self, *a):
        self.comp.release()


def quiet(comp):
    comp.monitor.period = math.inf       # the monitor's own pass would land in passes_last now and then
    return comp


# ---------------------------------------------------------------- Part 2 #3: aperture
def test_aperture_with_its_own_fade_crossfades_inside_the_circle(env):
    """The review's black disc. Cause (in the plan, stage/transport.py): an aperture multiplies the incoming clip's
    opacity by the progress, and an iris REPLACES the picture inside its circle, so the inside shows a dimmed clip
    over nothing. A reveal may now carry its own `fade` (inside the circle, mix in by this much); with fade =
    progress and the clip's own opacity, the inside is a crossfade and nothing goes dark."""
    red, blue = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
    today = two(env, iris(0.2, soft=0.35), op_new=0.2)                  # the plan as the transport sends it today
    assert today[45, 80].max() < 0.25                                   # a dark centre: the reported defect
    for p in (0.2, 0.5, 0.8):
        out = two(env, dict(iris(p, soft=0.35), fade=p))
        assert out[45, 80] == pytest.approx(red * (1 - p) + blue * p, abs=TOL), p
        assert out.max(-1).min() >= 0.5 - TOL, p                          # nowhere darker than a 50/50 crossfade
    assert np.abs(two(env, dict(iris(1.0, soft=0.35), fade=1.0)) - blue).max() <= TOL
    assert np.abs(two(env, dict(iris(0.0, soft=0.35), fade=0.0)) - red).max() <= TOL


# ---------------------------------------------------------------- Part 2 #1: soft highlights; #2: dither
def stack(cid, n=3):
    return plan(*[layer([draw(cid)], uid=f"s{k}") for k in range(n)])


def test_soft_highlights_keep_the_hue_of_an_additive_stack(qenv):
    with QComp(qenv["ctx"], qenv["cache"]) as soft, QComp(qenv["ctx"], qenv["cache"], **EXACT) as hard:
        for cid, c in (("neon", (0.9, 0.25, 0.55)), ("cyan", (0.05, 0.85, 0.95))):
            ref = hue_deg(c)[0]
            s_out = shot(qenv, stack(cid), soft)[45, 80]
            h_out = shot(qenv, stack(cid), hard)[45, 80]
            assert abs(hue_deg(h_out)[0] - ref) > 5.0, cid                    # the hard clip turns the hue
            assert abs(hue_deg(s_out)[0] - ref) < 2.0, (cid, s_out)           # the shoulder keeps it
            assert s_out.max() > 0.97                                         # as bright as the display goes
            assert sat(s_out) >= 0.75 * sat(c), (cid, s_out)                  # neon stays neon, not white


def test_soft_highlights_and_dither_leave_calm_content_within_one_step(qenv):
    p = plan(layer([draw("calm")]))
    with QComp(qenv["ctx"], qenv["cache"]) as dflt, QComp(qenv["ctx"], qenv["cache"], **EXACT) as exact, \
            QComp(qenv["ctx"], qenv["cache"], dither=False) as soft_only:
        a, b = shot(qenv, p, dflt), shot(qenv, p, exact)
        assert np.abs(a - b).max() <= 1 / 255 + 1e-9                          # dither: +/- 1 LSB at most
        assert abs((a - b).mean()) < 0.1 / 255                                # and no bias
        assert np.array_equal(shot(qenv, p, soft_only), b)                    # the shoulder alone: bit for bit
        black = shot(qenv, plan(), dflt)
        assert black.max() == 0.0                                             # black stays exactly black


def test_dither_breaks_up_banding_in_a_dark_gradient(qenv):
    p = plan(layer([draw("dark_ramp")]), master=0.37)                     # levels between the 8-bit steps
    ideal = np.round(np.linspace(0, 24, W)) * 0.37 / 255
    with QComp(qenv["ctx"], qenv["cache"]) as on, QComp(qenv["ctx"], qenv["cache"], **EXACT) as off:
        banded = shot(qenv, p, off)[..., 1]
        frames = [shot(qenv, p, on)[..., 1] for _ in range(4)]
    col_b, col_s = banded.mean(0), np.mean(frames, axis=0).mean(0)
    steps_b = len(np.unique(np.round(col_b * 255 * 64)))
    steps_s = len(np.unique(np.round(col_s * 255 * 64)))
    assert steps_s >= 4 * steps_b, (steps_b, steps_s)                       # flat bands become a smooth ramp
    assert np.abs(col_s - ideal).mean() < 0.5 * np.abs(col_b - ideal).mean()
    assert not np.array_equal(frames[0], frames[1])                         # the pattern moves every frame
    assert frames[0][:, :3].max() == 0.0                                    # exact black stays black


# ---------------------------------------------------------------- Part 2 #2: linear light, an option
def test_linear_light_fades_mix_light_and_effects_keep_their_meaning(qenv):
    with QComp(qenv["ctx"], qenv["cache"], **EXACT) as enc, \
            QComp(qenv["ctx"], qenv["cache"], linear_light=True, **EXACT) as lin:
        fade = plan(layer([draw("red", opacity=0.5), draw("blue", opacity=0.5)]))
        assert shot(qenv, fade, enc)[45, 80] == pytest.approx([0.5, 0, 0.5], abs=TOL)        # the approved look
        assert shot(qenv, fade, lin)[45, 80] == pytest.approx([0.7354, 0, 0.7354], abs=TOL)  # half the light
        one = plan(layer([draw("pat")]))
        assert np.abs(shot(qenv, one, lin) - shot(qenv, one, enc)).max() <= TOL            # one picture: same
        sel = dict(kind="luma", values=dict(lo=0.3, hi=1.0, soft=0.1))
        fx = plan(layer([draw("pat", effects=[fxe("invert", sel=sel, amount=1.0),
                                              fxe("levels", contrast=1.5, gamma=0.8)])]))
        assert np.abs(shot(qenv, fx, lin) - shot(qenv, fx, enc)).max() <= 2.5 / 255           # same controls
        g = plan(layer([draw("dot", effects=[fxe("glow", amount=1.0, radius=0.5, threshold=0.2)])]))
        ge, gl = shot(qenv, g, enc), shot(qenv, g, lin)
        assert gl[45, 92, 0] > ge[45, 92, 0] + 0.02                           # the blur averages light: wider halo


# ---------------------------------------------------------------- Part 2 #4: minification
def checker(w, h, k=1):
    c = (np.indices((h, w)).sum(0) % 2).astype(float)
    return rgba(np.kron(np.stack([c, c * 0.6 + 0.2, 1 - c], -1), np.ones((k, k, 1))))


def aliasing(ctx, effects, scale=1.0, **opts):
    """RMS difference between the 1x picture and a 4 x 4 supersampled reference of the same plan (float target)."""
    imgs = []
    for k in (1, 4):
        cache = FakeCache(ctx)
        cache.add("chk", checker(W, H, k))
        tex = ctx.texture((W * k, H * k), 4, dtype="f4")
        fbo = ctx.framebuffer([tex])
        with QComp(ctx, cache, size=(W * k, H * k), **dict(EXACT, **opts)) as comp:
            comp.render(plan(layer([draw("chk", scale=scale, effects=effects)])), fbo)
            a = np.frombuffer(fbo.read(components=4, dtype="f4"), np.float32).reshape(H * k, W * k, 4)[::-1, :, :3]
        fbo.release()
        tex.release()
        imgs.append(a.reshape(H, k, W, k, 3).mean((1, 3)))
    return float(np.sqrt(((imgs[0] - imgs[1]) ** 2).mean()))


MINIFY = dict(fly_plane=([fxe("fly_plane", travel=0.0, tilt=0.55, fog=0.0, mix=1.0)], 1.0),
              fly_tunnel=([fxe("fly_tunnel", travel=0.0, fog=0.0, mix=1.0)], 1.0),
              kaleidoscope=([fxe("kaleidoscope", folds=6, zoom=0.3, mix=1.0)], 1.0),
              zoom_out=([fxe("zoom", amount=-0.9)], 1.0),
              small_clip=([], 0.37))


@pytest.mark.parametrize("name", sorted(MINIFY))
def test_minified_pictures_do_not_alias(ctx, name):
    effects, scale = MINIFY[name]
    before = aliasing(ctx, effects, scale, filter_minified=False)
    after = aliasing(ctx, effects, scale)
    assert before > 0.05, (name, before)                                    # the shimmer is real without it
    assert after < 0.5 * before, (name, before, after)


# ---------------------------------------------------------------- Part 2 #5: glow selection acts on the emitters
def test_glow_with_a_luma_selection_spills_light_onto_dark_neighbours(qenv):
    sel = dict(kind="luma", values=dict(lo=0.5, hi=1.0, soft=0.1))
    away = dict(kind="radial", values=dict(x=-0.8, y=0.8, radius=0.2, width=2.0, soft=0.0))
    g = dict(amount=1.0, radius=0.3, threshold=0.2)
    with QComp(qenv["ctx"], qenv["cache"], **EXACT) as comp:
        keyed = shot(qenv, plan(layer([draw("dot", effects=[fxe("glow", sel=sel, **g)])])), comp)
        whole = shot(qenv, plan(layer([draw("dot", effects=[fxe("glow", **g)])])), comp)
        none = shot(qenv, plan(layer([draw("dot", effects=[fxe("glow", sel=away, **g)])])), comp)
        bare = shot(qenv, plan(layer([draw("dot")])), comp)
    assert keyed[45, 86].max() > 0.05                                       # the halo reaches the dark pixels
    assert np.abs(keyed - whole).max() <= 0.02           # the dot is the only emitter anyway (its filtered
                                                         # rim is half selected: a few steps less there)
    assert np.abs(none - bare).max() <= TOL                                 # nothing selected emits: no glow


# ---------------------------------------------------------------- Part 2 #6: frame blending
def fdraw(frame, pos, frames=4):
    return dict(draw("frames", frame=frame), position=pos, frames=frames)


def test_frame_blending_mixes_neighbouring_frames_by_position(env, ctx):
    on = env["comp"]                                                         # frame_blend is on by default
    v = lambda d, comp=on: shot(env, plan(layer([d])), comp)[45, 80]        # noqa: E731
    assert v(fdraw(2, 0.625)) == pytest.approx([0.6] * 3, abs=TOL)          # half way from frame 2 (0.5) to 3 (0.7)
    assert v(fdraw(3, 0.875)) == pytest.approx([0.4] * 3, abs=TOL)          # the last frame blends into the first
    assert v(fdraw(2, 0.0)) == pytest.approx([0.5] * 3, abs=TOL)            # a plan that sets frame alone: exact
    with QComp(ctx, env["cache"], frame_blend=False, **EXACT) as off:
        exact = shot(env, plan(layer([fdraw(2, 0.5)])))
        assert np.array_equal(exact, shot(env, plan(layer([fdraw(2, 0.5)])), off))   # on a frame: one sample
        assert v(fdraw(2, 0.625), off) == pytest.approx([0.5] * 3, abs=TOL)
    h = env["cache"].h["frames"]
    h.frames_ready = 3
    try:
        assert v(fdraw(2, 0.7)) == pytest.approx([0.5] * 3, abs=TOL)        # frame 3 not loaded yet: no blend
    finally:
        h.frames_ready = 4


# ---------------------------------------------------------------- Part 2 #7: straight-alpha fringes
def test_scaled_straight_alpha_sprites_have_no_dark_fringe(env):
    a = np.zeros((H, W, 4))
    a[25:65, 60:100] = (1.0, 0.0, 0.0, 1.0)
    hd = env["cache"].add("sprite", np.clip(np.round(a * 255), 0, 255).astype(np.uint8))
    hd.format, hd.format_id, hd.has_alpha = "hap_alpha", 1, True
    hd.tex.filter = (moderngl.LINEAR, moderngl.LINEAR)                     # the real cache filters linearly
    env["cache"].add("white", flat((1, 1, 1)))
    out = shot(env, plan(layer([draw("white")], uid="u"),
                         layer([draw("sprite", scale=1.37, rotate=0.03)], blend="alpha", uid="t")))
    edge = (out[..., 1] < 0.97) & (out[..., 1] > 0.03)                      # partly sprite, partly background
    assert edge.sum() > 40
    assert out[edge][:, 0].min() >= 1.0 - 2.0 / 255                         # red stays full: no dark rim


# ---------------------------------------------------------------- Part 2 #8: the held picture of the flash limiter
def test_flashlimit_envelope_moves_slowly_both_ways_and_snaps_when_free():
    ev = fl.Envelope(cells=2)
    for i in range(30):
        ev.push(i / FPS, [square(i / FPS, 10.0), 0.4])
    e0 = ev.step(1 / FPS, holding=False).copy()
    assert e0 == pytest.approx(ev.mean)                                     # nothing held: the average itself
    assert 0.25 < e0[0] < 0.75                                              # a strobe's average, not a dark frame
    ev.mean[:] = (1.0, 0.0)
    e1 = ev.step(1 / FPS, holding=True)
    assert np.abs(e1 - e0).max() <= fl.ENV_RATE / FPS + 1e-12                # either way, at most one rate step


def stripes(w, h, period=8, width=2, value=0.35):
    a = np.zeros((h, w, 3))
    a[:, (np.arange(w) % period) < width] = value
    return rgba(a)


def test_held_picture_keeps_fine_motion_and_never_locks_onto_a_dark_frame(lenv):
    cache = lenv["cache"]
    half = np.zeros((LH, LW, 3))
    half[:, :LW // 2] = 1.0
    cache.add("left_half", rgba(half))
    cache.add("stripes", stripes(LW, LH))
    cache.add("grey75", flat((0.75, 0.75, 0.75), LW, LH))

    def moving(i, t):                        # fine dim stripes drift on the right while the left half strobes
        ls = [layer([draw("stripes", x=0.5 + (i % 8) * 2.0 / LW)], uid="m")]   # 1 px a frame
        if square(t, 10.0):
            ls.append(layer([draw("left_half")], "lighten", uid="s"))
        return lp(*ls)
    ref, _ = sequence(lenv, moving, 3.0, limit=False)
    got, st = sequence(lenv, moving, 3.0)
    assert st["flash_limit"]["engaged_s"] > 1.5 and flashes_ok(got)
    right = slice(LW // 2 + 2, LW)
    di = np.diff(fl.luminance(ref[60:, :, right]), axis=0).ravel()
    do = np.diff(fl.luminance(got[60:, :, right]), axis=0).ravel()
    assert np.corrcoef(di, do)[0, 1] > 0.8                                  # the drift shows, frame by frame,
    assert do.std() > 0.25 * di.std()                                       # with a real share of its contrast
                                                                            # (the earlier hold: 0.035, a smear)

    strobe = lambda i, t: lp(plain("grey75")) if square(t, 10.0) else lp()  # noqa: E731
    ref, _ = sequence(lenv, strobe, 3.0, limit=False)
    got, st = sequence(lenv, strobe, 3.0)
    yin, yout = fl.luminance(ref).mean((1, 2)), fl.luminance(got).mean((1, 2))
    assert st["flash_limit"]["engaged_s"] > 1.5 and flashes_ok(got)
    assert yout[60:].mean() > 0.8 * yin[60:].mean()                         # the average light, not the dark phase


def test_black_inside_a_held_flashing_cell_stays_black(lenv):
    """Review 2026-12-10 F-2. White bars (3 of every 8 columns) flashing at 10 Hz on a black ground, as flashing text
    would: the held luminance was envelope + clamp(pixel - cell mean), which lit the black ground between the bars
    (measured here before the fix: 0.258 linear) for as long as the hold lasted."""
    lenv["cache"].add("bars", stripes(LW, LH, period=8, width=3, value=1.0))
    p = lambda i, t: lp(plain("bars")) if square(t, 10.0) else lp()            # noqa: E731
    ref, _ = sequence(lenv, p, 3.0, limit=False)
    got, st = sequence(lenv, p, 3.0)
    ground = (np.arange(LW) % 8) == 5                                           # well inside the black between two bars
    bar = (np.arange(LW) % 8) == 1
    assert fl.luminance(ref[:, :, ground]).max() == 0.0                         # never lit by the content
    assert st["flash_limit"]["engaged_s"] > 1.5 and flashes_ok(got)
    lit = fl.luminance(got[:, :, ground]).reshape(len(got), -1).max(1)
    print("black ground lit in frames", np.flatnonzero(lit > 1 / 255).tolist(), "to", round(float(lit.max()), 4))
    assert lit[30:].max() <= 1 / 255                                            # black for as long as the hold lasts
    # ... but for the hold's first frames when it begins in the strobe's dark phase: until the cell is next lit, a
    # black pixel may be the dark phase of what flashes there (showing those black would add a flash at the onset)
    assert np.count_nonzero(lit > 1 / 255) <= 3                                 # at most half a period of the strobe
    held = fl.luminance(got[90:][:, :, bar])
    assert held.min() > 0.1 and (held.max(0) - held.min(0)).max() < fl.DELTA_Y  # the bars are held as before: lit, steady
    assert pixel_flash_share(got, fl.DELTA_Y, fl.DARK_MAX, start_s=0.0) == 0.0  # no pixel over 3 flashes, onset included


def test_ground_that_has_shown_light_is_held_like_any_other_pixel(lenv):
    """The other half of F-2's fix: black ground keeps its black only until it first shows light. After that it is
    held (envelope + detail) for the rest of the hold and cannot drop back to black, or content that comes and goes
    could flash there. Left half: bars flashing at 10 Hz (the hold). Right: a white box on black from 1.0 to 2.5 s."""
    a = np.zeros((LH, LW, 3))
    a[:, (np.arange(LW) % 8 < 3) & (np.arange(LW) < LW // 2)] = 1.0
    lenv["cache"].add("bars_left", rgba(a))
    a = np.zeros((LH, LW, 3))
    a[:, 63:81] = 1.0                                                           # whole cells (3 px each)
    lenv["cache"].add("box_right", rgba(a))

    def p(i, t):
        ls = [plain("bars_left", uid="b")] if square(t, 10.0) else []
        if 60 <= i < 150:
            ls.append(layer([draw("box_right")], "lighten", uid="x"))
        return lp(*ls)
    got, st = sequence(lenv, p, 4.0)
    assert st["flash_limit"]["engaged_s"] > 3.0
    y = fl.luminance(got[:, :, 66:78]).reshape(len(got), -1)                    # inside the box
    assert y[30:60].max() <= 1 / 255                                            # ground before the box: black, though held
    assert y[140:150].min() > 0.1                                               # the box, held: it shows
    step = np.abs(np.diff(y[30:], axis=0)).max()
    print("largest frame-to-frame step inside the box while held:", round(float(step), 4))
    assert step <= 2 * fl.DETAIL_Y + 2 * fl.ENV_RATE / FPS                      # it comes and goes at the envelope's pace
    assert y[150:156].min() > 0.1                                               # gone from the content, not cut to black
    assert pixel_flash_share(got, fl.DELTA_Y, fl.DARK_MAX, start_s=0.0) == 0.0


@pytest.mark.parametrize("hz", [5.0, 10.0, 15.0, 30.0])
@pytest.mark.parametrize("way", sorted(WAYS))
def test_limiter_onset_on_the_gpu_stays_within_three_flashes(lenv, way, hz):
    """Review 2026-12-10 F-1, with the real measuring path (batches of two frames, fenced readback): the onset is
    counted too. Measured on the development GPU: 4 transitions at every rate (7 at 15 and 30 Hz before the fix)."""
    frames, st = sequence(lenv, WAYS[way](hz), 3.0)
    lum, _ = region_series(frames)
    assert worst_window(ref_transitions(lum, fl.DELTA_Y, fl.DARK_MAX), start_s=0.0) <= 6, (way, hz)
    assert st["flash_limit"]["strength"] == 1.0


@pytest.mark.parametrize("way", sorted(WAYS))
def test_limiter_guarantee_holds_with_the_default_output_stage(lenv, way):
    frames, st = sequence(lenv, WAYS[way](10.0), soft_highlights=True, dither=True)
    assert flashes_ok(frames) and st["flash_limit"]["engaged_s"] > 1.0


# ---------------------------------------------------------------- Part 2 #12: renderer-side cost
def test_neutral_effects_and_empty_selections_cost_no_pass(env, ctx):
    with QComp(ctx, env["cache"], **EXACT) as comp:
        quiet(comp)
        base = shot(env, plan(layer([draw("pat")], uid="nn")), comp)
        n0 = comp.stats()["passes_last"]
        assert n0 == 3                                                      # draw, composite, final
        for typ, vals in sorted(NEUTRAL.items()):
            e = [fxe(typ, **vals)]
            out = shot(env, plan(layer([draw("pat", effects=e)], effects=e, uid="nn_" + typ)), comp)
            assert comp.stats()["passes_last"] == n0, typ
            assert np.abs(out - base).max() <= TOL, typ
        nothing = (dict(kind="radial", values=dict(radius=0.0)), dict(kind="band", values=dict(width=0.0)),
                   dict(kind="luma", values=dict(lo=0.7, hi=0.3, soft=0.1)))
        for s in nothing:
            shot(env, plan(layer([draw("pat", effects=[fxe("invert", sel=s, amount=1.0)])], uid="ns")), comp)
            assert comp.stats()["passes_last"] == n0, s
        lit = [fxe("strobe", amount=1.0, rate_beats=4.0, duty=0.95)]             # a strobe in its lit phase
        shot(env, plan(layer([draw("pat", effects=lit)], uid="st"), beat=0.0), comp)
        assert comp.stats()["passes_last"] == n0
        shot(env, plan(layer([draw("pat", effects=[fxe("invert", amount=1.0)])], uid="w")), comp)
        assert comp.stats()["passes_last"] == n0 + 1                       # a working effect: one pass


def test_trails_restart_clean_after_resting_at_zero(env, ctx):
    with QComp(ctx, env["cache"], **EXACT) as comp:
        on, off = [fxe("trails", amount=0.9)], [fxe("trails", amount=0.0)]
        shot(env, plan(layer([draw("mark", x=-0.5, effects=on)], uid="tr")), comp)    # history: marker at x=60
        shot(env, plan(layer([draw("mark", x=0.0, effects=off)], uid="tr")), comp)    # resting (no pass)
        out = shot(env, plan(layer([draw("mark", x=0.0, effects=on)], uid="tr")), comp)
        assert out[45, 60].max() <= TOL                                     # no stale ghost from before the rest


def test_a_single_draw_layer_skips_the_copy_into_the_layer_buffer(env, ctx):
    with QComp(ctx, env["cache"], **EXACT) as comp:
        quiet(comp)
        out = shot(env, plan(layer([draw("pat")])), comp)
        assert comp.stats()["passes_last"] == 3 and np.abs(out - src(pattern())).max() <= TOL
        half = shot(env, plan(layer([draw("pat", opacity=0.5)])), comp)  # add: the draw opacity folds in
        assert comp.stats()["passes_last"] == 3 and np.abs(half - 0.5 * src(pattern())).max() <= TOL
        for blend, effects in (("alpha", None), ("screen", None), ("add", [fxe("invert", amount=1.0)])):
            def p(second):                   # a second, invisible draw forces the general path: the reference
                ds = [draw("pat", opacity=0.5)] + ([draw("blue", opacity=0.0)] if second else [])
                return plan(layer([draw("red")], uid="u"), layer(ds, blend=blend, effects=effects, uid="t"))
            ref = shot(env, p(True), comp)
            assert np.abs(shot(env, p(False), comp) - ref).max() <= TOL, blend


def test_preview_refreshes_at_most_8_times_a_second(env, ctx):
    with QComp(ctx, env["cache"], soft_highlights=False, dither=False) as comp:    # the default preview rate
        clock = [0.0]
        comp._now = lambda: clock[0]

        def pv(cid):
            p = plan()
            p["preview"] = [layer([draw(cid)], uid="pv")]
            return p
        drawn = 0
        for i in range(60):
            clock[0] = i / FPS
            f0 = comp.stats()["frames"]
            comp.render_preview(pv("red"), env["fbo"], dt=1 / FPS)
            drawn += comp.stats()["frames"] - f0
        assert drawn == 8
        assert read(env["fbo"])[45, 80] == pytest.approx([1, 0, 0], abs=TOL)     # the last picture stays
        clock[0] += 1 / FPS
        comp.render_preview(pv("blue"), env["fbo"], dt=1 / FPS)               # other clips: refreshed at once
        assert read(env["fbo"])[45, 80] == pytest.approx([0, 0, 1], abs=TOL)


# ---------------------------------------------------------------- Part 2 #7: antialiased edges on motion instances
def test_rotated_motion_instances_have_antialiased_edges(menv):
    out = mshot(menv, mdraw("sq", "pass", 0.5, tv=dict(rotate=0.06), **dict(PASS1, size=0.5)))[..., 0]
    m = out > 0.5
    edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
    partial = (out > 0.08) & (out < 0.92)
    assert partial.sum() >= edge.sum() > 100                   # a coverage ramp all round, not stair steps
    assert out[45, 80] > 0.99                                  # the inside stays solid


# ---------------------------------------------------------------- flights: no frame borders, no tile seams
def _bordered(w=W, h=H):
    """A bright picture with a black frame round it, like most real clips (a cockpit's struts, a vignette)."""
    a = np.full((h, w, 3), 0.8)
    b = h // 6
    a[:b] = a[-b:] = 0.0
    a[:, :b] = a[:, -b:] = 0.0
    return rgba(a)


def test_fly_into_can_fade_the_frame_border_of_each_nested_copy(env, ctx):
    """Each nested copy shows the source's outer part only, so a clip with a dark border used to put a dark box in the
    middle. `edge` cross-fades a copy's outer edge into the picture it sits in; edge 0 is the old hard nesting."""
    env["cache"].add("bordered", _bordered())
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False, **EXACT)
    try:
        def centre(edge):
            e = [fxe("fly_into", travel=0.0, ratio=4.0, edge=edge, mix=1.0)]
            out = shot(env, plan(layer([draw("bordered", effects=e)]), beat=0.0), comp)
            return out[H // 2 - H // 6:H // 2 + H // 6, W // 2 - W // 6:W // 2 + W // 6].mean()
        hard, soft = centre(0.0), centre(0.5)
        print("fly_into centre brightness: hard", hard, "soft", soft)
        assert hard < 0.65                                   # the dark frames of the nested copies fill the middle
        assert soft > hard + 0.12                            # faded: the middle shows the picture, not its frames
    finally:
        comp.release()


def test_fly_into_edge_is_seamless_when_the_phase_wraps(env, ctx):
    e = [fxe("fly_into", travel=1.0, ratio=4.0, spin=0.4, edge=0.4, mix=1.0)]
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False)
    try:
        a = shot(env, plan(layer([draw("pat", effects=e)]), beat=10.0), comp)
        shot(env, plan(layer([draw("pat", effects=e)]), beat=10.5), comp)
        b = shot(env, plan(layer([draw("pat", effects=e)]), beat=11.0), comp)
        assert np.abs(a - b).max() <= 3 / 255
    finally:
        comp.release()


def test_fly_plane_mirrors_its_tiles_so_unlike_edges_make_no_seam(env, ctx):
    """A clip whose left edge is dark and right edge bright: plain tiling puts a hard line where they meet; mirrored
    tiling (the default) has no step anywhere on the floor."""
    a = np.zeros((H, W, 3))
    a[...] = np.linspace(0.0, 1.0, W)[None, :, None]
    env["cache"].add("ramp", rgba(a))
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False, **EXACT)
    try:
        def worst_step(mirror):
            e = [fxe("fly_plane", travel=0.0, tilt=0.5, height=1.0, fog=0.0, mirror=mirror, mix=1.0)]
            out = shot(env, plan(layer([draw("ramp", effects=e)]), beat=0.0), comp)
            row = out[H - 8, :, 0]                           # a row near the bottom: close floor, big texels
            return np.abs(np.diff(row)).max()
        assert worst_step(False) > 0.3                       # the seam
        assert worst_step(True) < 0.1                        # none
    finally:
        comp.release()


# ---------------------------------------------------------------- review B1: fine patterns flashing per pixel
def _checker(period, inv=False, red=False, w=LW, h=LH):
    """A checker of period-pixel squares (white on black, or saturated red on black), or its inverse."""
    yy, xx = np.mgrid[0:h, 0:w]
    m = (((xx // period + yy // period) % 2) == (1 if inv else 0)).astype(float)
    a = np.zeros((h, w, 3))
    a[..., 0] = m * (0.6 if red else 1.0)
    if not red:
        a[..., 1] = a[..., 2] = m
    return rgba(a)


def pixel_flash_share(frames, th, dark, measure=fl.luminance, start_s=0.35):
    """The share of PIXELS that make more than 6 transitions (3 flashes) inside some one-second window from start_s."""
    v = measure(frames).reshape(len(frames), -1)
    c = fl.FlashCounter(v.shape[1], th, dark)
    tr = np.stack([c.push(i / FPS, v[i]) for i in range(len(v))]).astype(np.int32)
    cs = np.concatenate([np.zeros((1, v.shape[1]), np.int32), np.cumsum(tr, 0)])
    s, win = int(start_s * FPS), int(FPS)
    counts = cs[s + win:] - cs[s:len(v) + 1 - win]
    return float((counts.max(0) > 6).mean())


@pytest.mark.parametrize("period,red", [(1, False), (3, False), (2, True)])
def test_limiter_holds_a_fine_pattern_that_inverts_while_cell_means_stay_still(lenv, period, red):
    """Review B1: a checker and its inverse alternating at 10 Hz. Every pixel flashes 10 times a second, but each
    grid cell holds as much light as dark, so its MEAN never moves: the cell counter alone saw nothing."""
    lenv["cache"].add("chk", _checker(period, red=red))
    lenv["cache"].add("chk_inv", _checker(period, True, red=red))
    p = lambda i, t: lp(plain("chk" if square(t, 10.0) else "chk_inv"))          # noqa: E731
    th, dark, meas = (fl.DELTA_RED, np.inf, fl.red_energy) if red else (fl.DELTA_Y, fl.DARK_MAX, fl.luminance)
    ref, _ = sequence(lenv, p, limit=False)
    assert pixel_flash_share(ref, th, dark, meas) > 0.9                          # the hazard is real
    frames, st = sequence(lenv, p)
    print("pixel flash share held:", pixel_flash_share(frames, th, dark, meas), st["flash_limit"])
    assert st["flash_limit"]["engaged_s"] > 1.0
    assert pixel_flash_share(frames, th, dark, meas) <= 0.25


def test_limiter_leaves_a_still_or_slowly_moving_fine_pattern_alone(lenv):
    lenv["cache"].add("chk1", _checker(1))
    for p in (lambda i, t: lp(plain("chk1")),
              lambda i, t: lp(layer([draw("chk1", x=0.02 * math.sin(t))]))):
        frames, st = sequence(lenv, p, seconds=3.0)
        ref, _ = sequence(lenv, p, seconds=3.0, limit=False)
        assert st["flash_limit"]["engaged_s"] == 0.0 and np.abs(frames - ref).max() <= 1 / 255


def test_logic_survives_weights_with_no_rows():
    """Review B6: (0, CELLS) weights (no outputs) must not raise inside render; they mean 'no mapping'."""
    lg = fl.LimiterLogic()
    lg.weights = np.zeros((0, fl.CELLS))
    for i in range(30):
        lg.push(i / FPS, np.full(fl.CELLS, square(i / FPS, 10.0)), np.zeros(fl.CELLS))
    assert lg.engaged


def test_compositor_survives_limiter_weights_with_no_rows(lenv):
    comp = Compositor(lenv["ctx"], lenv["cache"], size=(LW, LH), **EXACT)
    try:
        comp.set_limiter_weights(np.zeros((0, fl.CELLS)))
        for i in range(30):
            comp.render(lp(plain("white")) if square(i / FPS, 10.0) else lp(), lenv["fbo"], dt=1 / FPS)
        assert comp.stats()["flash_limit"]["engaged"]
    finally:
        comp.release()


def test_fly_tunnel_mirrors_its_tiles_so_unlike_edges_make_no_seam(env, ctx):
    """Seen on the sheets as a dark cross through the centre: fly_tunnel tiled with fract, so a clip's left and right
    edges met on `repeat` spokes and its top and bottom on rings. Mirrored tiling (the default) has no step."""
    a = np.zeros((H, W, 3))
    a[...] = (np.linspace(0.0, 1.0, W)[None, :, None] + np.linspace(0.0, 1.0, H)[:, None, None]) * 0.5
    env["cache"].add("ramp2", rgba(a))
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False, **EXACT)
    try:
        def worst(mirror):
            e = [fxe("fly_tunnel", travel=0.0, repeat=4, radius=1.0, fog=0.0, mirror=mirror, mix=1.0)]
            out = shot(env, plan(layer([draw("ramp2", effects=e)]), beat=0.0), comp)[..., 0]
            ang = np.linspace(0, 2 * np.pi, 720, endpoint=False)          # a circle 30 px round the centre
            ring = out[(45 + 30 * np.sin(ang)).astype(int), (80 + 30 * np.cos(ang)).astype(int)]
            ray = out[45, 92:158]                         # a ray out to the right from 12 px: the depth seams
            return max(np.abs(np.diff(np.append(ring, ring[0]))).max(), np.abs(np.diff(ray)).max())
        assert worst(0) > 0.3                            # the seams
        assert worst(1) < 0.12                           # none
    finally:
        comp.release()


def test_fly_tunnel_mirrored_is_seamless_when_the_phase_wraps(env, ctx):
    e = [fxe("fly_tunnel", travel=1.0, twist=0.3, mix=1.0)]
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False)
    try:
        a = shot(env, plan(layer([draw("pat", effects=e)]), beat=10.0), comp)
        for b in (10.5, 11.0, 11.5):
            shot(env, plan(layer([draw("pat", effects=e)]), beat=b), comp)
        b = shot(env, plan(layer([draw("pat", effects=e)]), beat=12.0), comp)         # two whole periods on
        assert np.abs(a - b).max() <= 3 / 255
    finally:
        comp.release()


# ---------------------------------------------------------------- soup: the new world rises out of the dark of the old
def _half_dark(w=W, h=H):
    a = np.zeros((h, w, 3))
    a[:, w // 2:] = 0.8
    return rgba(a)


def test_soup_ends_exact_and_the_new_picture_comes_up_in_the_dark_first(env):
    """After the long dissolves of Johnathan Singer's sets: the incoming picture appears inside the dark areas of the
    one on screen, and the bright structure of the old picture is the last thing to go."""
    env["cache"].add("halfdark", _half_dark())
    old, new = src(_half_dark()), src(flat((0, 0, 1)))

    def at(p, soft=0.3):
        return shot(env, plan(layer([draw("halfdark"), draw("blue", reveal=iris(p, soft=soft, kind="soup"))])))
    assert np.abs(at(0.0) - old).max() <= TOL and np.abs(at(1.0) - new).max() <= TOL
    series = [at(p) for p in (0.15, 0.3, 0.45, 0.6, 0.75, 0.9)]
    dark = [s[:, :W // 2 - 4, 2].mean() for s in series]              # blue arriving where the old picture is black
    bright_old = [s[:, W // 2 + 4:, 0].mean() for s in series]         # the old grey still standing (its red channel)
    assert dark[1] > 0.4 and bright_old[1] > 0.6                       # early: blue is well into the dark, the grey is whole
    assert dark[3] > 0.9 and bright_old[3] > 0.25                      # later: the grey is still going
    assert all(b >= a - 0.01 for a, b in zip(dark, dark[1:]))           # one direction only, no flicker
    assert all(b <= a + 0.01 for a, b in zip(bright_old, bright_old[1:]))


def test_soup_never_dips_darker_than_both_pictures_on_the_way(env):
    """No grey trough half way: where both pictures are bright the mix stays bright (the old one lingers while the
    new one is already there)."""
    env["cache"].add("warm", flat((0.8, 0.6, 0.2)))
    env["cache"].add("cool", flat((0.2, 0.6, 0.8)))
    for p in (0.2, 0.4, 0.5, 0.6, 0.8):
        out = shot(env, plan(layer([draw("warm"), draw("cool", reveal=iris(p, soft=0.3, kind="soup"))])))
        lum = out @ np.array([0.2126, 0.7152, 0.0722])
        assert lum.min() >= 0.52                                      # both pictures have luminance about 0.61


def test_soup_edge_is_soft_and_moves_like_liquid_not_a_wipe(env):
    """On two flat pictures the only structure is the flowing noise: the boundary must be gradual (no hard line) and
    must not be a straight wipe."""
    # two dark pictures: the dissolve is early by design (darkness goes first), so look a third of the way in
    out = shot(env, plan(layer([draw("red"), draw("blue", reveal=iris(0.35, soft=0.3, kind="soup"))])))
    b = out[..., 2]
    assert 0.2 < b.mean() < 0.8 and b.std() > 0.05                      # patches, not one flat mix
    assert np.abs(np.diff(b, axis=1)).max() < 0.12 and np.abs(np.diff(b, axis=0)).max() < 0.12
    cols, rows = b.mean(axis=0), b.mean(axis=1)
    assert cols.std() < 0.3 and rows.std() < 0.3                         # not a left-to-right or top-to-bottom wipe


# ---------------------------------------------------------------- the flash limiter as a runtime switch (off by default
# in the app; the constructor's default is unchanged and the app passes the setting)
def _flashing(t):
    return lp(plain("white")) if square(t, 10.0) else lp()


def test_flash_limit_switch_off_on_off(lenv):
    """Built off, switched on, switched off again between frames: off is bit-identical to a compositor built with
    flash_limit=False, on holds full-screen flashing, and stats follow the switch."""
    comp = Compositor(lenv["ctx"], lenv["cache"], size=(LW, LH), flash_limit=False, **EXACT)
    ref = Compositor(lenv["ctx"], lenv["cache"], size=(LW, LH), flash_limit=False, **EXACT)
    fbo2 = lenv["ctx"].framebuffer([lenv["ctx"].texture((LW, LH), 4)])
    try:
        def run(seconds, t0):
            out, want = [], []
            for i in range(int(seconds * FPS)):
                t = t0 + i / FPS
                comp.render(_flashing(t), lenv["fbo"], dt=1 / FPS)
                ref.render(_flashing(t), fbo2, dt=1 / FPS)
                out.append(read(lenv["fbo"]))
                want.append(read(fbo2))
            return np.stack(out), np.stack(want)
        a, ra = run(0.5, 0.0)
        assert np.array_equal(a, ra) and comp.stats()["flash_limit"]["enabled"] is False
        comp.set_flash_limit(True)
        assert comp.stats()["flash_limit"]["enabled"] is True
        b, rb = run(2.0, 0.5)
        assert flashes_ok(b) and not flashes_ok(rb) and comp.stats()["flash_limit"]["engaged_s"] > 1.0
        comp.set_flash_limit(False)
        st = comp.stats()["flash_limit"]
        assert st["enabled"] is False and st["strength"] == 0.0 and not st["engaged"]
        c, rc = run(0.5, 2.5)
        assert np.array_equal(c, rc)                    # off again: exactly the unlimited picture from the first frame
    finally:
        fbo2.release()
        ref.release()
        comp.release()


def test_flash_limit_switched_off_mid_hold_and_on_again_starts_clean(lenv):
    comp = Compositor(lenv["ctx"], lenv["cache"], size=(LW, LH), **EXACT)
    try:
        for i in range(60):
            comp.render(_flashing(i / FPS), lenv["fbo"], dt=1 / FPS)
        assert comp.stats()["flash_limit"]["strength"] == 1.0          # holding
        comp.set_flash_limit(False)
        comp.render(lp(plain("white")), lenv["fbo"], dt=1 / FPS)
        assert read(lenv["fbo"]).min() > 0.99                           # no held picture left over
        comp.set_flash_limit(True)
        st = comp.stats()["flash_limit"]
        assert st["strength"] == 0.0 and not st["engaged"] and st["engaged_s"] == 0.0 and st["hot_cells"] == 0
        for k in range(30):                                             # calm content: no hold from old history
            comp.render(lp(plain("pat")), lenv["fbo"], dt=1 / FPS)
            assert np.abs(read(lenv["fbo"]) - src(pattern(LW, LH))).max() <= 1 / 255, k
        for i in range(60):                                             # and it still works
            comp.render(_flashing(i / FPS), lenv["fbo"], dt=1 / FPS)
        assert comp.stats()["flash_limit"]["engaged"]
    finally:
        comp.release()


def test_flash_limit_switch_keeps_the_extra_output_weights(lenv):
    """The per-output weights (projection mapping, extra outputs) set once survive the switch: a small flash that one
    output magnifies still engages after off -> on."""
    comp = Compositor(lenv["ctx"], lenv["cache"], size=(LW, LH), flash_limit=False, **EXACT)
    try:
        w = np.zeros((2, fl.CELLS))
        left = (np.arange(fl.CELLS) % fl.GRID[0]) < 3                    # the grid's left 3 columns (inside box10)
        w[0, left] = 1.0 / left.sum()                                    # output 0 shows only them, whole
        w[1, :] = 1.0 / fl.CELLS
        comp.set_limiter_weights(w)
        comp.set_flash_limit(True)
        comp.set_flash_limit(False)
        comp.set_flash_limit(True)
        assert np.array_equal(comp._lim.weights, w)
        p10 = lambda t: lp(plain("box10")) if square(t, 10.0) else lp()     # noqa: E731
        for i in range(90):
            comp.render(p10(i / FPS), lenv["fbo"], dt=1 / FPS)
        assert comp.stats()["flash_limit"]["engaged"]
    finally:
        comp.release()


# ---------------------------------------------------------------- fly_torus: flying inside a torus lined with the picture
def test_fly_torus_lines_the_whole_frame_and_is_not_a_flat_copy(env, ctx):
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False)
    try:
        base = shot(env, plan(layer([draw("pat")])), comp)
        out = shot(env, plan(layer([draw("pat", effects=[fxe("fly_torus", mix=1.0)])])), comp)
        assert out.std() > 0.03                                        # a picture, not a flat colour
        assert np.abs(out - base).mean() > 0.05                         # and not the picture as it was
        assert (out.max(-1) > 0.0).mean() > 0.97                        # the skin is all round us: no holes
    finally:
        comp.release()


def test_fly_torus_is_not_centrally_focused(env, ctx):
    """The far end of the tube (the darkest, most fogged part) is off to one side, not in the middle of the frame."""
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False)
    try:
        out = shot(env, plan(layer([draw("red", effects=[fxe("fly_torus", fog=1.0, shade=0.0, relief=0.0, mix=1.0)])])),
                   comp).mean(-1)                                       # a flat picture: only the fog shows depth
        far = out <= np.quantile(out, 0.05)
        ys, xs = np.nonzero(far)
        off = np.hypot(xs.mean() / W - 0.5, ys.mean() / H - 0.5)
        assert off > 0.12, off
    finally:
        comp.release()


@pytest.mark.parametrize("knob", ["travel", "drift"])
def test_fly_torus_is_continuous_when_it_comes_round_the_ring(env, ctx, knob):
    """travel 4 with 2 repeats round the ring goes all the way round in one beat; drift 4 goes round the tube in one
    beat. Either wraps at beat 1.0: no jump."""
    comp = Compositor(ctx, env["cache"], size=(W, H), flash_limit=False)
    try:
        v = dict(travel=0.0, drift=0.0, repeat_u=2, fog=0.0, mix=1.0)
        v[knob] = 4.0 if knob == "travel" else 1.0
        e = [fxe("fly_torus", **v)]
        frames = [shot(env, plan(layer([draw("pat", effects=e)]), beat=k * 0.02), comp) for k in range(56)]
        steps = np.array([np.abs(frames[k + 1] - frames[k]).mean() for k in range(55)])
        assert steps.min() > 0.0                                       # it moves
        assert steps.max() <= 3.0 * np.median(steps) + 2 / 255
    finally:
        comp.release()
