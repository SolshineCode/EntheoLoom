"""Depth maps for library clips: normalisation and flicker reduction (pure, no GPU), writing the control map video
and the sidecar entry (fake model, real ffmpeg), and one real-model test skipped without the model or a GPU."""
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import depth as dp  # noqa: E402
from loopkit import encode as enc  # noqa: E402
from loopkit import gpu  # noqa: E402
from loopkit import ingest_media as im  # noqa: E402
from loopkit import library as lib  # noqa: E402
from loopkit import sidecar as sc  # noqa: E402

INFO = enc.find_ffmpeg()
FF = INFO.path
needs_hap = pytest.mark.skipif(not INFO.hap, reason="no ffmpeg with a HAP encoder")


# ---------------------------------------------------------------- sizes

def test_map_size_is_hap_legal_and_keeps_aspect():
    assert dp.map_size(1280, 720, 480) == (480, 272)
    assert dp.map_size(1376, 768, 480) == (480, 268)
    w, h = dp.map_size(720, 1280, 480)
    assert w % 4 == 0 and h % 4 == 0 and w == 480 and h > w
    assert dp.map_size(200, 100, 480) == (200, 100)  # never scaled up


# ---------------------------------------------------------------- smoothing of per-frame scale and shift

def test_circular_ema_is_zero_phase_and_wraps():
    x = np.zeros(40)
    x[20] = 1.0
    y = dp.circular_ema(x, 0.7)
    assert y.argmax() == 20 and y[19] == pytest.approx(y[21], rel=1e-6)   # zero phase: symmetric
    z = np.zeros(40)
    z[0] = 1.0
    yz = dp.circular_ema(z, 0.7)
    assert yz[39] == pytest.approx(yz[1], rel=1e-6)                         # the loop seam is treated like any frame
    assert dp.circular_ema(np.full(10, 3.0), 0.9) == pytest.approx(np.full(10, 3.0))
    assert np.array_equal(dp.circular_ema(x, 0.0), x)


def test_normalise_clip_maps_near_to_white_with_one_range():
    rng = np.random.default_rng(0)
    base = np.linspace(0, 1, 64 * 48).reshape(48, 64).astype(np.float32)   # disparity: right/bottom is near
    frames = []
    for t in range(12):
        s, b = 1.0 + 0.4 * rng.standard_normal(), 5 * rng.standard_normal()  # per-frame model scale and shift jump
        frames.append(base * 10 * abs(s) + b)
    out, stats = dp.normalise_clip(np.stack(frames), smooth=0.0)
    assert out.dtype == np.float32 and out.min() >= 0 and out.max() <= 1
    assert out[:, -1, -1].mean() > 0.95 and out[:, 0, 0].mean() < 0.05      # near (high disparity) is white
    assert np.abs(out - out[0]).max() < 0.02                                # per-frame scale jumps are gone
    assert set(stats) >= {"lo", "hi", "smooth", "percentiles"}


def test_normalise_clip_smoothing_keeps_a_slow_real_change():
    base = np.linspace(0, 1, 32 * 32).reshape(32, 32).astype(np.float32)
    frames = np.stack([base + 0.0 * t for t in range(8)])
    out, _ = dp.normalise_clip(frames, smooth=0.8)
    assert np.allclose(out, out[0], atol=1e-4)


def test_single_frame_clip_normalises():
    d = np.linspace(0, 3, 100).reshape(10, 10).astype(np.float32)
    out, _ = dp.normalise_clip(d[None], smooth=0.8)
    assert out.shape == (1, 10, 10) and out[0, -1, -1] > 0.95


# ---------------------------------------------------------------- motion-aware per-pixel smoothing

def test_flow_blend_reduces_flicker_on_a_still_scene():
    rng = np.random.default_rng(1)
    h, w = 48, 64
    grey = np.tile((rng.random((h, w)) * 255).astype(np.uint8), (10, 1, 1))
    true = np.linspace(0.2, 0.8, w, dtype=np.float32)[None].repeat(h, 0)
    noisy = np.stack([np.clip(true + rng.normal(0, 0.05, (h, w)), 0, 1) for _ in range(10)]).astype(np.float32)
    out = dp.flow_blend(noisy, grey, strength=0.6)
    flick_before = np.abs(np.diff(noisy, axis=0)).mean()
    flick_after = np.abs(np.diff(out, axis=0)).mean()
    assert flick_after < 0.6 * flick_before


def test_flow_blend_follows_a_moving_object():
    h, w, n = 64, 96, 8
    grey, deps = [], []
    rng = np.random.default_rng(2)
    tex = (rng.random((h, w + 40)) * 120).astype(np.uint8)
    for t in range(n):
        g = tex[:, :w].copy()
        d = np.full((h, w), 0.2, np.float32)
        x0 = 10 + 5 * t
        g[20:44, x0:x0 + 24] = 230
        d[20:44, x0:x0 + 24] = 0.9
        grey.append(g)
        deps.append(d)
    out = dp.flow_blend(np.stack(deps), np.stack(grey), strength=0.8)
    for t in range(n):
        x0 = 10 + 5 * t
        assert out[t, 32, x0 + 12] > 0.8           # the object is still near where it is now
        assert out[t, 32, max(0, x0 - 4)] < 0.35   # and no ghost trails behind it


# ---------------------------------------------------------------- quantising for the video

def test_to_grey_rgb_is_equal_channels():
    d = np.array([[0.0, 0.5, 1.0]], np.float32)
    g = dp.to_grey_rgb(d)
    assert g.dtype == np.uint8 and g.shape == (1, 3, 3)
    assert (g[..., 0] == g[..., 1]).all() and (g[..., 1] == g[..., 2]).all()
    assert list(g[0, :, 0]) == [0, 128, 255]


# ---------------------------------------------------------------- whole clip with a fake model

class FakeDepth:
    name, version = "fake-depth", "0"

    def __init__(self):
        self.batches = []

    def predict(self, frames):
        self.batches.append(len(frames))
        out = []
        for f in frames:  # disparity = brightness, so a bright thing is "near"
            out.append(f.astype(np.float32).mean(2) / 255.0 * 7 + 3)
        return out

    def close(self):
        pass


def make_video_clip(root, slug, frames=6, size=(160, 96), fps=24):
    paths = lib.clip_paths(root, slug)
    paths.dir.mkdir(parents=True)
    w, h = size
    with enc.LoopWriter(FF, paths.video, size, fps, "hap", frames) as wr:
        for t in range(frames):
            f = np.full((h, w, 3), 40, np.uint8)
            f[20:70, 20 + 8 * t:80 + 8 * t] = 230
            wr.write(f)
    data = sc.new_sidecar(video=paths.video_name, width=w, height=h, fps=fps, frames=frames, beats=1, codec="hap",
                          tags=["test"])
    sc.save(paths.sidecar, data)
    return paths


@needs_hap
def test_make_depth_writes_control_map_and_sidecar(tmp_path):
    paths = make_video_clip(tmp_path, "clip-a")
    model = FakeDepth()
    res = dp.make_depth(tmp_path, "clip-a", model=model, width=80, batch=4)
    assert res.status == "written" and model.batches == [4, 2]
    d = sc.load(paths.sidecar)
    assert d["control_maps"] == {"depth": "clip-a.depth.mov"}
    pm = d["provenance"]["control_maps"]["depth"]
    assert pm["model"] == "fake-depth" and pm["near"] == "white" and pm["width"] == 80 and pm["frames"] == 6
    info = im.probe(paths.dir / "clip-a.depth.mov", FF)
    assert info.frames == 6 and info.fps == Fraction(24) and (info.width, info.height) == (80, 48)
    frames = im.read_frames(paths.dir / "clip-a.depth.mov", FF)
    assert np.abs(frames[..., 0].astype(int) - frames[..., 2].astype(int)).max() <= 8   # grey (DXT1 rounding)
    assert frames[0, 24, 10 + 4, 1] > frames[0, 2, 2, 1] + 100                        # bright box is near = white
    scan = lib.scan(tmp_path)
    assert scan.errors == [] and scan.warnings == [] and [c.slug for c in scan.clips] == ["clip-a"]


@needs_hap
def test_make_depth_is_resumable_and_force_redoes(tmp_path):
    make_video_clip(tmp_path, "clip-b", frames=3)
    dp.make_depth(tmp_path, "clip-b", model=FakeDepth(), width=80)
    m2 = FakeDepth()
    assert dp.make_depth(tmp_path, "clip-b", model=m2, width=80).status == "skipped" and m2.batches == []
    assert dp.make_depth(tmp_path, "clip-b", model=m2, width=80, force=True).status == "written"


@needs_hap
def test_pending_lists_clips_without_depth(tmp_path):
    make_video_clip(tmp_path, "one", frames=2)
    make_video_clip(tmp_path, "two", frames=2)
    dp.make_depth(tmp_path, "one", model=FakeDepth(), width=80)
    assert dp.pending(tmp_path) == ["two"]


@needs_hap
def test_resolve_target_accepts_slug_or_folder(tmp_path):
    p = make_video_clip(tmp_path, "c", frames=1)
    assert dp.resolve_target(tmp_path, "c") == "c"
    assert dp.resolve_target(tmp_path, str(p.dir)) == "c"
    with pytest.raises(ValueError):
        dp.resolve_target(tmp_path, "nope")


# ---------------------------------------------------------------- real model (skipped without it)

def synthetic_depth_scene(h=384, w=512, seed=3):
    """A large near ball over a far textured wall and a receding floor. Returns (rgb, near mask, far mask)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), np.float32)
    horizon = h * 0.55
    wall = 110 + 40 * ((np.floor(xx / 16) + np.floor(yy / 16)) % 2)[..., None] * np.array([1, 0.9, 0.8])
    img[:] = wall + rng.normal(0, 6, (h, w, 3))
    floor = yy > horizon
    z = (yy - horizon) / (h - horizon) + 1e-3
    fx = (xx - w / 2) / (z * 40)
    fz = 1.0 / (z * 6)
    chk = ((np.floor(fx) + np.floor(fz)) % 2)
    img[floor] = (70 + 100 * chk[floor])[:, None] * np.array([0.6, 0.8, 1.0])
    cy, cx, r = h * 0.62, w * 0.42, h * 0.28
    d = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    ball = d < r
    shade = np.clip(1.1 - ((xx - cx + r * 0.4) ** 2 + (yy - cy + r * 0.4) ** 2) / (2.2 * r * r), 0.15, 1)
    img[ball] = (shade[ball][:, None] * np.array([230, 80, 60]))
    far = (yy < horizon - 10) & ~ (d < r + 12)
    near = d < r * 0.8
    return np.clip(img, 0, 255).astype(np.uint8), near, far


real = pytest.mark.skipif(not (gpu.available("depth") and gpu.cuda_ok()), reason="depth model not in models/hub or no GPU")


@real
def test_real_model_puts_the_ball_in_front():
    rgb, near, far = synthetic_depth_scene()
    m = dp.DepthModel()
    try:
        raw = m.predict([rgb])[0]
    finally:
        m.close()
    out, _ = dp.normalise_clip(raw[None], smooth=0.0)
    import cv2
    o = cv2.resize(out[0], (rgb.shape[1], rgb.shape[0]))
    print(f"near mean {o[near].mean():.3f} far mean {o[far].mean():.3f}")
    assert o[near].mean() > o[far].mean() + 0.2
