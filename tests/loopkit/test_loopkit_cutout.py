"""Image cut-outs: the pure mask logic (no GPU, fake models), the ingest path with --cutout, and one real-model test
that is skipped unless the model is already in models/hub/ and a CUDA GPU is present."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import cutout as co  # noqa: E402
from loopkit import encode as enc  # noqa: E402
from loopkit import gpu  # noqa: E402
from loopkit import ingest as ing  # noqa: E402
from loopkit import library as lib  # noqa: E402

INFO = enc.find_ffmpeg()
FF = INFO.path
needs_hap = pytest.mark.skipif(not INFO.hap, reason="no ffmpeg with a HAP encoder")
NOWIN = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}


# ---------------------------------------------------------------- helpers

def disc_mask(h, w, cy, cx, r, soft=1.5):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    return np.clip((r - d) / soft + 0.5, 0, 1).astype(np.float32)


class FakeModel:
    """Stands in for a matting network: returns a fixed alpha at its own square input size, and records calls."""
    name, version = "fake", "0"

    def __init__(self, fn, size=64):
        self.fn, self.size, self.calls = fn, size, []

    def predict(self, rgb):
        self.calls.append(rgb.shape)
        return self.fn(rgb)

    def close(self):
        pass


# ---------------------------------------------------------------- letterbox

def test_letterbox_keeps_aspect_and_margin_and_round_trips():
    rgb = np.zeros((30, 60, 3), np.uint8)
    rgb[:, :30] = 200
    sq, box = co.letterbox(rgb, 64, margin=0.1)
    assert sq.shape == (64, 64, 3)
    # the picture occupies at most (1 - 2*margin) of the square on its long side, centred
    assert box.w <= int(64 * 0.8) + 1 and abs(box.x - (64 - box.x - box.w)) <= 1
    assert abs(box.w / box.h - 2.0) < 0.15
    alpha_sq = np.zeros((64, 64), np.float32)
    alpha_sq[box.y:box.y + box.h, box.x:box.x + box.w // 2] = 1.0
    back = co.unletterbox(alpha_sq, box, (30, 60))
    assert back.shape == (30, 60)
    assert back[:, :25].mean() > 0.9 and back[:, 35:].mean() < 0.1


def test_letterbox_pad_uses_edge_colour_not_black():
    rgb = np.full((20, 40, 3), 90, np.uint8)
    sq, box = co.letterbox(rgb, 32, margin=0.1)
    assert sq.min() >= 85  # replicated edges, no artificial black frame for the model to cut around


# ---------------------------------------------------------------- alpha cleanup

def test_soft_alpha_is_threshold_free_and_rejects_nan():
    raw = np.array([[-0.2, 0.0, 0.3], [0.5, 0.99, 1.4]], np.float32)
    a = co.soft_alpha(raw)
    assert a.dtype == np.float32 and a.min() == 0.0 and a.max() == 1.0
    assert a[0, 2] == pytest.approx(0.3) and a[1, 0] == pytest.approx(0.5)  # middle values kept, not snapped
    with pytest.raises(ValueError):
        co.soft_alpha(np.array([[np.nan, 1.0]], np.float32))


def test_feather_softens_only_the_edge():
    a = np.zeros((40, 40), np.float32)
    a[10:30, 10:30] = 1
    f = co.feather(a, 2.0)
    assert f[20, 20] == pytest.approx(1.0, abs=1e-3) and f[0, 0] == pytest.approx(0.0, abs=1e-3)
    assert 0.2 < f[20, 10] < 0.8
    assert np.array_equal(co.feather(a, 0), a)


def test_largest_component_drops_specks_but_keeps_soft_edge():
    a = disc_mask(80, 80, 40, 40, 20, soft=3.0)
    a[2:6, 2:6] = 1.0           # a speck far away
    k = co.largest_component(a)
    assert k[3, 3] == 0.0
    assert k[40, 40] == pytest.approx(1.0)
    edge = (a > 0.1) & (a < 0.9) & (np.abs(np.mgrid[0:80, 0:80][0] - 40) < 30)
    assert np.allclose(k[edge], a[edge], atol=1e-3)  # the soft edge of the kept subject is untouched


def test_largest_component_keeps_big_second_subject():
    a = np.zeros((60, 120), np.float32)
    a[10:50, 5:50] = 1
    a[10:50, 70:110] = 1        # two eagles of similar size: both stay
    assert co.largest_component(a, keep_ratio=0.25)[30, 90] == 1.0


def test_decontaminate_removes_background_halo():
    h = w = 64
    a = disc_mask(h, w, 32, 32, 18, soft=4.0)
    fg = np.array([230, 40, 30], np.float32)
    bg = np.array([20, 60, 240], np.float32)
    img = (a[..., None] * fg + (1 - a[..., None]) * bg).astype(np.uint8)
    out = co.decontaminate(img, a)
    edge = (a > 0.15) & (a < 0.85)
    assert edge.sum() > 50
    before = np.abs(img[edge].astype(np.float32) - fg).mean()
    after = np.abs(out[edge].astype(np.float32) - fg).mean()
    assert after < before * 0.35, (before, after)
    inside = a > 0.99
    assert np.array_equal(out[inside], img[inside])  # opaque pixels never change


def test_has_real_alpha():
    rgba = np.full((50, 50, 4), 255, np.uint8)
    assert not co.has_real_alpha(rgba)
    assert not co.has_real_alpha(rgba[..., :3])
    rgba[:10, :10, 3] = 0
    assert co.has_real_alpha(rgba)
    rgba2 = np.full((100, 100, 4), 255, np.uint8)
    rgba2[0, 0, 3] = 200                         # one stray pixel is not real transparency
    assert not co.has_real_alpha(rgba2)


# ---------------------------------------------------------------- choosing the subject among candidate masks

def _scene_and_candidates():
    h = w = 96
    rgb = np.full((h, w, 3), 60, np.uint8)
    disc = disc_mask(h, w, 48, 48, 20)
    rgb[disc > 0.5] = (230, 200, 40)
    background = 1.0 - disc
    speck = disc_mask(h, w, 10, 85, 2)
    half = np.zeros((h, w), np.float32)
    half[:, :48] = 1  # a meaningless half-picture mask that touches three borders
    return rgb, disc, np.stack([background, disc, speck, half]), np.array([0.95, 0.9, 0.97, 0.6], np.float32)


def test_select_subject_prefers_the_central_distinct_object():
    rgb, disc, probs, scores = _scene_and_candidates()
    alpha, info = co.select_subjects(probs, scores, rgb, max_subjects=1)
    assert info[0]["index"] == 1
    assert np.abs(alpha - disc).mean() < 0.02


def test_select_subjects_takes_two_separate_objects():
    h, w = 80, 160
    rgb = np.full((h, w, 3), 50, np.uint8)
    a = disc_mask(h, w, 40, 45, 18)
    b = disc_mask(h, w, 40, 115, 17)
    rgb[a > 0.5] = 220
    rgb[b > 0.5] = 210
    bg = 1 - np.maximum(a, b)
    alpha, info = co.select_subjects(np.stack([bg, a, b, a]), np.array([0.9, 0.92, 0.9, 0.91]), rgb, max_subjects=3)
    assert sorted(i["index"] for i in info) in ([1, 2], [2, 3])  # the duplicate of a is not taken twice
    assert alpha[40, 45] > 0.9 and alpha[40, 115] > 0.9 and alpha[5, 5] < 0.1


def test_select_subjects_with_no_candidate_falls_back_to_best_scored():
    rgb = np.zeros((20, 20, 3), np.uint8)
    full = np.ones((1, 20, 20), np.float32)
    alpha, info = co.select_subjects(full, np.array([0.5]), rgb)
    assert info and alpha.shape == (20, 20)


def test_refine_edges_follows_image_edges():
    h = w = 64
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[:, 32:] = 255                      # a sharp image edge at x = 32
    ideal = (np.arange(w) >= 32).astype(np.float32)[None].repeat(h, 0)
    coarse = co.feather(ideal, 3)          # a blurry low-resolution mask around the right place (SAM's 256 px masks)
    r = co.refine_edges(rgb, coarse, radius=4)
    # the guided filter keeps the edge on the image edge and never makes it worse (it is not a sharpener)
    assert np.abs(r - ideal).mean() <= 1.05 * np.abs(coarse - ideal).mean()
    crossing = np.argmax(r[32] >= 0.5)
    assert 31 <= crossing <= 33
    assert r.min() >= 0 and r.max() <= 1


# ---------------------------------------------------------------- Matting with an injected model

def test_cut_out_uses_letterbox_and_returns_rgba():
    def fn(sq):  # alpha = 1 where the square input is bright
        return (sq.mean(2) > 128).astype(np.float32)
    m = co.Matting(model=FakeModel(fn, 64))
    rgb = np.full((40, 80, 3), 30, np.uint8)
    rgb[10:30, 30:50] = 220
    out = m.cut_out(rgb)
    assert out.shape == (40, 80, 4) and out.dtype == np.uint8
    assert out[20, 40, 3] > 200 and out[2, 2, 3] < 30
    assert m.model.calls == [(64, 64, 3)]
    assert m.last_stats["opaque_fraction"] == pytest.approx((out[..., 3] >= 128).mean(), abs=1e-6)


def test_cut_out_accepts_rgba_and_combines_existing_alpha():
    m = co.Matting(model=FakeModel(lambda sq: np.ones(sq.shape[:2], np.float32), 32))
    rgba = np.full((32, 32, 4), 255, np.uint8)
    rgba[:, :16, 3] = 0
    out = m.cut_out(rgba)
    assert out[:, :16, 3].max() == 0 and out[:, 20:, 3].min() == 255


class PointModel:
    """Fake candidate-producing model: for every prompt point, three masks (a disc of radius 4, 10 and 20 square
    pixels around the point) with scores that prefer the middle one."""
    name, version, size, wants_box = "fake-points", "0", 64, True

    def __init__(self):
        self.seen = None

    def predict(self, sq, box=None, points=None):
        self.seen = points
        lg, sc, gr = [], [], []
        for g, (x, y) in enumerate(points):
            for r, s in ((4, 0.5), (10, 0.9), (20, 0.6)):
                lg.append((disc_mask(64, 64, y, x, r) - 0.5) * 40)
                sc.append(s)
                gr.append(g)
        return {"logits": np.array(lg, np.float32), "scores": np.array(sc), "groups": np.array(gr)}

    def close(self):
        pass


def test_points_pick_best_mask_per_point_and_skip_auto_selection():
    m = co.Matting(model=PointModel(), points=[(0.25, 0.5), (0.75, 0.5)], refine=False, decontaminate=False)
    rgb = np.zeros((64, 64, 3), np.uint8)
    out = m.cut_out(rgb)
    sq_pts = m.model.seen
    assert len(sq_pts) == 2 and sq_pts[0][0] < sq_pts[1][0]           # normalised points mapped into the square
    a = out[..., 3]
    assert a[32, 16] == 255 and a[32, 48] == 255 and a[32, 32] == 0    # both radius-10 discs, nothing between
    assert [s["index"] for s in m.last_stats["subjects"]] == [1, 4]
    assert m.settings()["points"] == [[0.25, 0.5], [0.75, 0.5]]


class LowConfidencePointModel(PointModel):
    def __init__(self, low=(1,)):
        super().__init__()
        self.low = low

    def predict(self, sq, box=None, points=None):
        out = super().predict(sq, box, points)
        out["scores"] = np.where(np.isin(out["groups"], self.low), out["scores"] * 0.3, out["scores"])  # unsure
        return out


def test_points_with_low_confidence_are_dropped():
    m = co.Matting(model=LowConfidencePointModel(), points=[(0.25, 0.5), (0.75, 0.5)], decontaminate=False)
    out = m.cut_out(np.zeros((64, 64, 3), np.uint8))
    assert out[32, 16, 3] == 255 and out[32, 48, 3] == 0
    assert [s["point"] for s in m.last_stats["subjects"]] == [[0.25, 0.5]]
    assert m.last_stats["dropped_points"] == [[0.75, 0.5]]


def test_all_points_low_confidence_is_an_error():
    m = co.Matting(model=LowConfidencePointModel(low=(0,)), points=[(0.75, 0.5)])
    with pytest.raises(ValueError, match="confident"):
        m.cut_out(np.zeros((64, 64, 3), np.uint8))


def test_parse_points():
    assert co.parse_point("0.2,0.7") == (0.2, 0.7)
    for bad in ("1.2,0.5", "a,b", "0.5"):
        with pytest.raises(ValueError):
            co.parse_point(bad)


def test_settings_are_recorded():
    m = co.Matting(model=FakeModel(lambda sq: np.ones(sq.shape[:2], np.float32), 32), feather_px=1.5,
                   largest_only=True)
    s = m.settings()
    assert s["model"] == "fake" and s["feather_px"] == 1.5 and s["largest_only"] is True
    assert "decontaminate" in s and "margin" in s
    json.dumps(s)


# ---------------------------------------------------------------- GPU helper logic (fakes, no GPU)

def test_run_guarded_falls_back_to_fp32_on_nan():
    seen = []

    def step(dtype, device):
        seen.append((dtype, device))
        return np.array([np.nan]) if dtype == "fp16" else np.array([1.0])
    out, used = gpu.run_guarded(step, device="cuda", half=True, check=lambda r: bool(np.isfinite(r).all()),
                                oom_types=(MemoryError,))
    assert used == ("fp32", "cuda") and seen == [("fp16", "cuda"), ("fp32", "cuda")]


def test_run_guarded_falls_back_to_cpu_on_oom():
    def step(dtype, device):
        if device == "cuda":
            raise MemoryError("CUDA out of memory")
        return 5
    out, used = gpu.run_guarded(step, device="cuda", half=True, oom_types=(MemoryError,))
    assert out == 5 and used == ("fp32", "cpu")


def test_run_guarded_treats_cuda_allocation_runtime_errors_as_oom():
    def step(dtype, device):
        if device == "cuda":
            raise RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate(handle)")
        return 7
    assert gpu.run_guarded(step, device="cuda", half=True, oom_types=())[0] == 7


def test_run_guarded_other_runtime_errors_propagate():
    def step(dtype, device):
        raise RuntimeError("shape mismatch")
    with pytest.raises(RuntimeError, match="shape"):
        gpu.run_guarded(step, device="cuda", half=False, oom_types=())


def test_run_guarded_cpu_never_uses_half():
    calls = []
    gpu.run_guarded(lambda d, dev: calls.append((d, dev)) or 1, device="cpu", half=True)
    assert calls == [("fp32", "cpu")]


# ---------------------------------------------------------------- ingest --cutout (fake model, real ffmpeg)

def write_png(path, rgba):
    h, w, _ = rgba.shape
    r = subprocess.run([FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}", "-i",
                        "-", "-frames:v", "1", str(path)], input=np.ascontiguousarray(rgba).tobytes(),
                       capture_output=True, **NOWIN)
    assert r.returncode == 0, r.stderr.decode()
    return Path(path)


def bright_disc_matting():
    return co.Matting(model=FakeModel(lambda sq: (sq.mean(2) > 128).astype(np.float32), 64))


@needs_hap
def test_ingest_image_cutout_writes_alpha_and_provenance(tmp_path):
    rgba = np.full((60, 90, 4), 255, np.uint8)
    rgba[..., :3] = 25
    rgba[15:45, 30:60, :3] = 230
    src = write_png(tmp_path / "pic.png", rgba)
    clip = ing.ingest_image(src, tmp_path / "lib", name="pic", cutout=True, matting=bright_disc_matting())
    d = clip.sidecar
    assert "cutout" in d["tags"] and "image" in d["tags"]
    cut = d["provenance"]["cutout"]
    assert cut["model"] == "fake" and cut["applied"] is True and "seconds" in cut
    assert lib.scan(tmp_path / "lib").errors == []
    r = subprocess.run([FF, "-loglevel", "error", "-i", str(clip.dir / d["video"]), "-frames:v", "1", "-f", "rawvideo",
                        "-pix_fmt", "rgba", "-"], capture_output=True, **NOWIN)
    out = np.frombuffer(r.stdout, np.uint8).reshape(d["height"], d["width"], 4)
    assert out[d["height"] // 2, d["width"] // 2, 3] > 200 and out[3, 3, 3] < 30


@needs_hap
def test_ingest_image_cutout_skips_real_transparency_unless_forced(tmp_path):
    rgba = np.full((40, 40, 4), 255, np.uint8)
    rgba[:, :20, 3] = 0
    src = write_png(tmp_path / "t.png", rgba)
    m = bright_disc_matting()
    clip = ing.ingest_image(src, tmp_path / "lib", name="t", cutout=True, matting=m)
    cut = clip.sidecar["provenance"]["cutout"]
    assert cut["applied"] is False and "transparency" in cut["note"] and m.model.calls == []
    assert "cutout" not in clip.sidecar["tags"]
    clip2 = ing.ingest_image(src, tmp_path / "lib", name="t2", cutout="force", matting=m)
    assert clip2.sidecar["provenance"]["cutout"]["applied"] is True and len(m.model.calls) == 1


def test_cli_parses_cutout_flag():
    assert ing.parse_cutout(None) is False
    assert ing.parse_cutout("") is True
    assert ing.parse_cutout("force") == "force"
    with pytest.raises(ValueError):
        ing.parse_cutout("maybe")


# ---------------------------------------------------------------- real model (skipped without it)

def synthetic_scene(h=512, w=512, seed=1):
    """A bright textured disc and a darker figure on a gradient plus noise. Returns (rgb, known subject mask)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg = np.stack([60 + 80 * xx / w, 90 + 60 * yy / h, 140 - 60 * xx / w], -1)
    bg += rng.normal(0, 28, (h, w, 3))
    for _ in range(40):  # clutter: random small rectangles
        y0, x0 = rng.integers(0, h - 20), rng.integers(0, w - 20)
        bg[y0:y0 + rng.integers(5, 20), x0:x0 + rng.integers(5, 20)] = rng.integers(0, 255, 3)
    disc = disc_mask(h, w, h * 0.45, w * 0.42, h * 0.2, soft=1.0)
    tex = 200 + 40 * np.sin(xx / 4)[..., None] * np.cos(yy / 5)[..., None]
    col = np.concatenate([tex, tex * 0.85, tex * 0.3], -1)
    img = bg * (1 - disc[..., None]) + col * disc[..., None]
    fig = ((np.abs(xx - w * 0.7) < w * 0.06) & (yy > h * 0.35) & (yy < h * 0.85)).astype(np.float32)
    fig = np.maximum(fig, disc_mask(h, w, h * 0.3, w * 0.7, h * 0.06, soft=1.0))
    img = img * (1 - fig[..., None]) + np.array([40, 25, 70], np.float32) * fig[..., None]
    return np.clip(img, 0, 255).astype(np.uint8), np.maximum(disc, fig) > 0.5


real = pytest.mark.skipif(not (co.model_available() and gpu.cuda_ok()), reason="cut-out model not in models/hub or no GPU")


@real
def test_real_model_finds_the_subject():
    rgb, known = synthetic_scene()
    m = co.Matting()
    try:
        out = m.cut_out(rgb)
    finally:
        m.close()
    a = out[..., 3] >= 128
    iou = (a & known).sum() / max(1, (a | known).sum())
    print(f"real cut-out IoU={iou:.3f} time={m.last_stats['seconds']:.2f}s device={m.last_stats['device']}")
    assert iou > co.REAL_TEST_IOU, iou
