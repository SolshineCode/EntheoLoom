"""Tests for stage.lean.budgets, mesh decimation/refusal, texture caps, frame pacing, and memory watchdog."""
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stage import meshes as sm  # noqa: E402
from stage import safety as sf  # noqa: E402
from stage.lean import budgets as lb  # noqa: E402
from stage.lean import profile as lp  # noqa: E402


def _make_grid_mesh(nx=40, ny=40, with_uv=True, with_glow=True):
    """Build a synthetic triangulated grid mesh with 2 * nx * ny triangles (e.g. 40x40 -> 3,200 triangles)."""
    xs = np.linspace(-1.0, 1.0, nx + 1, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, ny + 1, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    gz = 0.1 * np.sin(gx * 3.0) * np.cos(gy * 3.0)
    verts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3).astype(np.float32)
    idx = []
    stride = ny + 1
    for i in range(nx):
        for j in range(ny):
            a = i * stride + j
            b = (i + 1) * stride + j
            c = (i + 1) * stride + (j + 1)
            d = i * stride + (j + 1)
            idx.extend([a, b, c, a, c, d])
    idx = np.asarray(idx, dtype=np.int64)
    pos = verts[idx]
    t = pos.reshape(-1, 3, 3)
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    ln = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.where(ln > 1e-12, fn / np.maximum(ln, 1e-20), np.array([0.0, 0.0, 1.0]))
    nrm = np.repeat(fn, 3, axis=0).astype(np.float32)
    col = np.full((len(pos), 3), (0.8, 0.4, 0.2), dtype=np.float32)
    uv = ((pos[:, :2] + 1.0) * 0.5).astype(np.float32) if with_uv else None
    glow = np.full((len(pos), 3), (0.1, 0.2, 0.3), dtype=np.float32) if with_glow else None
    return sm.Mesh(pos, nrm, col, len(idx) // 3, uv, glow)


def _pack_glb(mesh):
    """Pack a Mesh's flat positions into a minimal valid binary glTF 2.0 (.glb) bytes payload."""
    pos = np.ascontiguousarray(mesh.positions, dtype="<f4")
    bin_bytes = pos.tobytes()
    while len(bin_bytes) % 4:
        bin_bytes += b"\x00"
    js = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "mode": 4}]}],
        "accessors": [{
            "bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3",
            "min": pos.min(0).tolist(), "max": pos.max(0).tolist(),
        }],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos.tobytes())}],
        "buffers": [{"byteLength": len(pos.tobytes())}],
    }
    js_bytes = json.dumps(js).encode("utf-8")
    while len(js_bytes) % 4:
        js_bytes += b" "
    total = 12 + 8 + len(js_bytes) + 8 + len(bin_bytes)
    hdr = struct.pack("<III", 0x46546C67, 2, total)
    c_js = struct.pack("<II", len(js_bytes), 0x4E4F534A) + js_bytes
    c_bin = struct.pack("<II", len(bin_bytes), 0x004E4942) + bin_bytes
    return hdr + c_js + c_bin


# ------------------------------------------------------------------ resolution, texture & frame pacer

def test_scaled_size_and_texture_budget_clamping():
    assert lb.scaled_size((854, 480), 1.0) == (854, 480)
    assert lb.scaled_size((1280, 720), 0.75) == (960, 540)
    assert lb.scaled_size((854, 480), 0.5) == (428, 240)
    # Texture cap: 1024 px max
    ok, clamped, why = lb.check_texture_budget(2048, 1024, max_dim=1024)
    assert ok is False and clamped == (1024, 512) and "1024" in why
    ok2, clamped2, why2 = lb.check_texture_budget(1024, 768, max_dim=1024)
    assert ok2 is True and clamped2 == (1024, 768) and why2 is None


def test_frame_pacer_enforces_hard_fps_cap_without_negative_sleep():
    t = [10.0]
    pacer = lb.FramePacer(fps_cap=30, now=lambda: t[0])
    # Frame took 10 ms out of 33.33 ms budget -> sleep ~23.33 ms
    sleep = pacer.sleep_needed(frame_start=10.0, now_t=10.010)
    assert 0.022 < sleep < 0.025
    # Frame overran budget (50 ms > 33.33 ms) -> sleep 0.0
    assert pacer.sleep_needed(frame_start=10.0, now_t=10.050) == 0.0
    # Uncapped pacer -> 0.0
    assert lb.FramePacer(fps_cap=None).sleep_needed(10.0, 10.001) == 0.0


# ------------------------------------------------------------------ mesh decimation & budget refusal

def test_decimate_mesh_reduces_triangles_within_budget_preserving_attributes():
    mesh = _make_grid_mesh(40, 40)  # 3,200 triangles
    assert mesh.triangles == 3200
    dec = lb.decimate_mesh(mesh, max_triangles=500)
    assert 1 <= dec.triangles <= 500
    assert dec.positions.shape == (dec.triangles * 3, 3)
    assert dec.normals.shape == (dec.triangles * 3, 3)
    assert dec.colors.shape == (dec.triangles * 3, 3)
    assert dec.uvs is not None and dec.uvs.shape == (dec.triangles * 3, 2)
    assert dec.glows is not None and dec.glows.shape == (dec.triangles * 3, 3)
    assert np.isfinite(dec.positions).all()
    assert np.isfinite(dec.normals).all()
    # Normals are unit length
    lens = np.linalg.norm(dec.normals, axis=1)
    assert np.allclose(lens, 1.0, atol=1e-3)


def test_decimate_mesh_is_noop_when_already_within_budget():
    mesh = _make_grid_mesh(10, 10)  # 200 triangles
    out = lb.decimate_mesh(mesh, max_triangles=500)
    assert out is mesh


def test_decimate_arrays_rejects_non_finite_positions_within_and_over_budget():
    for val in (np.nan, np.inf, -np.inf):
        bad = np.array([[0.0, 0.0, 0.0], [1.0, val, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        with pytest.raises(ValueError, match="finite"):
            lb.decimate_arrays(bad, None, None, None, None, 10)  # within budget
        with pytest.raises(ValueError, match="finite"):
            lb.decimate_arrays(np.vstack([bad, bad]), None, None, None, None, 1)  # over budget


def test_load_glb_honors_lean_triangle_budget_by_decimating_or_refusing():
    mesh = _make_grid_mesh(30, 30)  # 1,800 triangles
    glb = _pack_glb(mesh)
    # Default: unchanged, loads all 1,800 triangles
    full = sm.load_glb(glb)
    assert full.triangles == 1800
    # Decimate at load to <= 400 triangles
    dec = sm.load_glb(glb, max_triangles=400, decimate=True)
    assert 1 <= dec.triangles <= 400
    # Refuse cleanly when decimate=False
    with pytest.raises(sm.ModelError) as exc:
        sm.load_glb(glb, max_triangles=400, decimate=False)
    msg = str(exc.value).lower()
    assert "400" in msg and "triangle" in msg


def test_load_glb_enforces_source_triangle_cap_before_decimation(monkeypatch):
    from stage.lean import gate as lg

    mesh = _make_grid_mesh(30, 30)  # 1,800 triangles
    glb = _pack_glb(mesh)
    # Simulate source ceiling of 1,000 triangles while target budget is 400
    monkeypatch.setattr(lg, "MAX_DECIMATE_SOURCE_TRIANGLES", 1000)
    called = []
    monkeypatch.setattr(lb, "enforce_model_budget", lambda *a, **k: called.append(True))

    with pytest.raises(lb.ModelBudgetError):
        sm.load_glb(glb, max_triangles=400, decimate=True)
    assert called == []

    # Under the source ceiling (2,000 >= 1,800), decimation still proceeds to the 400-triangle budget
    monkeypatch.setattr(lg, "MAX_DECIMATE_SOURCE_TRIANGLES", 2000)
    monkeypatch.undo()
    monkeypatch.setattr(lg, "MAX_DECIMATE_SOURCE_TRIANGLES", 2000)
    dec = sm.load_glb(glb, max_triangles=400, decimate=True)
    assert 1 <= dec.triangles <= 400


# ------------------------------------------------------------------ process memory watchdog & Health hook

def test_memory_watchdog_warns_at_threshold_respects_cooldown_and_recovers():
    t = [0.0]
    rss = [600.0]
    logs = []
    dog = lb.MemoryWatchdog(budget_mb=1200, warn_ratio=0.85, cooldown_s=30.0,
                            read_rss_mb=lambda: rss[0], now=lambda: t[0], log=logs.append)
    s0 = dog.sample(force=True)
    assert s0["state"] == "ok" and s0["rss_mb"] == 600.0 and logs == []

    # Cross 85% warn threshold (1020 MB)
    t[0] = 10.0
    rss[0] = 1050.0
    s1 = dog.sample(force=True)
    assert s1["state"] == "warn" and len(logs) == 1
    assert "1050" in logs[0] and "1200" in logs[0]

    # Within cooldown -> no duplicate warning
    t[0] = 20.0
    rss[0] = 1080.0
    dog.sample(force=True)
    assert len(logs) == 1

    # Cross 100% critical -> escalates immediately
    t[0] = 25.0
    rss[0] = 1260.0
    s2 = dog.sample(force=True)
    assert s2["state"] == "over" and len(logs) == 2

    # Recover well below warn threshold -> resets cleanly
    t[0] = 60.0
    rss[0] = 700.0
    s3 = dog.sample(force=True)
    assert s3["state"] == "ok"


def test_health_accepts_lean_p95_limit_and_memory_watchdog_without_changing_defaults():
    t = [0.0]
    logs = []
    dog = lb.MemoryWatchdog(budget_mb=1200, read_rss_mb=lambda: 800.0, now=lambda: t[0], log=logs.append)
    # 30 fps Lean Mode: 33 ms frames should NOT trigger the 20 ms 60fps watchdog
    h = sf.Health(now=lambda: t[0], log=logs.append, window=60, watchdog=True,
                  p95_limit_ms=lb.p95_limit_for_fps(30), memory_watchdog=dog)
    for _ in range(30):
        t[0] += 0.25
        h.record(1.0 / 30.0)
        snap = h.snapshot(lambda: {}, lambda: {})
    assert logs == []
    assert snap["late_frames"] == 0  # 33.3 ms frames at 30 fps must not trip the 60 fps 25 ms threshold
    assert snap["memory"]["rss_mb"] == 800.0
    assert snap["memory"]["budget_mb"] == 1200
    assert snap["memory"]["state"] == "ok"
    # Genuinely late frames (> 50 ms at 30 fps) must still increment late_frames
    h.record(0.060)
    t[0] += 0.6
    snap2 = h.snapshot(lambda: {}, lambda: {})
    assert snap2["late_frames"] == 1


def test_late_ms_for_fps_and_process_rss_mb_on_current_platform():
    assert lb.late_ms_for_fps(None) == 25.0
    assert lb.late_ms_for_fps(60) == 25.0
    assert lb.late_ms_for_fps(30) == 50.0
    assert lb.late_ms_for_fps(24) == 62.5
    if sys.platform == "win32":
        rss = lb.process_rss_mb()
        assert rss > 5.0, f"expected real Windows process RSS > 5 MB, got {rss}"


def test_subsystem_policy_disables_unused_and_privacy_sensitive_subsystems_in_lean():
    v = lb.subsystem_policy(lp.get_preset("venue11"))
    assert v["midi"] is False
    assert v["assistant"] is False
    assert v["senses"] is False
    assert v["camera"] is False
    assert v["microphone"] is False
    assert v["preview"] is False
    assert v["monitor"] is False
    assert v["recorder"] is False
    assert v["extra_outputs"] is False
    assert v["flash_limit_preserved"] is True


def test_compositor_scaled_size_caps_to_profile_output_size_before_render_scale():
    from stage.render.compositor import Compositor

    c = Compositor.__new__(Compositor)
    v11 = lp.get_preset("venue11")
    c._output_size = v11.output_size
    c._render_scale = v11.render_scale
    assert c._scaled_size(1920, 1080) == (854, 480)
    assert c._scaled_size(640, 360) == (640, 360)

    c._render_scale = 0.5
    assert c._scaled_size(1920, 1080) == (428, 240)

    c._output_size = None
    c._render_scale = 1.0
    assert c._scaled_size(1920, 1080) == (1920, 1080)


def test_compositor_handle_enforces_lean_clip_resolution_and_vram_limits(tmp_path):
    from collections import Counter
    from stage.lean import gate as lg
    from stage.render.compositor import Compositor

    # 1) 4K clip with sidecar on disk must be blocked BEFORE cache.want() is ever called
    clip_dir = tmp_path / "clips" / "huge-4k"
    clip_dir.mkdir(parents=True)
    vid_4k = clip_dir / "huge-4k.mov"
    vid_4k.write_bytes(b"fake")
    (clip_dir / "huge-4k.loop.json").write_text(json.dumps({
        "width": 3840, "height": 2160, "frames": 10, "codec": "hap",
    }), encoding="utf-8")

    # 2) Normal 480p clip with sidecar
    ok_dir = tmp_path / "clips" / "ok-480p"
    ok_dir.mkdir(parents=True)
    vid_ok = ok_dir / "ok-480p.mov"
    vid_ok.write_bytes(b"fake")
    (ok_dir / "ok-480p.loop.json").write_text(json.dumps({
        "width": 854, "height": 480, "frames": 60, "codec": "hap",
    }), encoding="utf-8")

    class _Handle:
        def __init__(self, w, h, frames, fmt="hap"):
            self.width, self.height, self.frames, self.frames_ready, self.format = w, h, frames, frames, fmt

    wanted = []
    handles = {
        "cid-4k": _Handle(3840, 2160, 10),
        "cid-over-vram": _Handle(854, 480, 600),  # ~117 MB > 100.8 MB single-clip cap
        "cid-ok": _Handle(854, 480, 60),
    }

    class _FakeCache:
        def want(self, cid, path):
            wanted.append((cid, path))
        def get(self, cid):
            return handles.get(cid)
        def status(self, cid):
            return None

    paths = {"cid-4k": str(vid_4k), "cid-ok": str(vid_ok)}
    prof = lp.get_preset("venue11")
    c = Compositor.__new__(Compositor)
    c._lean_profile = prof
    c._lean_gate = lg.CapabilityGate(prof)
    c._clip_allowed = {}
    c._notes = Counter()
    c.cache = _FakeCache()
    c.resolve_path = paths.get

    assert c._handle("cid-4k") is None
    assert wanted == []
    assert c._notes["lean_clip_blocked"] == 1

    # Over-budget handle without sidecar is also blocked before drawing
    assert c._handle("cid-over-vram") is None
    assert c._notes["lean_clip_blocked"] == 2

    # Within-budget 480p clip loads and returns handle normally
    assert c._handle("cid-ok") is handles["cid-ok"]
    assert wanted == [("cid-ok", str(vid_ok))]


def test_compositor_degraded_transition_crossfades_and_bypasses_dive_zoom():
    from collections import Counter
    from stage.render.compositor import Compositor

    calls = []
    uniforms = {}

    class _FakeTg:
        size = (854, 480)
        tex = {"C0": "texC0", "L0": "texL0", "L1": "texL1"}
        fbo = {"C0": "fboC0", "L0": "fboL0", "L1": "fboL1"}

    c = Compositor.__new__(Compositor)
    c._degraded_transitions = {"morph": "fade", "soup": "fade", "dive": "fade"}
    c._notes = Counter()
    c._set = lambda prog, k, v: uniforms.setdefault(prog, {}).__setitem__(k, v)
    c._pass = lambda prog, dst, texs, size: calls.append((prog, dict(uniforms.get(prog, {}))))

    lay = {"i": 0, "blend": "alpha", "direct": False}
    fs = {"tg": _FakeTg(), "w": 854, "h": 480, "name": "output"}
    c._finish_draw(0, lay, fs, op=0.8, reveal={"kind": "morph", "progress": 0.4, "soft": 0.05, "x": 0.0, "y": 0.0, "fade": 1.0}, additive=False)
    assert len(calls) == 1
    prog, vals = calls[0]
    assert prog != "blend_add"
    assert prog == "blend_iris"
    assert vals["op"] == pytest.approx(0.8)
    assert vals["fade"] == pytest.approx(0.4)
    assert vals["radius"] >= 1000.0

    # Dive zoom/dimming helper must be bypassed when dive is degraded
    assert c._dive_transform({"kind": "dive", "progress": 0.5, "x": 0.2, "y": -0.3, "soft": 0.05, "fade": 1.0}, fs) == ((0.0, 0.0), 1.0, 1.0)
    assert c._dive_transform({"kind": "dive_out", "progress": 0.5, "x": 0.2, "y": -0.3, "soft": 0.05, "fade": 1.0}, fs) == ((0.0, 0.0), 1.0, 1.0)

    # Without degradation, dive_out zooms and dims as usual
    c._degraded_transitions = {}
    zc, zf, bright = c._dive_transform({"kind": "dive_out", "progress": 0.5, "x": 0.2, "y": -0.3, "soft": 0.05, "fade": 1.0}, fs)
    assert zc == (0.2, -0.3) and zf > 1.0 and bright < 1.0


def _prefetch_compositor(preview_enabled, wanted):
    from collections import Counter
    from stage.lean import gate as lg
    from stage.render.compositor import Compositor

    class _FakeCache:
        def want(self, cid, path):
            wanted.append((cid, path))

    prof = lp.get_preset("venue11")
    c = Compositor.__new__(Compositor)
    c._lean_profile = prof
    c._lean_gate = lg.CapabilityGate(prof)
    c._clip_allowed = {}
    c._notes = Counter()
    c.cache = _FakeCache()
    c._preview_enabled = preview_enabled
    c.resolve_path = lambda cid: None if cid.startswith("model:") else f"/lib/{cid}.mov"
    return c


def _cued(*layers):
    return {"preview": [{"draws": [{"clip_id": cid} for cid in ids]} for ids in layers]}


def test_lean_prefetches_cued_clips_before_go_only_when_the_preview_is_off_and_only_on_a_change():
    wanted = []
    c = _prefetch_compositor(False, wanted)
    plan = _cued(["a"], ["b", "model:cube"], ["a"])
    assert c.prefetch_cued(plan) == 2                      # a and b (once each); the model has no library path
    assert wanted == [("a", "/lib/a.mov"), ("b", "/lib/b.mov")]
    assert c.prefetch_cued(plan) == 0 and len(wanted) == 2  # same cue: nothing asked again, every frame is cheap
    assert c.prefetch_cued(_cued(["c"])) == 1 and wanted[-1] == ("c", "/lib/c.mov")
    assert c.prefetch_cued({"preview": []}) == 0 and c.prefetch_cued({}) == 0 and c.prefetch_cued(None) == 0


def test_standard_mode_with_a_preview_never_prefetches_and_a_clip_over_the_lean_budget_is_not_asked_for():
    wanted = []
    assert _prefetch_compositor(True, wanted).prefetch_cued(_cued(["a"])) == 0 and wanted == []
    c = _prefetch_compositor(False, wanted)
    c._clip_allowed["big"] = False                         # the gate already refused it: baked-only, never loaded live
    assert c.prefetch_cued(_cued(["big", "ok"])) == 1 and wanted == [("ok", "/lib/ok.mov")]
