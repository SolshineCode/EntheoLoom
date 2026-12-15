"""Integration tests for Lean Mode wiring across app, engine, server, assistant, and MCP (no GPU, no devices)."""
import json
import sys
import urllib.request
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from loopkit import library as lk_lib  # noqa: E402
from loopkit import sidecar as lk_sc  # noqa: E402
from stage import app  # noqa: E402
from stage import assistant as sa  # noqa: E402
from stage import engine as se  # noqa: E402
from stage import library as sl  # noqa: E402
from stage import mcp_server as ms  # noqa: E402
from stage import server as ss  # noqa: E402
from stage.clock import Clock  # noqa: E402
from stage.lean import budgets as lb  # noqa: E402
from stage.lean import gate as lg  # noqa: E402
from stage.lean import profile as lp  # noqa: E402

FEATURES = ["level", "low", "mid", "high", "flux", "silence", "stale", "kick", "snare", "hat", "onset",
            "kick_n", "snare_n", "hat_n", "onset_n"] + [f"band{i}" for i in range(8)]
TOKEN = "lean-test-token"


class DummyAnalyzer:
    def features(self):
        return {k: 0.0 for k in FEATURES}


def _make_clip(root, slug, width=854, height=480, frames=96, codec="hap", tags=()):
    p = lk_lib.clip_paths(root, slug)
    p.dir.mkdir(parents=True, exist_ok=True)
    p.video.write_bytes(b"fake")
    cid = str(uuid.uuid4())
    data = lk_sc.new_sidecar(
        video=p.video_name, width=width, height=height, fps={"num": 30, "den": 1}, frames=frames,
        beats=4.0, codec=codec, tags=list(tags), id=cid, palette=["#112233"],
        provenance={"program": "loopkit.ingest", "source_name": None},
    )
    lk_sc.save(p.sidecar, data)
    return cid


# ------------------------------------------------------------------ CLI & app.run() wiring

def test_parse_args_accepts_lean_flags_with_safe_defaults():
    a0 = app.parse_args([])
    assert a0.lean is None and a0.lean_preset is None and a0.fps_cap is None
    a1 = app.parse_args(["--lean", "on", "--lean-preset", "venue11", "--fps-cap", "24"])
    assert a1.lean == "on" and a1.lean_preset == "venue11" and a1.fps_cap == 24
    a2 = app.parse_args(["--lean", "auto"])
    assert a2.lean == "auto"


class _FakeWindow:
    def __init__(self, renderer="Fake GPU NVIDIA", size=(1280, 720), frames=3):
        self.renderer = renderer
        self.size = size
        self.fb = size
        self.frames_left = frames
        self.swaps = 0

    def should_close(self):
        return self.frames_left <= 0

    def framebuffer_size(self):
        self.frames_left -= 1
        return self.fb

    def swap(self):
        self.swaps += 1

    def poll(self, wait=None):
        pass

    def service(self):
        pass

    def close(self):
        pass


class _FakePipeline:
    def __init__(self):
        self.rendered = 0
        self.previews = 0
        self.flash_states = []
        self.comp = type("C", (), {"stats": lambda self: {}})()
        self.cache = type("K", (), {"stats": lambda self: {}})()

    def pin(self, ids):
        pass

    def service(self):
        pass

    def set_flash_limit(self, on):
        self.flash_states.append(bool(on))

    def render(self, plan, fw, fh, dt):
        self.rendered += 1

    def render_preview(self, plan):
        self.previews += 1

    def monitor_jpeg(self, name):
        return None

    def release(self):
        pass


class _FakeBackend:
    def __init__(self, renderer="Fake GPU NVIDIA", frames=3):
        self.renderer = renderer
        self.frames = frames
        self.window = None
        self.pipeline = None
        self.seen_args = None
        self.recorder_called = False
        self.extras_called = False

    def open_window(self, args):
        self.window = _FakeWindow(renderer=self.renderer, frames=self.frames)
        return self.window

    def make_pipeline(self, window, args, resolve_path):
        self.seen_args = args
        self.pipeline = _FakePipeline()
        return self.pipeline

    def make_recorder(self, window, pipeline, args, source):
        self.recorder_called = True
        return None

    def make_extras(self, window, pipeline, engine, args, *a, **k):
        self.extras_called = True
        return None


def test_app_run_in_venue11_skips_preview_midi_assistant_senses_recorder_and_clamps_vram(monkeypatch, tmp_path):
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    # Pre-populate settings with a microphone input: Lean Mode must NEVER open a microphone!
    (state_dir / "settings.json").write_text(json.dumps({
        "version": 1,
        "audio_input": {"name": "Built-in Microphone", "kind": "input"},
    }), encoding="utf-8")

    started = dict(midi=False, assistant=False, audio_choices=[], senses=False)

    monkeypatch.setattr(app, "start_midi", lambda eng, st, enabled=True, warn=None: started.__setitem__("midi", bool(enabled)) or None)
    monkeypatch.setattr(app, "make_assistant", lambda eng, lib: started.__setitem__("assistant", True) or None)

    class _NoAudioInput:
        def __init__(self, analyzer, choice=None, **kw):
            started["audio_choices"].append(dict(choice or {}))
            self._choice = dict(choice or {"name": "none", "kind": "none"})

        def start(self):
            pass

        def stop(self):
            pass

        def state(self):
            return dict(name=self._choice.get("name", "none"), kind=self._choice.get("kind", "none"), ok=True, error=None)

        def devices(self):
            return []

        def select(self, dev, kind=None):
            return self.state()

    monkeypatch.setattr(app, "AudioInput", _NoAudioInput)

    # Capture Engine instance created during run()
    seen_engine = []
    real_engine = app.Engine

    def wrap_engine(*a, **k):
        e = real_engine(*a, **k)
        seen_engine.append(e)
        return e

    monkeypatch.setattr(app, "Engine", wrap_engine)
    monkeypatch.setattr(app, "start_server", lambda *a, **k: type("S", (), {"url": "http://127.0.0.1:1/?k=t", "stop": lambda self: None})())

    backend = _FakeBackend(renderer="Intel(R) HD Graphics 4200", frames=3)
    args = app.parse_args([
        "--library", str(lib_dir), "--state", str(state_dir),
        "--hidden", "--no-browser", "--port", "0",
        "--lean", "on", "--lean-preset", "venue11", "--flash-limit", "on",
    ])
    rc_code = app.run(args, backend)
    assert rc_code == 0
    assert backend.pipeline.rendered == 3
    assert backend.pipeline.previews == 0                      # no preview rendering in Lean!
    assert backend.pipeline.flash_states == [True]             # output flash limiter untouched!
    assert backend.seen_args.vram == 224                       # clamped to venue11 cache budget!
    assert started["midi"] is False                            # MIDI off!
    assert started["assistant"] is False                       # local LLM / assistant off!
    assert backend.recorder_called is False                    # recorder off!
    assert backend.extras_called is False                      # extra outputs off!
    # Microphone choice was sanitized away so a mic is NEVER opened!
    assert all(c.get("kind") != "input" for c in started["audio_choices"])

    eng = seen_engine[0]
    assert eng.lean_active is True
    assert eng.live()["lean"]["preset"] == "venue11"
    assert eng.live()["lean"]["features"]["flash_limit"] == lg.ON
    assert eng.live()["lean"]["features"]["preview"] == lg.OFF
    # Trying to switch audio_input to a microphone at runtime is refused
    with pytest.raises(ValueError):
        eng.audio_input_command({"device": "Built-in Microphone", "kind": "input"})


def test_app_run_with_lean_off_preserves_standard_preview_and_behavior(monkeypatch, tmp_path):
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    state_dir = tmp_path / "state"
    monkeypatch.setattr(app, "start_midi", lambda *a, **k: None)
    monkeypatch.setattr(app, "make_assistant", lambda *a, **k: None)
    monkeypatch.setattr(app, "start_server", lambda *a, **k: type("S", (), {"url": "http://127.0.0.1:1/?k=t", "stop": lambda self: None})())

    backend = _FakeBackend(renderer="Fake GPU NVIDIA", frames=3)
    args = app.parse_args([
        "--library", str(lib_dir), "--state", str(state_dir),
        "--hidden", "--no-browser", "--no-audio", "--port", "0", "--lean", "off",
    ])
    rc_code = app.run(args, backend)
    assert rc_code == 0
    assert backend.pipeline.rendered == 3
    assert backend.pipeline.previews == 3                      # preview still renders when Lean is OFF!
    assert backend.seen_args.vram == 1200


# ------------------------------------------------------------------ Engine, Server, Assistant, and MCP exposure

def test_engine_blocks_cameras_and_server_and_mcp_expose_lean_capability_gate(tmp_path):
    root = tmp_path / "lib"
    root.mkdir()
    baked_id = _make_clip(root, "ascend-portal-480p", width=856, height=480, frames=96, codec="hap", tags=["baked", "ascend", "portal"])
    heavy_id = _make_clip(root, "ascend-portal-4k", width=3840, height=2160, frames=300, codec="hap_q", tags=["ascend", "portal"])
    lib = sl.Library(root)
    lib.rescan()
    panel = tmp_path / "panel"
    panel.mkdir()
    (panel / "index.html").write_text("<html></html>", encoding="utf-8")

    t = [1000.0]
    eng = se.Engine(root, tmp_path / "state", analyzer=DummyAnalyzer(), clock=Clock(now=lambda: t[0]),
                    now=lambda: t[0], library=lib)
    cam_probed = []
    eng.sources_lister = lambda busy_cameras=(), include_cameras=False, camera_cache_s=30.0: (
        cam_probed.append(bool(include_cameras)) or
        ([dict(id="live:camera:0", name="USB Cam", kind="camera", size=(640, 480), ok=True)] if include_cameras else [])
    )

    sel = lp.select_profile(mode="on", preset="venue11")
    gate = lg.CapabilityGate(sel.profile)
    dog = lb.MemoryWatchdog(budget_mb=1200, read_rss_mb=lambda: 750.0, now=lambda: t[0], log=lambda m: None)
    eng.attach_lean(sel, gate=gate, memory_watchdog=dog)
    eng.frame(1.0 / 30.0)

    # Camera probing is forced OFF in Lean Mode, and slot_from_source refuses cameras
    assert eng.list_sources(cameras=True) == []
    assert cam_probed == [False]
    eng.submit(dict(cmd="slot_from_source", deck=0, layer=0, column=0, source_id="live:camera:0"))
    eng.frame(1.0 / 30.0)
    assert any("camera" in e["error"].lower() or "webcam" in e["error"].lower() or "lean" in e["error"].lower()
               for e in eng.live()["errors"])

    # HTTP server exposes /api/live (with lean), /api/meta (with lean), /api/lean, and annotated /api/library
    srv = ss.StageServer(eng, lib, panel, port=0, token=TOKEN)
    srv.start()
    try:
        def get(path):
            rq = urllib.request.Request(f"http://127.0.0.1:{srv.port}{path}", headers={"X-Token": TOKEN})
            with urllib.request.urlopen(rq, timeout=5) as resp:
                return json.loads(resp.read())

        live = get("/api/live")
        assert live["lean"]["active"] is True
        assert live["lean"]["preset"] == "venue11"
        assert live["lean"]["features"]["sdf_morph"] == lg.DEGRADED
        assert live["lean"]["features"]["smoke_particles"] == lg.OFF
        assert live["lean"]["features"]["flash_limit"] == lg.ON
        assert live["lean"]["memory"]["rss_mb"] == 750.0

        meta = get("/api/meta")
        assert meta["lean"]["active"] is True
        assert "hue" in meta["lean_runnable"]["effects"]
        assert "glow" not in meta["lean_runnable"]["effects"]

        cat = get("/api/lean")
        assert cat["summary"]["preset"] == "venue11"
        assert "ascend_portal" in cat["items"]["generators"]
        assert cat["items"]["generators"]["ascend_portal"]["cost"] == lg.BAKED_ONLY
        assert baked_id in cat["items"]["generators"]["ascend_portal"]["baked_alternative"]

        lib_resp = get("/api/library")
        by_id = {c["id"]: c for c in lib_resp["clips"]}
        assert by_id[baked_id]["lean"]["cost"] == lg.LIVE_OK
        assert by_id[heavy_id]["lean"]["cost"] == lg.BAKED_ONLY
        assert baked_id in by_id[heavy_id]["lean"]["baked_alternative"]

        # Assistant compact context includes LEAN info when active
        summary = sa.summarise(eng.structure()[1], live, lib_resp["clips"])
        assert "LEAN ON" in summary and "venue11" in summary and "baked" in summary.lower()

        # MCP Hub exposes Lean Mode in stage_state (text and json) and stage_library_search
        hub = ms.Hub([ms.Stage("main", f"http://127.0.0.1:{srv.port}", TOKEN)])
        st_json = json.loads(hub.tool_state("main", fmt="json"))
        assert st_json["lean"]["active"] is True
        assert st_json["lean"]["preset"] == "venue11"
        assert st_json["lean"]["features"]["sdf_morph"] == lg.DEGRADED
        st_text = hub.tool_state("main", fmt="text")
        assert "lean:" in st_text.lower() and "venue11" in st_text
        lib_text = hub.tool_library("main")
        assert "baked-only" in lib_text and baked_id in lib_text
    finally:
        srv.stop()
        eng.close()
        lib.close()
