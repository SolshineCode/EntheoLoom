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


# ------------------------------------------------------------------ Cross-stream integration (core + phone + bake)

def test_end_to_end_profile_selection_gate_stage_state_phone_panel_and_bake_budget_refusal(tmp_path):
    """End-to-end GPU-free integration across all three streams:
    profile selection -> gate state in stage_state -> phone panel routes serving lean block ->
    bake recipe refused when over budget (both disk budget and Lean profile clip VRAM cap).
    """
    import http.client
    import shutil
    import subprocess

    from stage.bake import queue as bq
    from stage.bake import recipe as br
    from stage.lean import bench as lbench

    # 1. Profile selection (Dell Venue 11 Pro 7130 synthetic probe -> venue11 preset)
    venue_probe = lbench.HardwareProbe(
        renderer="Intel(R) HD Graphics 4200",
        vendor="Intel",
        gl_version="4.3.0 - Build 20.19.15.5126",
        version_code=430,
        software_gl=False,
        usable_gpu=True,
        ram_mb=4096,
        logical_cores=4,
        gpu_score=0.18,
        cpu_score=0.45,
        bench_ms=14.2,
    )
    sel = lp.select_profile(mode="auto", probe=venue_probe)
    assert sel.auto_triggered is True
    assert sel.profile.active is True
    assert sel.profile.name == "venue11"
    assert sel.profile.output_size == (854, 480)
    assert sel.profile.fps_cap == 30
    assert sel.profile.vram_budget_mb == 224

    # 2. Gate state in stage_state & phone panel routes serving real stage/panel assets + lean block
    root = tmp_path / "lib"
    root.mkdir()
    baked_id = _make_clip(root, "temple-orbit-baked", width=852, height=480, frames=120, codec="hap", tags=["baked", "temple"])
    lib = sl.Library(root)
    lib.rescan()
    panel_dir = ROOT / "stage" / "panel"

    t = [2000.0]
    eng = se.Engine(root, tmp_path / "state", analyzer=DummyAnalyzer(), clock=Clock(now=lambda: t[0]),
                    now=lambda: t[0], library=lib)
    gate = lg.CapabilityGate(sel.profile, probe=venue_probe)
    dog = lb.MemoryWatchdog(budget_mb=sel.profile.process_memory_mb, read_rss_mb=lambda: 680.0,
                            now=lambda: t[0], log=lambda m: None)
    eng.attach_lean(sel, gate=gate, memory_watchdog=dog)
    eng.frame(1.0 / 30.0)

    srv = ss.StageServer(eng, lib, panel_dir, port=0, token=TOKEN)
    srv.start()
    try:
        # 2a. MCP stage_state exposes the exact lean block + capability gate
        hub = ms.Hub([ms.Stage("main", f"http://127.0.0.1:{srv.port}", TOKEN)])
        st = json.loads(hub.tool_state("main", fmt="json"))
        assert st["lean"]["active"] is True
        assert st["lean"]["preset"] == "venue11"
        assert st["lean"]["budgets"]["output_size"] == [854, 480]
        assert st["lean"]["budgets"]["fps_cap"] == 30
        assert st["lean"]["budgets"]["vram_budget_mb"] == 224
        assert st["lean"]["features"]["sdf_morph"] == lg.DEGRADED
        assert st["lean"]["features"]["smoke_particles"] == lg.OFF
        assert st["lean"]["features"]["flash_limit"] == lg.ON
        assert st["lean"]["degraded_transitions"]["morph"] == "fade"
        assert "glow" in st["lean"]["blocked_effects"]
        assert "ascend_portal" in st["lean"]["blocked_generators"]

        # 2b. Phone panel route flow: /?phone=1&k=TOKEN -> 302 /?phone=1 + cookie -> HTML + /api/live + /api/lean
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
        conn.request("GET", f"/?phone=1&k={TOKEN}", headers={"Host": f"127.0.0.1:{srv.port}"})
        r0 = conn.getresponse()
        r0.read()
        assert r0.status == 302
        assert r0.getheader("Location") == "/?phone=1"
        cookie = r0.getheader("Set-Cookie").split(";")[0]

        conn.request("GET", "/?phone=1", headers={"Host": f"127.0.0.1:{srv.port}", "Cookie": cookie})
        r1 = conn.getresponse()
        html = r1.read().decode("utf-8")
        assert r1.status == 200
        assert 'id="phone-root"' in html and "/static/phone.css" in html

        conn.request("GET", "/api/live", headers={"Host": f"127.0.0.1:{srv.port}", "X-Token": TOKEN})
        r2 = conn.getresponse()
        live_pkt = json.loads(r2.read().decode("utf-8"))
        assert r2.status == 200
        assert live_pkt["lean"]["preset"] == "venue11"
        assert live_pkt["lean"]["memory"]["rss_mb"] == 680.0

        conn.request("GET", "/api/lean", headers={"Host": f"127.0.0.1:{srv.port}", "X-Token": TOKEN})
        r3 = conn.getresponse()
        lean_cat = json.loads(r3.read().decode("utf-8"))
        assert r3.status == 200
        assert lean_cat["summary"]["preset"] == "venue11"
        assert baked_id in lean_cat["items"]["generators"]["ascend_portal"]["baked_alternative"]
        conn.close()

        # 2c. Verify phone_logic.js formats both the live packet / stage_state lean block and /api/lean catalog
        node = shutil.which("node")
        if node:
            js_payload = json.dumps({"live": live_pkt, "stageState": st, "catalog": lean_cat})
            script = (
                "import { formatLeanState, formatCapabilityGate } from './phone_logic.js';"
                f"const data = {js_payload};"
                "console.log(JSON.stringify({"
                "  fromLive: formatLeanState(data.live),"
                "  fromStageState: formatLeanState({ stage_state: data.stageState }),"
                "  fromCatalog: formatCapabilityGate(data.catalog),"
                "}));"
            )
            # Feed the script on stdin: the live packet is tens of KB, which would
            # exceed the Windows command-line limit if passed via `node -e`.
            proc = subprocess.run([node, "--input-type=module", "-"], input=script,
                                  cwd=str(panel_dir), capture_output=True, text=True, timeout=15)
            assert proc.returncode == 0, proc.stderr
            parsed = json.loads(proc.stdout)
            for key in ("fromLive", "fromStageState"):
                fl = parsed[key]
                assert fl["active"] is True
                assert fl["preset"] == "venue11"
                assert "854x480" in fl["summary"] and "30 fps" in fl["summary"]
                assert any("224 MB" in d for d in fl["details"])
                assert any("680 / 1200 MB" in d for d in fl["details"])
                assert fl["gate"] is not None
                assert fl["gate"]["degradedTransitions"]["morph"] == "fade"
                assert "glow" in fl["gate"]["blockedEffects"]
                assert any(x["id"] == "flash_limit" for x in fl["gate"]["on"])
            cat_gate = parsed["fromCatalog"]
            assert any(x["id"] == "sdf_morph" and x["degradedTo"] == "fade" for x in cat_gate["degraded"])
            assert any(x["id"] == "smoke_particles" for x in cat_gate["off"])
    finally:
        srv.stop()
        eng.close()
        lib.close()

    # 3. Bake recipe refused when over budget (both disk budget and core LeanProfile clip VRAM cap)
    # 3a. Refused when over disk budget
    rec_v11 = br.model_recipe("temple", camera_move="orbit", preset="venue11")
    assert rec_v11.size == sel.profile.output_size and rec_v11.fps == sel.profile.fps_cap
    q_disk = bq.BakeQueue(tmp_path / "bake_lib_disk", budget_bytes=64 * 1024, profile=sel.profile)
    q_disk.add([rec_v11])
    rendered_disk = []
    with pytest.raises(bq.BudgetExceededError, match="budget"):
        q_disk.run(bake_fn=lambda r, d: rendered_disk.append(r))
    assert rendered_disk == []
    assert q_disk.progress()["refused_budget"] == 1

    # 3b. Refused when over the venue11 profile's single-clip decoded VRAM budget (even with a 4 GB disk budget)
    rec_huge = br.model_recipe("temple", camera_move="orbit", preset="venue11", size=(3840, 2160), beats=32, fps=30)
    q_vram = bq.BakeQueue(tmp_path / "bake_lib_vram", budget_bytes=4 * 1024 ** 3, profile=sel.profile)
    q_vram.add([rec_huge])
    rendered_vram = []
    with pytest.raises(bq.BudgetExceededError, match="VRAM"):
        q_vram.run(bake_fn=lambda r, d: rendered_vram.append(r))
    assert rendered_vram == []
    assert q_vram.progress()["refused_budget"] == 1


def test_unified_decimation_and_core_budgets_shared_between_core_bake_and_pack(tmp_path):
    """Bake and Pack use stage.lean's single decimation helper and preset budgets (no duplicate helpers)."""
    from stage.bake import decimate as bd
    from stage.bake import pack as bpack
    from stage.bake import recipe as br

    # Single canonical decimate_mesh function shared by core and bake
    assert bd.decimate_mesh is lb.decimate_mesh
    v11 = lp.get_preset("venue11")
    lgen = lp.get_preset("lean-generic")
    assert bd.DEFAULT_MAX_TRIANGLES == v11.model_max_triangles == 50_000
    assert bd.DEFAULT_MAX_TEXTURE_PX == v11.model_max_texture_px == 1024

    # Bake presets match core LeanProfile presets
    assert br.PRESETS["venue11"]["size"] == v11.output_size
    assert br.PRESETS["venue11"]["fps"] == v11.fps_cap
    assert br.PRESETS["lean-generic"]["size"] == lgen.output_size
    assert br.PRESETS["lean-generic"]["fps"] == lgen.fps_cap

    # Pack defaults derive from core profile budgets for the requested preset
    lib = tmp_path / "lib"
    lib.mkdir()
    out_dir = tmp_path / "pack_lgen"
    res = bpack.build_pack(lib, out_dir, preset="lean-generic")
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert manifest["max_triangles"] == lgen.model_max_triangles == 75_000
    assert manifest["max_texture_px"] == lgen.model_max_texture_px == 1024


def test_cli_flags_help_coherence_and_lean_off_unchanged(capsys):
    """--lean, --host, --no-browser, --headless, bake, and pack live together coherently with --help text."""
    from entheoloom import cli as ecli
    from stage.bake import cli as bcli

    # Combined Lean + Headless flags
    combined = app.parse_args(["--lean", "on", "--lean-preset", "venue11", "--headless", "--qr-overlay"])
    assert combined.lean == "on"
    assert combined.lean_preset == "venue11"
    assert combined.headless is True
    assert combined.host == "0.0.0.0"
    assert combined.no_browser is True
    assert combined.no_midi is True
    assert combined.qr_overlay is True

    # Lean OFF preserves existing defaults unchanged
    std = app.parse_args(["--lean", "off"])
    assert std.lean == "off"
    assert std.host == "127.0.0.1"
    assert std.no_browser is False
    assert std.no_midi is False
    assert std.headless is False
    assert std.vram == 1200

    # stage.app --help includes all Lean + Headless + LAN flags
    with pytest.raises(SystemExit) as ex:
        app.parse_args(["--help"])
    assert ex.value.code == 0
    stage_help = capsys.readouterr().out
    for flag in ("--lean", "--lean-preset", "--fps-cap", "--host", "--no-browser", "--headless", "--qr-overlay"):
        assert flag in stage_help

    # entheoloom help covers play (with --lean/--host/--no-browser), bake, lean-pack, and pack alias
    assert ecli.main(["help", "play"]) == 0
    play_help = capsys.readouterr().out
    for flag in ("--lean", "--lean-preset", "--fps-cap", "--host", "--no-browser", "--headless"):
        assert flag in play_help

    assert ecli.main(["help", "bake"]) == 0
    bake_help = capsys.readouterr().out
    assert "model" in bake_help and "decimate" in bake_help

    assert ecli.main(["help", "pack"]) == 0
    pack_help = capsys.readouterr().out
    assert "lean-pack" in pack_help and "--preset" in pack_help

    # stage.bake pack --help exposes presets and model budget options
    with pytest.raises(SystemExit) as ex2:
        bcli.main(["pack", "--help"])
    assert ex2.value.code == 0
    bpack_help = capsys.readouterr().out
    assert "venue11" in bpack_help and "lean-generic" in bpack_help and "--max-triangles" in bpack_help


def test_lean_enforces_source_restrictions_at_command_and_source_cache_boundaries(tmp_path):
    from stage.sources import SourceCache, clip_dict

    root = tmp_path / "lib"
    root.mkdir()
    lib = sl.Library(root)
    t = [1000.0]
    eng = se.Engine(root, tmp_path / "state", analyzer=DummyAnalyzer(), clock=Clock(now=lambda: t[0]),
                    now=lambda: t[0], library=lib)
    sel = lp.select_profile(mode="on", preset="venue11")
    gate = lg.CapabilityGate(sel.profile)
    eng.attach_lean(sel, gate=gate)
    eng.frame(1.0 / 30.0)

    # Direct slot_set with camera must be rejected
    eng.submit(dict(cmd="slot_set", deck=0, layer=0, column=0, clip=clip_dict("live:camera:0")))
    eng.frame(1.0 / 30.0)
    assert eng.comp.decks[0].slots.get((0, 0)) is None
    assert eng.live()["errors"]

    # slot_from_source and direct slot_set with Spout under venue11 must be rejected
    eng.submit(dict(cmd="slot_from_source", deck=0, layer=0, column=1, source_id="live:spout:VJ"))
    eng.submit(dict(cmd="slot_set", deck=0, layer=0, column=2, clip=clip_dict("live:spout:VJ")))
    eng.frame(1.0 / 30.0)
    assert eng.comp.decks[0].slots.get((0, 1)) is None
    assert eng.comp.decks[0].slots.get((0, 2)) is None

    # SourceCache with lean gate must refuse camera and venue11 Spout across pin/want/get
    created = []
    class _FakeClipCache:
        def want(self, cid, path=None): pass
        def pin(self, cids): pass
        def get(self, cid): return None
        def status(self, cid): return None
        def release(self): pass

    sc = SourceCache(_FakeClipCache(), None, source_factory=lambda sid, ctx: created.append(sid) or None, lean=gate)
    sc.pin(["live:camera:0", "live:spout:VJ"])
    sc.want("live:camera:0")
    sc.want("live:spout:VJ")
    assert sc.get("live:camera:0") is None
    assert sc.get("live:spout:VJ") is None
    assert created == []
    assert sc.status("live:camera:0").state == "failed"
    assert sc.status("live:spout:VJ").state == "failed"

    # Under lean-generic (non-venue11, hardware GL), Spout is allowed while camera stays blocked
    gen_gate = lg.CapabilityGate(lp.select_profile(mode="on", preset="lean-generic").profile)
    class _StubSource:
        frames_ready = 0
        handle = None
        last_wanted = 0.0
        def status(self): return None
        def release(self): pass
    sc2 = SourceCache(_FakeClipCache(), None, source_factory=lambda sid, ctx: created.append(sid.id) or _StubSource(), lean=gen_gate)
    sc2.want("live:camera:0")
    sc2.want("live:spout:VJ")
    assert created == ["live:spout:VJ"]
    eng.close()
    lib.close()


def test_lean_rejects_implicit_microphone_selection_for_main_and_sidechain(monkeypatch, tmp_path):
    from stage.audio_input import AudioInput

    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()

    fake_devices = [
        {"name": "Speakers", "kind": "loopback", "default": True},
        {"name": "USB Mic", "kind": "input", "default": True},
        {"name": "Headset", "kind": "loopback", "default": False},
        {"name": "Headset", "kind": "input", "default": False},
    ]
    opened = []

    class _FakeSrc:
        def __init__(self, device, capture):
            opened.append((device, capture is not None))
            self.taps = []
        def start(self): pass
        def stop(self): pass

    def _make_audio_input(analyzer, choice=None, devices=None, **kw):
        return AudioInput(
            analyzer, choice=choice, devices=devices or (lambda: list(fake_devices)),
            capture_for=lambda kind, name: (lambda *a: None) if kind == "input" else None,
            make_source=lambda an, dev, cap, log, bo: _FakeSrc(dev, cap),
            log=lambda *a: None,
        )

    monkeypatch.setattr(app, "AudioInput", _make_audio_input)
    monkeypatch.setattr(app, "start_midi", lambda *a, **k: None)
    monkeypatch.setattr(app, "make_assistant", lambda *a, **k: None)
    monkeypatch.setattr(app, "start_server", lambda *a, **k: type("S", (), {"url": "http://127.0.0.1:1/?k=t", "stop": lambda self: None})())

    seen_engine = []
    real_engine = app.Engine
    def wrap_engine(*a, **k):
        e = real_engine(*a, **k)
        seen_engine.append(e)
        return e
    monkeypatch.setattr(app, "Engine", wrap_engine)

    # Keep AudioInput open long enough to test commands inside a frame hook
    results = {}
    orig_frame = real_engine.frame
    ran = [False]
    def wrapped_frame(self, dt):
        if not ran[0] and self.audio_input_command is not None and self.sidechain_input_command is not None:
            ran[0] = True
            for label, fn in (("main", self.audio_input_command), ("sidechain", self.sidechain_input_command)):
                try:
                    fn({"device": "USB Mic"})
                    results[f"{label}_mic"] = "ALLOWED"
                except ValueError as ex:
                    results[f"{label}_mic"] = str(ex)
                results[f"{label}_headset"] = fn({"device": "Headset"})
                results[f"{label}_speakers"] = fn({"device": "Speakers"})
        return orig_frame(self, dt)
    monkeypatch.setattr(real_engine, "frame", wrapped_frame)

    backend = _FakeBackend(renderer="Intel(R) HD Graphics 4200", frames=2)
    args = app.parse_args([
        "--library", str(lib_dir), "--state", str(state_dir),
        "--hidden", "--no-browser", "--port", "0",
        "--lean", "on", "--lean-preset", "venue11",
    ])
    assert app.run(args, backend) == 0
    assert "microphone" in results["main_mic"].lower()
    assert "microphone" in results["sidechain_mic"].lower()
    assert results["main_headset"]["kind"] == "loopback"
    assert results["sidechain_headset"]["kind"] == "loopback"
    assert results["main_speakers"]["kind"] == "loopback"
    assert results["sidechain_speakers"]["kind"] == "loopback"
    assert all(not is_input for _, is_input in opened)


def test_lean_allow_audio_input_flag_enables_line_in_and_suppresses_nvidia_note(tmp_path, monkeypatch):
    from stage import app
    from stage.audio_input import AudioInput

    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()

    fake_devices = [
        {"name": "Speakers", "kind": "loopback", "default": True},
        {"name": "USB DJ Mixer", "kind": "input", "default": False},
    ]
    opened = []

    class _FakeSrc:
        def __init__(self, device, capture):
            opened.append((device, capture is not None))
            self.taps = []
        def start(self): pass
        def stop(self): pass

    def _make_audio_input(analyzer, choice=None, devices=None, **kw):
        return AudioInput(
            analyzer, choice=choice, devices=devices or (lambda: list(fake_devices)),
            capture_for=lambda kind, name: (lambda *a: None) if kind == "input" else None,
            make_source=lambda an, dev, cap, log, bo: _FakeSrc(dev, cap),
            log=lambda *a: None,
        )

    said = []
    monkeypatch.setattr(app, "_say", said.append)
    monkeypatch.setattr(app, "AudioInput", _make_audio_input)
    monkeypatch.setattr(app, "start_midi", lambda *a, **k: None)
    monkeypatch.setattr(app, "make_assistant", lambda *a, **k: None)
    monkeypatch.setattr(app, "start_server", lambda *a, **k: type("S", (), {"url": "http://127.0.0.1:1/?k=t", "stop": lambda self: None})())

    selected = {}
    real_engine = app.Engine
    orig_frame = real_engine.frame
    ran = [False]
    def wrapped_frame(self, dt):
        if not ran[0] and self.audio_input_command is not None and self.audio_devices_fn is not None:
            ran[0] = True
            selected["devices"] = self.audio_devices_fn()
            selected["choice"] = self.audio_input_command({"device": "USB DJ Mixer", "kind": "input"})
        return orig_frame(self, dt)
    monkeypatch.setattr(real_engine, "frame", wrapped_frame)

    backend = _FakeBackend(renderer="Intel(R) HD Graphics 4200", frames=2)
    args = app.parse_args([
        "--library", str(lib_dir), "--state", str(state_dir),
        "--hidden", "--no-browser", "--port", "0",
        "--lean", "on", "--lean-preset", "venue11", "--allow-audio-input",
    ])
    assert args.allow_audio_input is True
    assert app.run(args, backend) == 0
    assert any(d["name"] == "USB DJ Mixer" and d["kind"] == "input" for d in selected["devices"])
    assert selected["choice"] == {"name": "USB DJ Mixer", "kind": "input"}
    assert any(is_input for _, is_input in opened)
    assert not any("not running on the NVIDIA card" in line for line in said)
