"""Tests for stage.lean.profile and stage.lean.bench (no GPU, no window, no devices)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stage import settings as st_mod  # noqa: E402
from stage.lean import bench as lb  # noqa: E402
from stage.lean import profile as lp  # noqa: E402


# ------------------------------------------------------------------ presets & validation

def test_named_presets_exist_with_venue11_target_numbers():
    assert set(lp.PRESETS) >= {"off", "venue11", "lean-generic"}
    v = lp.get_preset("venue11")
    assert v.name == "venue11"
    assert v.active is True
    assert v.output_size == (854, 480)
    assert v.fps_cap == 30
    assert 192 <= v.vram_budget_mb <= 256
    assert v.preview_enabled is False
    assert v.monitor_enabled is False
    assert v.msaa_samples == 0
    assert v.single_pass_shading is True
    assert v.model_max_triangles == 50_000
    assert v.model_max_texture_px == 1024
    assert v.process_memory_mb <= 1200
    assert v.midi_enabled is False
    assert v.assistant_enabled is False
    assert v.senses_enabled is False
    assert v.camera_allowed is False
    assert v.microphone_allowed is False
    assert v.flash_limit_untouched is True

    off = lp.get_preset("off")
    assert off.active is False
    assert off.preview_enabled is True
    assert off.monitor_enabled is True
    assert off.midi_enabled is True

    gen = lp.get_preset("lean-generic")
    assert gen.active is True
    assert gen.fps_cap in (24, 30)
    assert gen.preview_enabled is False
    assert gen.camera_allowed is False
    assert gen.microphone_allowed is False


def test_unknown_preset_raises_value_error():
    with pytest.raises(ValueError):
        lp.get_preset("nonexistent-preset")


def test_clean_setting_validates_and_normalizes():
    assert lp.clean_setting(None) is None
    c = lp.clean_setting({"mode": "on", "preset": "venue11", "tier": "venue11"})
    assert c["mode"] == "on" and c["preset"] == "venue11" and c["tier"] == "venue11"
    c2 = lp.clean_setting({"mode": "auto"})
    assert c2["mode"] == "auto" and c2["preset"] is None
    with pytest.raises(ValueError):
        lp.clean_setting("on")
    with pytest.raises(ValueError):
        lp.clean_setting({"mode": "maybe"})
    with pytest.raises(ValueError):
        lp.clean_setting({"mode": "on", "preset": "bogus"})


def test_settings_json_stores_and_reloads_lean_tier(tmp_path):
    p = tmp_path / "settings.json"
    s = st_mod.Settings(p)
    assert s.get("lean") is None
    s.update(lean={"mode": "auto", "preset": "venue11", "tier": "venue11", "reason": "Intel HD 4200"})
    s2 = st_mod.Settings(p)
    got = s2.get("lean")
    assert got["mode"] == "auto"
    assert got["preset"] == "venue11"
    assert got["tier"] == "venue11"
    assert got["reason"] == "Intel HD 4200"


# ------------------------------------------------------------------ hardware classification & auto selection

def _probe(renderer="NVIDIA GeForce GTX 1650 Ti", vendor="NVIDIA Corporation", gl_version="4.6.0",
           version_code=460, ram_mb=16384, logical_cores=8, gpu_score=1.0, cpu_score=1.0,
           software_gl=False, usable_gpu=True, throttled=False):
    return lb.HardwareProbe(
        renderer=renderer, vendor=vendor, gl_version=gl_version, version_code=version_code,
        software_gl=software_gl, usable_gpu=usable_gpu, ram_mb=ram_mb, logical_cores=logical_cores,
        gpu_score=gpu_score, cpu_score=cpu_score, bench_ms=12.0, cpu_info=lb.CpuSpeedInfo(
            os_name="Windows", os_major=10, os_build=19045, current_mhz=1600, max_mhz=2300,
            logical_cores=logical_cores, throttled=throttled, source="fake",
        ),
    )


def test_auto_selection_stays_off_on_capable_discrete_gpu():
    sel = lp.select_profile(mode="auto", preset=None, probe=_probe())
    assert sel.profile.name == "off"
    assert sel.profile.active is False
    assert sel.tier == "standard"
    assert sel.auto_triggered is False


def test_auto_selection_triggers_on_software_gl_llvmpipe():
    p = _probe(renderer="llvmpipe (LLVM 15.0.7, 256 bits)", vendor="Mesa", gl_version="4.5 (Core Profile) Mesa 23.0",
               version_code=450, software_gl=True, usable_gpu=False, gpu_score=0.08, ram_mb=8192)
    sel = lp.select_profile(mode="auto", preset=None, probe=p)
    assert sel.profile.active is True
    assert sel.profile.name == "venue11"
    assert sel.tier == "software-gl"
    assert sel.auto_triggered is True
    assert "software" in sel.reason.lower() or "llvmpipe" in sel.reason.lower()


def test_auto_selection_triggers_on_no_usable_gpu():
    p = _probe(renderer="", vendor="", gl_version="", version_code=0, usable_gpu=False, gpu_score=0.0)
    sel = lp.select_profile(mode="auto", preset=None, probe=p)
    assert sel.profile.active is True
    assert sel.auto_triggered is True
    assert sel.tier == "no-gpu"


def test_auto_selection_triggers_venue11_on_hd4200_4gb_ram():
    p = _probe(renderer="Intel(R) HD Graphics 4200", vendor="Intel", gl_version="4.3.0 - Build 20.19.15",
               version_code=430, ram_mb=4096, logical_cores=4, gpu_score=0.18, cpu_score=0.30)
    sel = lp.select_profile(mode="auto", preset=None, probe=p)
    assert sel.profile.active is True
    assert sel.profile.name == "venue11"
    assert sel.auto_triggered is True
    assert sel.tier == "venue11"


def test_auto_selection_triggers_lean_generic_on_moderate_integrated_gpu_with_8gb_ram():
    p = _probe(renderer="Intel(R) UHD Graphics 620", vendor="Intel", gl_version="4.6.0",
               version_code=460, ram_mb=8192, logical_cores=4, gpu_score=0.28, cpu_score=0.55)
    sel = lp.select_profile(mode="auto", preset=None, probe=p)
    assert sel.profile.active is True
    assert sel.profile.name == "lean-generic"
    assert sel.auto_triggered is True


def test_explicit_flags_override_auto_detection():
    # Force ON even on strong GPU
    sel_on = lp.select_profile(mode="on", preset="venue11", probe=_probe())
    assert sel_on.profile.name == "venue11" and sel_on.profile.active is True and sel_on.auto_triggered is False
    # Default preset for --lean on without preset is lean-generic (or venue11 if probe is weak)
    sel_on_default = lp.select_profile(mode="on", preset=None, probe=_probe())
    assert sel_on_default.profile.active is True and sel_on_default.profile.name == "lean-generic"
    # Force OFF even on llvmpipe
    weak = _probe(renderer="llvmpipe", software_gl=True, usable_gpu=False, gpu_score=0.05)
    sel_off = lp.select_profile(mode="off", preset=None, probe=weak)
    assert sel_off.profile.name == "off" and sel_off.profile.active is False


def test_explicit_mode_ignores_saved_off_preset_while_preserving_explicit_off_preset():
    saved_off = {"mode": "off", "preset": "off"}
    hd4200 = _probe(renderer="Intel(R) HD Graphics 4200", vendor="Intel", gl_version="4.3.0",
                    version_code=430, ram_mb=4096, logical_cores=4, gpu_score=0.18, cpu_score=0.30)

    # Explicit --lean on ignores saved preset='off'
    sel_on = lp.select_profile(mode="on", preset=None, probe=_probe(), saved=saved_off)
    assert sel_on.profile.active is True and sel_on.profile.name == "lean-generic"

    # Explicit --lean auto ignores saved preset='off' and runs hardware detection
    sel_auto = lp.select_profile(mode="auto", preset=None, probe=hd4200, saved=saved_off)
    assert sel_auto.profile.active is True and sel_auto.profile.name == "venue11" and sel_auto.auto_triggered is True

    # Explicit --lean-preset off still disables Lean
    sel_preset_off = lp.select_profile(mode="on", preset="off", probe=hd4200, saved=None)
    assert sel_preset_off.profile.active is False and sel_preset_off.profile.name == "off"

    # Omitted mode still inherits saved preset='off'
    sel_inherited = lp.select_profile(mode=None, preset=None, probe=hd4200, saved={"mode": "auto", "preset": "off"})
    assert sel_inherited.profile.active is False and sel_inherited.profile.name == "off"


def test_fps_cap_override_is_validated_and_applied():
    sel = lp.select_profile(mode="on", preset="venue11", probe=_probe(), fps_cap=24)
    assert sel.profile.fps_cap == 24
    with pytest.raises(ValueError):
        lp.select_profile(mode="on", preset="venue11", probe=_probe(), fps_cap=0)


# ------------------------------------------------------------------ micro-benchmark & Windows 10/11 CPU speed

class FakeFBO:
    def __init__(self):
        self.uses = 0
        self.clears = 0
        self.released = False

    def use(self):
        self.uses += 1

    def clear(self, *a):
        self.clears += 1

    def release(self):
        self.released = True


class FakeTex:
    def __init__(self, size, comps):
        self.size, self.comps = size, comps
        self.released = False

    def release(self):
        self.released = True


class FakeProg:
    def __init__(self):
        self.released = False
        self.uniforms = {}

    def get(self, k, default=None):
        return None

    def release(self):
        self.released = True


class FakeVAO:
    def __init__(self, on_render):
        self._on_render = on_render
        self.renders = 0
        self.released = False

    def render(self, mode=None, vertices=3):
        self.renders += 1
        self._on_render()

    def release(self):
        self.released = True


class FakeCtx:
    def __init__(self, renderer="Intel(R) HD Graphics 4200", vendor="Intel", version="4.3.0",
                 version_code=430, step_s=0.002, clock=None):
        self.info = {"GL_RENDERER": renderer, "GL_VENDOR": vendor, "GL_VERSION": version}
        self.version_code = version_code
        self.extensions = {"GL_EXT_texture_compression_s3tc"}
        self._step_s = step_s
        self._clock = clock
        self.created = []

    def texture(self, size, comps, dtype="f1"):
        t = FakeTex(size, comps)
        self.created.append(t)
        return t

    def framebuffer(self, attachments):
        f = FakeFBO()
        self.created.append(f)
        return f

    def program(self, vertex_shader, fragment_shader):
        p = FakeProg()
        self.created.append(p)
        return p

    def vertex_array(self, prog, content):
        v = FakeVAO(self._tick)
        self.created.append(v)
        return v

    def finish(self):
        pass

    def _tick(self):
        if self._clock is not None:
            self._clock[0] += self._step_s


def test_startup_micro_benchmark_runs_on_fake_gl_context_and_releases_all_objects():
    t = [0.0]
    ctx = FakeCtx(step_s=0.004, clock=t)  # 4 ms per bench pass -> weak integrated GPU
    probe = lb.probe_hardware(ctx=ctx, now=lambda: t[0], max_seconds=0.05, cpu_bench_iters=1000,
                              ram_mb=4096, logical_cores=4)
    assert probe.usable_gpu is True
    assert probe.software_gl is False
    assert 0.0 < probe.gpu_score < 0.5
    assert probe.bench_ms > 0.0
    assert all(obj.released for obj in ctx.created), "micro-bench must release every temporary GL object"


def test_startup_micro_benchmark_classifies_software_renderers():
    for name in ("llvmpipe (LLVM 15.0.7, 256 bits)", "Microsoft Basic Render Driver", "GDI Generic",
                 "SwiftShader Device", "Mesa DRI softpipe"):
        assert lb.is_software_renderer(name) is True, name
    for name in ("Intel(R) HD Graphics 4200", "NVIDIA GeForce GTX 1650 Ti", "AMD Radeon RX 6600"):
        assert lb.is_software_renderer(name) is False, name


def test_windows_version_and_cpu_speed_supports_windows_10_and_windows_11():
    # Windows 10 22H2 (build 19045)
    w10 = lb.classify_windows_version(10, 0, 19045)
    assert w10["name"] == "Windows 10" and w10["supported"] is True and w10["build"] == 19045
    # Windows 10 RTM (build 10240)
    w10_rtm = lb.classify_windows_version(10, 0, 10240)
    assert w10_rtm["name"] == "Windows 10" and w10_rtm["supported"] is True
    # Windows 11 22H2+ (build 22000+)
    w11 = lb.classify_windows_version(10, 0, 26100)
    assert w11["name"] == "Windows 11" and w11["supported"] is True

    # Processor power info parser (from CallNtPowerInformation(ProcessorInformation)):
    # Each core tuple: (number, max_mhz, current_mhz, mhz_limit, max_idle, current_idle)
    throttled_cores = [(0, 2300, 798, 1200, 3, 1), (1, 2300, 798, 1200, 3, 1)]
    info_t = lb.summarize_processor_power(throttled_cores, os_info=w10)
    assert info_t.throttled is True
    assert info_t.current_mhz == 798
    assert info_t.max_mhz == 2300
    assert info_t.os_name == "Windows 10"
    assert info_t.throttle_ratio < 0.6

    normal_cores = [(0, 2300, 2200, 2300, 3, 0), (1, 2300, 2250, 2300, 3, 0)]
    info_ok = lb.summarize_processor_power(normal_cores, os_info=w11)
    assert info_ok.throttled is False
    assert info_ok.os_name == "Windows 11"


def test_live_cpu_speed_info_runs_cleanly_on_this_machine():
    info = lb.cpu_speed_info()
    assert info.logical_cores >= 1
    assert isinstance(info.throttled, bool)
    assert isinstance(info.os_name, str) and info.os_name
    d = info.as_dict()
    assert json.loads(json.dumps(d))["logical_cores"] == info.logical_cores


def test_allow_audio_input_is_strictly_opt_in_for_lean_mode():
    sel_default = lp.select_profile(mode="on", preset="venue11")
    assert sel_default.profile.active is True
    assert sel_default.profile.microphone_allowed is False
    assert sel_default.profile.camera_allowed is False

    sel_opt_in = lp.select_profile(mode="on", preset="venue11", allow_audio_input=True)
    assert sel_opt_in.profile.active is True
    assert sel_opt_in.profile.microphone_allowed is True
    assert sel_opt_in.profile.camera_allowed is False  # cameras remain blocked even when audio input is opted in

    # Auto mode with low-RAM/iGPU probe also respects allow_audio_input
    probe = lb.HardwareProbe(
        renderer="Intel(R) HD Graphics 4200", vendor="Intel", gl_version="4.3.0", version_code=430,
        software_gl=False, usable_gpu=True, ram_mb=4016, logical_cores=4, gpu_score=1.6, cpu_score=4.0, bench_ms=0.2,
    )
    sel_auto = lp.select_profile(mode="auto", probe=probe, allow_audio_input=True)
    assert sel_auto.profile.name == "venue11"
    assert sel_auto.profile.microphone_allowed is True
