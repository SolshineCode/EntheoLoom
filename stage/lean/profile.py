"""Lean Mode profiles, named presets (`off`, `venue11`, `lean-generic`), selection logic, and settings validation.

Default policy (`--lean auto`): stay OFF unless the machine is clearly weak:
- no usable GPU (no GL 3.3 context), or
- software GL (Mesa llvmpipe, SwiftShader, Microsoft Basic Render Driver, GDI Generic), or
- weak integrated GPU (low startup micro-benchmark score or known low-power iGPU like Intel HD 4200), or
- severely constrained RAM (<= 4608 MB, e.g. 4 GB shared with an iGPU).
"""
from dataclasses import dataclass, replace
from typing import Any, Dict, Optional, Tuple

from .bench import HardwareProbe, is_integrated_renderer, is_weak_integrated_renderer

MODES = ("auto", "on", "off")
ALLOWED_FPS_CAPS = (24, 30, 60)

# Thresholds for `--lean auto`
WEAK_GPU_SCORE = 0.35           # below this on integrated GPU -> Lean Mode
VERY_WEAK_GPU_SCORE = 0.22      # below this -> venue11 preset
LOW_RAM_MB = 4608               # 4 GB (often reported as 3900-4096 MB) -> venue11 preset
MODEST_RAM_MB = 6144            # <= 6 GB with integrated GPU -> lean-generic


@dataclass(frozen=True)
class LeanProfile:
    name: str
    label: str
    active: bool
    output_size: Optional[Tuple[int, int]]      # None = unchanged / user or display size
    render_scale: float                         # internal render scale (0.5..1.0)
    fps_cap: Optional[int]                      # None = uncapped (vsync); 24 or 30 in Lean
    vram_budget_mb: int                         # Hap / video texture cache cap in MB
    preview_enabled: bool                       # render local preview FBO?
    monitor_enabled: bool                       # render/encode panel monitor thumbnails?
    msaa_samples: int                           # 0 in Lean (no MSAA)
    post_fx_mode: str                           # "full" | "cheap-only" | "off"
    single_pass_shading: bool                   # 3D models: skip multi-pass aura/bloom
    working_dtype: str                          # "f2" (RGBA16F) | "f1" (RGBA8) for non-limiter targets
    max_layers: int                             # compositor active layer cap
    max_effects_per_owner: int                  # effects per layer / clip cap
    max_motion_instances: int                   # floater instance cap
    model_max_triangles: int                    # .glb triangle budget
    model_draw_triangles: int                   # total triangles drawn per 3D pass
    model_max_texture_px: int                   # max model / skin texture dimension in px
    model_decimate_on_load: bool                # decimate over-budget .glb at load (False -> refuse)
    process_memory_mb: int                      # whole-process RSS budget (MB)
    midi_enabled: bool
    assistant_enabled: bool                     # local LLM / CLI assistant
    senses_enabled: bool                        # voice, lyrics, room, pose
    recorder_enabled: bool
    extra_outputs_enabled: bool
    background_corridor_enabled: bool           # background corridor search for 3D fly-through
    camera_allowed: bool                        # NEVER True in Lean Mode
    microphone_allowed: bool                    # False by default in Lean Mode; opt-in via --allow-audio-input
    degrade_transitions: bool                   # morph/soup/dive -> fade crossfade
    relief_skins_enabled: bool                  # bump/relief shading on skins/torus
    smoke_particles_enabled: bool               # particle/smoke effects
    filter_minified: bool                       # mipmaps & anisotropy for minified effects
    frame_blend: bool                           # inter-frame blending
    disable_gpu_timer: bool                     # skip GL_TIME_ELAPSED queries
    flash_limit_untouched: bool = True          # invariant: safety limits are never weakened

    def as_dict(self) -> Dict[str, Any]:
        return dict(
            name=self.name,
            label=self.label,
            active=self.active,
            output_size=list(self.output_size) if self.output_size else None,
            render_scale=self.render_scale,
            fps_cap=self.fps_cap,
            vram_budget_mb=self.vram_budget_mb,
            preview_enabled=self.preview_enabled,
            monitor_enabled=self.monitor_enabled,
            msaa_samples=self.msaa_samples,
            post_fx_mode=self.post_fx_mode,
            single_pass_shading=self.single_pass_shading,
            working_dtype=self.working_dtype,
            max_layers=self.max_layers,
            max_effects_per_owner=self.max_effects_per_owner,
            max_motion_instances=self.max_motion_instances,
            model_max_triangles=self.model_max_triangles,
            model_draw_triangles=self.model_draw_triangles,
            model_max_texture_px=self.model_max_texture_px,
            model_decimate_on_load=self.model_decimate_on_load,
            process_memory_mb=self.process_memory_mb,
            midi_enabled=self.midi_enabled,
            assistant_enabled=self.assistant_enabled,
            senses_enabled=self.senses_enabled,
            recorder_enabled=self.recorder_enabled,
            extra_outputs_enabled=self.extra_outputs_enabled,
            background_corridor_enabled=self.background_corridor_enabled,
            camera_allowed=self.camera_allowed,
            microphone_allowed=self.microphone_allowed,
            degrade_transitions=self.degrade_transitions,
            relief_skins_enabled=self.relief_skins_enabled,
            smoke_particles_enabled=self.smoke_particles_enabled,
            filter_minified=self.filter_minified,
            frame_blend=self.frame_blend,
            disable_gpu_timer=self.disable_gpu_timer,
            flash_limit_untouched=self.flash_limit_untouched,
        )


PRESETS: Dict[str, LeanProfile] = {
    "off": LeanProfile(
        name="off",
        label="Standard (Lean Mode off)",
        active=False,
        output_size=None,
        render_scale=1.0,
        fps_cap=None,
        vram_budget_mb=1200,
        preview_enabled=True,
        monitor_enabled=True,
        msaa_samples=0,
        post_fx_mode="full",
        single_pass_shading=False,
        working_dtype="f2",
        max_layers=16,
        max_effects_per_owner=8,
        max_motion_instances=32,
        model_max_triangles=2_000_000,
        model_draw_triangles=1_000_000,
        model_max_texture_px=4096,
        model_decimate_on_load=False,
        process_memory_mb=0,
        midi_enabled=True,
        assistant_enabled=True,
        senses_enabled=True,
        recorder_enabled=True,
        extra_outputs_enabled=True,
        background_corridor_enabled=True,
        camera_allowed=True,
        microphone_allowed=True,
        degrade_transitions=False,
        relief_skins_enabled=True,
        smoke_particles_enabled=True,
        filter_minified=True,
        frame_blend=True,
        disable_gpu_timer=False,
    ),
    "venue11": LeanProfile(
        name="venue11",
        label="Venue 11 (854x480 @ 30 fps, Intel HD 4200 / 4 GB RAM)",
        active=True,
        output_size=(854, 480),
        render_scale=1.0,
        fps_cap=30,
        vram_budget_mb=224,             # within 192-256 MB target
        preview_enabled=False,
        monitor_enabled=False,
        msaa_samples=0,
        post_fx_mode="cheap-only",
        single_pass_shading=True,
        working_dtype="f1",             # RGBA8 working targets cut shared-RAM bandwidth in half
        max_layers=3,
        max_effects_per_owner=2,
        max_motion_instances=8,
        model_max_triangles=50_000,
        model_draw_triangles=150_000,
        model_max_texture_px=1024,
        model_decimate_on_load=True,
        process_memory_mb=1200,         # whole-process memory target under ~1.2 GB
        midi_enabled=False,
        assistant_enabled=False,
        senses_enabled=False,
        recorder_enabled=False,
        extra_outputs_enabled=False,
        background_corridor_enabled=False,
        camera_allowed=False,
        microphone_allowed=False,
        degrade_transitions=True,
        relief_skins_enabled=False,
        smoke_particles_enabled=False,
        filter_minified=False,
        frame_blend=False,
        disable_gpu_timer=True,
    ),
    "lean-generic": LeanProfile(
        name="lean-generic",
        label="Lean Generic (960x540 @ 30 fps, integrated / low-power GPU)",
        active=True,
        output_size=(960, 540),
        render_scale=0.85,
        fps_cap=30,
        vram_budget_mb=256,
        preview_enabled=False,
        monitor_enabled=False,
        msaa_samples=0,
        post_fx_mode="cheap-only",
        single_pass_shading=True,
        working_dtype="f1",
        max_layers=4,
        max_effects_per_owner=3,
        max_motion_instances=12,
        model_max_triangles=75_000,
        model_draw_triangles=250_000,
        model_max_texture_px=1024,
        model_decimate_on_load=True,
        process_memory_mb=1536,
        midi_enabled=False,
        assistant_enabled=False,
        senses_enabled=False,
        recorder_enabled=False,
        extra_outputs_enabled=False,
        background_corridor_enabled=False,
        camera_allowed=False,
        microphone_allowed=False,
        degrade_transitions=True,
        relief_skins_enabled=False,
        smoke_particles_enabled=False,
        filter_minified=False,
        frame_blend=False,
        disable_gpu_timer=True,
    ),
}


def get_preset(name: str) -> LeanProfile:
    if not isinstance(name, str) or name not in PRESETS:
        raise ValueError(f"unknown lean preset {name!r}; expected one of {', '.join(PRESETS)}")
    return PRESETS[name]


def clean_setting(raw: Any) -> Optional[Dict[str, Any]]:
    """Validate the `lean` entry in settings.json. Returns None or a clean dict; raises ValueError if malformed."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("lean setting must be an object with mode (auto, on or off)")
    mode = raw.get("mode", "auto")
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError("lean.mode must be one of " + ", ".join(MODES))
    preset = raw.get("preset")
    if preset is not None and (not isinstance(preset, str) or preset not in PRESETS):
        raise ValueError("lean.preset must be one of " + ", ".join(PRESETS) + " or null")
    tier = raw.get("tier")
    if tier is not None and (not isinstance(tier, str) or not 1 <= len(tier) <= 32):
        raise ValueError("lean.tier must be a short string or null")
    reason = raw.get("reason")
    if reason is not None and not isinstance(reason, str):
        raise ValueError("lean.reason must be text or null")
    fps_cap = raw.get("fps_cap")
    if fps_cap is not None:
        if isinstance(fps_cap, bool) or not isinstance(fps_cap, int) or not 15 <= fps_cap <= 60:
            raise ValueError("lean.fps_cap must be a whole number from 15 to 60 or null")
    return dict(
        mode=mode,
        preset=preset,
        tier=tier,
        reason=(reason[:160] if isinstance(reason, str) else None),
        fps_cap=fps_cap,
    )


@dataclass(frozen=True)
class Selection:
    mode: str                 # "auto" | "on" | "off"
    profile: LeanProfile
    tier: str                 # "standard" | "lean-generic" | "venue11" | "software-gl" | "no-gpu"
    auto_triggered: bool
    reason: str
    probe: Optional[HardwareProbe] = None

    def to_setting(self) -> Dict[str, Any]:
        return dict(
            mode=self.mode,
            preset=self.profile.name if self.profile.active else None,
            tier=self.tier,
            reason=self.reason[:160],
            fps_cap=self.profile.fps_cap,
        )

    def as_dict(self) -> Dict[str, Any]:
        return dict(
            mode=self.mode,
            preset=self.profile.name,
            active=self.profile.active,
            tier=self.tier,
            auto_triggered=self.auto_triggered,
            reason=self.reason,
            profile=self.profile.as_dict(),
            probe=self.probe.as_dict() if self.probe is not None else None,
        )


def _apply_fps_cap(profile: LeanProfile, fps_cap: Optional[int]) -> LeanProfile:
    if fps_cap is None:
        return profile
    if isinstance(fps_cap, bool) or not isinstance(fps_cap, int) or not 15 <= fps_cap <= 60:
        raise ValueError("fps_cap must be a whole number from 15 to 60")
    return replace(profile, fps_cap=fps_cap)


def _auto_classify(probe: Optional[HardwareProbe]) -> Tuple[str, str, str, bool]:
    """Return (preset_name, tier, reason, auto_triggered) for `--lean auto`."""
    if probe is None:
        return "off", "standard", "no hardware probe available; staying in standard mode", False
    if probe.software_gl:
        name = probe.renderer or "software OpenGL"
        return "venue11", "software-gl", f"software OpenGL detected ({name}): Lean Mode enabled", True
    if not probe.usable_gpu:
        why = probe.error or "no usable OpenGL 3.3 GPU"
        return "venue11", "no-gpu", f"no usable GPU ({why}): Lean Mode enabled", True

    weak_igpu = is_weak_integrated_renderer(probe.renderer, probe.vendor)
    integrated = is_integrated_renderer(probe.renderer, probe.vendor)
    low_ram = 0 < probe.ram_mb <= LOW_RAM_MB
    modest_ram = 0 < probe.ram_mb <= MODEST_RAM_MB
    very_slow_gpu = 0.0 < probe.gpu_score < VERY_WEAK_GPU_SCORE
    slow_gpu = 0.0 < probe.gpu_score < WEAK_GPU_SCORE

    if low_ram and (integrated or weak_igpu or slow_gpu):
        return (
            "venue11",
            "venue11",
            f"low RAM ({probe.ram_mb} MB) with integrated graphics ({probe.renderer or 'iGPU'}, score {probe.gpu_score:.2f})",
            True,
        )
    if weak_igpu and (very_slow_gpu or low_ram or probe.logical_cores <= 4):
        return (
            "venue11",
            "venue11",
            f"low-power integrated graphics ({probe.renderer}, score {probe.gpu_score:.2f})",
            True,
        )
    if very_slow_gpu:
        return (
            "venue11",
            "venue11",
            f"startup GPU micro-benchmark score {probe.gpu_score:.2f} ({probe.bench_ms:.1f} ms/pass)",
            True,
        )
    if integrated and (slow_gpu or modest_ram):
        return (
            "lean-generic",
            "lean-generic",
            f"integrated graphics ({probe.renderer or 'iGPU'}, score {probe.gpu_score:.2f}, {probe.ram_mb} MB RAM)",
            True,
        )
    if low_ram:
        return (
            "venue11",
            "venue11",
            f"system memory {probe.ram_mb} MB is at or below {LOW_RAM_MB} MB",
            True,
        )
    return "off", "standard", f"capable hardware ({probe.renderer or 'GPU'}, score {probe.gpu_score:.2f})", False


def select_profile(
    mode: str = "auto",
    preset: Optional[str] = None,
    probe: Optional[HardwareProbe] = None,
    saved: Optional[Dict[str, Any]] = None,
    fps_cap: Optional[int] = None,
    allow_audio_input: bool = False,
) -> Selection:
    """Resolve the active LeanProfile from CLI flags, saved setting, and startup hardware probe."""
    saved_clean = None
    if isinstance(saved, dict):
        try:
            saved_clean = clean_setting(saved)
        except ValueError:
            saved_clean = None

    eff_mode = mode if mode is not None else (saved_clean["mode"] if saved_clean else "auto")
    if eff_mode not in MODES:
        raise ValueError(f"lean mode must be one of {', '.join(MODES)}, not {eff_mode!r}")

    saved_preset = saved_clean["preset"] if saved_clean else None
    if preset is not None:
        eff_preset = preset
    elif mode is not None and saved_preset == "off":
        eff_preset = None
    else:
        eff_preset = saved_preset
    eff_fps = fps_cap if fps_cap is not None else (saved_clean.get("fps_cap") if saved_clean else None)

    if eff_mode == "off" or eff_preset == "off":
        prof = _apply_fps_cap(get_preset("off"), fps_cap)
        return Selection(
            mode="off",
            profile=prof,
            tier="standard",
            auto_triggered=False,
            reason="Lean Mode switched off",
            probe=probe,
        )

    if eff_mode == "on":
        if eff_preset is None:
            auto_preset, _, _, _ = _auto_classify(probe)
            chosen = auto_preset if auto_preset != "off" else "lean-generic"
        else:
            chosen = eff_preset
        prof = _apply_fps_cap(get_preset(chosen), eff_fps)
        if allow_audio_input and prof.active:
            prof = replace(prof, microphone_allowed=True)
        return Selection(
            mode="on",
            profile=prof,
            tier=chosen,
            auto_triggered=False,
            reason=f"Lean Mode forced on (preset {chosen})",
            probe=probe,
        )

    # mode == "auto"
    auto_preset, tier, reason, triggered = _auto_classify(probe)
    if triggered:
        chosen = eff_preset if (eff_preset and eff_preset != "off") else auto_preset
        prof = _apply_fps_cap(get_preset(chosen), eff_fps)
        if allow_audio_input and prof.active:
            prof = replace(prof, microphone_allowed=True)
        return Selection(
            mode="auto",
            profile=prof,
            tier=tier,
            auto_triggered=True,
            reason=reason,
            probe=probe,
        )
    prof = _apply_fps_cap(get_preset("off"), fps_cap)
    return Selection(
        mode="auto",
        profile=prof,
        tier="standard",
        auto_triggered=False,
        reason=reason,
        probe=probe,
    )
