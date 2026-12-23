"""Lean Mode: hardware-aware profiles, budgets, capability gate, micro-benchmark, and OpenGL 4.3 audit.

Pure Python + numpy (no window creation, no audio/camera device access). Any OpenGL calls operate strictly on
a caller-supplied context (or a fake in tests).
"""
from .bench import (
    CpuSpeedInfo,
    HardwareProbe,
    classify_windows_version,
    cpu_speed_info,
    is_integrated_renderer,
    is_software_renderer,
    probe_hardware,
    summarize_processor_power,
    system_memory_mb,
)
from .budgets import (
    FramePacer,
    MemoryWatchdog,
    ModelBudgetError,
    check_texture_budget,
    clamp_texture_size,
    decimate_mesh,
    enforce_model_budget,
    late_ms_for_fps,
    p95_limit_for_fps,
    process_rss_mb,
    scaled_size,
    subsystem_policy,
)
from .gate import (
    BAKED_ONLY,
    DEGRADED,
    LIVE_OK,
    OFF,
    ON,
    UNAVAILABLE,
    CapabilityEntry,
    CapabilityGate,
)
from .gl_audit import TARGET_GL_VERSION, audit_gl_context
from .profile import (
    MODES,
    PRESETS,
    LeanProfile,
    Selection,
    clean_setting,
    get_preset,
    select_profile,
)

__all__ = [
    "CpuSpeedInfo",
    "HardwareProbe",
    "LeanProfile",
    "MODES",
    "PRESETS",
    "Selection",
    "classify_windows_version",
    "clean_setting",
    "cpu_speed_info",
    "get_preset",
    "is_integrated_renderer",
    "is_software_renderer",
    "probe_hardware",
    "select_profile",
    "summarize_processor_power",
    "system_memory_mb",
]
