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
