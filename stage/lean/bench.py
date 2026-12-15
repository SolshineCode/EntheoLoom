"""Startup micro-benchmark and hardware / CPU throttling probes (Windows 10, Windows 11, and portable fallbacks).

Design goals:
- Never open a window or flash the screen: the GL probe runs on the context the caller already holds (or a fake in
  tests), allocates tiny offscreen objects, times a bounded number of passes (default <= 0.35 s, hard cap <= 3.0 s),
  and releases every GL object before returning.
- Never open audio, camera, or network devices.
- Windows 10 and Windows 11 support: uses `ntdll.RtlGetVersion` (accurate on Win 10 and Win 11 regardless of app
  manifest), `powrprof.CallNtPowerInformation(ProcessorInformation=11)` (supported since Windows Vista, works on both
  Windows 10 and Windows 11 to detect thermal/power-plan CPU throttling without spawning PowerShell or WMI),
  `kernel32.GlobalMemoryStatusEx`, and safe fallbacks (`psutil`, `winreg`, `os.cpu_count`).
"""
from dataclasses import dataclass
import ctypes
import os
import platform
import sys
import time
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

# Substring tokens (lowercased) for renderer classification — plain membership checks, no regexes.
_SOFTWARE_TOKENS = (
    "llvmpipe",
    "softpipe",
    "swr",
    "swiftshader",
    "microsoft basic render",
    "gdi generic",
    "software rasterizer",
    "mesa offscreen",
    "lavapipe",
)

_INTEGRATED_TOKENS = (
    "intel",
    "hd graphics",
    "uhd graphics",
    "iris",
    "vega",
    "radeon(tm) graphics",
    "mali",
    "adreno",
    "apple m",
)

_WEAK_INTEGRATED_TOKENS = (
    "hd graphics 2",
    "hd graphics 3",
    "hd graphics 4",
    "hd graphics 5",
    "hd graphics 400",
    "hd graphics 500",
    "hd graphics 600",
    "hd graphics 4000",
    "hd graphics 4200",
    "hd graphics 4400",
    "hd graphics 4600",
    "hd graphics 5000",
    "hd graphics 515",
    "hd graphics 520",
    "hd graphics 530",
    "hd graphics 5500",
    "hd graphics 615",
    "uhd graphics 600",
    "uhd graphics 605",
    "uhd graphics 615",
    "intel(r) hd graphics",
)

_BENCH_VERT = """#version 330
const vec2 P[3] = vec2[](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
out vec2 uv;
void main() {
    gl_Position = vec4(P[gl_VertexID], 0.0, 1.0);
    uv = 0.5 * (P[gl_VertexID] + 1.0);
}
"""

_BENCH_FRAG = """#version 330
in vec2 uv;
out vec4 frag;
void main() {
    vec2 p = uv * 6.2831853;
    float a = 0.0;
    for (int i = 0; i < 12; i++) {
        float fi = float(i) + 1.0;
        a += sin(p.x * fi + cos(p.y * fi * 0.7)) * 0.08;
    }
    frag = vec4(0.5 + a, 0.5 - a, fract(a * 3.0), 1.0);
}
"""

BENCH_SIZE = (512, 288)
DEFAULT_MAX_SECONDS = 0.35
HARD_MAX_SECONDS = 3.0
REF_PASS_MS = 0.35          # reference ~0.35 ms/pass for a discrete GPU -> score ~1.0
REF_CPU_OPS_S = 18_000_000  # reference numpy float ops/s for a modern desktop core -> score ~1.0
THROTTLE_RATIO = 0.70       # current_mhz / max_mhz below this (or mhz_limit < 0.75 * max_mhz) signals throttling


@dataclass(frozen=True)
class CpuSpeedInfo:
    os_name: str
    os_major: int
    os_build: int
    current_mhz: int
    max_mhz: int
    logical_cores: int
    throttled: bool
    source: str
    mhz_limit: int = 0
    throttle_ratio: float = 1.0
    win_supported: bool = True

    def as_dict(self) -> Dict[str, Any]:
        return dict(
            os_name=self.os_name,
            os_major=self.os_major,
            os_build=self.os_build,
            current_mhz=self.current_mhz,
            max_mhz=self.max_mhz,
            mhz_limit=self.mhz_limit,
            logical_cores=self.logical_cores,
            throttled=self.throttled,
            throttle_ratio=round(self.throttle_ratio, 3),
            source=self.source,
            win_supported=self.win_supported,
        )


@dataclass(frozen=True)
class HardwareProbe:
    renderer: str
    vendor: str
    gl_version: str
    version_code: int
    software_gl: bool
    usable_gpu: bool
    ram_mb: int
    logical_cores: int
    gpu_score: float          # 0.0 (no GPU) .. 1.0+ (discrete GPU)
    cpu_score: float          # 0.0 .. 1.0+
    bench_ms: float           # mean ms per shader micro-bench pass (0.0 if not run)
    cpu_info: Optional[CpuSpeedInfo] = None
    bench_passes: int = 0
    error: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return dict(
            renderer=self.renderer,
            vendor=self.vendor,
            gl_version=self.gl_version,
            version_code=self.version_code,
            software_gl=self.software_gl,
            usable_gpu=self.usable_gpu,
            ram_mb=self.ram_mb,
            logical_cores=self.logical_cores,
            gpu_score=round(self.gpu_score, 3),
            cpu_score=round(self.cpu_score, 3),
            bench_ms=round(self.bench_ms, 3),
            bench_passes=self.bench_passes,
            cpu_info=self.cpu_info.as_dict() if self.cpu_info is not None else None,
            error=self.error,
        )


# ------------------------------------------------------------------ renderer classification

def is_software_renderer(renderer: str, vendor: str = "") -> bool:
    """True when the GL renderer / vendor string identifies a software rasterizer (Mesa llvmpipe, GDI, etc.)."""
    hay = f"{renderer or ''} {vendor or ''}".lower().strip()
    if not hay:
        return False
    return any(tok in hay for tok in _SOFTWARE_TOKENS)


def is_integrated_renderer(renderer: str, vendor: str = "") -> bool:
    """True when the GL renderer looks like an integrated GPU."""
    hay = f"{renderer or ''} {vendor or ''}".lower().strip()
    if not hay or is_software_renderer(renderer, vendor):
        return False
    if "nvidia" in hay or "geforce" in hay or "rtx" in hay or "gtx" in hay or "quadro" in hay:
        return False
    return any(tok in hay for tok in _INTEGRATED_TOKENS)


def is_weak_integrated_renderer(renderer: str, vendor: str = "") -> bool:
    """True for known low-power / legacy integrated GPUs (e.g. Intel HD Graphics 4200)."""
    hay = f"{renderer or ''} {vendor or ''}".lower().strip()
    if not hay or is_software_renderer(renderer, vendor):
        return False
    if "nvidia" in hay or "geforce" in hay or "rtx" in hay or "gtx" in hay:
        return False
    return any(tok in hay for tok in _WEAK_INTEGRATED_TOKENS)


# ------------------------------------------------------------------ Windows 10 & Windows 11 OS + CPU speed

def classify_windows_version(major: int, minor: int, build: int) -> Dict[str, Any]:
    """Classify a Windows kernel version tuple. Supports both Windows 10 (build 10240..21999) and Windows 11 (22000+)."""
    major, minor, build = int(major), int(minor), int(build)
    if major > 10 or (major == 10 and build >= 22000):
        return dict(name="Windows 11", major=11, minor=minor, build=build, supported=True)
    if major == 10 and build >= 10240:
        return dict(name="Windows 10", major=10, minor=minor, build=build, supported=True)
    if major == 10:
        return dict(name="Windows 10", major=10, minor=minor, build=build, supported=True)
    return dict(name=f"Windows {major}.{minor}", major=major, minor=minor, build=build, supported=False)


def windows_version_info() -> Dict[str, Any]:
    """Read the real OS version via RtlGetVersion on Windows (accurate on Win 10 & Win 11 without manifest lies)."""
    if sys.platform != "win32":
        return dict(name=platform.system() or "Unknown", major=0, minor=0, build=0, supported=True)
    try:
        class _OSVERSIONINFOW(ctypes.Structure):
            _fields_ = [
                ("dwOSVersionInfoSize", ctypes.c_ulong),
                ("dwMajorVersion", ctypes.c_ulong),
                ("dwMinorVersion", ctypes.c_ulong),
                ("dwBuildNumber", ctypes.c_ulong),
                ("dwPlatformId", ctypes.c_ulong),
                ("szCSDVersion", ctypes.c_wchar * 128),
            ]
        info = _OSVERSIONINFOW()
        info.dwOSVersionInfoSize = ctypes.sizeof(info)
        res = ctypes.windll.ntdll.RtlGetVersion(ctypes.byref(info))
        if res == 0:
            return classify_windows_version(info.dwMajorVersion, info.dwMinorVersion, info.dwBuildNumber)
    except Exception:
        pass
    try:
        v = sys.getwindowsversion()
        return classify_windows_version(v.major, v.minor, v.build)
    except Exception:
        return dict(name="Windows", major=10, minor=0, build=0, supported=True)


def summarize_processor_power(
    cores: Sequence[Tuple[int, int, int, int, int, int]],
    os_info: Optional[Dict[str, Any]] = None,
    source: str = "CallNtPowerInformation",
) -> CpuSpeedInfo:
    """Summarize PROCESSOR_POWER_INFORMATION tuples: (number, max_mhz, current_mhz, mhz_limit, max_idle, cur_idle)."""
    os_info = os_info or dict(name="Windows", major=10, build=0, supported=True)
    n = len(cores)
    if n == 0:
        return CpuSpeedInfo(
            os_name=str(os_info.get("name", "Unknown")),
            os_major=int(os_info.get("major", 0)),
            os_build=int(os_info.get("build", 0)),
            current_mhz=0,
            max_mhz=0,
            mhz_limit=0,
            logical_cores=max(1, int(os.cpu_count() or 1)),
            throttled=False,
            throttle_ratio=1.0,
            source=source,
            win_supported=bool(os_info.get("supported", True)),
        )
    max_mhz = max(int(c[1]) for c in cores)
    cur_mhz = int(round(sum(int(c[2]) for c in cores) / n))
    lim_mhz = min(int(c[3]) for c in cores if int(c[3]) > 0) if any(int(c[3]) > 0 for c in cores) else max_mhz
    ratio = (cur_mhz / float(max_mhz)) if max_mhz > 0 else 1.0
    lim_ratio = (lim_mhz / float(max_mhz)) if max_mhz > 0 and lim_mhz > 0 else 1.0
    throttled = bool(max_mhz > 0 and (ratio < THROTTLE_RATIO or lim_ratio < 0.75))
    return CpuSpeedInfo(
        os_name=str(os_info.get("name", "Unknown")),
        os_major=int(os_info.get("major", 0)),
        os_build=int(os_info.get("build", 0)),
        current_mhz=cur_mhz,
        max_mhz=max_mhz,
        mhz_limit=lim_mhz,
        logical_cores=n,
        throttled=throttled,
        throttle_ratio=min(max(ratio, 0.0), 2.0),
        source=source,
        win_supported=bool(os_info.get("supported", True)),
    )


def _win_processor_power_info() -> Optional[Sequence[Tuple[int, int, int, int, int, int]]]:
    """Query powrprof.CallNtPowerInformation(ProcessorInformation=11), supported on Windows 10 and Windows 11."""
    if sys.platform != "win32":
        return None
    try:
        class _PPI(ctypes.Structure):
            _fields_ = [
                ("Number", ctypes.c_ulong),
                ("MaxMhz", ctypes.c_ulong),
                ("CurrentMhz", ctypes.c_ulong),
                ("MhzLimit", ctypes.c_ulong),
                ("MaxIdleState", ctypes.c_ulong),
                ("CurrentIdleState", ctypes.c_ulong),
            ]
        n = max(1, int(os.cpu_count() or 1))
        arr = (_PPI * n)()
        powrprof = ctypes.windll.powrprof
        # InformationLevel 11 = ProcessorInformation
        status = powrprof.CallNtPowerInformation(11, None, 0, ctypes.byref(arr), ctypes.sizeof(arr))
        if status != 0:
            return None
        return [
            (int(c.Number), int(c.MaxMhz), int(c.CurrentMhz), int(c.MhzLimit),
             int(c.MaxIdleState), int(c.CurrentIdleState))
            for c in arr
        ]
    except Exception:
        return None


def cpu_speed_info() -> CpuSpeedInfo:
    """Read CPU clock speed and throttling state safely on Windows 10, Windows 11, or other platforms."""
    os_info = windows_version_info()
    cores = _win_processor_power_info()
    if cores:
        return summarize_processor_power(cores, os_info=os_info, source="CallNtPowerInformation")
    # Fallback 1: psutil.cpu_freq() (works on Win 10, Win 11, Linux, macOS)
    n_cores = max(1, int(os.cpu_count() or 1))
    try:
        import psutil
        freq = psutil.cpu_freq()
        if freq is not None:
            cur = int(round(freq.current or 0))
            mx = int(round(freq.max or cur or 0))
            ratio = (cur / float(mx)) if mx > 0 else 1.0
            return CpuSpeedInfo(
                os_name=str(os_info["name"]),
                os_major=int(os_info["major"]),
                os_build=int(os_info["build"]),
                current_mhz=cur,
                max_mhz=mx,
                mhz_limit=mx,
                logical_cores=n_cores,
                throttled=bool(mx > 0 and ratio < THROTTLE_RATIO),
                throttle_ratio=min(max(ratio, 0.0), 2.0),
                source="psutil",
                win_supported=bool(os_info["supported"]),
            )
    except Exception:
        pass
    # Fallback 2: Windows registry ~MHz (nominal speed; works on Win 10 & Win 11 even if powrprof is blocked)
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                mhz, _ = winreg.QueryValueEx(k, "~MHz")
                mhz = int(mhz)
                return CpuSpeedInfo(
                    os_name=str(os_info["name"]),
                    os_major=int(os_info["major"]),
                    os_build=int(os_info["build"]),
                    current_mhz=mhz,
                    max_mhz=mhz,
                    mhz_limit=mhz,
                    logical_cores=n_cores,
                    throttled=False,
                    throttle_ratio=1.0,
                    source="winreg",
                    win_supported=bool(os_info["supported"]),
                )
        except Exception:
            pass
    return CpuSpeedInfo(
        os_name=str(os_info["name"]),
        os_major=int(os_info["major"]),
        os_build=int(os_info["build"]),
        current_mhz=0,
        max_mhz=0,
        mhz_limit=0,
        logical_cores=n_cores,
        throttled=False,
        throttle_ratio=1.0,
        source="unknown",
        win_supported=bool(os_info["supported"]),
    )


def system_memory_mb() -> int:
    """Total physical RAM in MB (psutil, or Windows GlobalMemoryStatusEx, or 0 if unavailable)."""
    try:
        import psutil
        return int(psutil.virtual_memory().total // (1024 * 1024))
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            st = _MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(st)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return int(st.ullTotalPhys // (1024 * 1024))
        except Exception:
            pass
    return 0


# ------------------------------------------------------------------ micro-benchmarks (GL + CPU)

def _cpu_micro_score(iters: int = 80_000, now: Callable[[], float] = time.perf_counter) -> float:
    """Tiny numpy arithmetic micro-benchmark (takes a few milliseconds). Returns a normalized score (1.0 = desktop)."""
    n = max(256, int(iters))
    a = np.linspace(0.0, 6.2831853, n, dtype=np.float32)
    t0 = now()
    out = np.sin(a) * np.cos(a * 0.5) + 0.25 * a
    _ = float(out.sum())
    dt = max(now() - t0, 1.0e-6)
    ops_per_s = (n * 4.0) / dt
    return min(max(ops_per_s / float(REF_CPU_OPS_S), 0.02), 4.0)


def _gl_micro_bench(
    ctx: Any,
    now: Callable[[], float] = time.perf_counter,
    max_seconds: float = DEFAULT_MAX_SECONDS,
    size: Tuple[int, int] = BENCH_SIZE,
) -> Tuple[float, int, Optional[str]]:
    """Run a tiny offscreen full-screen shader loop on an existing GL context (no window created or flashed).
    Returns (mean_ms_per_pass, passes_completed, error_or_None). Every temporary GL object is released."""
    budget = min(max(float(max_seconds), 0.01), HARD_MAX_SECONDS)
    tex = fbo = prog = vao = None
    try:
        tex = ctx.texture(size, 4, dtype="f1")
        fbo = ctx.framebuffer([tex])
        prog = ctx.program(vertex_shader=_BENCH_VERT, fragment_shader=_BENCH_FRAG)
        vao = ctx.vertex_array(prog, [])
        fbo.use()
        # One warm-up pass (driver shader compilation / first bind)
        vao.render(4, vertices=3)
        if hasattr(ctx, "finish"):
            ctx.finish()
        t0 = now()
        deadline = t0 + budget
        passes = 0
        min_passes, max_passes = 4, 60
        while passes < max_passes and (passes < min_passes or now() < deadline):
            vao.render(4, vertices=3)
            passes += 1
        if hasattr(ctx, "finish"):
            ctx.finish()
        elapsed = max(now() - t0, 1.0e-6)
        return (elapsed * 1000.0) / max(passes, 1), passes, None
    except Exception as ex:
        return 0.0, 0, f"{type(ex).__name__}: {ex}"[:160]
    finally:
        for obj in (vao, prog, fbo, tex):
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass


def score_from_pass_ms(pass_ms: float) -> float:
    """Convert mean ms per shader bench pass into a 0..2 score (0.35 ms -> 1.0; 3.5 ms -> 0.1)."""
    if pass_ms <= 0.0:
        return 0.0
    return min(max(REF_PASS_MS / float(pass_ms), 0.01), 2.0)


def probe_hardware(
    ctx: Any = None,
    now: Callable[[], float] = time.perf_counter,
    max_seconds: float = DEFAULT_MAX_SECONDS,
    cpu_bench_iters: int = 80_000,
    ram_mb: Optional[int] = None,
    logical_cores: Optional[int] = None,
    cpu_info: Optional[CpuSpeedInfo] = None,
) -> HardwareProbe:
    """Measure the machine's GL, RAM, and CPU capabilities with zero window flashes."""
    info = getattr(ctx, "info", None) if ctx is not None else None
    info = info if isinstance(info, dict) else {}
    renderer = str(info.get("GL_RENDERER", "") or "")
    vendor = str(info.get("GL_VENDOR", "") or "")
    gl_version = str(info.get("GL_VERSION", "") or "")
    version_code = int(getattr(ctx, "version_code", 0) or 0) if ctx is not None else 0

    cinfo = cpu_info if cpu_info is not None else cpu_speed_info()
    ram = int(ram_mb) if ram_mb is not None else system_memory_mb()
    cores = int(logical_cores) if logical_cores is not None else max(1, int(cinfo.logical_cores or os.cpu_count() or 1))
    cpu_score = _cpu_micro_score(cpu_bench_iters, now=now)

    if ctx is None:
        return HardwareProbe(
            renderer=renderer, vendor=vendor, gl_version=gl_version, version_code=0,
            software_gl=False, usable_gpu=False, ram_mb=ram, logical_cores=cores,
            gpu_score=0.0, cpu_score=cpu_score, bench_ms=0.0, cpu_info=cinfo,
            bench_passes=0, error="no OpenGL context",
        )

    soft = is_software_renderer(renderer, vendor)
    bench_ms, passes, err = _gl_micro_bench(ctx, now=now, max_seconds=max_seconds)
    usable = (not soft) and (err is None) and (version_code == 0 or version_code >= 330)
    gpu_score = 0.0 if err is not None else score_from_pass_ms(bench_ms)
    if soft:
        gpu_score = min(gpu_score, 0.15)
    return HardwareProbe(
        renderer=renderer,
        vendor=vendor,
        gl_version=gl_version,
        version_code=version_code,
        software_gl=soft,
        usable_gpu=usable,
        ram_mb=ram,
        logical_cores=cores,
        gpu_score=gpu_score,
        cpu_score=cpu_score,
        bench_ms=bench_ms,
        cpu_info=cinfo,
        bench_passes=passes,
        error=err,
    )
