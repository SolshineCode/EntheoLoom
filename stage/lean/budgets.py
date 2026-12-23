"""Resource budgets, mesh decimation, texture dimension caps, frame pacing, and process memory watchdog.

Pure Python + numpy (no GL, no device access). Used by Lean Mode to keep Stage within the Dell Venue 11 Pro 7130
target envelope (854x480 @ 30 fps, 192-256 MB texture cache, <= 50k model triangles, <= 1024 px textures,
< 1.2 GB process RAM, unused subsystems off).
"""
import ctypes
import math
import os
import sys
import time
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from ..meshes import Mesh, ModelError
from .profile import LeanProfile, PRESETS, get_preset

DEFAULT_MAX_TRIANGLES = PRESETS["venue11"].model_max_triangles
DEFAULT_MAX_TEXTURE_PX = PRESETS["venue11"].model_max_texture_px
_MAX_CLUSTER_GRID = 512


class ModelBudgetError(ModelError):
    """Raised when a .glb model exceeds the active Lean triangle budget and decimation is off."""


def profile_model_budgets(preset: str = "venue11") -> Tuple[int, int]:
    """Return `(max_triangles, max_texture_px)` for a named Lean preset (falls back to `venue11` for non-Lean presets)."""
    prof = PRESETS.get(preset)
    if prof is not None and prof.active:
        return int(prof.model_max_triangles), int(prof.model_max_texture_px)
    v11 = get_preset("venue11")
    return int(v11.model_max_triangles), int(v11.model_max_texture_px)


def estimate_clip_vram_mb(width: int, height: int, frames: int, codec: str = "hap") -> float:
    """Estimate decoded texture VRAM footprint in MB for a looping clip (DXT1=8 B/block, DXT5=16 B/block)."""
    w = max(int(width or 0), 0)
    h = max(int(height or 0), 0)
    n = max(int(frames or 1), 1)
    if w <= 0 or h <= 0:
        return 0.0
    bw = (w + 3) // 4
    bh = (h + 3) // 4
    c = str(codec or "hap").lower()
    block_bytes = 8 if c == "hap" else 16            # DXT1 = 8 B/block, DXT5 (hap_alpha, hap_q) = 16 B/block
    return (bw * bh * block_bytes * n) / (1024.0 * 1024.0)


def max_clip_vram_mb(profile: LeanProfile) -> float:
    """Single-clip VRAM budget in MB for `profile` (matches CapabilityGate.classify_clip)."""
    return max(32.0, float(profile.vram_budget_mb) * 0.45)


# ------------------------------------------------------------------ long clips (streamed, LONG_CLIPS_DESIGN.md)
STREAM_SHARE = 0.35          # a streamed clip's ring may take this share of the clip cache budget
STREAM_MIN_MB, STREAM_MAX_MB = 16.0, 256.0
MIN_STREAM_SECONDS = 2.0     # less read-ahead than this and disk hiccups show: the clip is not played live


def stream_ring_mb(vram_budget_mb: float) -> float:
    """VRAM one streamed long clip's ring may take, for a clip cache of `vram_budget_mb` (stage.decode.cache stream_mb)."""
    return max(STREAM_MIN_MB, min(STREAM_MAX_MB, float(vram_budget_mb) * STREAM_SHARE))


def stream_seconds(width: int, height: int, fps: float, codec: str, ring_mb: float) -> float:
    """Seconds of read-ahead a ring of `ring_mb` holds for a clip of that size and frame rate (0 when unknown)."""
    frame_mb = estimate_clip_vram_mb(width, height, 1, codec)
    if frame_mb <= 0.0 or not fps or fps <= 0.0:
        return 0.0
    return (ring_mb / frame_mb) / float(fps)


# ------------------------------------------------------------------ resolution, textures, frame pacing

def scaled_size(size: Tuple[int, int], scale: float, min_w: int = 160, min_h: int = 90) -> Tuple[int, int]:
    """Internal render size for output `size` and `scale` (even dimensions, clamped to >= min_w x min_h)."""
    w, h = max(int(size[0]), 1), max(int(size[1]), 1)
    s = min(max(float(scale), 0.25), 1.0)
    if s >= 0.999:
        return w, h
    rw = max(min_w, int(round(w * s / 2.0)) * 2)
    rh = max(min_h, int(round(h * s / 2.0)) * 2)
    return min(rw, w), min(rh, h)


def clamp_texture_size(w: int, h: int, max_dim: int = 1024) -> Tuple[int, int]:
    """Scale (w, h) proportionally so max(w, h) <= max_dim, keeping even positive dimensions."""
    w, h, cap = max(int(w), 1), max(int(h), 1), max(int(max_dim), 2)
    mx = max(w, h)
    if mx <= cap:
        return w, h
    ratio = cap / float(mx)
    nw = max(2, int(round(w * ratio / 2.0)) * 2)
    nh = max(2, int(round(h * ratio / 2.0)) * 2)
    return min(nw, cap), min(nh, cap)


def check_texture_budget(w: int, h: int, max_dim: int = 1024) -> Tuple[bool, Tuple[int, int], Optional[str]]:
    """Return (within_budget, clamped_size, reason_or_None)."""
    w, h, cap = max(int(w), 1), max(int(h), 1), max(int(max_dim), 2)
    clamped = clamp_texture_size(w, h, cap)
    if max(w, h) <= cap:
        return True, (w, h), None
    return False, clamped, f"texture {w}x{h} exceeds Lean limit of {cap} px (clamped to {clamped[0]}x{clamped[1]})"


def p95_limit_for_fps(fps_cap: Optional[int]) -> float:
    """Appropriate Health watchdog p95 frame-time threshold (ms) for a capped frame rate."""
    if fps_cap is None or fps_cap <= 0:
        return 20.0
    return round((1000.0 / float(fps_cap)) * 1.2, 1)


def late_ms_for_fps(fps_cap: Optional[int]) -> float:
    """Appropriate Health late-frame threshold (ms) for a capped frame rate (1.5x frame period)."""
    if fps_cap is None or fps_cap <= 0:
        return 25.0
    return round((1000.0 / float(fps_cap)) * 1.5, 1)


class FramePacer:
    """Enforces a hard frame-rate cap (e.g. 24 or 30 fps) without negative sleeps or busy-waiting."""

    def __init__(self, fps_cap: Optional[int], now: Callable[[], float] = time.perf_counter):
        self.fps_cap = int(fps_cap) if fps_cap is not None and int(fps_cap) > 0 else None
        self.period = (1.0 / float(self.fps_cap)) if self.fps_cap else 0.0
        self._now = now

    def sleep_needed(self, frame_start: float, now_t: Optional[float] = None) -> float:
        if not self.period:
            return 0.0
        t = self._now() if now_t is None else float(now_t)
        rem = self.period - max(0.0, t - float(frame_start))
        return rem if rem > 0.0 else 0.0


# ------------------------------------------------------------------ .glb mesh decimation & budget enforcement

def _recompute_normals(pos_flat: np.ndarray, candidate_n3: Optional[np.ndarray] = None) -> np.ndarray:
    """Compute valid unit normals for flat triangles (T*3, 3), using `candidate_n3` where finite and same-hemisphere."""
    t = np.asarray(pos_flat, dtype=np.float64).reshape(-1, 3, 3)
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    ln = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.where(ln > 1e-20, fn / np.maximum(ln, 1e-30), np.array([0.0, 0.0, 1.0]))
    out = np.repeat(fn, 3, axis=0)
    if candidate_n3 is not None:
        cn = np.asarray(candidate_n3, dtype=np.float64).reshape(-1, 3)
        cl = np.linalg.norm(cn, axis=1, keepdims=True)
        good = np.isfinite(cn).all(axis=1) & (cl[:, 0] > 1e-6)
        dot = np.einsum("ij,ij->i", cn, out)
        good &= dot > 0.0
        out[good] = cn[good] / cl[good]
    return np.ascontiguousarray(out, dtype=np.float32)


def _cluster_triangles(pos3: np.ndarray, grid: int, lo: np.ndarray, scale: float):
    """Assign each triangle corner in `pos3` (N, 3, 3) to an isotropic 3D grid cell and return surviving triangle
    indices, their cluster IDs (K, 3), and cluster centroids (C, 3). Degenerate and duplicate cluster triangles are
    dropped, keeping the largest-area original triangle per unique cluster triple."""
    n = len(pos3)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty((0, 3), dtype=np.int64), np.empty((0, 3), dtype=np.float64)
    flat = pos3.reshape(-1, 3)
    cell = np.floor((flat - lo) / scale * grid).astype(np.int64)
    cell = np.clip(cell, 0, grid - 1)
    g1 = grid
    cid_flat = (cell[:, 0] * g1 + cell[:, 1]) * g1 + cell[:, 2]

    uniq_keys, inv = np.unique(cid_flat, return_inverse=True)
    num_c = len(uniq_keys)
    counts = np.bincount(inv, minlength=num_c).astype(np.float64)
    centroids = np.empty((num_c, 3), dtype=np.float64)
    for ax in range(3):
        centroids[:, ax] = np.bincount(inv, weights=flat[:, ax], minlength=num_c) / counts

    tri_c = inv.reshape(n, 3)
    non_deg = (tri_c[:, 0] != tri_c[:, 1]) & (tri_c[:, 1] != tri_c[:, 2]) & (tri_c[:, 0] != tri_c[:, 2])
    cand_idx = np.nonzero(non_deg)[0]
    if len(cand_idx) == 0:
        return cand_idx, np.empty((0, 3), dtype=np.int64), centroids

    cand_pos = pos3[cand_idx]
    areas = 0.5 * np.linalg.norm(
        np.cross(cand_pos[:, 1] - cand_pos[:, 0], cand_pos[:, 2] - cand_pos[:, 0]), axis=1
    )
    order = np.argsort(-areas, kind="stable")
    cand_idx = cand_idx[order]
    cand_c = tri_c[cand_idx]

    sorted_c = np.sort(cand_c, axis=1)
    _, first = np.unique(sorted_c, axis=0, return_index=True)
    first.sort()
    keep_idx = cand_idx[first]
    keep_c = cand_c[first]

    cp = centroids[keep_c]
    fn = np.cross(cp[:, 1] - cp[:, 0], cp[:, 2] - cp[:, 0])
    good = np.linalg.norm(fn, axis=1) > 1e-12
    return keep_idx[good], keep_c[good], centroids


def decimate_arrays(
    positions: np.ndarray,
    normals: Optional[np.ndarray],
    colors: Optional[np.ndarray],
    uvs: Optional[np.ndarray],
    glows: Optional[np.ndarray],
    max_triangles: int,
):
    """Canonical pure-numpy triangle decimation on flat triangle-corner arrays of shape (T*3, ...).

    Uses binary search over isotropic 3D vertex clustering resolution, preserving UV seams, vertex colors,
    emissive glows, and unit normals. Shared by Lean Mode runtime loading and offline Lean Pack decimation.
    """
    if isinstance(max_triangles, bool) or not isinstance(max_triangles, int) or max_triangles < 1:
        raise ValueError(f"max_triangles must be a positive whole number, got {max_triangles!r}")
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3, 3)
    if not np.isfinite(pos).all():
        raise ValueError("positions must be finite (no NaN or infinity)")
    n_tris = len(pos)
    if n_tris <= max_triangles:
        return (
            np.ascontiguousarray(pos.reshape(-1, 3), dtype=np.float32),
            None if normals is None else np.ascontiguousarray(normals, dtype=np.float32),
            None if colors is None else np.ascontiguousarray(colors, dtype=np.float32),
            None if uvs is None else np.ascontiguousarray(uvs, dtype=np.float32),
            None if glows is None else np.ascontiguousarray(glows, dtype=np.float32),
            n_tris,
        )

    flat = pos.reshape(-1, 3)
    lo = flat.min(axis=0)
    hi = flat.max(axis=0)
    scale = float(max((hi - lo).max(), 1e-9))

    best = None
    g_lo, g_hi = 2, _MAX_CLUSTER_GRID
    while g_lo <= g_hi:
        g_mid = (g_lo + g_hi) // 2
        keep_idx, keep_c, centroids = _cluster_triangles(pos, g_mid, lo, scale)
        count = len(keep_idx)
        if count <= max_triangles:
            if count > 0:
                best = (keep_idx, keep_c, centroids)
            g_lo = g_mid + 1
        else:
            g_hi = g_mid - 1

    if best is None:
        keep_idx, keep_c, centroids = _cluster_triangles(pos, 2, lo, scale)
        if len(keep_idx) == 0:
            areas = 0.5 * np.linalg.norm(np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0]), axis=1)
            take = np.argsort(-areas, kind="stable")[:max_triangles]
            out_pos = np.ascontiguousarray(pos[take].reshape(-1, 3), dtype=np.float32)
            out_nrm = _recompute_normals(out_pos, None if normals is None else normals.reshape(-1, 3, 3)[take])
            out_col = None if colors is None else np.ascontiguousarray(colors.reshape(-1, 3, 3)[take].reshape(-1, 3), dtype=np.float32)
            out_uv = None if uvs is None else np.ascontiguousarray(uvs.reshape(-1, 3, 2)[take].reshape(-1, 2), dtype=np.float32)
            out_glow = None if glows is None else np.ascontiguousarray(glows.reshape(-1, 3, 3)[take].reshape(-1, 3), dtype=np.float32)
            return out_pos, out_nrm, out_col, out_uv, out_glow, len(take)
        if len(keep_idx) > max_triangles:
            keep_idx = keep_idx[:max_triangles]
            keep_c = keep_c[:max_triangles]
        best = (keep_idx, keep_c, centroids)

    keep_idx, keep_c, centroids = best
    new_pos3 = centroids[keep_c]
    new_pos = np.ascontiguousarray(new_pos3.reshape(-1, 3), dtype=np.float32)

    if normals is not None:
        orig_n3 = np.asarray(normals, dtype=np.float64).reshape(-1, 3, 3)[keep_idx]
        num_c = len(centroids)
        c_flat = keep_c.reshape(-1)
        n_flat = orig_n3.reshape(-1, 3)
        c_nrm = np.empty((num_c, 3), dtype=np.float64)
        for ax in range(3):
            c_nrm[:, ax] = np.bincount(c_flat, weights=n_flat[:, ax], minlength=num_c)
        n_len = np.linalg.norm(c_nrm, axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            c_nrm = c_nrm / np.maximum(n_len, 1e-30)
        out_nrm = _recompute_normals(new_pos, c_nrm[keep_c])
    else:
        out_nrm = _recompute_normals(new_pos, None)

    out_col = None if colors is None else np.ascontiguousarray(
        np.asarray(colors, dtype=np.float32).reshape(-1, 3, 3)[keep_idx].reshape(-1, 3), dtype=np.float32
    )
    out_uv = None if uvs is None else np.ascontiguousarray(
        np.asarray(uvs, dtype=np.float32).reshape(-1, 3, 2)[keep_idx].reshape(-1, 2), dtype=np.float32
    )
    out_glow = None if glows is None else np.ascontiguousarray(
        np.asarray(glows, dtype=np.float32).reshape(-1, 3, 3)[keep_idx].reshape(-1, 3), dtype=np.float32
    )
    return new_pos, out_nrm, out_col, out_uv, out_glow, len(keep_idx)


def decimate_mesh(mesh: Mesh, max_triangles: int = DEFAULT_MAX_TRIANGLES) -> Mesh:
    """Deterministically reduce `mesh` to at most `max_triangles` triangles using pure-numpy vertex clustering.

    Preserves finite positions, unit normals, vertex colors, UVs, and emissive glows. Returns `mesh` untouched
    when it is already within budget.
    """
    if isinstance(max_triangles, bool) or not isinstance(max_triangles, int) or max_triangles < 1:
        raise ValueError(f"max_triangles must be a positive whole number, got {max_triangles!r}")
    if mesh.triangles <= max_triangles:
        return mesh
    pos, nrm, col, uv, glow, n_tris = decimate_arrays(
        mesh.positions, mesh.normals, mesh.colors, mesh.uvs, mesh.glows, max_triangles
    )
    return Mesh(
        positions=pos,
        normals=nrm,
        colors=col,
        triangles=n_tris,
        uvs=uv,
        glows=glow,
    )


def enforce_model_budget(
    mesh: Mesh,
    max_triangles: int,
    decimate: bool = True,
    name: str = "",
) -> Tuple[Mesh, Optional[str]]:
    """Enforce `max_triangles` on `mesh`. Returns (mesh, note_or_None) or raises ModelBudgetError."""
    budget = max(1, int(max_triangles))
    if mesh.triangles <= budget:
        return mesh, None
    who = f"model {name!r}" if name else "the 3D model"
    if not decimate:
        raise ModelBudgetError(
            f"{who} has {mesh.triangles:,} triangles, over the Lean budget of {budget:,} "
            f"(decimate the .glb or use a baked video loop instead)"
        )
    before = mesh.triangles
    out = decimate_mesh(mesh, budget)
    return out, f"decimated from {before:,} to {out.triangles:,} triangles (Lean budget {budget:,})"


# ------------------------------------------------------------------ process memory watchdog

def process_rss_mb() -> float:
    """Current process resident set size (working set on Windows) in MB."""
    try:
        import psutil
        return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(pmc)
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.argtypes = []
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            h = k32.GetCurrentProcess()
            for dll_name, fn_name in (("psapi", "GetProcessMemoryInfo"), ("kernel32", "K32GetProcessMemoryInfo")):
                try:
                    dll = ctypes.WinDLL(dll_name, use_last_error=True)
                    fn = getattr(dll, fn_name)
                    fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
                    fn.restype = wintypes.BOOL
                    if fn(h, ctypes.byref(pmc), pmc.cb):
                        return float(pmc.WorkingSetSize) / (1024.0 * 1024.0)
                except Exception:
                    continue
        except Exception:
            pass
    return 0.0


class MemoryWatchdog:
    """Tracks process memory against a Lean budget and logs bounded warnings on threshold crossings."""

    def __init__(
        self,
        budget_mb: int,
        warn_ratio: float = 0.85,
        cooldown_s: float = 30.0,
        sample_every_s: float = 2.0,
        read_rss_mb: Optional[Callable[[], float]] = None,
        now: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = print,
    ):
        self.budget_mb = max(0, int(budget_mb))
        self.warn_ratio = min(max(float(warn_ratio), 0.1), 0.99)
        self.cooldown_s = max(1.0, float(cooldown_s))
        self.sample_every_s = max(0.1, float(sample_every_s))
        self._read = read_rss_mb or process_rss_mb
        self._now = now
        self._log = log
        self._last_sample = -math.inf
        self._last_log = -math.inf
        self._last_state = "ok"
        self._warnings = 0
        self._cached: Optional[Dict[str, Any]] = None

    def sample(self, force: bool = False) -> Dict[str, Any]:
        t = self._now()
        if not force and self._cached is not None and (t - self._last_sample) < self.sample_every_s:
            return dict(self._cached)
        self._last_sample = t
        try:
            rss = max(0.0, float(self._read()))
        except Exception:
            rss = 0.0
        budget = self.budget_mb
        ratio = (rss / float(budget)) if budget > 0 else 0.0
        if budget <= 0:
            state = "ok"
            detail = f"RSS {rss:.0f} MB (no Lean memory cap)"
        elif rss >= budget:
            state = "over"
            detail = f"RSS {rss:.0f} MB exceeds Lean memory budget of {budget} MB"
        elif ratio >= self.warn_ratio:
            state = "warn"
            detail = f"RSS {rss:.0f} MB is near Lean memory budget of {budget} MB ({ratio:.0%})"
        else:
            state = "ok"
            detail = f"RSS {rss:.0f} MB / {budget} MB"

        # Log on state escalation (ok->warn, warn->over, ok->over) or after cooldown while still elevated
        escalated = (state == "over" and self._last_state != "over") or (state == "warn" and self._last_state == "ok")
        if state in ("warn", "over") and (escalated or (t - self._last_log) >= self.cooldown_s):
            self._last_log = t
            self._warnings += 1
            try:
                self._log(
                    f"[stage] memory watchdog ({state}): process uses {rss:.0f} MB vs {budget} MB Lean budget "
                    f"(reduce loaded clips or use baked 480p loops)"
                )
            except Exception:
                pass
        if state == "ok" and ratio < max(0.0, self.warn_ratio - 0.05):
            self._last_state = "ok"
        elif state in ("warn", "over"):
            self._last_state = state

        self._cached = dict(
            rss_mb=round(rss, 1),
            budget_mb=budget,
            ratio=round(ratio, 3),
            state=state,
            warnings=self._warnings,
            detail=detail,
        )
        return dict(self._cached)


# ------------------------------------------------------------------ subsystem policy

def subsystem_policy(profile: LeanProfile) -> Dict[str, Any]:
    """Unified enable/disable flags derived from `profile` (safety flash limiter is always preserved)."""
    return dict(
        midi=bool(profile.midi_enabled),
        assistant=bool(profile.assistant_enabled),
        senses=bool(profile.senses_enabled),
        camera=bool(profile.camera_allowed),
        microphone=bool(profile.microphone_allowed),
        preview=bool(profile.preview_enabled),
        monitor=bool(profile.monitor_enabled),
        recorder=bool(profile.recorder_enabled),
        extra_outputs=bool(profile.extra_outputs_enabled),
        background_corridor=bool(profile.background_corridor_enabled),
        flash_limit_preserved=True,
    )


def loader_limits(profile):
    """How many decoded pictures may wait in ordinary memory for the graphics chip (stage.decode.loader), as its arguments. Decoding
    outruns the upload, so in Lean Mode the usual 192 MB would come on top of everything while clips load; 32 MB are plenty."""
    if profile is None or not getattr(profile, "active", False):
        return {}
    return dict(max_pending_bytes=16 * 2 ** 20, max_total_pending_bytes=32 * 2 ** 20)
