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
from .profile import LeanProfile


class ModelBudgetError(ModelError):
    """Raised when a .glb model exceeds the active Lean triangle budget and decimation is off."""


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

def _recompute_normals(pos_tris: np.ndarray) -> np.ndarray:
    """Flat unit face normals repeated per triangle corner for (T, 3, 3) positions."""
    fn = np.cross(pos_tris[:, 1] - pos_tris[:, 0], pos_tris[:, 2] - pos_tris[:, 0])
    ln = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.where(ln > 1e-12, fn / np.maximum(ln, 1e-20), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    return np.repeat(fn.astype(np.float32), 3, axis=0)


def _cluster_once(pos_tris: np.ndarray, cols_tris: np.ndarray, uvs_tris: Optional[np.ndarray],
                  glows_tris: Optional[np.ndarray], grid_n: int) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Vertex-clustering decimation on a uniform 3D grid of resolution `grid_n`."""
    flat_pos = pos_tris.reshape(-1, 3)
    lo = flat_pos.min(axis=0)
    span = np.maximum(flat_pos.max(axis=0) - lo, 1.0e-6)
    cell = np.floor((flat_pos - lo) / span * float(grid_n - 1)).astype(np.int64)
    cell = np.clip(cell, 0, grid_n - 1)
    gn = np.int64(grid_n)
    keys = (cell[:, 0] * gn + cell[:, 1]) * gn + cell[:, 2]
    uniq, inv = np.unique(keys, return_inverse=True)
    m = len(uniq)

    counts = np.bincount(inv, minlength=m).astype(np.float64)[:, None]
    counts = np.maximum(counts, 1.0)

    def _avg(arr: np.ndarray) -> np.ndarray:
        out = np.zeros((m, arr.shape[1]), dtype=np.float64)
        np.add.at(out, inv, arr)
        return (out / counts).astype(np.float32)

    c_pos = _avg(flat_pos)
    c_col = _avg(cols_tris.reshape(-1, 3))
    c_uv = _avg(uvs_tris.reshape(-1, 2)) if uvs_tris is not None else None
    c_glow = _avg(glows_tris.reshape(-1, 3)) if glows_tris is not None else None

    tri_idx = inv.reshape(-1, 3)
    non_deg = (tri_idx[:, 0] != tri_idx[:, 1]) & (tri_idx[:, 1] != tri_idx[:, 2]) & (tri_idx[:, 0] != tri_idx[:, 2])
    tri_idx = tri_idx[non_deg]
    if len(tri_idx) == 0:
        return (
            np.zeros((0, 3, 3), dtype=np.float32),
            np.zeros((0, 3, 3), dtype=np.float32),
            np.zeros((0, 3, 2), dtype=np.float32) if c_uv is not None else None,
            np.zeros((0, 3, 3), dtype=np.float32) if c_glow is not None else None,
        )

    # Deduplicate identical vertex triples (same unordered triple collapsed to one cell set)
    sorted_tri = np.sort(tri_idx, axis=1)
    _, keep = np.unique(sorted_tri, axis=0, return_index=True)
    keep.sort()
    tri_idx = tri_idx[keep]

    out_pos = c_pos[tri_idx]
    out_col = c_col[tri_idx]
    out_uv = c_uv[tri_idx] if c_uv is not None else None
    out_glow = c_glow[tri_idx] if c_glow is not None else None
    return out_pos, out_col, out_uv, out_glow


def decimate_mesh(mesh: Mesh, max_triangles: int) -> Mesh:
    """Deterministically reduce `mesh` to at most `max_triangles` triangles using pure-numpy vertex clustering.

    Preserves finite positions, unit normals, vertex colors, UVs, and emissive glows. Returns `mesh` untouched
    when it is already within budget.
    """
    budget = max(1, int(max_triangles))
    if mesh.triangles <= budget:
        return mesh

    pos_tris = np.asarray(mesh.positions, dtype=np.float32).reshape(-1, 3, 3)
    col_tris = np.asarray(mesh.colors, dtype=np.float32).reshape(-1, 3, 3)
    uv_tris = np.asarray(mesh.uvs, dtype=np.float32).reshape(-1, 3, 2) if mesh.uvs is not None else None
    glow_tris = np.asarray(mesh.glows, dtype=np.float32).reshape(-1, 3, 3) if mesh.glows is not None else None

    # Pick initial grid resolution from desired reduction ratio (triangle count scales roughly with grid_n^2 on a surface).
    ratio = math.sqrt(budget / float(max(mesh.triangles, 1)))
    grid_n = max(4, min(256, int(round(math.sqrt(budget) * 1.15 * max(ratio, 0.25) + 4))))

    best = None
    for _ in range(6):
        cand_pos, cand_col, cand_uv, cand_glow = _cluster_once(pos_tris, col_tris, uv_tris, glow_tris, grid_n)
        n = len(cand_pos)
        if 0 < n <= budget:
            best = (cand_pos, cand_col, cand_uv, cand_glow)
            if n >= budget * 0.55 or grid_n >= 256:
                break
            grid_n = min(256, max(grid_n + 2, int(round(grid_n * math.sqrt(budget / float(n)) * 0.92))))
        elif n > budget:
            if best is None:
                best = (cand_pos, cand_col, cand_uv, cand_glow)
            next_g = max(2, int(round(grid_n * math.sqrt(budget / float(n)) * 0.88)))
            if next_g >= grid_n:
                next_g = max(2, grid_n - 1)
            if next_g == grid_n:
                break
            grid_n = next_g
        else:
            # Collapsed everything — refine grid
            next_g = min(256, max(grid_n + 4, int(round(grid_n * 1.6))))
            if next_g == grid_n:
                break
            grid_n = next_g

    if best is None or len(best[0]) == 0:
        # Degenerate geometry: deterministic strided sample of original triangles
        idx = np.linspace(0, len(pos_tris) - 1, budget, dtype=np.int64)
        out_pos, out_col = pos_tris[idx], col_tris[idx]
        out_uv = uv_tris[idx] if uv_tris is not None else None
        out_glow = glow_tris[idx] if glow_tris is not None else None
    else:
        out_pos, out_col, out_uv, out_glow = best
        if len(out_pos) > budget:
            # Final deterministic cap: keep largest-area triangles first so silhouette is preserved
            areas = np.linalg.norm(
                np.cross(out_pos[:, 1] - out_pos[:, 0], out_pos[:, 2] - out_pos[:, 0]), axis=1
            )
            keep = np.argpartition(areas, -budget)[-budget:]
            keep.sort()
            out_pos, out_col = out_pos[keep], out_col[keep]
            out_uv = out_uv[keep] if out_uv is not None else None
            out_glow = out_glow[keep] if out_glow is not None else None

    out_nrm = _recompute_normals(out_pos)
    n_tris = len(out_pos)
    return Mesh(
        positions=np.ascontiguousarray(out_pos.reshape(-1, 3), dtype=np.float32),
        normals=np.ascontiguousarray(out_nrm, dtype=np.float32),
        colors=np.ascontiguousarray(out_col.reshape(-1, 3), dtype=np.float32),
        triangles=n_tris,
        uvs=np.ascontiguousarray(out_uv.reshape(-1, 2), dtype=np.float32) if out_uv is not None else None,
        glows=np.ascontiguousarray(out_glow.reshape(-1, 3), dtype=np.float32) if out_glow is not None else None,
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
            h = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                return float(pmc.WorkingSetSize) / (1024.0 * 1024.0)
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
