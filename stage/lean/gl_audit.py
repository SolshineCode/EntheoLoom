"""OpenGL 4.3 / Intel HD 4200 & software-GL (Mesa llvmpipe) compatibility audit and fallback table.

Inspects a moderngl-like context (or fake in tests) and checks every GL feature Stage uses:
- Shader language version (`#version 330` core — no GLSL 440/450/460 features used)
- Compute shaders (Stage uses none)
- MSAA (Stage uses none; kept off in Lean Mode)
- S3TC/DXT texture compression (`GL_EXT_texture_compression_s3tc`, required for Hap clip playback)
- Immutable texture storage (`glTexStorage3D` / GL 4.2 — fallback `glCompressedTexImage3D` already in cache.py)
- Texture views & copy image (`GL_ARB_texture_view` / `GL_ARB_copy_image` / GL 4.3 — fallback already in glutil.py)
- Floating-point FBOs (`RGBA16F` `"f2"` / `RGBA32F` `"f4"` — Lean falls back to `RGBA8` `"f1"` for working buffers,
  while keeping the flash limiter's float targets intact)
- Anisotropic filtering (`GL_EXT_texture_filter_anisotropic`, core only in GL 4.6! — guarded + disabled in Lean)
- Timer queries (`GL_TIME_ELAPSED`, GL 3.3 — disabled in Lean / software GL)
- Fence sync (`glFenceSync` / `glClientWaitSync`, GL 3.2 — used by async Readback)
- MRT (2 color attachments, GL 3.0+) & instancing (GL 3.1+)
- Texture array layer limit (`GL_MAX_ARRAY_TEXTURE_LAYERS`) & max texture size (`GL_MAX_TEXTURE_SIZE`)

Everything that cannot be verified without the physical Dell Venue 11 Pro 7130 (Intel HD 4200, Windows 10) is
explicitly flagged `UNTESTED ON THE TARGET`.
"""
from typing import Any, Dict, List, Optional

from .bench import is_software_renderer
from .profile import LeanProfile

TARGET_GL_VERSION = 430          # Intel HD Graphics 4200 on Windows 10 Pro exposes OpenGL 4.3


def audit_gl_context(ctx: Any, profile: Optional[LeanProfile] = None) -> Dict[str, Any]:
    """Audit `ctx` against Stage's GL usage and OpenGL 4.3 limits. Never makes destructive GL calls."""
    info = getattr(ctx, "info", None) if ctx is not None else None
    info = info if isinstance(info, dict) else {}
    exts = set(getattr(ctx, "extensions", None) or ())
    ver = int(getattr(ctx, "version_code", 0) or 0)
    renderer = str(info.get("GL_RENDERER", "") or "")
    vendor = str(info.get("GL_VENDOR", "") or "")
    gl_version = str(info.get("GL_VERSION", "") or "")
    soft = is_software_renderer(renderer, vendor)
    lean_on = bool(profile is not None and profile.active)

    checks: List[Dict[str, Any]] = []
    beyond_43: List[str] = []

    def add(feature: str, need_gl: str, status: str, fallback: str, note: str = "", target_tested: bool = False):
        row = dict(
            feature=feature,
            need_gl=need_gl,
            status=status,          # ok | fallback | warn | missing | unused
            fallback=fallback,
            note=note,
            untested_on_target=not target_tested,
        )
        checks.append(row)

    # 1. GLSL 330 core shaders
    meets_33 = ver == 0 or ver >= 330
    add(
        "glsl_330", "3.3 Core", "ok" if meets_33 else "missing",
        "None (Stage requires OpenGL 3.3 Core Profile)",
        "All Stage shaders use #version 330 (no GLSL 440/450/460 features)",
    )

    # 2. Compute shaders (GL 4.3)
    add(
        "compute_shaders", "none", "unused",
        "Not used by Stage",
        "Stage uses fragment shaders only; zero compute shaders",
        target_tested=True,
    )

    # 3. MSAA
    add(
        "msaa", "none", "unused",
        "MSAA kept at 0 samples in Lean Mode",
        "Stage renders single-sampled FBOs only",
        target_tested=True,
    )

    # 4. S3TC / DXT texture compression (Hap clips)
    has_s3tc = "GL_EXT_texture_compression_s3tc" in exts
    add(
        "s3tc_hap", "EXT (GL_EXT_texture_compression_s3tc)",
        "ok" if has_s3tc else "missing",
        "ClipCache reports missing S3TC cleanly; generators and 3D models still run",
        "Required for GPU-compressed Hap / Hap Alpha / Hap Q playback; Intel HD 4200 Windows drivers advertise it (UNTESTED ON THE TARGET)",
    )

    # 5. Float working FBOs (RGBA16F / RGBA32F)
    use_f1 = lean_on and getattr(profile, "working_dtype", "f2") == "f1"
    add(
        "float_working_fbo", "3.0+ (RGBA16F)",
        "fallback" if use_f1 else "ok",
        "Working targets use RGBA8 (f1) in Lean Mode (50% less VRAM and memory bandwidth); flash limiter keeps float targets",
        "Flash limiter retains f4/f2 measurement targets so output safety is untouched (UNTESTED ON THE TARGET)",
    )

    # 6. Immutable texture storage (GL 4.2)
    has_storage = ver >= 420 or "GL_ARB_texture_storage" in exts
    add(
        "texture_storage", "4.2 / GL_ARB_texture_storage",
        "ok" if has_storage else "fallback",
        "ClipCache falls back to glCompressedTexImage3D; LiveTexture falls back to glTexImage2D/3D",
        "Within OpenGL 4.3",
    )

    # 7. Texture view & copy image (GL 4.3)
    has_view = ver >= 430 or "GL_ARB_texture_view" in exts
    has_copy = ver >= 430 or "GL_ARB_copy_image" in exts
    add(
        "texture_view_copy", "4.3 / ARB_texture_view + ARB_copy_image",
        "ok" if (has_view and has_copy) else "fallback",
        "LiveTexture falls back to FBO + glCopyTexSubImage3D (already implemented in stage/sources/glutil.py)",
        "Only used by live sources (cameras/Spout are disabled in venue11 anyway)",
    )

    # 8. Anisotropic filtering (core only in GL 4.6!)
    has_aniso = ver >= 460 or "GL_EXT_texture_filter_anisotropic" in exts or "GL_ARB_texture_filter_anisotropic" in exts
    aniso_disabled = lean_on or soft or not has_aniso
    add(
        "anisotropy", "4.6 / GL_EXT_texture_filter_anisotropic",
        "fallback" if aniso_disabled else "ok",
        "Anisotropy clamped to 1.0 and guarded; filter_minified=False in Lean Mode skips mipmaps and anisotropy",
        "Only Stage GL feature whose core promotion is beyond GL 4.3 (GL 4.6); extension-gated and safely disabled in Lean",
    )

    # 9. Timer queries (GL_TIME_ELAPSED, GL 3.3)
    timer_off = (lean_on and getattr(profile, "disable_gpu_timer", False)) or soft
    add(
        "timer_queries", "3.3 (GL_TIME_ELAPSED)",
        "fallback" if timer_off else "ok",
        "GPU timer disabled in Lean Mode and software GL (uses no-op timer, gpu_ms=None)",
        "Avoids driver overhead/stalls on Intel HD 4200 and Mesa llvmpipe (UNTESTED ON THE TARGET)",
    )

    # 10. Fence sync (GL 3.2)
    add(
        "fence_sync", "3.2 (glFenceSync)",
        "ok" if (ver == 0 or ver >= 320) else "missing",
        "Monitor readbacks disabled in Lean Mode; flash limiter uses fenced PBO readbacks",
        "Within OpenGL 4.3; Intel HD 4200 sync latency is UNTESTED ON THE TARGET",
    )

    # 11. MRT & instancing (GL 3.0 / 3.1)
    add(
        "mrt_instancing", "3.1 Core",
        "ok" if (ver == 0 or ver >= 310) else "missing",
        "Single-pass 3D shading skips extra aura/bloom passes; motion instance count capped in Lean",
        "Models use 2 color attachments + depth; flash_px uses 2 color attachments (well within GL 3.3 minimum of 8)",
    )

    # 12. Texture array layers & max texture size
    max_layers = int(info.get("GL_MAX_ARRAY_TEXTURE_LAYERS") or 0)
    max_tex = int(info.get("GL_MAX_TEXTURE_SIZE") or 0)
    layer_status = "warn" if (0 < max_layers < 512) else "ok"
    add(
        "texture_array_layers", "3.3 (>=256) / 4.3 (>=2048)",
        layer_status,
        f"Reported GL_MAX_ARRAY_TEXTURE_LAYERS={max_layers or 'unknown'}; keep loops <= {max_layers or 256} frames",
        "At 30 fps an 8-beat 120 bpm loop is 120 frames (fits even 256-layer drivers)",
    )
    tex_status = "warn" if (0 < max_tex < 4096) else "ok"
    add(
        "max_texture_size", "3.3 (>=1024) / 4.3 (>=4096)",
        tex_status,
        f"Reported GL_MAX_TEXTURE_SIZE={max_tex or 'unknown'}; Lean clamps textures to 1024 px",
        "Intel HD 4200 supports 16384 px textures on Windows (UNTESTED ON THE TARGET)",
    )

    untested = [c["feature"] for c in checks if c["untested_on_target"]]
    return dict(
        renderer=renderer,
        vendor=vendor,
        gl_version=gl_version,
        version_code=ver,
        target_gl_version=TARGET_GL_VERSION,
        meets_gl33=meets_33,
        software_gl=soft,
        beyond_gl43_required=beyond_43,
        checks=checks,
        untested_on_target=untested,
    )
