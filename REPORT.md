# Lean Core Stream Report (`lean-core`)

## What Was Built

1. **Lean Mode Profiles, Presets, and Auto-Selection** (`stage/lean/profile.py`, `stage/lean/bench.py`, `stage/settings.py`):
   - Named presets: `off`, `venue11` (`854x480`, `30 fps` cap, `224 MB` VRAM cache cap within `192-256 MB`, no preview/monitor render, MSAA off, cheap-only post-FX, single-pass 3D shading, `RGBA8` working targets, max 3 layers / 2 effects / 8 motion instances, `50,000` model triangles / `1024 px` texture budget, `1200 MB` process memory target, MIDI / assistant / senses / recorder / extra outputs off, microphone & webcam strictly blocked, flash limiter untouched), and `lean-generic` (`960x540`, `0.85` render scale, `30 fps`, `256 MB` cache, `75,000` triangles, `1536 MB` memory target).
   - CLI flags in `stage/app.py`: `--lean on|off|auto`, `--lean-preset venue11|lean-generic|off`, `--fps-cap N`.
   - Automatic selection (`--lean auto`, default off unless clearly weak): runs a short offscreen shader micro-benchmark on the already-open GL context (never creates or flashes a second window; releases all temporary GL objects) plus CPU/RAM/renderer classification (triggers on no usable GPU, software GL like Mesa `llvmpipe`/`SwiftShader`/`GDI Generic`, low RAM `<= 4608 MB`, or weak integrated GPU like Intel HD Graphics 4200).
   - Persists the resolved tier in `<state_dir>/settings.json` under the validated `lean` setting.

2. **Resource Budgets, Mesh Decimation/Refusal, and Memory Watchdog** (`stage/lean/budgets.py`, small hooks in `stage/meshes.py`, `stage/safety.py`):
   - `scaled_size()`, `clamp_texture_size()`, `check_texture_budget()`, `FramePacer`, `p95_limit_for_fps()`, and `subsystem_policy()`.
   - Pure-numpy vertex-clustering mesh decimator (`decimate_mesh()`, no `trimesh`/`scipy` needed) and `ModelBudgetError` refusal path wired optionally into `stage.meshes.load_glb(..., max_triangles=None, decimate=False)`.
   - `MemoryWatchdog` (reads process RSS via `psutil` with Windows `psapi.GetProcessMemoryInfo` ctypes fallback, warns at 85% and 100% with cooldown & recovery) integrated optionally into `stage.safety.Health`.

3. **Capability Gate and Feature Degradation** (`stage/lean/gate.py`, wired into `stage/engine.py`, `stage/server.py`, `stage/mcp_server.py`, `stage/assistant.py`):
   - Assigns every effect, generator, transition, blend, selection, motion, library clip, 3D model, live source, and control/feature a cost class (`live-ok` / `baked-only` / `unavailable`) and state (`ON` / `DEGRADED` / `OFF`) from the active profile and optional measured per-pass costs (`measured_ms`).
   - No regex text classification anywhere in `stage/lean/` (uses exact membership sets, numeric budgets, and delimiter-split token/tag matching for baked alternatives).
   - Enforces degradations: `morph`/`soup`/`dive` -> `fade` crossfade (`DEGRADED`), `smoke_particles` -> `OFF` (`baked-only`), `relief_skins` -> `OFF`, 3D `model_shading` -> single-pass (`DEGRADED`), heavy procedural scenes & multi-pass post-FX -> `baked-only` with one-line reason and baked alternative pointer, `camera`/`microphone` -> `unavailable`/`OFF`, `flash_limit` -> `ON` (untouched).
   - Exposed through:
     - `engine.live()["lean"]` (panel live packet)
     - `GET /api/meta` (`lean`, `lean_runnable`)
     - `GET /api/lean` (full capability gate catalog + GL audit)
     - `GET /api/library` and `GET /api/models` (per-item `lean` annotations when Lean Mode is active)
     - MCP `stage_state` (both `text` and `json`) and `stage_library_search`
     - `stage.assistant.summarise()` compact context

4. **OpenGL 4.3 Audit and Cheap Real Fallbacks** (`stage/lean/gl_audit.py`, small hooks in `stage/render/compositor.py`, `stage/render/models.py`):
   - Audited Stage's GL usage against OpenGL 4.3 (Intel HD 4200) and Mesa `llvmpipe`: all shaders use `#version 330`; zero compute shaders; zero MSAA; the only Stage GL feature whose core promotion exceeds GL 4.3 is anisotropic filtering (core GL 4.6, extension `GL_EXT_texture_filter_anisotropic`).
   - Real cheap fallbacks implemented (opt-in behind `lean=None` default so standard mode is unchanged):
     - `Compositor`: `RGBA8` (`f1`) working buffers in Lean Mode (keeping flash limiter float targets untouched), internal `render_scale`, disabled `Monitor` thread & `render_preview`, `_NoopTimer` (no `GL_TIME_ELAPSED`), guarded anisotropy, layer/effect/motion-instance caps, blocked effects/generators skipped, `morph`/`soup`/`dive` degraded to crossfade, `fly_torus` relief forced to `0.0`, depth selections disabled.
     - `Models`: single-pass shading (skips `_aura` and `_bloom`), `max_triangles` + `decimate_models` forwarded to `load_glb`, `draw_triangles` budget cap, and disabled background corridor search thread.

5. **Windows 10 and Windows 11 CPU Speed / Throttling Probe** (`stage/lean/bench.py`):
   - `windows_version_info()` via `ntdll.RtlGetVersion` (accurate on Windows 10 builds 10240–21999 and Windows 11 builds 22000+).
   - `cpu_speed_info()` via `powrprof.CallNtPowerInformation(ProcessorInformation=11)` (supported on both Windows 10 and Windows 11 without WMI/PowerShell) with `psutil` and Windows registry `~MHz` fallbacks.

6. **Documentation**:
   - Added `docs/LEAN_CORE.md` (add-only, relative paths, honest `UNTESTED ON THE TARGET` markers).

---

## Test Counts

All new tests run without a GPU (fake GL contexts, localhost HTTP, and in-memory harnesses). No `*_gl.py` tests and no full-suite runs were executed.

| Test File(s) | Result |
|---|---|
| `tests/stage/test_stage_lean_profile.py` | 15 passed |
| `tests/stage/test_stage_lean_budgets.py` | 8 passed |
| `tests/stage/test_stage_lean_gate.py` | 6 passed |
| `tests/stage/test_stage_lean_gl_audit.py` | 6 passed |
| `tests/stage/test_stage_lean_integration.py` | 4 passed |
| **Total new Lean tests** | **39 passed** (2.56 s) |
| Closely related: `tests/stage/test_stage_meshes.py` + `tests/stage/test_stage_safety.py` | 154 passed (162 total with `test_stage_lean_budgets.py`) |
| Closely related: `tests/stage/test_stage_assistant.py` + `tests/stage/test_stage_mcp.py` | 328 passed |
| Closely related: `tests/stage/test_stage_server.py` + `tests/stage/test_stage_engine.py` | 359 passed, 1 skipped |

---

## Files Touched

### Owned new files
- `stage/lean/__init__.py`
- `stage/lean/bench.py`
- `stage/lean/budgets.py`
- `stage/lean/gate.py`
- `stage/lean/gl_audit.py`
- `stage/lean/profile.py`
- `tests/stage/test_stage_lean_profile.py`
- `tests/stage/test_stage_lean_budgets.py`
- `tests/stage/test_stage_lean_gate.py`
- `tests/stage/test_stage_lean_gl_audit.py`
- `tests/stage/test_stage_lean_integration.py`
- `docs/LEAN_CORE.md`

### Minimal hooks outside `stage/lean/` (all opt-in; standard mode unchanged when Lean is OFF)
- `stage/settings.py` — added `lean` setting validator in `CLEAN`.
- `stage/meshes.py` — added optional `max_triangles=None, decimate=False` parameters to `load_glb`.
- `stage/safety.py` — added optional `p95_limit_ms=None, memory_watchdog=None` parameters to `Health`.
- `stage/render/models.py` — added optional `max_triangles`, `decimate_models`, `single_pass`, `draw_triangles`, `corridor_enabled` parameters to `Models` and `max_triangles` to `fly_plan`.
- `stage/render/compositor.py` — added optional `lean=None` parameter, `_NoopTimer`, `f1` working target dtype, `render_scale`, guarded anisotropy, and Lean gate enforcement while keeping `flash_limit` untouched.
- `stage/app.py` — added `--lean`, `--lean-preset`, `--fps-cap` flags, `_resolve_lean`, subsystem/preview/VRAM/FPS-cap/microphone enforcement, and Lean wiring.
- `stage/engine.py` — added `attach_lean`, `lean_active`, `lean_packet`, `lean_catalog`, `lean` in `live()` and `settings`, and webcam blocking in `list_sources` / `slot_from_source`.
- `stage/server.py` — added `GET /api/lean` and Lean annotations on `/api/meta`, `/api/library`, `/api/models`.
- `stage/mcp_server.py` — exposed Lean tier/features/blocked items in `stage_state` and `stage_library_search`.
- `stage/assistant.py` — added compact `LEAN` block to `summarise()` when Lean Mode is active.

### Commits on `lean-core`
- `362cb03` Add Lean Mode profiles, startup micro-benchmark, and Win10/11 CPU speed probe
- `b296ff6` Add Lean Mode budgets, mesh decimation/refusal, frame pacer, and memory watchdog
- `f2b0612` Add Lean Mode capability gate, cost classes, and feature degradation
- `095d6f6` Add OpenGL 4.3 audit and cheap Lean Mode fallbacks in compositor and models
- `4bc94c1` Wire Lean Mode into app, engine, server, assistant, and MCP
- `a6ee560` Document Lean Mode core profile, capability gate, and GL 4.3 audit

---

## What Is Missing or Uncertain

- **Physical target hardware (`UNTESTED ON THE TARGET`)**: None of the OpenGL 4.3 paths, Intel HD Graphics 4200 Windows 10 driver behaviours (`GL_EXT_texture_compression_s3tc`, `RGBA8` working targets vs `RGBA16F` flash-limiter targets, `glFenceSync` readback latency), Mesa `llvmpipe` frame rates, or Core i5-4310Y thermal throttling under real 4 GB shared-RAM show load have been measured on an actual Dell Venue 11 Pro 7130.
- **Pre-existing resource-awareness files**: The shared brief referenced `stage/cpu_speed.py`, `gpu_wait`, and hardware tier detection, none of which exist on this branch (`lean-core`). CPU speed/throttling and hardware tier probing were therefore implemented in `stage/lean/bench.py` and `stage/lean/profile.py` while extending existing `stage/safety.py` and `stage/assistant.py`. If another branch adds `stage/cpu_speed.py`, the two should be consolidated during merge.
- **Per-shader live cost calibration**: `CapabilityGate` accepts a `measured_ms` dict and demotes slow items automatically, and `probe_hardware()` measures a baseline shader fill pass, but running a full per-effect `bench_fx` sweep at startup is intentionally omitted to keep startup fast (a few seconds max). A future offline/cached calibration pass can feed `measured_ms` directly into `CapabilityGate`.
- **Browser panel UI & baking pipeline**: Owned by the sibling Lean streams; this stream exposes all required data over `/api/live`, `/api/meta`, `/api/lean`, `/api/library`, `/api/models`, and MCP `stage_state`.
- **Embedded `.glb` image textures**: `stage/meshes.py` currently ignores embedded `.glb` textures (only geometry, normals, vertex colors, UVs, and emissive factors are loaded; skins come from Hap clips in the library). Texture dimension enforcement (`check_texture_budget` / `clamp_texture_size`) is implemented in `stage/lean/budgets.py` and ready for skin/texture loaders when needed.
