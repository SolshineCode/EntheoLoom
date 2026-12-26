# Lean Mode Core Profile and Capability Gate

Lean Mode adapts Stage (`stage/`) to run live shows reliably on constrained, headless integrated-GPU hardware while preserving as much live VJ functionality as fits the device (3D models with video skins, Hap loops, transitions, show playback, and web-panel control over LAN) and routing everything too heavy to pre-baked video loops.

Target device: Dell Venue 11 Pro 7130 (Windows 10 Pro, Intel Core i5-4310Y 2c/4t, Intel HD Graphics 4200 exposing OpenGL 4.3 on Windows, 4 GB RAM shared with the iGPU, 128 GB SSD, single Mini-HDMI to a 480p/720p DLP projector, phone web panel on the same LAN).

> [!IMPORTANT]
> Nothing in this document was run on a physical Dell Venue 11 Pro 7130. All device-specific timings, Intel HD Graphics 4200 driver quirks, Windows 10 thermal throttling behaviour under show load, and real-world 4 GB shared-RAM headroom are **UNTESTED ON THE TARGET**. Every claim below about code behaviour is backed by unit and integration tests using fake GL contexts and localhost HTTP/MCP harnesses.

---

## 1. Presets and Profile Selection

Defined in `stage/lean/profile.py` and probed by `stage/lean/bench.py`.

| Setting | `off` (Standard) | `venue11` | `lean-generic` |
|---|---|---|---|
| Active | No | Yes | Yes |
| Output resolution | Native / user | `854x480` | `960x540` |
| Internal render scale | `1.0` | `1.0` | `0.85` |
| Hard FPS cap | Uncapped (vsync) | `30` (overrideable to `24`) | `30` |
| Hap/video texture cache cap | `1200 MB` | `224 MB` (within 192–256 MB) | `256 MB` |
| Working target format | `RGBA16F` (`f2`) | `RGBA8` (`f1`) | `RGBA8` (`f1`) |
| Local preview & monitor thumbs | On | Off | Off |
| MSAA | 0 (unused) | 0 (Off) | 0 (Off) |
| Post-FX policy | Full | Cheap single-pass only | Cheap single-pass only |
| 3D model shading | Multi-pass + aura + bloom | Single-pass | Single-pass |
| Active layers cap | 16 | 3 | 4 |
| Effects per layer/clip cap | 8 | 2 | 3 |
| Motion instances cap | 32 | 8 | 12 |
| `.glb` triangle budget | 2,000,000 | 50,000 (decimate on load) | 75,000 (decimate on load) |
| 3D draw triangle budget | 1,000,000 | 150,000 | 250,000 |
| Texture dimension cap | 4096 px | 1024 px | 1024 px |
| Process memory target | Uncapped | 1200 MB (watchdog) | 1536 MB (watchdog) |
| MIDI / Assistant / Senses / Recorder / Extra outputs | On / default | Off | Off |
| Microphone & webcam access | Allowed when chosen | **Blocked (never opened)** | **Blocked (never opened)** |
| Output flash limiter | Untouched | **Untouched** | **Untouched** |

### CLI flags and persistence

- `--lean on|off|auto` (default `auto`: stays `off` unless hardware is clearly weak)
- `--lean-preset venue11|lean-generic|off`
- `--fps-cap N` (15–60, e.g. `24` or `30`)
- Stored in `<state_dir>/settings.json` under the `lean` key (`{mode, preset, tier, reason, fps_cap}`), validated by `stage.lean.profile.clean_setting` and `stage/settings.py`.

### Automatic selection (`--lean auto`)

`stage.lean.bench.probe_hardware()` inspects the already-open OpenGL context (no second window is created or flashed), runs a short offscreen full-screen shader micro-benchmark (default <= 0.35 s, hard ceiling 3.0 s, releasing every temporary GL object before returning) plus a small numpy CPU micro-benchmark, and reads system RAM and CPU speed/throttling.

Auto-selection enables Lean Mode only when:
1. Software OpenGL is detected (Mesa `llvmpipe`, `softpipe`, `SwiftShader`, `Microsoft Basic Render Driver`, `GDI Generic`, `lavapipe`) -> `venue11` (tier `software-gl`).
2. No usable OpenGL 3.3 GPU is available -> `venue11` (tier `no-gpu`).
3. Low system RAM (<= 4608 MB) or a known low-power integrated GPU (e.g. Intel HD Graphics 4200) or very low startup GPU micro-bench score (< 0.22) -> `venue11`.
4. Moderate integrated GPU with slow bench score (< 0.35) or <= 6 GB RAM -> `lean-generic`.
5. Otherwise -> `off` (tier `standard`), leaving existing shows and behaviour completely unchanged.

---

## 2. Budgets, Mesh Decimation, and Memory Watchdog

Implemented in `stage/lean/budgets.py`, with small opt-in hooks in `stage/meshes.py` and `stage/safety.py`.

- **Resolution and render scale**: `scaled_size()` computes even internal buffer dimensions; `Compositor` renders working buffers at the scaled size and lets its existing `final` shader draw to the full viewport.
- **Hard FPS cap**: `FramePacer` and `stage/app.py`'s `_loop` pace frames to `1 / fps_cap` even when vsync is on (e.g. 60 Hz display capped to 30 or 24 fps). `stage.safety.Health` scales its watchdog p95 frame-time threshold (`p95_limit_for_fps`) so 30 fps Lean Mode does not trigger false 60 fps stutter alerts.
- **Texture cache cap**: `stage/app.py` clamps `--vram` to `profile.vram_budget_mb` (`224 MB` in `venue11`). Note that Loopkit's Hap encoder requires dimensions divisible by 4 (e.g. `856x480` or `852x480` for 480p Hap loops, whereas the display window is `854x480`).
- **3D `.glb` triangle & texture budgets**:
  - `load_glb(src, max_triangles=..., decimate=...)` in `stage/meshes.py` stays 100% unchanged when `max_triangles=None`.
  - When `decimate=True`, `decimate_mesh()` reduces over-budget meshes deterministically via pure-numpy 3D vertex clustering (no `trimesh` or `scipy` dependency required), recomputing unit face normals and preserving vertex colors, UVs, and emissive glows.
  - When `decimate=False`, `ModelBudgetError` (subclass of `ModelError`) refuses the model immediately with its triangle count, budget, and a pointer to use a pre-baked video loop.
  - `check_texture_budget()` / `clamp_texture_size()` enforce the `1024 px` texture dimension ceiling.
- **Process memory watchdog**: `MemoryWatchdog` samples process RSS via `psutil` (with a Windows `psapi.GetProcessMemoryInfo` ctypes fallback), publishes `{rss_mb, budget_mb, ratio, state: "ok"|"warn"|"over", warnings, detail}` into `health["memory"]` and `live["lean"]["memory"]`, and logs bounded `[stage]` warnings when crossing 85% or 100% of the 1200 MB budget.
- **Privacy & unused subsystems**: `subsystem_policy()` disables MIDI, local LLM/assistant, senses (voice/lyrics/room/pose), recording, extra outputs, and background 3D corridor search by default in Lean Mode. Saved microphone selections (`kind == "input"`) are sanitized to `none` at startup and refused at runtime; webcam probing (`cameras=True`) is forced off and `live:camera:*` slots are rejected. The one exception is a mapping scan after the person allowed the camera for it (`stage/lean/cammap.py`, [LEAN_MAPPING.md](LEAN_MAPPING.md)).
- **Output safety**: The output flash limiter (`stage/render/flashlimit.py` and `Compositor.set_flash_limit`) is untouched and keeps its floating-point measurement targets even when working targets fall back to `RGBA8`.

---

## 3. Capability Gate and Feature Degradation

Implemented in `stage/lean/gate.py` without any regex text classification (uses exact sets, numeric budgets, and delimiter-split token/tag overlap).

- **Cost classes**: `live-ok`, `baked-only`, `unavailable`.
- **Feature states**: `ON`, `DEGRADED`, `OFF`.
- **Measured costs**: `CapabilityGate(profile, measured_ms=...)` accepts measured per-effect/per-generator frame times (ms) and demotes any item exceeding the profile's single-pass budget (`5.5 ms` in `venue11`, `7.5 ms` in `lean-generic`) to `baked-only` with the measured timing in its one-line reason.
- **Feature degradations in `venue11`**:
  - `sdf_morph` (`morph`, `soup`, `dive` transitions) -> `DEGRADED` (`degraded_to: "fade"` crossfade; enforced in `Compositor._finish_draw`).
  - `smoke_particles` -> `OFF` (`baked-only`, pointer to pre-baked particle/smoke Hap loop).
  - `liquid`, `smoke` (generators) and `ripples`, `apart` (effects) -> `DEGRADED` (`degraded_to: "flow-lean"`, live): small fields, a budget of 8 ms each (`FLOW_BUDGET_MS`) and the step-down order `LEAN_FLOW_ORDER`, see [FLOW_SCENES.md](FLOW_SCENES.md).
  - `relief_skins` -> `OFF` (`fly_torus` relief forced to `0.0` in `Compositor._effect`, single-pass flat skin).
  - `model_shading` -> `DEGRADED` (`single-pass`: skips multi-pass aura shells and bloom in `Models.draw`).
  - `post_fx` -> `DEGRADED` (`cheap-only`: multi-pass/feedback effects such as `glow`, `blur`, `blur_dir`, `blur_radial`, `fly_torus`, `trails`, `infinite_zoom`, `kaleido_polar` are `baked-only` and skipped in `Compositor._effect`; cheap single-pass color/key effects remain `live-ok`).
  - Heavy procedural 3D scenes (`ascend_portal`, `glass_torus`, `hilbert_torus`, `twirl_tunnel`, `sacred_lotus`, `hyper_cube`, `plasma_nebula`, `fractal_temple`) -> `baked-only` with a one-line reason and a pointer to a matching baked clip in the library (tag `baked` or `lean`) when present, else a default baked-loop hint.
  - `depth` selections -> `unavailable` / `OFF` (degrades to `all`, saving depth-map VRAM).
  - `flash_limit` -> `ON` (`live-ok`, untouched).
- **Exposure**:
  - Panel live packet: `GET /api/live` -> `lean` (compact summary < 3.5 KB).
  - Panel metadata: `GET /api/meta` -> `lean` and (when active) `lean_runnable`.
  - Full capability catalog: `GET /api/lean` -> `{summary, features, items, runnable, gl_audit?}`.
  - Library and model lists: `GET /api/library` and `GET /api/models` annotate each item with `lean` when Lean Mode is active.
  - MCP `stage_state` (both `text` and `json`), MCP `stage_library_search`, and `stage.assistant.summarise()` expose the active tier, `ON` / `DEGRADED` / `OFF` states, runnable vs baked-only items, and baked alternatives.

---

## 4. OpenGL 4.3 Audit and Cheap Fallbacks

Implemented in `stage/lean/gl_audit.py` and wired into `stage/render/compositor.py` and `stage/render/models.py`.

Stage's entire GL codebase (`stage/render/`, `stage/decode/`, `stage/mapping/`, `stage/sources/`, `stage/overlay.py`) was audited against OpenGL 4.3 (Intel HD Graphics 4200 on Windows 10) and Mesa `llvmpipe`:

| GL Feature | Stage Requirement | Exceeds GL 4.3? | Fallback / Status | Target Verification |
|---|---|---|---|---|
| Shaders (`#version 330`) | OpenGL 3.3 Core | No | None needed (all Stage shaders use `#version 330`) | UNTESTED ON THE TARGET |
| Compute shaders | None | No | Unused by Stage | Verified statically |
| MSAA FBOs | None (`samples=0`) | No | Unused; kept `0` in Lean Mode | Verified statically |
| `GL_EXT_texture_filter_anisotropic` | Core in **GL 4.6** (extension on 4.3) | **Core > 4.3** | Real fallback added: extension-gated & exception-guarded in `compositor.py`; skipped in Lean (`filter_minified=False`) | UNTESTED ON THE TARGET |
| Float working FBOs (`RGBA16F` `f2`) | OpenGL 3.0+ | No | Real fallback added: Lean uses `RGBA8` (`f1`) for working targets (50% less VRAM/bandwidth); flash limiter keeps `f4`/`f2` | UNTESTED ON THE TARGET |
| `GL_EXT_texture_compression_s3tc` | Extension (Hap DXT1/DXT5) | Extension | Checked by `ClipCache` and `audit_gl_context`; reports missing S3TC cleanly (generators & 3D models still run) | UNTESTED ON THE TARGET |
| `glTexStorage3D` / `GL_ARB_texture_storage` | OpenGL 4.2 | No | Existing fallback to `glCompressedTexImage3D` (`cache.py`) and `glTexImage2D/3D` (`glutil.py`) | UNTESTED ON THE TARGET |
| `glTextureView` / `glCopyImageSubData` | OpenGL 4.3 | No | Existing fallback to FBO + `glCopyTexSubImage3D` (`glutil.py`); live sources off in `venue11` | UNTESTED ON THE TARGET |
| `GL_TIME_ELAPSED` timer queries | OpenGL 3.3 | No | Real fallback added: `_NoopTimer` in Lean Mode and software GL | UNTESTED ON THE TARGET |
| `glFenceSync` / `glClientWaitSync` | OpenGL 3.2 | No | Used by `Readback` (monitor readbacks disabled in Lean; flash limiter readback kept) | UNTESTED ON THE TARGET |
| MRT (2 attachments) & instancing | OpenGL 3.0 / 3.1 | No | Single-pass 3D skips aura/bloom; motion instance count capped in Lean | UNTESTED ON THE TARGET |
| `GL_MAX_ARRAY_TEXTURE_LAYERS` / `GL_MAX_TEXTURE_SIZE` | >= 256 layers (3.3), >= 2048 (4.3) | No | Checked by `audit_gl_context`; 480p 8-beat 30 fps loop = 120 frames | UNTESTED ON THE TARGET |

---

## 5. Windows 10 and Windows 11 CPU Speed / Throttling

Implemented in `stage/lean/bench.py` (`windows_version_info`, `classify_windows_version`, `summarize_processor_power`, `cpu_speed_info`, `system_memory_mb`).

Note: `stage/cpu_speed.py`, `gpu_wait`, and prior hardware-tier detection files were not present on this branch (`lean-core`), so this probe was built cleanly in `stage/lean/bench.py` rather than duplicating anything.

- **OS version detection**: Uses `ntdll.RtlGetVersion` via `ctypes` (accurate on both Windows 10 builds 10240–21999 and Windows 11 builds 22000+, without being misled by manifest compatibility shims), with `sys.getwindowsversion()` fallback.
- **CPU speed & throttling**: Uses `powrprof.CallNtPowerInformation(ProcessorInformation=11)` (supported on both Windows 10 and Windows 11 without spawning PowerShell or WMI) to read per-core `MaxMhz`, `CurrentMhz`, and `MhzLimit` and flag thermal/power-plan throttling when `current_mhz / max_mhz < 0.70` or `mhz_limit / max_mhz < 0.75`.
- **Fallbacks**: Falls back to `psutil.cpu_freq()`, then Windows registry `HARDWARE\DESCRIPTION\System\CentralProcessor\0\~MHz`, then core-count-only info. Never raises.
- Windows 10 real-hardware throttling behaviour on the Core i5-4310Y is **UNTESTED ON THE TARGET** (parser and classification logic are tested with synthetic Windows 10 build 10240/19045 and Windows 11 build 26100 payloads).

---

## 6. Verification

All new Lean Mode tests run without a GPU (using fake GL contexts and localhost HTTP/in-memory harnesses):

- `tests/stage/test_stage_lean_profile.py` (15 tests): presets, `settings.json` persistence, auto selection (`off`, `venue11`, `lean-generic`, `software-gl`, `no-gpu`), fake-GL startup micro-bench & resource cleanup, Windows 10 & Windows 11 CPU speed/throttling parsing.
- `tests/stage/test_stage_lean_budgets.py` (8 tests): render scale, texture cap, frame pacer, pure-numpy mesh decimation & refusal (`ModelBudgetError`), `MemoryWatchdog` warning/cooldown/recovery, `Health` integration, subsystem policy.
- `tests/stage/test_stage_lean_gate.py` (6 tests): cost classification of every effect, generator, transition, blend, selection, motion, clip, model, and source; `ON`/`DEGRADED`/`OFF` states; measured-cost demotion; baked alternative linking; compact packet & agent summary.
- `tests/stage/test_stage_lean_gl_audit.py` (6 tests): OpenGL 4.3 & software-GL audit, fake-GL `Compositor` `f1` targets / render scale / layer cap / blocked effects / `morph`->`fade` degradation / preview & monitor disable / flash-limiter preservation, `Models` single-pass & triangle budget.
- `tests/stage/test_stage_lean_integration.py` (4 tests): CLI flags, `app.run()` enforcement (no preview, no MIDI/assistant/senses/recorder/extras, VRAM cap, microphone & webcam strictly blocked, flash limiter preserved), `GET /api/live`, `GET /api/meta`, `GET /api/lean`, `GET /api/library`, `assistant.summarise()`, MCP `stage_state` and `stage_library_search`.
