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
   - `windows_version_info()` via `ntdll.RtlGetVersion` (accurate on Windows 10 builds 10240â€“21999 and Windows 11 builds 22000+).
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
- `stage/settings.py` â€” added `lean` setting validator in `CLEAN`.
- `stage/meshes.py` â€” added optional `max_triangles=None, decimate=False` parameters to `load_glb`.
- `stage/safety.py` â€” added optional `p95_limit_ms=None, memory_watchdog=None` parameters to `Health`.
- `stage/render/models.py` â€” added optional `max_triangles`, `decimate_models`, `single_pass`, `draw_triangles`, `corridor_enabled` parameters to `Models` and `max_triangles` to `fly_plan`.
- `stage/render/compositor.py` â€” added optional `lean=None` parameter, `_NoopTimer`, `f1` working target dtype, `render_scale`, guarded anisotropy, and Lean gate enforcement while keeping `flash_limit` untouched.
- `stage/app.py` â€” added `--lean`, `--lean-preset`, `--fps-cap` flags, `_resolve_lean`, subsystem/preview/VRAM/FPS-cap/microphone enforcement, and Lean wiring.
- `stage/engine.py` â€” added `attach_lean`, `lean_active`, `lean_packet`, `lean_catalog`, `lean` in `live()` and `settings`, and webcam blocking in `list_sources` / `slot_from_source`.
- `stage/server.py` â€” added `GET /api/lean` and Lean annotations on `/api/meta`, `/api/library`, `/api/models`.
- `stage/mcp_server.py` â€” exposed Lean tier/features/blocked items in `stage_state` and `stage_library_search`.
- `stage/assistant.py` â€” added compact `LEAN` block to `summarise()` when Lean Mode is active.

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

---

# Lean Phone Stream Report (`lean-phone`)

## What Was Built

1. **Pure-Python QR Code Encoder & Pairing Module (`stage/pairing.py`)**
   - Zero-dependency ISO/IEC 18004 QR code encoder (Byte mode, Versions 1â€“10, Error Correction Level L, GF(256) Reed-Solomon, multi-block interleaving, BCH(15,5) format info, BCH(18,6) version info, and all 8 ISO mask penalty evaluations).
   - Terminal QR renderer (`render_ascii`, `terminal_qr`) using Unicode half-blocks (`â–ˆ`/`â–€`/`â–„`/` `) on UTF-8 terminals with pure-ASCII (`##`) fallback for legacy consoles.
   - Projector overlay RGBA renderer (`qr_image`) with pure-Python RGBA output and optional Pillow caption bar (`overlay_label`, never displaying the raw token).
   - LAN IPv4 selection (`pick_lan_address`) preferring the active default route and RFC 1918 subnets (`192.168.x.x`, `10.x.x.x`, `172.16-31.x.x`) while excluding loopback/APIPA.
   - Log token redaction helper (`redact_token`) and thread-safe `PairingState`.

2. **LAN URL, Token Rotation, and Pairing API (`stage/server.py`)**
   - Fixed `StageServer.url` when bound to `0.0.0.0` (LAN) so printed and QR links use the machine's LAN IPv4 address (`lan_host` / `display_host`) rather than `127.0.0.1`, while preserving `local_url` for local browser launch and `phone_url` (`/?phone=1&k=...`) for QR scanning.
   - Loopback (`127.0.0.1`) remains the default; LAN binding only happens when explicitly requested and prints the two-line unencrypted-HTTP security warning.
   - Updated `GET /?k=...` redirect to strip `k` from the address bar while preserving safe query parameters (such as `?phone=1`).
   - Added thread-safe `rotate_token()` (rotates both API `token` and `HttpOnly` cookie `page_token`, invalidating all old sessions immediately) and authenticated `X-Token` routes:
     - `GET /api/pairing` (never includes the token)
     - `POST /api/pairing/overlay` (`{"on": bool}` or `{"toggle": true}`)
     - `POST /api/pairing/rotate` (returns the new token and sets the new cookie for the caller)
   - Verified via `caplog` that tokens are never written to Python logs across normal requests, auth failures, 500 errors, and rotation.

3. **Headless CLI Flags & Projector QR Overlay (`stage/app.py`, `entheoloom/cli.py`)**
   - Added `--headless` (implies `--host 0.0.0.0` unless `--host` is given, `--no-browser`, `--no-midi`, and fullscreen on the external projector or sole display via `pick_headless_monitor`), `--qr-overlay` (start with QR overlay on the projector), and `--no-qr` (suppress terminal QR).
   - Added `GlfwPipeline.draw_qr` (drawn after recorder capture and preview so the QR/token is never recorded or exposed on `/monitor/output.jpg`) and `Q` key toggle in `GlfwWindow`.
   - Prints the LAN control link, phone link, and terminal QR banner on LAN startup and on token rotation.
   - Verified with a fake backend that abrupt client socket disconnects mid-request do not interrupt rendering and subsequent phone reconnects succeed.

4. **Mobile-First Phone Control Surface (`stage/panel/phone_logic.js`, `stage/panel/fly.js`, `stage/panel/phone.css`, `stage/panel/phone.js`)**
   - Auto-selected on small touch screens (`<= 768 px` with coarse pointer or `<= 640 px` with touch) or `?phone=1`; switchable to desktop (`?phone=0`) and back via Desktop **Setup -> Phone & Pairing**.
   - Essentials up front with large touch targets (`>= 48 px`, panic/GO `>= 56-64 px`):
     - Sticky **Stale / Reconnecting** banner with exponential backoff countdown, **Retry now**, and **Reload** on `403`.
     - Top status bar (connection dot, BPM, FPS/p95, live clips) + defensive **Lean** status badge reading `live.lean` or `live.stage_state.lean` (renders nothing when absent).
     - **BLACKOUT / RESTORE** and **FREEZE / UNFREEZE** (explicit `on`/`off`), touch **Master** fader.
     - **GO / NOW / CANCEL**, Deck selector, **Scene (Column)** grid with `Tap: Cue` / `Tap: Launch` toggle, color-tinted **Clip** chips per layer (zero thumbnails), per-layer **Stop**, and **Transitions** selectors.
   - Collapsed `<details>` sections:
     - **Fly-through (Move / Look):** reuses `stage/panel/fly.js` (2D Move and Look touch pads, double-tap to center, Fly toggle, Center, Speed, Roll).
     - **Theme & Show:** Full Show (`showpilot`) controls + optional Assistant theme prompt + saved show loader.
     - **Tempo & Sound:** TAP, RESYNC, 1/2, 2x, BPM, compact meter.
     - **Status, Telemetry & Pairing:** health/Lean details, configurable telemetry rate (`2 / 4 / 8 / 15 Hz`, lowered to `>= 2000 ms` when hidden), manual on-demand output snapshot, Projector QR toggle, and Rotate token.
   - Low-overhead hooks (`stage/panel/monitors.js`, `stage/panel/thumbs.js`, `stage/panel/state.js`, `stage/panel/api.js`): phone mode disables continuous `/monitor/*.jpg` polling and `/thumb/*` fetches by default, throttles telemetry, and safely retries only idempotent state-setting commands (`set`, `blackout on|off`, `freeze on|off`, `showpilot`, `settings`, etc.) while never replaying timing-sensitive commands (`go`, `tap`, `launch_cell`) or toggles.

5. **Documentation (`docs/LEAN_PHONE.md`)**
   - Covers one-command headless launch, pairing & token security, phone hotspot venue setup, phone UI controls, and an explicit verification table marking target hardware items as **UNTESTED ON THE TARGET**.

---

## Test Counts

- **New tests (37 passed, 0 failed, 0 skipped):**
  - `tests/stage/test_stage_phone_pairing.py`: **13 passed** (includes an independent ISO/IEC 18004 QR decoder verifying GF(256) RS syndromes and BCH format/version codes across Versions 1â€“10)
  - `tests/stage/test_stage_phone_server.py`: **8 passed**
  - `tests/stage/test_stage_phone_headless.py`: **6 passed**
  - `tests/stage/test_stage_phone_logic.py`: **6 passed** (pure Node ES module unit tests)
  - `tests/stage/test_stage_phone_ui.py`: **4 passed** (static security checks, HTTP serving, Node `--check` ES syntax verification)
- **Closely related existing tests (171 passed, 1 skipped, 0 failed):**
  - `tests/stage/test_stage_server.py`: **154 passed, 1 skipped**
  - `tests/stage/test_stage_app.py` (pure non-GL subset): **11 passed**
  - `tests/stage/test_stage_panel_static.py` (static contract subset): **6 passed**
- No `*_gl.py` tests or full suite runs were executed.

---

## Files Touched

### New Files
- `stage/pairing.py`
- `stage/panel/phone_logic.js`
- `stage/panel/fly.js`
- `stage/panel/phone.css`
- `stage/panel/phone.js`
- `docs/LEAN_PHONE.md`
- `tests/stage/test_stage_phone_pairing.py`
- `tests/stage/test_stage_phone_server.py`
- `tests/stage/test_stage_phone_headless.py`
- `tests/stage/test_stage_phone_logic.py`
- `tests/stage/test_stage_phone_ui.py`

### Modified Files
- `stage/server.py` (LAN `url`/`lan_host`/`phone_url`/`local_url`, `?phone=1` redirect preservation, thread-safe `rotate_token`, `/api/pairing*` routes)
- `stage/app.py` (`--headless`, `--qr-overlay`, `--no-qr`, `pick_headless_monitor`, `format_pairing_banner`, `GlfwPipeline.draw_qr`, `Q` key toggle)
- `entheoloom/cli.py` (minimal edit: record `0.0.0.0` in run note when `--headless` is passed, document new flags in `play` help)
- `stage/panel/index.html` (minimal edit: link `/static/phone.css`, add `#phone-root` container)
- `stage/panel/main.js` (minimal edit: initialize `initPhone` before monitors/polling)
- `stage/panel/api.js` (minimal edit: `setToken` for in-place token rotation, `isSafeToRetry` integration)
- `stage/panel/state.js` (minimal edit: `setTelemetryConfig`, `retryNow`, configurable/hidden-throttled poll delay, stale connection state)
- `stage/panel/monitors.js` (minimal edit: `setMonitorsEnabled` so phone mode skips background JPEG polling)
- `stage/panel/thumbs.js` (minimal edit: `setThumbsEnabled` so phone mode skips background thumbnail fetches)

No edits were made to `stage/engine.py`, `stage/settings.py`, `stage/render/*`, or safety limiter logic.

---

## What Is Missing, Noted, or Uncertain

1. **`stage/panel/fly.js` did not exist on this branch:** The brief noted `(stage/panel/fly.js exists: reuse)`, but the `lean-phone` branch only contained the backend 3D fly-through engine/shaders (`stage/effects.py`, `stage/render/models.py`, `stage/meshes.py`). I created a clean, modular `stage/panel/fly.js` targeting those exact `clip/<d>/<l>/<c>/gen/{fly,lane_x,lane_y,look_x,look_y,fly_speed,roll}` paths and reused it from `phone.js`. If another branch also adds `fly.js`, reconcile the import/exports during merge.
2. **Defensive `lean` state schema:** Because another engineer is adding the `lean` key to `stage_state` / live packet, `formatLeanState()` reads both `live.lean` and `live.stage_state.lean` defensively across common field names (`enabled`/`active`/`on`, `preset`, `resolution`/`size`, `target_fps`/`fps_cap`, `vram_budget_mb`/`cache_mb`, `memory_mb`/`rss_mb`, `software_gl`/`llvmpipe`, `gpu_wait_ms`, `warnings`/`notes`), and renders nothing if absent. Once the final `lean` schema lands, double-check field names match.
3. **Browser UI click-through & Target Hardware (`UNTESTED ON THE TARGET`):**
   - Phone layout logic, ES syntax, static security rules, and HTTP serving are tested via pytest + Node, without launching a real browser or GPU window.
   - Real Dell Venue 11 Pro 7130 hardware (Windows 10 Pro, Intel HD 4200, Mini-HDMI fullscreen projector output, QR overlay rendering in GL), real iOS/Android camera QR scanning of terminal/projector output, real phone hotspot / Windows Firewall behavior, and mobile touch ergonomics are all **UNTESTED ON THE TARGET**.

---

# Lean Bake + Lean Pack Stream Report (`lean-bake`)

## Summary of What Was Built

1. **Pure-NumPy `.glb` Decimation Helper (`stage/bake/decimate.py`)**
   - `decimate_mesh(mesh, max_triangles=50_000)` reduces in-memory `stage.meshes.Mesh` objects using isotropic 3D
     vertex clustering (binary search over grid resolution) with NumPy only, preserving `TEXCOORD_0` skin UVs,
     normals, vertex colours, and emissive glows.
   - `decimate_glb(...)` / `decimate_glb_file(...)` decimates `.glb` files per material group to the triangle budget
     and downscales embedded PNG/JPEG/WebP textures above `max_texture_px=1024` using Pillow (already in
     `requirements.txt`; zero new dependencies). Outputs round-trip cleanly through `stage.meshes.load_glb`.
   - Ready for use both by Lean Pack and by Lean Mode at model load time.

2. **Bake Recipes, Presets, Variants, and Compositor Plans (`stage/bake/recipe.py`)**
   - Named presets `venue11` (`854x480`, `30 fps`) and `hd720` (`1280x720`, `30 fps`), with codec auto-selection
     (`hap` / `hap_alpha` preferred for cheap decode, `h264_intra` fallback) and codec dimension alignment (`852x480`
     for HAP's multiple-of-4 constraint; `854x480` for `h264_intra`).
   - Four recipe kinds: `model` (3D model + skin + periodic camera moves: `orbit`, `hero_tilt`, `low_sweep`,
     `wobble_spin`, `top_down`), `fly` (3D fly-through world + skin + periodic flight moves: `cruise`, `banked`,
     `weave`, `barrel_roll`), `morph` (A-to-B morph pair using Stage's `morph` transition reveal, `roundtrip` or `ab`),
     and `chapter` (themed-show JSON or Stage show JSON chapters).
   - Variant expansion helpers (`expand_model_variants`, `expand_fly_variants`, `expand_morph_pairs`) and
     deterministic `recipe_key()` SHA-256 hashing.
   - Pure-Python `build_plans()` generating exact `stage.render.Compositor` plan dicts.

3. **Baked Library Entries & Credits Sidecars (`stage/bake/library_entry.py`)**
   - Writes standard `loopkit` `psyloop` v1 sidecars (`<slug>.loop.json`), 320 px JPEG thumbnails (`<slug>.jpg`,
     reusing a live thumbnail if provided), dominant palettes, and separate `<slug>.credits.json` sidecars (credits
     are never burned into video pixels).
   - Records `BAKED` badge, title, tags (including `"baked"`), `bake_version`, `source_recipe`, `source_live_id`,
     licence flags, and credits in `provenance.extra` and `provenance.source_name`.
   - Verified with `loopkit.library.scan` (0 errors, 0 warnings), `stage.library.Library` (searchable by title and
     `"baked"` tag), and `stage.showpilot.ShowPilot` (scheduled as an ordinary clip).

4. **Offline Bake Runner & Restart-Safe Queue (`stage/bake/runner.py`, `stage/bake/queue.py`)**
   - `StageCompositorRenderer` drives Stage's existing `stage.render.Compositor` on a standalone OpenGL context (no
     window, preview off, flash limiter opt-in via `--flash-limit`, off by default) and encodes via `loopkit.encode.LoopWriter` (no second
     renderer invented).
   - `BakeQueue` persists per-item progress atomically to `<library>/.stage/bake_queue.json`, resets interrupted
     `"running"` items on restart, skips finished items via both queue state and library sidecar `recipe_key` lookup,
     and enforces a configurable library size budget (default 4 GB) with clear `BudgetExceededError` refusal before
     rendering and post-write rollback.

5. **Lean Pack Bundler & Verifier (`stage/bake/pack.py`)**
   - Bundles chosen baked clips, skins, decimated `.glb` models, credits sidecars, and show/theme files (including
     automatic dependency resolution from show/theme JSON) into a portable target folder with `manifest.json`,
     SHA-256 checksums, `CREDITS.json`, and `CREDITS.txt`.
   - Enforces pack size budget (staging directory rolled back cleanly on `PackBudgetError`).
   - Explicitly flags non-commercial and non-CC0 assets in `manifest.json` and travels their credits sidecars with
     them.
   - Excludes all files marked private (via `"private"` tag, SQLite user tag `"private"`, sidecar fields, `.private`
     marker files, `privacy.json` / `.private.json`, show/theme `"private": true`, model meta/credits `"private": true`,
     or explicit `private_ids`) from both the output folder and `manifest.json`.
   - `verify_pack()` validates path safety, sizes, SHA-256 digests, and budget compliance.

6. **CLI & Engine Hooks (`stage/bake/cli.py`, `stage/bake/__main__.py`, `stage/engine.py`, `entheoloom/cli.py`)**
   - Subcommands `model`, `fly`, `morph`, `chapter`, `status`, `decimate`, `pack`, `verify-pack` via
     `python -m stage.bake`, `entheoloom bake`, and `entheoloom lean-pack`.
   - Engine hook (`{"cmd": "bake", "op": ...}` validated by `stage.bake.validate_cmd`, `engine.bake_command`,
     `engine.bake_state`, compact `bake` status in `engine.live()`).

---

## Test Counts

All tests ran without a GPU (no `*_gl.py` tests run, no full suite run):

- **New bake tests (`tests/stage/test_stage_bake_*.py`): 30 passed**
  - `tests/stage/test_stage_bake_decimate.py`: 6 passed
  - `tests/stage/test_stage_bake_recipe.py`: 8 passed
  - `tests/stage/test_stage_bake_library_entry.py`: 3 passed
  - `tests/stage/test_stage_bake_queue.py`: 6 passed
  - `tests/stage/test_stage_bake_pack.py`: 4 passed
  - `tests/stage/test_stage_bake_cli_engine.py`: 3 passed
- **Closely related existing test suites verified (no regressions):**
  - `tests/stage/test_stage_meshes.py`: 73 passed (run alongside `test_stage_bake_decimate.py`: 79 passed total)
  - `tests/stage/test_stage_library.py` + `tests/stage/test_stage_showpilot.py`: 320 passed, 1 skipped (run alongside `test_stage_bake_library_entry.py`: 323 passed, 1 skipped total)
  - `tests/stage/test_stage_engine.py` + `tests/entheoloom/test_cli.py`: 248 passed (run alongside all 30 bake tests: 278 passed total)

---

## Files Touched

### New files (owned package, tests, docs, report)
- `stage/bake/__init__.py`
- `stage/bake/__main__.py`
- `stage/bake/decimate.py`
- `stage/bake/recipe.py`
- `stage/bake/library_entry.py`
- `stage/bake/runner.py`
- `stage/bake/queue.py`
- `stage/bake/pack.py`
- `stage/bake/cli.py`
- `tests/stage/test_stage_bake_decimate.py`
- `tests/stage/test_stage_bake_recipe.py`
- `tests/stage/test_stage_bake_library_entry.py`
- `tests/stage/test_stage_bake_queue.py`
- `tests/stage/test_stage_bake_pack.py`
- `tests/stage/test_stage_bake_cli_engine.py`
- `docs/LEAN_BAKE.md`
- `REPORT.md`

### Minimal edits outside `stage/bake/`
- `stage/engine.py` (+26/-3 lines): added `"bake"` to `PILOT_NOT_OPERATOR` and `_ENGINE_CMDS`, added optional
  `bake_command` / `bake_state` callbacks, `_cmd_bake`, and `_bake_live` following the existing `rec` pattern.
- `entheoloom/cli.py` (+22/-0 lines): registered `bake` and `lean-pack` commands in `COMMANDS`.

---

## What Is Missing, Uncertain, or Untested

- **NOT RUN ON GPU:** `StageCompositorRenderer` (creating a standalone `moderngl` context, warming `ClipCache` /
  `Models`, and rendering live frames through `stage.render.Compositor` into real `ffmpeg` HAP / H.264 output) was
  verified structurally with fake `Compositor` / `fbo` / `Popen` objects only. Real GPU rendering and visual seam
  inspection require a human-run bake step on a machine with OpenGL 3.3+ and HAP-enabled `ffmpeg`.
- **UNTESTED ON THE TARGET:** Actual HAP / H.264 decode performance, memory footprint (<1.2 GB), and 30 fps playback
  of baked clips and decimated `.glb` models on the Dell Venue 11 Pro 7130 (i5-4310Y, Intel HD Graphics 4200, 4 GB RAM)
  have not been measured.
- **UI panel badge / background worker wiring:** The `stage.bake` engine hook (`engine.bake_command`, `engine.bake_state`,
  `live()["bake"]`) and `library_entry.baked_metadata()` (`badge: "BAKED"`) are in place for the Lean Mode app/panel
  streams to attach a background queue runner and render the `BAKED` badge in the web panel without modifying
  `stage/panel/` or `stage/app.py` from this stream.
- **Note on `854x480` HAP alignment:** `loopkit.encode` and `loopkit.sidecar` enforce width and height divisible by 4
  for HAP codecs (`854 % 4 == 2`), so `align_size` aligns `854x480` down to `852x480` for HAP and keeps `854x480` for
  `h264_intra`.
- **Decimation quality on extreme meshes:** Isotropic 3D vertex clustering is fast and pure-NumPy, and preserves UV
  charts on our synthetic bumpy grid and UV-seamed sphere tests, but very thin/anisotropic production meshes with
  complex UV atlases have not been visually inspected after decimation (**UNTESTED ON REAL ASSETS**).

