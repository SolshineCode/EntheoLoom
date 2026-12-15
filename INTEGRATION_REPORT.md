# Lean Mode Integration Report (`lean-mode`)

## 1. Branches Merged

Merged into `lean-mode` (branched from `main` at `2af38d5`) in the required order using `--no-ff`:

1. **`lean-core`** (`dde86c4 Merge lean-core into lean-mode`):
   - Profiles & presets (`off`, `venue11`, `lean-generic`), startup hardware probe & Win10/11 CPU speed/throttling (`stage/lean/profile.py`, `stage/lean/bench.py`).
   - Resource budgets, mesh decimation/refusal, frame pacer, `MemoryWatchdog` (`stage/lean/budgets.py`).
   - `CapabilityGate` (`live-ok` / `baked-only` / `unavailable`, `ON` / `DEGRADED` / `OFF`) and OpenGL 4.3 audit + fallbacks (`stage/lean/gate.py`, `stage/lean/gl_audit.py`, `stage/render/compositor.py`, `stage/render/models.py`).
   - Hooks in `stage/app.py`, `stage/engine.py`, `stage/server.py`, `stage/mcp_server.py`, `stage/assistant.py`, `stage/meshes.py`, `stage/safety.py`, `stage/settings.py`, and `docs/LEAN_CORE.md`.
2. **`lean-phone`** (`b3814a4 Merge lean-phone into lean-mode`):
   - Pure-Python ISO/IEC 18004 QR encoder & pairing (`stage/pairing.py`).
   - Headless CLI flags (`--headless`, `--qr-overlay`, `--no-qr`), LAN URL & token rotation (`/api/pairing*`), projector QR overlay (`stage/app.py`, `stage/server.py`, `entheoloom/cli.py`).
   - Mobile-first phone panel (`stage/panel/phone_logic.js`, `stage/panel/fly.js`, `stage/panel/phone.css`, `stage/panel/phone.js`) and low-overhead telemetry hooks, plus `docs/LEAN_PHONE.md`.
3. **`lean-bake`** (`88b3842 Merge lean-bake into lean-mode`):
   - Offline scene baking (`model`, `fly`, `morph`, `chapter`), `StageCompositorRenderer`, restart-safe budgeted `BakeQueue`, credits sidecars, `.glb` decimation, and checksummed Lean Pack bundler (`stage/bake/*`).
   - Engine `bake` hook (`stage/engine.py`), `entheoloom bake` / `entheoloom lean-pack` (`entheoloom/cli.py`), and `docs/LEAN_BAKE.md`.

---

## 2. Merge Conflicts Resolved

All conflicts were resolved preserving both sides' intent and verified to import cleanly before committing:

- **`stage/app.py`** (`lean-core` vs `lean-phone`): Kept both `args.vram_given` (for Lean VRAM cap enforcement) and `host_given` + `--headless` default wiring (`--host 0.0.0.0`, `--no-browser`, `--no-midi`).
- **`stage/server.py`** (`lean-core` vs `lean-phone`): Kept both `**self._pairing_routes()` (`/api/pairing*`) and `"/api/lean": ("GET", self.r_lean)` in `StageServer.routes()`.
- **`REPORT.md`** (`lean-core` vs `lean-phone` vs `lean-bake`): Retained all three stream reports in sequence separated by horizontal rules.
- `stage/engine.py` and `entheoloom/cli.py` auto-merged cleanly on `lean-bake`.

---

## 3. Seams Wired Across the Three Streams

1. **Phone panel <-> `stage_state` / `live.lean` & Capability Gate (`stage/panel/phone_logic.js`, `stage/panel/phone.js`, `stage/panel/phone.css`):**
   - Updated `formatLeanState()` to read the canonical `stage.lean.gate.CapabilityGate.packet()` schema (`budgets.output_size`, `budgets.fps_cap`, `budgets.vram_budget_mb`, `budgets.process_memory_mb`, `memory.rss_mb`, `memory.budget_mb`, `memory.state`, `tier === 'software-gl'`, `features`, `degraded_transitions`, `blocked_effects`, `blocked_generators`) while staying backwards-compatible with flat/nested `stage_state.lean` fields.
   - Added `formatCapabilityGate()` to format `ON`, `DEGRADED`, `OFF`, degraded transitions, and baked-only effects/generators from either `live.lean` or `/api/lean`.
   - Wired `phone.js` to display the `lean` banner + capability gate summary when Lean Mode is active (hidden when Lean is OFF so standard behaviour is untouched), annotate degraded transitions in the phone transition selector (`Morph (fade in Lean)` etc.), and render the full **Capability Gate** readout inside **Status, Telemetry & Pairing** (enriched lazily via `GET /api/lean`).

2. **Unified decimation & core budgets (`stage/lean/budgets.py`, `stage/lean/gate.py`, `stage/bake/decimate.py`, `stage/bake/recipe.py`, `stage/bake/pack.py`, `stage/bake/queue.py`, `stage/bake/cli.py`):**
   - Consolidated the duplicate pure-NumPy mesh clustering / decimation implementations into a single canonical implementation in `stage/lean/budgets.py` (`decimate_arrays`, `decimate_mesh`, preserving UV seams, unit normals, vertex colors, and emissive glows).
   - Removed the duplicate clustering/decimation helpers from `stage/bake/decimate.py` (-162 lines) and delegated directly to `stage.lean.budgets` (`decimate_arrays`, `decimate_mesh`, `clamp_texture_size`, `DEFAULT_MAX_TRIANGLES`, `DEFAULT_MAX_TEXTURE_PX`).
   - Moved clip VRAM estimation (`estimate_clip_vram_mb`, `max_clip_vram_mb`, `profile_model_budgets`) into `stage/lean/budgets.py` so `stage/lean/gate.py`, `stage/bake/queue.py`, and `stage/bake/pack.py` share one source of truth.
   - Derived `stage/bake/recipe.py` `PRESETS["venue11"]` and `PRESETS["lean-generic"]` directly from `stage.lean.profile.PRESETS`.
   - Wired `stage/bake/pack.py` and `stage/bake/cli.py` so `--max-triangles` and `--max-texture` automatically default to the selected preset's core budgets (`50,000 / 1024` for `venue11`, `75,000 / 1024` for `lean-generic`).
   - Extended `BakeQueue` to accept an optional `LeanProfile` (`profile=...`, wired in `stage/bake/cli.py`) so over-budget recipes are refused both when exceeding the disk budget (`budget_bytes`) and when exceeding the Lean profile's single-clip decoded VRAM cap.

3. **CLI & `--help` coherence + cross-stream fixes (`stage/app.py`, `entheoloom/cli.py`, `stage/assistant.py`):**
   - Guarded `format_pairing_banner()` and browser URL selection in `stage/app.py` with `getattr(server, "host", "127.0.0.1")` / `getattr(server, "lan_host", None)` so minimal test server stubs work alongside LAN `StageServer`.
   - Added `--lean`, `--lean-preset`, and `--fps-cap` to `entheoloom help play`, and registered `pack` as an alias for `lean-pack` in `entheoloom/cli.py` so `--lean`, `--host`, `--no-browser`, `--headless`, `bake`, and `pack`/`lean-pack` all live together coherently.
   - Registered `"bake"` in `stage/assistant.py`'s `COMMANDS` allowlist table (`allow=False`, matching `"rec"`) to satisfy the engine-handler contract test (`test_every_command_handler_has_a_table_entry`).

4. **Cross-stream integration tests (`tests/stage/test_stage_lean_integration.py`):**
   - Kept all 4 existing tests from `lean-core` untouched and added 3 end-to-end GPU-free integration tests covering:
     - `HardwareProbe` -> `select_profile("auto")` (`venue11`) -> `CapabilityGate` in MCP `stage_state` -> `StageServer` phone routes (`/?phone=1&k=...`, `/?phone=1`, `/api/live`, `/api/lean`) -> Node ES module verification of `phone_logic.js` formatting both `live.lean`/`stage_state.lean` and `/api/lean` -> `BakeQueue` refusing over-budget recipes (both disk budget and `venue11` clip VRAM cap).
     - Shared single `decimate_mesh` identity and core preset budgets across `stage.lean`, `stage.bake.decimate`, `stage.bake.recipe`, and `stage.bake.pack`.
     - Combined CLI flags (`--lean`, `--lean-preset`, `--headless`, `--qr-overlay`), `--help` coherence across `stage.app`, `entheoloom`, and `stage.bake`, and Lean OFF preserving standard defaults.

5. **Documentation (add-only):**
   - Created `docs/LEAN_MODE.md`: unified human guide covering Dell Venue 11 Pro 7130 setup (including phone hotspot), commands, live/degraded/baked-only/unavailable matrix, honest measured-vs-untested table, and links to `docs/LEAN_CORE.md`, `docs/LEAN_PHONE.md`, and `docs/LEAN_BAKE.md`.
   - Added a concise **Lean Mode** section and `bake` / `lean-pack` command rows to `README.md` (add-only).
   - Added a **Lean Mode** pointer section at the end of `stage/DESIGN.md` (add-only).

---

## 4. Test Counts (GPU-Free, No `*_gl.py`, No Full Suite)

| Test Suite | Result |
|---|---|
| Lean, Phone & Bake suites (16 files: `test_stage_lean_*.py`, `test_stage_phone_*.py`, `test_stage_bake_*.py`, incl. 7 tests in `test_stage_lean_integration.py`) | **109 passed** (8.27 s) |
| `tests/entheoloom/test_cli.py` + `tests/stage/test_stage_meshes.py` + `tests/stage/test_stage_safety.py` | **197 passed** (6.68 s) |
| `tests/stage/test_stage_server.py` + `tests/stage/test_stage_engine.py` + `tests/stage/test_stage_mcp.py` + `tests/stage/test_stage_assistant.py` (after adding `"bake"` to `stage/assistant.py` `COMMANDS` and re-verifying `test_stage_assistant.py`: 277 passed) | **687 passed, 1 skipped** |
| `tests/stage/test_stage_panel_static.py` (non-browser static contract checks) | **5 passed** (2.92 s) |
| `tests/stage/test_stage_app.py` (pure non-GL helper subset) | **6 passed** (1.16 s) |
| **Total verified** | **1,004 passed, 1 skipped, 0 failed** |

---

## 5. Gaps & Items `UNTESTED ON THE TARGET`

- **Physical Dell Venue 11 Pro 7130 hardware (`UNTESTED ON THE TARGET`):** Intel HD Graphics 4200 OpenGL 4.3 driver quirks, real 480p Hap S3TC decode throughput, 30 fps frame pacing, `< 1.2 GB` RSS under 4 GB shared RAM, Core i5-4310Y thermal throttling on Windows 10, and Mini-HDMI fullscreen projector output have not been measured on real hardware.
- **Phone hotspot, Windows Firewall & mobile browsers (`UNTESTED ON THE TARGET`):** Real iOS/Android camera scanning of terminal and projector QR overlays, Windows 10 Private-network firewall prompts, Wi-Fi/hotspot packet drops, and real mobile touch ergonomics have not been field-tested.
- **Real GPU baking & decimation visual inspection (`NOT RUN ON GPU` / `UNTESTED ON REAL ASSETS`):** `StageCompositorRenderer` + `LoopWriter` HAP/H.264 baking was verified structurally with fake compositor/encoder doubles; production `.glb` decimation quality and baked loop seam inspection require a GPU workstation run.
- **Interactive background bake worker in `stage/app.py`:** `stage/engine.py` exposes `engine.bake_command`, `engine.bake_state`, and `live()["bake"]`, while offline baking currently runs via CLI (`entheoloom bake ...`). Wiring an in-app background bake worker thread to `engine.bake_command` remains optional follow-up work (intentionally omitted on Lean targets, which should bake offline on a workstation).
