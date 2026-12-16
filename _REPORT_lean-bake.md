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
     window, preview off, `flash_limit=True` kept intact) and encodes via `loopkit.encode.LoopWriter` (no second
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
