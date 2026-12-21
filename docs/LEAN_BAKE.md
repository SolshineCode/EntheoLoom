# Offline Baking and Lean Pack (`stage.bake`)

Offline baking turns heavy live scenes (3D models with video skins, fly-through worlds, A-to-B morph pairs, and
themed-show chapters) into ordinary looping video clips sized for Lean targets such as the `venue11` preset
(`854x480` at `30 fps`). Lean Pack bundles chosen baked clips, decimated `.glb` models, skins, credits sidecars, and
show/theme files into a portable folder with a manifest and SHA-256 checksums.

> **Verification status:** All unit and integration tests in `tests/stage/test_stage_bake_*.py` run without a GPU
> using fake renderers and fake encoder processes. Real OpenGL rendering through `stage.render.Compositor`, real
> `ffmpeg` HAP/H.264 encoding, and playback on the Dell Venue 11 Pro 7130 (`venue11`) are **NOT RUN ON GPU** and
> **UNTESTED ON THE TARGET** until a human runs the verification checklist at the bottom of this document.

---

## 1. Presets, resolution alignment, and codecs

| Preset | Requested size | FPS | HAP encoded size | H.264 intra size |
| --- | --- | --- | --- | --- |
| `venue11` | `854x480` | `30` | `852x480` | `854x480` |
| `hd720` | `1280x720` | `30` | `1280x720` | `1280x720` |

- **HAP preferred, H.264 fallback:** `--codec auto` chooses `hap` (`hap_alpha` when `--alpha` is set) whenever
  `loopkit.encode.find_ffmpeg()` finds a HAP-capable `ffmpeg`, and falls back to `h264_intra` otherwise.
- **Block alignment:** HAP requires dimensions divisible by 4 (`loopkit/encode.py`, `loopkit/sidecar.py`), so
  `align_size((854, 480), "hap")` aligns down to `852x480`. `h264_intra` requires even dimensions and keeps `854x480`.
  Both the requested size and actual encoded size are recorded in the sidecar.
- **Existing renderer and safety limits:** `stage/bake/runner.py` drives `stage.render.Compositor` on a standalone
  OpenGL context (no window, no microphone, no webcam, preview disabled) and the output flash limiter off unless `--flash-limit` is given (opt-in, never forced), and
  pipes frames into `loopkit.encode.LoopWriter`. No second renderer is introduced.

---

## 2. Baking scenes and variants

All commands work through either `entheoloom bake ...` or `python -m stage.bake ...`:

### 3D models (camera moves x skins)

```powershell
entheoloom bake model temple --moves orbit,hero_tilt,low_sweep --skins none,neon-skin --preset venue11
```

Built-in periodic camera moves (`stage/bake/recipe.py`): `orbit`, `hero_tilt`, `low_sweep`, `wobble_spin`, `top_down`.
Each move completes a periodic cycle over the recipe's beat length so frame `0` matches the wrapped closing frame.

### Fly-through worlds

```powershell
entheoloom bake fly city_street --axis 0 --moves cruise,banked --skins none,cyber-skin --preset venue11
```

Built-in periodic flight moves: `cruise`, `banked`, `weave`, `barrel_roll` (`axis`: `0` Z, `1` X, `2` Y).

### A-to-B morph pairs

```powershell
entheoloom bake morph clip-a clip-b --mode roundtrip --preset venue11
entheoloom bake morph --pairs "model:cube|model:sphere,clip-a|clip-b" --mode roundtrip
```

Uses Stage's existing `morph` transition reveal. `roundtrip` sweeps smoothly `A -> B -> A` for seamless looping;
`ab` renders a one-way transition.

### Themed-show and Stage-show chapters

```powershell
entheoloom bake chapter path/to/theme_or_show.json --chapter "Arrival" --preset venue11
```

Accepts either a themed-show JSON (`{"theme": "...", "chapters": [...]}`) or an ordinary Stage show file
(`format: "stage-comp"`, turning each deck into a chapter and each filled column into a scene).

---

## 3. Sidecars, `BAKED` marking, and credits

Each baked clip is written into `<library>/clips/<slug>/` with:

- `<slug>.mov` (HAP) or `<slug>.mp4` (`h264_intra`), written atomically via `LoopWriter`'s `.partial` rename
- `<slug>.loop.json` — valid `psyloop` v1 sidecar with:
  - `tags`: includes `"baked"` plus kind/move/theme/user tags
  - `provenance.program`: `"stage.bake"`
  - `provenance.source_name`: the live item's title (indexed by `stage.library.Library` text search)
  - `provenance.extra`: `baked: true`, `badge: "BAKED"`, `title`, `bake_version`, `recipe_key`, `source_recipe`,
    `source_live_id`, `licence`, `licence_notes`, `cc0`, `non_cc0`, `commercial`, `non_commercial`, `credits_sidecar`,
    `credits`, `private`
- `<slug>.jpg` — 320 px JPEG thumbnail (reuses a live thumbnail when supplied, else taken from the rendered clip)
- `<slug>.credits.json` — structured attribution sidecar (`format: "entheoloom-credits"`, version 1). Credits are
  never burned into the video pixels.

Because baked clips are ordinary `loopkit` clips, `stage.library.Library` indexes them with zero errors or warnings
and `stage.showpilot.ShowPilot` schedules them as ordinary clips (verified in
`tests/stage/test_stage_bake_library_entry.py`).

---

## 4. Restart-safe queue and library size budget

`stage.bake.queue.BakeQueue` persists per-item status atomically to `<library>/.stage/bake_queue.json` (override with
`--queue FILE`):

- **Restart-safe:** On restart, any interrupted `"running"` item returns to `"pending"`. Finished items are skipped
  using both the queue state and a scan of library sidecars matching `recipe_key`.
- **Size budget:** Defaults to `4 GB` (`--budget-gb`). Before each item is rendered (and again after writing), disk
  usage under `clips/` and `models/` is checked against the budget. If the next clip would exceed the budget, the
  queue refuses with `BudgetExceededError` without leaving partial files behind.
- **Status:** `entheoloom bake status [--json]` reports counts, percentage, and remaining budget.

### Engine hook

`stage/engine.py` exposes `engine.bake_command`, `engine.bake_state`, command `{"cmd": "bake", "op": ...}`
(`enqueue`, `start`, `cancel`, `status`, `pack`, validated by `stage.bake.validate_cmd`), and a compact `bake` summary
in `engine.live()`. When no bake handler is attached, `bake` commands are rejected cleanly into `errors` and existing
behaviour is unchanged.

---

## 5. Model decimation helper (`stage.bake.decimate`)

Used by Lean Pack and callable directly by Lean Mode at load time:

- `decimate_mesh(mesh, max_triangles=50_000)` — pure-NumPy isotropic 3D vertex clustering with binary search over grid
  resolution to fit the triangle budget while preserving `TEXCOORD_0` skin UVs, unit normals, material colours, and
  emissive glows.
- `decimate_glb(src, max_triangles=50_000, max_texture_px=1024)` / `decimate_glb_file(src, dst, ...)` — decimates
  `.glb` primitives per material group and downscales embedded PNG/JPEG/WebP textures larger than `max_texture_px`
  using Pillow (already a core requirement; no new dependencies). Outputs load cleanly through `stage.meshes.load_glb`.

```powershell
entheoloom bake decimate library/models/temple.glb temple_lean.glb --max-triangles 50000 --max-texture 1024
```

---

## 6. Lean Pack (`entheoloom lean-pack` / `stage.bake.pack`)

Bundles chosen baked clips, skins, decimated models, credits sidecars, and show/theme files into a portable target
folder with `manifest.json`, SHA-256 checksums, `CREDITS.json`, and `CREDITS.txt`:

```powershell
entheoloom lean-pack --out dist/venue11_pack `
  --shows stage_state/shows/main_set.json `
  --models temple,city_street `
  --budget-mb 2048 --max-triangles 50000 --max-texture 1024

entheoloom bake verify-pack dist/venue11_pack
```

Guarantees (verified by `tests/stage/test_stage_bake_pack.py`):

- **Size budget:** Stages in a temporary folder and raises `PackBudgetError` (cleaning up staging) if total bytes
  would exceed the budget.
- **Licence flags and credits:** Non-commercial and non-CC0 assets are explicitly flagged (`non_commercial`,
  `non_cc0`, `licence`, `credits_file`) in `manifest.json`, their `.credits.json` sidecars travel beside them, and
  pack-level `CREDITS.json` and `CREDITS.txt` summarize all attributions.
- **Privacy exclusion:** Files marked private by sidecar tag (`"private"`), Stage SQLite user tag (`"private"`),
  `provenance.extra.private`, top-level `"private": true`, `.private` marker files, `privacy.json` / `.private.json`,
  or explicit `private_ids` are never copied into the pack and never appear in `manifest.json`.
- **Checksums:** `verify_pack(pack_dir)` checks path safety, file sizes, SHA-256 digests, and budget compliance.

---

## 7. Manual GPU and target verification checklist (NOT RUN ON GPU / UNTESTED ON THE TARGET)

Run these steps once on a GPU workstation and on the target Dell Venue 11 Pro 7130:

1. **Real GPU bake (workstation):** Run `entheoloom bake model city_street --moves orbit --preset venue11` and
   `entheoloom bake fly city_street --axis 0 --moves cruise --preset venue11` with a real OpenGL 3.3+ GPU and HAP
   `ffmpeg`; inspect the output `.mov`, `.loop.json`, `.jpg`, and `.credits.json`, and play the baked clip in Stage.
2. **Real decimation on production `.glb`:** Run `entheoloom bake decimate` on a real >50k-triangle textured `.glb`
   and verify visual fidelity and skin UV alignment in Stage.
3. **Target playback (`venue11`):** Build a pack with `entheoloom lean-pack`, copy it to the Dell Venue 11 Pro 7130,
   run `entheoloom bake verify-pack`, and confirm smooth 30 fps playback at `854x480` within the target memory cap.
