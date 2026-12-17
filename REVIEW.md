# Adversarial Code Review: Branch `lean-mode` (vs `main`)

Scope: Full adversarial audit of `git diff main...HEAD` (64 files, +14,239 / -131 lines) covering `stage/lean/*`, `stage/pairing.py`, `stage/bake/*`, `stage/panel/*`, hooks in `stage/` and `entheoloom/cli.py`, docs, reports, and all 16 new test suites.

Baseline checks before fixes:
- Import-time side effects: importing all 15 new Python modules (`stage.lean.*`, `stage.pairing`, `stage.bake.*`) takes ~0.25 s and loads zero GL/audio/camera/network modules (`moderngl`, `glfw`, `OpenGL`, `soundcard`, `cv2`, `torch` absent from `sys.modules`).
- New hard dependencies: none (pure standard library + existing `numpy` / `Pillow`).
- Subprocess / shell injection: no `shell=True`, `os.system`, `eval`, or `exec` introduced; `loopkit.encode.LoopWriter` receives list arguments and `slugify()` strips shell metacharacters, leading hyphens, and path separators from titles/themes (confirmed with `; calc.exe; #`, `$(whoami)`, `-vf evil`, `../../escape`, null bytes).
- Zip/tar extraction: none added in `lean-mode`.
- Existing 16 new Lean/Phone/Bake test files pass (`109 passed in 8.16s`), open no windows/devices, and write no files outside `tmp_path`.
- Target hardware (Dell Venue 11 Pro 7130, Intel HD 4200, 4 GB RAM, Windows 10, phone panel over LAN) remains **UNTESTED ON THE TARGET**.

---

## MUST-FIX Findings

### MF-1: Path traversal, arbitrary read/write, and destructive `rmtree` in Lean Pack & Bake command validation
- **Locations:**
  - `stage/bake/pack.py:362-366, 459-490, 501-511, 547-587, 666-668, 687-700, 740`
  - `stage/bake/cli.py:48-65`
  - `stage/bake/recipe.py:269-280, 392-418`
  - `stage/bake/library_entry.py:269-277`
  - `stage/bake/queue.py:142, 255-258, 339-340`
- **Failing scenarios:**
  1. `build_pack(lib, out_dir, models=["../../secret_outside"])` skips `_meshes.model_name()` whenever the `model:` prefix is omitted, reads arbitrary `.glb` and `.credits.json` files outside `library/models/`, and writes to `stage_dir / "library/models/../../secret_outside.glb"` (escaping `stage_dir` entirely with `../../../...`) because `_add_bytes` / `_add_file` never validate `rel_posix` with `_safe_rel()`. Similarly, `clip.data["video"]` and `clip.data["thumbnail"]` are copied without checking containment inside `clip_dir`.
  2. `build_pack(lib_root, lib_root)` (or any `out_dir` that equals or is an ancestor of `library_root`, or a filesystem root) executes `shutil.rmtree(dest_dir)` and destroys the source library.
  3. `stage/bake/cli.py:validate_cmd` accepts `{"cmd": "bake", "op": "pack", "out": "../../etc/evil"}` and unvalidated `models`/`shows`/`themes`, and accepts `{"cmd": "bake", "op": "enqueue", "recipe": {"kind": "model", "title": "x", "params": {"model": "../../evil"}}}` because `BakeRecipe.from_dict()` never validates kind-specific `params` or `size`/`slug_hint`.
  4. `library_entry.baked_metadata(sidecar, clip_dir)` joins `Path(clip_dir) / extra["credits_sidecar"]` without containment checks, reading arbitrary JSON outside `clip_dir` (e.g. `../../secret.json`).
  5. `BakeQueue` (`queue.py:256, 340`) passes unvalidated `slug` values from persisted queue JSON / worker results directly into `clips_dir / slug` and `shutil.rmtree(clips_dir / res.slug)`.
  6. `pack.verify_pack` / `_safe_rel` (`pack.py:687-700`) does not reject `\x00` or catch `ValueError` during `.resolve()`, crashing with an unhandled `ValueError: stat: embedded null character in path`, does not reject duplicate `path` entries in `manifest.json`, and accepts `bool` `budget_bytes`.
- **How confirmed:** Executed throwaway Python probes against `build_pack`, `validate_cmd`, `verify_pack`, and `baked_metadata`:
  - `build_pack(lib, out_dir, models=["../../secret_outside"])` succeeded and packed the outside `.glb` with manifest path `library/models/../../secret_outside.glb`.
  - `build_pack(lib_wipe, lib_wipe)` deleted `lib_wipe/important.txt`.
  - `validate_cmd` accepted `out="../../etc/evil"` and `params={"model": "../../evil"}`.
  - `verify_pack` crashed with unhandled `ValueError` on `"foo\x00bar"`.
  - `baked_metadata` read `[{"author": "SECRET_DATA"}]` from `../../secret.json`.

### MF-2: Private clips silently leak into Lean Pack when library path contains `#`, `?`, or `%`
- **Location:** `stage/bake/pack.py:119-136` (specifically line 126)
- **Failing scenario:** `_load_db_private_ids` opens SQLite with `sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=2)`. If the library path contains `#`, `?`, or `%` (e.g. `my#lib`), SQLite treats `#` as a URI fragment, raises `sqlite3.OperationalError`, and `_load_db_private_ids` silently catches `sqlite3.Error` and returns `set()`. All clips marked `private` via Stage SQLite user tags are then copied into the Lean Pack and listed in `manifest.json`.
- **How confirmed:** Throwaway probe created a library in `tmp/my#lib`, tagged a clip `private` via `stage.library.Library.set_user`, and ran `pack.build_pack`: the private clip was copied into the pack (`leaked=True`, `excluded=()`).

### MF-3: Microphone block in Lean Mode is bypassed when `kind` is omitted
- **Location:** `stage/app.py:884-898, 924-941`
- **Failing scenario:** `_audio_select` and `sidechain_select` check only `if lean_prof.active and c.get("kind") == "input":`. Sending `{"cmd": "audio_input", "device": "USB Mic"}` (or `sidechain_input`) with `kind` omitted (`None`) bypasses the guard and calls `AudioInput.select("USB Mic", None)` -> `AudioInput.resolve("USB Mic", None)`, which matches the microphone (and even prefers `kind == "input"` over `"loopback"` at `stage/audio_input.py:189`) and opens it. Additionally, `AudioInput` still enumerates microphones via the default `list_audio_devices` in Lean Mode.
- **How confirmed:** Probe ran `AudioInput.resolve("USB Mic", None)` with a mic + speaker list and confirmed it returned `{"name": "USB Mic", "kind": "input"}`, bypassing `c.get("kind") == "input"`.

### MF-4: Webcam (and `venue11` Spout) block is bypassed via direct `slot_set`, saved shows, `SourceCache.pin`/`want`/`get`, and `Compositor._draw`
- **Locations:**
  - `stage/engine.py:289-292, 400-405, 433-434, 738-747`
  - `stage/app.py:714, 962-963, 1229-1236`
  - `stage/render/compositor.py:1216`
  - `stage/sources/cache.py:59-105`
- **Failing scenarios:**
  1. Direct `{"cmd": "slot_set", "deck": 0, "layer": 0, "column": 0, "clip": {"id": "live:camera:0", ...}}` is accepted in `venue11` with zero errors (only `slot_from_source` was checked).
  2. `{"cmd": "slot_from_source", ..., "source_id": "live:spout:Arena"}` is accepted in `venue11` despite `CapabilityGate.classify_source` marking Spout `UNAVAILABLE / OFF`.
  3. Any saved show or autosave containing a `live:camera:0` slot (or `live:spout:*` in `venue11`) flows through `app.py` (`resolve_path`, `pipeline.pin(ids)`) into `SourceCache._touch()` -> `CameraSource(sid, ctx)` and through `Compositor._draw` -> `cache.want()`/`cache.get()`, opening the webcam/Spout device in Lean Mode.
- **How confirmed:** Probe submitted direct `slot_set` with `live:camera:0` and `slot_from_source` with `live:spout:Arena` to `Engine` in `venue11` (both accepted into `comp.decks[0].slots`), and rendered a plan containing `live:camera:0` and `live:spout:Arena` through `Compositor(..., lean=gate)` (confirmed `TrackCache` received `want` and `get` for both).

### MF-5: Degrade-to-crossfade (`morph`/`soup`/`dive` -> `fade`) performs additive blowout (`A + B * p`), not a crossfade, and still zooms/dims `dive`
- **Location:** `stage/render/compositor.py:1230-1236, 1296-1302, 1408-1412`
- **Failing scenario:** When `reveal["kind"]` is in `self._degraded_transitions` (`morph`, `soup`, `dive`), `Compositor._finish_draw` invokes `blend_add` (`frag = texture(lay, uv) + texture(src, uv) * op`) with `op = op * reveal["progress"]`. Because `stage/transport.py:772-782` emits outgoing clip `A` at full opacity `1.0` and incoming clip `B` with `reveal`, this draws `A + B * progress` (reaching 200% brightness as `progress -> 1.0`, never fading out `A`, then snapping when `A` disappears) instead of `mix(A, B * op, progress)`. In addition, `_draw` and `_gen_draw` still execute `dive` zoom-in and `dive_out` zoom-out/dim math when `dive` is degraded.
- **How confirmed:** Inspected `stage/render/shaders.py:1568-1586` (`BLEND_ADD` vs `BLEND_IRIS`) and `stage/transport.py:768-782`, and ran a fake-GL probe on `Compositor`: `blend_add` was called twice with `op = 0.8` for `progress = 0.8`, while `blend_iris` / crossfade was called `0` times.

### MF-6: Panel token leaks into Python `logging` when callback or route exceptions contain the URL/token; `redact_token` is unused in production
- **Locations:** `stage/server.py:265, 562, 1130`, `stage/pairing.py:540-557`, `stage/app.py:203-205`
- **Failing scenario:** `stage/server.py` calls `log.exception(...)` directly without redacting `self.token` / `self.page_token` or `?k=...` / `stage_token=...` / `X-Token: ...` from the formatted exception/traceback. If `on_token_rotated` or any route raises an exception containing `phone_url`, `url`, or headers, the raw secret is written to Python logs. Meanwhile `stage/pairing.redact_token()` is never called outside its unit test and does not scrub `stage_token=` or `X-Token:`.
- **How confirmed:** Probe registered an `on_token_rotated` callback raising `RuntimeError(f"failed printing {s.phone_url}")` and attached a `logging.Handler` to `stage.server.log`; the newly rotated token appeared verbatim in the captured log record.

### MF-7: `Compositor` never enforces `profile.output_size` (`854x480` in `venue11`) on larger displays/projectors
- **Location:** `stage/render/compositor.py:391-425, 689-692`
- **Failing scenario:** `Compositor` reads `lp.render_scale` (which is `1.0` in `venue11`) but completely ignores `lp.output_size` (`(854, 480)` in `venue11`, `(960, 540)` in `lean-generic`). When projecting directly to a 1920x1080 or 1280x720 display (unmapped direct path in `MappingOutput`, or standalone `Compositor.render`), working targets are allocated at full native `(1920, 1080)` instead of capping to `854x480`.
- **How confirmed:** Probe instantiated `Compositor(ctx, FakeCache(), size=(1920, 1080), flash_limit=False, lean=get_preset("venue11"))` and rendered to a `1920x1080` target: `list(comp._targets.keys())` was `[(1920, 1080)]`.

### MF-8: Capability Gate only labels over-budget clips and >400k-triangle models instead of refusing them; clip VRAM limits disagree between `budgets.py` and `gate.py`
- **Locations:**
  - `stage/render/compositor.py:1216-1223`
  - `stage/meshes.py:375-388, 449-453`
  - `stage/render/models.py:298-305`
  - `stage/lean/budgets.py:51-53`
  - `stage/lean/gate.py:12, 67, 398, 429`
- **Failing scenarios:**
  1. `Compositor._draw` renders a `3840x2160` 300-frame `hap_q` clip (>1 GB VRAM) in `venue11` (`draws_last=1`), ignoring `CapabilityGate.classify_clip` (`BAKED_ONLY / OFF`).
  2. `stage/meshes.py:load_glb(src, max_triangles=50_000, decimate=True)` passes `max_triangles=None` to `_load()`, loading up to `MAX_TRIANGLES` (2,000,000) into RAM before decimation instead of refusing models over `MAX_DECIMATE_SOURCE_TRIANGLES` (400,000) as `CapabilityGate.classify_model` and `docs/LEAN_MODE.md:153` state.
  3. `budgets.max_clip_vram_mb(venue11)` computes `max(32.0, 224 * 0.45) = 100.8 MB` (its docstring claims it matches `CapabilityGate.classify_clip`), while `gate.py:398` computes `224 * 0.60 = 134.4 MB` and never uses the `max_clip_vram_mb` it imports on line 12. A `117 MB` clip is `live-ok` in `CapabilityGate` yet refused by `BakeQueue`.
- **How confirmed:** Probes confirmed `Compositor._draw` drew the 4K clip (`draws_last=1`), `meshes.load_glb` had no reference to `MAX_DECIMATE_SOURCE_TRIANGLES`, and the `117.0 MB` clip diverged between `CapabilityGate` (`live-ok`) and `BakeQueue` (`refused`).

### MF-9: Saved `preset: "off"` overrides explicit `--lean on` and `--lean auto`
- **Location:** `stage/lean/profile.py:366-382`
- **Failing scenario:** If `settings.json` contains `{"mode": "off", "preset": "off"}`, calling `select_profile(mode="on", preset=None, saved=saved)` or `select_profile(mode="auto", preset=None, probe=llvmpipe_probe, saved=saved)` inherits `eff_preset = "off"` from `saved`, hits `if eff_mode == "off" or eff_preset == "off":` on line 373, and forces Lean Mode OFF despite explicit `mode="on"` or software-GL auto-detection.
- **How confirmed:** Probe ran both calls and confirmed both returned `active=False, preset="off"`.

---

## SHOULD-FIX Findings

### SF-1: Odd sizes, `NaN`, `inf`, `bool`, zero, and negative budgets/FPS crash or misbehave in `budgets.py`, `bench.py`, `gate.py`, and `app.py`
- **Locations:** `stage/lean/budgets.py:58-78, 90-110, 351-423`, `stage/lean/bench.py:433, 467-471`, `stage/lean/gate.py:173-179, 422`, `stage/app.py:90, 1204-1209, 1312-1314`
- **Failing scenarios confirmed by probe:**
  - `scaled_size((854, 480), float("nan"))` raises `ValueError`; `scaled_size((855, 481), 1.0)` returns odd `(855, 481)`; `scaled_size((101, 61), 0.5)` returns odd `(101, 61)`; `scaled_size((0, 0), 0.5)` returns `(1, 1)`.
  - `clamp_texture_size(513, 513, 1024)` returns odd `(513, 513)`.
  - `p95_limit_for_fps(float("nan"))` returns `nan`; `p95_limit_for_fps(float("inf"))` returns `0.0`; `p95_limit_for_fps(True)` returns `1200.0`.
  - `FramePacer(float("nan"))` raises `ValueError`; `FramePacer(True)` caps to `1` fps; `FramePacer(30).sleep_needed(float("nan"), 10.0)` returns `0.0333s` instead of `0.0`; `FramePacer` is never used by `stage/app.py:_loop`.
  - `MemoryWatchdog(1200, warn_ratio=float("nan"))` silently stays `"ok"` at 92% RSS; `read_rss_mb=lambda: float("inf")` emits non-JSON `inf`; negative `budget_mb` silently disables cap instead of raising `ValueError`.
  - `bench.score_from_pass_ms(float("nan"))` returns `nan`; `_gl_micro_bench` does not guard `max_seconds=NaN`.
  - `CapabilityGate` accepts `measured_ms={"fx:hue": float("inf")}` (non-JSON `inf`) and treats `triangles=True` as `1`.
  - `stage/app.py:parse_args(["--fps-cap", "0"])`, `["--fps-cap", "-5"]`, and `["--vram", "-100"]` are accepted without CLI validation, causing unhandled `ValueError` inside `run()` or negative `pace` in `_loop`.

### SF-2: `stage/bake/cli.py` silently accepts negative budgets and crashes with unhandled `OverflowError` on `inf`
- **Location:** `stage/bake/cli.py:216, 331`
- **Failing scenario confirmed by probe:** `bake_cli.main(["pack", "--out", ..., "--budget-mb", "-5"])` and `["model", "temple", "--budget-gb", "-2", "--enqueue-only"]` silently clamp negative budgets to `0.01 MB` / `0.001 GB` and return exit code `0`. Passing `--budget-mb inf` or `--budget-gb inf` crashes with unhandled `OverflowError: cannot convert float infinity to integer`.

### SF-3: `stage/bake/decimate.py:_allocate_budgets` exceeds `max_triangles` when material groups > budget; `decimate_arrays` unguarded against `NaN`/`inf`
- **Location:** `stage/bake/decimate.py:203-216`, `stage/lean/budgets.py:193-208`
- **Failing scenario confirmed by probe:** `_allocate_budgets([10, 10, 10, 10, 10], 3)` returns `[1, 1, 1, 1, 1]` (sum `5 > 3`), violating `max_triangles`. Calling `decimate_arrays` directly with `NaN`/`inf` vertices fails to reject non-finite inputs.

### SF-4: `stage/bake/pack.py` corrupts `manifest.json` on duplicate show/theme basenames
- **Location:** `stage/bake/pack.py:606-609`
- **Failing scenario confirmed by probe:** `build_pack(..., shows=[a/show.json, b/show.json])` writes both files to `shows/show.json` and appends two conflicting entries for `shows/show.json` in `manifest.json`; `verify_pack` immediately fails with `size mismatch for shows/show.json`.

### SF-5: `stage/bake/recipe.py` double-fades outgoing clips in `morph` and non-fade `chapter` transitions
- **Location:** `stage/bake/recipe.py:1022-1032, 1067-1093`
- **Failing scenario confirmed by inspection:** For `morph` recipes (line 1023) and non-fade `chapter` transitions (lines 1074, 1082), `build_plan_at` scales outgoing/incoming draw opacity by `(1 - progress)` / `progress` in addition to setting `reveal={"kind": "morph"|"soup"|"iris"|...}`. Because those reveal shaders already interpolate `mix(o, n * op, w)` (cf. `stage/transport.py:770-779`), this double-fades the transition into a dark trough.

### SF-6: `stage/panel/phone_logic.js` crashes on malformed percent-encoding and propagates `NaN` in `padPointToAxes`
- **Location:** `stage/panel/phone_logic.js:23-33, 89-102`
- **Failing scenario confirmed via Node:** `parseTelemetryRate('?rate=%zz')` and `detectPhoneMode({ search: '?%zz=1&phone=1' })` throw uncaught `URIError: URI malformed` (breaking `initPhone` on page load). `padPointToAxes(NaN, NaN, rect)` returns `{x: NaN, y: NaN}`.

### SF-7: `stage/pairing.py:606` produces malformed unbracketed IPv6 URLs in `PairingState.snapshot`
- **Location:** `stage/pairing.py:594-607`
- **Failing scenario confirmed by probe:** `PairingState().snapshot("::1", 8770)["display_url"]` returns `"http://::1:8770/"` instead of `"http://[::1]:8770/"`.

### SF-8: `stage/bake/runner.py` leaks GL/loader resources on partial init failure and checks raw `rec.codec` for `want_alpha`
- **Location:** `stage/bake/runner.py:119-165`
- **Failing scenario confirmed by inspection:** `ctx`, `loader`, `cache`, `tex`, `fbo` are created outside the `try...finally` block; any error during `ClipCache`, `framebuffer`, or `Compositor` construction leaks them. Line 157 uses `rec.codec != "h264_intra"` rather than the resolved codec when `rec.codec == "auto"` without HAP.

### SF-9: Weak and silently-skipping tests in Lean test suites
- **Locations:**
  - `tests/stage/test_stage_lean_integration.py:440` (`if node:` silently skips all Node/JS checks when `node` is missing instead of failing or calling `pytest.skip`).
  - `tests/stage/test_stage_lean_gl_audit.py:342-356` (`test_models_single_pass_skips_aura_and_bloom_and_caps_draw_triangles` only asserts constructor attributes on `rm.Models`; it never invokes `draw()`, `_corridor()`, or `_submit()`).
  - `tests/stage/test_stage_lean_gl_audit.py:318-320` only verified `blend_morph` had 0 calls, letting the broken `blend_add` crossfade pass.

### SF-10: Documentation claims out of sync with code & `REPORT.md` UTF-8 mojibake
- **Locations:** `docs/LEAN_CORE.md:70, 86, 146`, `docs/LEAN_MODE.md:152`, `docs/LEAN_BAKE.md:17-20`, `REPORT.md:35, 78-87, 114-115, 158`
- **Issues confirmed by inspection:**
  - `docs/LEAN_CORE.md:70` states `check_texture_budget()` / `clamp_texture_size()` enforce the 1024 px texture ceiling without noting that runtime `stage/meshes.py` ignores embedded `.glb` textures and texture clamping runs offline in `stage/bake/decimate.py` (while clip resolution limits are enforced by `CapabilityGate`/`Compositor`).
  - `docs/LEAN_CORE.md:86` and `docs/LEAN_MODE.md:152` list `smoke_particles` as `OFF` without noting that Stage has no built-in smoke/particle shader in `stage/effects.py` (it is a capability-gate policy entry for external/baked particle loops).
  - `docs/LEAN_CORE.md:146` lists `4 tests` for `test_stage_lean_integration.py` (actual: `7+` tests).
  - `docs/LEAN_BAKE.md:17-20` preset table omits `lean-generic` (`960x540 @ 30 fps`).
  - `REPORT.md` contains UTF-8 mojibake (`â€“`, `â€”`, `â–ˆ`, `â–€`, `â–„`) introduced during merge conflict resolution.

---

## NIT Findings

- **NIT-1 (`_REPORT_lean-bake.md`, `_REPORT_lean-core.md`, `_REPORT_lean-phone.md`, `suite_failures.txt`):** Four untracked scratch/report files sit in the clone root. Leave untracked and do not commit them.
- **NIT-2 (`stage/panel/api.js:71`):** Dead constant `RETRY_OK` left behind after switching to `isSafeToRetry`.
- **NIT-3 (`stage/lean/bench.py:206-209`):** Redundant `if major == 10 and build >= 10240:` branch immediately followed by an identical `if major == 10:` branch.
- **NIT-4 (`stage/server.py:288`):** Prints the LAN exposure warning even when bound to `::1` or `localhost` (only skips `"127.0.0.1"`).
- **NIT-5 (`stage/server.py:960-964`):** `r_pairing_rotate` calls `self.cookie_header()` outside `_token_lock` after `self.rotate_token()`.
