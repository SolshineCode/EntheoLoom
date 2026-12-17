# Merge Report: `main` into `lean-mode`

Merged `main` (`7a99925`, including PRs #30–#37: Gwaneum release, observability, object mapping, psy-worlds, 3D morph transitions, hands-on flying, morph anchors, and theme show) into `lean-mode` (`b94b976`) with `git merge --no-ff FETCH_HEAD`.

## Conflicts Resolved (12 files + 1 CSS scoping fix)

1. **`stage/settings.py`** (1 hunk)
   - Kept both `_lean` (Lean Mode profile setting) and `_switch` (`session_log`, `session_thumbs` from `main`), and included all three keys in `CLEAN`.

2. **`stage/safety.py`** (3 hunks)
   - `Health.__init__`: merged parameters from both sides (`cpu=None`, `p95_limit_ms=None`, `memory_watchdog=None`).
   - `Health.snapshot`: kept Lean Mode's `memory` watchdog sample alongside `main`'s `flying` camera status and `cpu_speed` / `cpu_held` reporting.
   - `Health._dog`: combined Lean Mode's configurable `self._p95_limit` threshold in the log header with `main`'s CPU-throttling (`HELD_BACK`) diagnostic branch.

3. **`stage/meshes.py`** (1 hunk)
   - Kept `main`'s `SPACE_GRID`, `SPACE_SECONDS`, `SPACE_SAMPLES`, `occupancy()`, and `reachable()` helpers above `load_glb`, while preserving Lean Mode's `load_glb(src, max_triangles=None, decimate=False)` signature and `load_cap` enforcement.

4. **`stage/mcp_server.py`** (1 hunk)
   - Included both Lean Mode's `out["lean"]` and `main`'s `out["fly_by_hand"]`, `out["flying"]`, `out["cpu_speed"]`, and `out["cpu_held"]` fields in `state_dict()`.

5. **`stage/render/compositor.py`** (1 hunk)
   - Combined Lean Mode's `None`-safe `self.monitor.bytes_held()` check with `main`'s `+ self._models.texture_bytes()` inside `_vram()`.

6. **`stage/render/models.py`** (2 hunks)
   - Kept `main`'s `elif pv is not None:` (object-mapping pose view) and upgraded `else:` (`close_view`, `anchored_view`, `cruise`, `heading`) branches in `Models.draw()`, while applying Lean Mode's `self.draw_triangles` budget cap (`tri_cap`) in both non-flying branches (and in `_scene_aura`).
   - Preserved Lean Mode's `self.single_pass` gating of `aura` and `bloom` while passing `main`'s `dist` parameter through `_bloom(...)` and `Pics(...)`.
   - Kept all of `main`'s new methods (`_draw_morph`, `_draw_percept`, `_draw_scene`, `_bind_skin`, `_scene_aura`, `_seam_targets`, `_scene_seam`) and respected `self.single_pass` for optional `aura`/`bloom`/seam passes in those methods too (behavior is identical to `main` when `single_pass=False`).

7. **`stage/server.py`** (1 hunk)
   - Merged `routes()` to include `main`'s `**self._obs_routes()` alongside Lean Mode's `**self._pairing_routes()` and `"/api/lean": ("GET", self.r_lean)`.

8. **`stage/engine.py`** (4 hunks)
   - `PILOT_NOT_OPERATOR`: took the union of both sides (`bake` + `humanfly`, `anchors`, `theme`).
   - `Engine.__init__`: initialized both Lean Mode attributes (`lean_selection`, `lean_gate`, `lean_gl_audit`, `lean_memory`) and `main`'s attributes (`obs`, `flight`, `humanfly`, `anchor_desk`, `theme_desk`, etc.).
   - Engine methods: kept both Lean Mode's methods (`lean_active`, `attach_lean`, `lean_packet`, `lean_catalog`) and `main`'s local-model methods (`_LOCAL`, `attach_local_model`, `_local_log`, `_local_answer`, `_local_still`, `_local_status`, `_local_frame`).
   - `_ENGINE_CMDS`: preserved `"bake"` alongside `main`'s `_HF_*` constants and `"humanfly"`, `"anchors"`, `"theme"`, `"objcal"` command registrations.

9. **`stage/app.py`** (10 hunks)
   - Imports: kept both `pairing` and `cpu_speed`.
   - `parse_args`: kept both Lean Mode CLI flags (`--lean`, `--lean-preset`, `--fps-cap`) and `main`'s flags (`--local-model`, `--anchor-agent`, `--session-log`, `--session-thumbs`).
   - `handle_key`: wired both `FlyKeys` and `KEY_Q` QR overlay toggle, ordering `FlyKeys` before `KEY_Q` so that while hands-on flying is active `Q` steers (down/roll) rather than toggling the QR overlay, and while flying is off `Q` falls through to toggle the QR overlay.
   - Startup wiring: kept both `attach_lean` (and saving `lean` setting) and `make_session_log`; kept `by_key = labelled(engine, "keyboard")` for keyboard/recorder/extras/fly-keys while preserving Lean Mode's `lean_prof.recorder_enabled`, `lean_prof.extra_outputs_enabled`, and `lean_prof.assistant_enabled` guards; passed `local_model=getattr(args, "local_model", None)` to `make_assistant`.
   - Browser launch & awake: kept Lean Mode's `local_url` fallback when bound to `0.0.0.0` together with `main`'s `awake.keep_awake()` stack entry.
   - `make_guard`: passed `cpu=cpu_speed.CpuSpeed().value`, `p95_limit_ms=p95_lim`, and `memory_watchdog=getattr(args, "_lean_mem", None)` to `safety_mod.Health`.
   - `_loop`: kept both `main`'s `FLY: CAMERA` / `FLY: MODEL` output overlay (when help is hidden) and Lean Mode's `draw_qr` projector QR overlay.

10. **`stage/panel/fly.js`** (add/add conflict)
    - Combined both modules into a single ES module with no colliding exports:
      - Phone panel exports (Lean Mode): `createTouchPad`, `createFlyControl`
      - Desktop hands-on fly exports (`main`): `FLY_KEYS`, `flyOn`, `flyAxes`, `flyPopOpen`, `flyKey`, `flyStatus`, `flyButton`
    - Also scoped `.fly-pads`, `.fly-pad`, and `.fly-pad.active` in `stage/panel/phone.css` under `.fly-box` so `phone.css` (loaded after `options.css` in `index.html`) does not override `options.css`'s 3-column `.fly-pads` layout inside the desktop `.fly-pop` popover.

11. **`stage/panel/main.js`** (1 hunk)
    - Kept both `import { initPhone } from './phone.js';` and `import './setup_log.js';`.

12. **`stage/DESIGN.md`** (1 hunk)
    - Kept all of `main`'s new design sections (3D scenes through Theme show) followed by Lean Mode's design section.

## Verification

- **Module import check**: Passed (`entheoloom.cli`, `stage.app`, `stage.engine`, `stage.server`, `stage.safety`, `stage.settings`, `stage.meshes`, `stage.mcp_server`, `stage.assistant`, `stage.render.compositor`, `stage.render.models`, `stage.lean.*`, `stage.bake.cli`, `stage.humanfly`, `stage.themeshow`, `stage.themedesk`, `stage.anchors`, `stage.anchor_desk`).
- **Required pytest run** (`-q -p no:cacheprovider --ignore-glob=*_gl.py` across the 9 specified test files):
  - `tests/stage/test_stage_lean_integration.py`
  - `tests/stage/test_stage_phone_ui.py`
  - `tests/stage/test_stage_bake_cli_engine.py`
  - `tests/stage/test_stage_bake_decimate.py`
  - `tests/stage/test_stage_bake_recipe.py`
  - `tests/stage/test_stage_importer.py`
  - `tests/stage/test_stage_app.py`
  - `tests/stage/test_stage_humanfly.py`
  - `tests/stage/test_stage_theme_agents.py`
  - **Result: 221 passed, 0 failed, 0 skipped (59.21s).**

## Uncertainties / Follow-Up Notes

- **Lean Mode transition degradation vs. new 3D morph transitions**: `stage/lean/gate.py` defines `DEGRADED_TRANSITIONS = frozenset(("morph", "soup", "dive"))` and was not modified to add `main`'s new 3D morph transitions (`morph3d`, `melt3d`, `unfold3d`, `evert3d`, `hollow3d`, `flat3d`, `pivot3d`, `nest3d`, `smoke3d`, `mercury3d`). If 3D SDF/perception morphs should also degrade to `fade` in Lean Mode, that can be decided explicitly in a follow-up change along with corresponding capability-gate tests.
- **GL and Playwright browser tests**: Per task constraints, `*_gl.py` and full-suite browser tests were not run here. The CSS scoping fix in `stage/panel/phone.css` (`.fly-box .fly-pads` / `.fly-box .fly-pad`) was verified statically and via `test_stage_phone_ui.py` Node checks, and should be visually verified in a browser alongside `.fly-pop` when running UI checks.
- **Session log / local model / anchor agent under Lean Mode**: `make_session_log`, `_attach_local_model`, and `_attach_anchor_agent` remain wired as on `main` (local model and anchor agent are lazy/opt-in and cost nothing unless enabled; session logging is configurable via `--session-log` or Setup). If Lean Mode profiles should default `--session-log` to off, that can be tuned separately.
