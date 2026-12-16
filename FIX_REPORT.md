# Lean Mode Test Fix Report

## Summary

All 31 failing test IDs listed in `suite_failures.txt` were rerun individually first. Every single one reproduced as a real failure when run alone (0 graphics/GL intermittents). All 31 failures came from 3 root causes introduced during the Lean Mode (`lean-phone`) integration:

1. **Stale `FakeServer` mock signature in `tests/stage/test_stage_app.py`** (24 failures)
2. **Missing `/api/pairing` (and `/api/lean`) routes in `stage/panel/dev_server.py`** (6 failures)
3. **Em dashes in `stage/panel/phone.js`** (1 failure)

After fixing all three issues, every affected test file passed completely when run alone.

---

## Known Graphics Intermittents

None. None of the 31 test IDs in `suite_failures.txt` were graphics/GL tests (`*_gl.py`), and none passed when rerun alone prior to fixes.

---

## Real Failures, Root Causes, and Fixes

### 1. Stale `FakeServer.__init__` in `tests/stage/test_stage_app.py` (24 failures)

**Failing test IDs (all failed alone with exit code 1):**
- `tests/stage/test_stage_app.py::test_a_broken_clip_is_replaced_by_the_fallback_before_the_compositor_and_listed`
- `tests/stage/test_stage_app.py::test_a_busy_port_falls_back_to_a_free_one_and_says_which`
- `tests/stage/test_stage_app.py::test_a_finished_import_refreshes_the_engines_paths_and_the_cache`
- `tests/stage/test_stage_app.py::test_a_frozen_minimised_window_draws_nothing_and_does_not_spin`
- `tests/stage/test_stage_app.py::test_a_hanging_close_step_cannot_hold_the_exit_for_long`
- `tests/stage/test_stage_app.py::test_a_hidden_run_never_saves_a_window_place`
- `tests/stage/test_stage_app.py::test_a_minimised_window_does_not_spin_and_draws_nothing`
- `tests/stage/test_stage_app.py::test_a_minimised_window_still_ticks_the_recorder_without_a_picture`
- `tests/stage/test_stage_app.py::test_a_pipeline_that_cannot_hold_just_keeps_drawing`
- `tests/stage/test_stage_app.py::test_a_pipeline_without_a_source_cache_leaves_the_engine_alone`
- `tests/stage/test_stage_app.py::test_a_recorder_that_cannot_start_never_stops_the_show`
- `tests/stage/test_stage_app.py::test_a_remembered_sidechain_input_is_opened_given_to_the_engine_and_released_at_exit`
- `tests/stage/test_stage_app.py::test_a_visible_window_draws_swaps_and_polls_without_waiting`
- `tests/stage/test_stage_app.py::test_ctrl_c_is_a_normal_exit_with_everything_released`
- `tests/stage/test_stage_app.py::test_freeze_skips_the_compositor_and_holds_the_last_picture_until_released`
- `tests/stage/test_stage_app.py::test_help_is_drawn_after_the_picture_and_the_recorder_and_only_while_visible`
- `tests/stage/test_stage_app.py::test_no_audio_means_no_input_picker`
- `tests/stage/test_stage_app.py::test_no_sidechain_chosen_opens_no_second_capture_and_costs_the_engine_nothing`
- `tests/stage/test_stage_app.py::test_run_releases_everything_in_reverse_order_of_creation`
- `tests/stage/test_stage_app.py::test_the_engine_is_told_which_live_sources_are_open_so_cameras_in_use_are_not_probed`
- `tests/stage/test_stage_app.py::test_the_recorder_is_made_after_the_renderer_captures_each_frame_and_closes_before_it`
- `tests/stage/test_stage_app.py::test_the_remembered_sound_input_is_restored_and_the_engine_can_switch_it`
- `tests/stage/test_stage_app.py::test_the_renderer_follows_the_flash_limiter_in_force_not_only_the_saved_switch`
- `tests/stage/test_stage_app.py::test_the_window_place_is_saved_at_exit_and_when_it_moves`

**Cause:**
`stage/app.py` (`start_server` and `run`) passes `pairing=pairing_state` and `on_token_rotated=on_rotated` to `StageServer(...)`, matching `StageServer.__init__` in `stage/server.py`. In `tests/stage/test_stage_app.py`, the `fakes` fixture monkeypatches `app.StageServer` with a test double `FakeServer` whose `__init__` had not been updated for the two new optional keyword arguments. Every test invoking `app.run(...)` with `fakes` aborted during startup with:
`TypeError: fakes.<locals>.FakeServer.__init__() got an unexpected keyword argument 'pairing'`.

**Fix (test double updated):**
The production signature in `stage/app.py` and `stage/server.py` is correct; the test double was stale (matching how `FakeServer.__init__` was previously updated when `assistant=None` was added to `StageServer.__init__`). Updated `FakeServer.__init__` in `tests/stage/test_stage_app.py` to accept `pairing=None, on_token_rotated=None` and store them on `self`.

---

### 2. Missing `/api/pairing` routes in `stage/panel/dev_server.py` (6 failures)

**Failing test IDs (all failed alone with exit code 1):**
- `tests/stage/test_stage_panel_static.py::test_browser_setup_sheet_flash_limiter_switch`
- `tests/stage/test_stage_panel_static.py::test_browser_setup_sheet_osc_card`
- `tests/stage/test_stage_panel_static.py::test_browser_setup_sheet_outputs_card`
- `tests/stage/test_stage_panel_static.py::test_browser_setup_sheet_says_the_flash_limiter_is_on_while_a_pilot_plays`
- `tests/stage/test_stage_panel_static.py::test_browser_setup_sheet_senses_card[size0]`
- `tests/stage/test_stage_panel_static.py::test_browser_setup_sheet_senses_card[size1]`

**Cause:**
`stage/panel/phone.js` registers a "Phone & Pairing" Setup card that calls `GET /api/pairing` whenever the Setup sheet opens. While `stage/server.py` implements `/api/pairing`, `/api/pairing/overlay`, `/api/pairing/rotate`, and `/api/lean`, the standalone mock server `stage/panel/dev_server.py` did not implement them, returning HTTP 404. Each browser test's `open_panel` helper records HTTP 4xx/5xx responses in `bad`, causing `assert not bad` to fail with `['404 http://127.0.0.1:<port>/api/pairing']`.

**Fix (code):**
Updated `stage/panel/dev_server.py` to stay in parity with `stage/server.py` using the standard-library-only `stage.pairing.PairingState`:
- Added `self.pairing = PairingState()` on `Mock`.
- Added `GET /api/pairing`, `POST /api/pairing/overlay`, `POST /api/pairing/rotate` (updating the handler's active token and setting the `stage_token` cookie), and `GET /api/lean` (returning the standard inactive Lean catalog shape).

---

### 3. Em dashes in `stage/panel/phone.js` (1 failure)

**Failing test ID (failed alone with exit code 1):**
- `tests/stage/test_stage_panel_static.py::test_panel_text_has_no_em_dashes`

**Cause:**
`stage/panel/phone.js` contained three U+2014 em dashes (`—`) in connection-banner UI copy (lines 122, 610, and 613), violating the panel style invariant enforced by `test_panel_text_has_no_em_dashes`.

**Fix (code):**
Replaced the three ` — ` separators with `: ` in `stage/panel/phone.js`, matching the punctuation style used in the rest of `stage/panel/`.

---

## Verification

Commands run after applying fixes (no full-suite runs and no `*_gl.py` runs):

- `pytest -q tests/stage/test_stage_app.py` -> **67 passed** in 36.72s
- `pytest -q tests/stage/test_stage_panel_static.py` -> **208 passed** in 485.66s (8m05s)
- `pytest -q tests/stage/test_stage_phone_ui.py tests/stage/test_stage_lean_integration.py` -> **11 passed** in 4.43s

All 31 previously failing tests now pass both within their full file runs and alongside the Lean/phone test files.

## Scope & Target Notes

- All verification above ran on the local development host against localhost mock/dev/Stage servers and headless Chromium.
- Real target hardware behavior (Dell Venue 11 Pro 7130, Intel HD 4200, 4 GB RAM, Windows 10, phone panel over LAN) is **UNTESTED ON THE TARGET**.
