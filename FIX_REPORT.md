# PR #38 (Lean Mode) Test Fix Report

Branch: `lean-mode` (base commit `37f8f33`)

No test files were modified and no assertions or security checks were weakened. All five target failures were fixed in production code and committed separately.

## Fixes

### 1. Bake recipe validation and enqueue path-traversal checks (`1866fe6`)

**Affected tests:**
- `tests/stage/test_stage_bake_recipe.py::test_bake_recipe_from_dict_validates_params_size_and_bools`
- `tests/stage/test_stage_bake_cli_engine.py::test_validate_cmd_rejects_path_traversal_and_invalid_models`

**Cause:**
- `BakeRecipe.from_dict()` coerced `size`, `fps`, `bpm`, `alpha`, `private`, and `bake_version` with `int()`, `float()`, and `bool()` without rejecting `bool` values or out-of-range dimensions (`[-10, 480]`, `fps=True`).
- Neither `BakeRecipe.from_dict()` nor `BakeRecipe.__post_init__()` validated per-kind `params` (missing `model` or path traversal like `../../evil`, missing `source_a`/`source_b` on `morph`, missing/empty `scenes` on `chapter`, or unsafe `skin`/`clip_id` values).
- Because `stage.bake.cli.validate_cmd()` delegates `op="enqueue"` validation to `BakeRecipe.from_dict()`, invalid model names in enqueue commands bypassed path-traversal checks.

**Fix (`stage/bake/recipe.py`):**
- Added `_validate_size()`, `_validate_source_id()`, and `_validate_params()` and called them from `BakeRecipe.__post_init__()`.
- Hardened `BakeRecipe.from_dict()` to validate `size`, `params`, `fps`, `bpm`, `alpha`, `private`, `commercial`, `bake_version`, `codec`, and `tags` before construction without coercing booleans into integers/floats, and normalized `model` names via `_clean_model_name()`.

### 2. Material-group triangle budget over-allocation (`ab1136a`)

**Affected test:**
- `tests/stage/test_stage_bake_decimate.py::test_allocate_budgets_never_exceeds_total_budget_with_many_groups`

**Cause:**
- `stage.bake.decimate._allocate_budgets()` assigned `max(1, ...)` triangles to every material group and stopped trimming once all groups reached `1`, so when the number of material groups exceeded `total_budget` (e.g. 5 groups with `total_budget=3`), the returned allocation summed to `5 > 3`.
- Additionally, `decimate_glb()` passed every group's budget straight to `decimate_arrays()`, which rejects `max_triangles < 1`.

**Fix (`stage/bake/decimate.py`):**
- Updated `_allocate_budgets()` to handle empty inputs, non-positive budgets, and zero-triangle groups, and when the number of non-empty groups exceeds `total_budget`, allocate `1` triangle to each of the `total_budget` largest groups and `0` to the rest.
- Skipped groups with `budget <= 0` in `decimate_glb()`.

### 3. Early HTTP error rejection socket reset on Windows (`d77bdf7`)

**Affected tests:**
- `tests/stage/test_stage_importer.py::test_a_missing_filename_header_is_refused`
- `tests/stage/test_stage_importer.py::test_bad_parameters_are_400[?beats=3]`

**Cause:**
- When `StageServer` rejected a streamed `/api/library/import` request before reading the request body (such as missing `X-Filename` or invalid `?beats=3`), `_Handler._serve()` caught `_Reply` and closed the socket with `Connection: close` without draining unread/in-flight request bytes or performing an HTTP half-close.
- Under Windows Winsock, closing a socket while unread client body bytes are in flight or buffered triggers a TCP RST (`ConnectionAbortedError` / `ConnectionResetError`) before the client reads the `400` response. Reproduced deterministically (20/20 failures) when a 10 ms gap separated request headers and body writes.

**Fix (`stage/server.py`):**
- Added `_Handler._finish_early_close()` (RFC 7230 section 6.6 tear-down): when sending any error response with `close=True`, flush `wfile`, call `connection.shutdown(socket.SHUT_WR)` so the client immediately receives the response and EOF, and then drain up to 64 KB of any unread request body until client EOF or a brief socket timeout (`0.1s`).
- Removed the redundant pre-response `_drain_available()` call on the 403 auth rejection path so all early-close rejections share the same graceful tear-down.
- Re-verified the 10 ms header/body gap reproducer: 0/20 errors, 20/20 HTTP `400` responses.

## Verification Counts

| Run | Result |
| --- | --- |
| `tests/stage/test_stage_bake_cli_engine.py::test_validate_cmd_rejects_path_traversal_and_invalid_models` (alone) | 1 passed |
| `tests/stage/test_stage_bake_decimate.py::test_allocate_budgets_never_exceeds_total_budget_with_many_groups` (alone) | 1 passed |
| `tests/stage/test_stage_bake_recipe.py::test_bake_recipe_from_dict_validates_params_size_and_bools` (alone) | 1 passed |
| `tests/stage/test_stage_importer.py::test_a_missing_filename_header_is_refused` (alone) | 1 passed |
| `tests/stage/test_stage_importer.py::test_bad_parameters_are_400[?beats=3]` (alone) | 1 passed |
| Combined 4 target files (`test_stage_bake_cli_engine.py`, `test_stage_bake_decimate.py`, `test_stage_bake_recipe.py`, `test_stage_importer.py`) | 90 passed |
| Related bake & lean files (`test_stage_bake_library_entry.py`, `test_stage_bake_pack.py`, `test_stage_bake_queue.py`, `test_stage_lean_budgets.py`, `test_stage_lean_gate.py`, `test_stage_lean_integration.py`, `test_stage_lean_profile.py`) | 67 passed |
| `test_stage_server.py` + 2 importer 400 tests | 156 passed, 1 skipped |
