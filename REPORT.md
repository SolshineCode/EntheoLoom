# Lean Phone Stream Report (`lean-phone`)

## What Was Built

1. **Pure-Python QR Code Encoder & Pairing Module (`stage/pairing.py`)**
   - Zero-dependency ISO/IEC 18004 QR code encoder (Byte mode, Versions 1–10, Error Correction Level L, GF(256) Reed-Solomon, multi-block interleaving, BCH(15,5) format info, BCH(18,6) version info, and all 8 ISO mask penalty evaluations).
   - Terminal QR renderer (`render_ascii`, `terminal_qr`) using Unicode half-blocks (`█`/`▀`/`▄`/` `) on UTF-8 terminals with pure-ASCII (`##`) fallback for legacy consoles.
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
  - `tests/stage/test_stage_phone_pairing.py`: **13 passed** (includes an independent ISO/IEC 18004 QR decoder verifying GF(256) RS syndromes and BCH format/version codes across Versions 1–10)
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
