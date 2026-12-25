# Headless Run & Phone Control Surface (Lean Mode)

Run EntheoLoom Stage headless on a compact projector machine (such as a Dell Venue 11 Pro connected to a portable projector over Mini-HDMI) and control the show from a smartphone browser on the same local network or phone hotspot.

> **Honesty note:** Automated unit and localhost integration tests verify the QR encoder, server auth/LAN URL/token rotation, headless CLI flags, disconnect survival, and phone UI logic. Real target hardware (Dell Venue 11 Pro 7130, Mini-HDMI projector output, real phone cameras, real Wi-Fi / phone hotspots, and mobile browser touch ergonomics) is **UNTESTED ON THE TARGET**.

---

## 1. One-Command Headless Launch

By default, Stage binds only to `127.0.0.1` (loopback). It listens on the LAN **only** when you explicitly ask for it:

```powershell
# One-command headless projector launch (binds 0.0.0.0, no browser, no MIDI, fullscreen on projector)
.\entheoloom --headless

# Same, and show the pairing QR code directly on the projector until dismissed
.\entheoloom --headless --qr-overlay

# Explicit flags (equivalent when picking display 1 manually)
.\entheoloom --host 0.0.0.0 --no-browser --no-midi --monitor 1
```

Or directly via Python:

```powershell
python -m stage --headless --qr-overlay
```

### Flags

| Flag | Default | What it does |
|---|---|---|
| `--host 0.0.0.0` | `127.0.0.1` | Bind the control panel to all interfaces so a phone on the LAN can connect. Prints a two-line security warning. |
| `--no-browser` | off | Do not launch a local desktop browser on the projector machine. |
| `--headless` | off | Convenience flag for projector-only setups: sets `--host 0.0.0.0` (unless `--host` was given), `--no-browser`, `--no-midi`, and fullscreen on the external projector (display 1 if 2+ displays exist, else display 0) unless `--monitor` or `--windowed` is passed. |
| `--qr-overlay` | off | Show the pairing QR overlay on the projector output at startup (hide it from the phone or by pressing `Q` in the output window). |
| `--no-qr` | off | Suppress printing the ASCII/Unicode QR code in the terminal. |

---

## 2. Pairing, QR Codes, and Token Security

When bound to a LAN address (`--host 0.0.0.0` or `--headless`), Stage:

1. **Resolves the machine's LAN IPv4 address** (preferring the active default route and RFC 1918 private addresses like `192.168.x.x` / `10.x.x.x` / `172.16-31.x.x`, never `127.0.0.1` when a LAN interface is up).
2. **Prints a clear warning** that anyone on the network with the link can control the show and that traffic travels over plain HTTP (unencrypted).
3. **Prints both links and a scannable terminal QR code** for the phone URL (`http://<lan-ip>:<port>/?phone=1&k=<token>`), using Unicode half-blocks on UTF-8 terminals or pure ASCII (`##`) fallback.
4. **Optionally shows the QR on the projector output** when requested via:
   - Startup flag `--qr-overlay`
   - Keyboard `Q` in the output window
   - Phone panel: **Status, Telemetry & Pairing -> Projector QR**
   - Desktop panel: **Setup -> Phone & Pairing -> Projector QR overlay**
   - Authenticated API: `POST /api/pairing/overlay` with `{"on": true}` / `{"on": false}` / `{"toggle": true}`

   The projector QR overlay is drawn **after** performance recording and monitor readback, so the QR code (and its token) never appears in recorded MP4 files or `/monitor/output.jpg`.

### Security Model & Token Rotation

- **Query token stripped immediately:** Opening `/?phone=1&k=<token>` sets an `HttpOnly; SameSite=Strict` cookie (`stage_token`, holding a separate secret that cannot open `/api/*`) and responds `302 Location: /?phone=1`, removing `k` from the browser address bar while preserving `?phone=1`.
- **Host & Origin checks:** DNS rebinding and cross-site requests are refused (`403`). When bound to `0.0.0.0`, the server refreshes its allowed local LAN addresses on a host miss (rate-limited to once every 10 s), so switching networks works without restarting.
- **Token never logged:** Tokens are not written to Python `logging`, `settings.json`, the session log, or frame logs. While a show runs, `entheoloom.run.json` in the state folder holds the panel's address with its key, for `entheoloom ctl` and for a second start of the installed program. Only your own account and the system can open it, and it is deleted when the show ends. The panel's address is also printed where Stage was started; the installed program keeps that text in its own `logs` folder.
- **Rotate token anytime:** Tap **Rotate token** in the phone panel (or Desktop **Setup -> Phone & Pairing**, or `POST /api/pairing/rotate`). Both the API token and cookie secret are immediately replaced:
  - The authenticated phone that requested rotation receives the new token and cookie seamlessly so it stays connected.
  - Every other device holding the old link or cookie immediately receives `403`.
  - If the projector QR overlay is on, it automatically regenerates with the new token.

---

## 3. Venue Setup with a Phone Hotspot (No Venue Wi-Fi)

> **UNTESTED ON THE TARGET:** The hotspot procedure below has not been field-tested on the Dell Venue 11 Pro 7130 with a physical phone and projector. Test it before a live show.

When performing where there is no trusted Wi-Fi router:

1. **Create a dedicated hotspot on your control phone:**
   - Enable Personal Hotspot / Mobile Hotspot on the phone with WPA2/WPA3 security.
   - Mobile data does not need to be on (Stage needs no internet access).
2. **Connect the projector machine to the phone's hotspot:**
   - Join the hotspot from Windows Wi-Fi settings and tick **Connect automatically**.
   - Set the network profile to **Private** in Windows Settings so Windows Firewall allows inbound connections on port `8770` (allow `python.exe` on Private networks when prompted).
3. **Connect the projector and start Stage headless:**
   ```powershell
   .\entheoloom --headless --qr-overlay
   ```
   Stage detects the hotspot subnet IP (typically `192.168.43.x` on Android or `172.20.10.x` on iOS) and shows the pairing QR code on the projector.
4. **Scan and go live:**
   - Point the phone's camera at the QR code (or type the printed LAN URL).
   - Once the phone panel opens, expand **Status, Telemetry & Pairing** and tap **Projector QR: Off** to clear the QR from the audience screen.
5. **If your phone locks or disconnects mid-set:**
   - Stage keeps rendering and projecting on the projector machine without interruption.
   - When you unlock your phone, the **Stale / Reconnecting** banner automatically retries with exponential backoff (or tap **Retry now**) and resyncs the current state.

---

## 4. Phone Control Surface (`?phone=1`)

The phone panel (`stage/panel/phone.js`, `stage/panel/phone.css`) is auto-selected on small touch screens (`<= 768 px` with a coarse pointer, or `<= 640 px` with touch input), or explicitly via `?phone=1`. Use `?phone=0` or the **Desktop** button in the top bar to switch to the full desktop layout.

### Essentials First (Always Visible)

- **Stale / Reconnect Banner:** Appears immediately when polling drops or goes stale, showing retry backoff and a **Retry now** button (or **Reload** if the token was rotated or Stage restarted).
- **Status Bar & Lean Badge:** Connection dot, BPM, FPS / p95 frame time, playing summary, and **Desktop** switch. If the engine reports a `lean` object in live/stage state, a compact **LEAN** badge displays its preset, resolution, FPS cap, cache/memory, or software-GL status; if `lean` is absent, nothing is rendered.
- **Safety & Master:** BLACKOUT also hides the pairing QR code on the projector until it ends. Large touch **BLACKOUT / RESTORE** and **FREEZE / UNFREEZE** buttons plus a wide touch **Master** fader (highlights red at 0%).
- **Scene & Clip Launch:** Large **GO**, **NOW**, and **CANCEL** buttons, Deck tabs, a **Scene (Column)** grid with a **Tap: Cue / Tap: Launch** toggle, and color-tinted **Clip** chips per layer with per-layer **Stop** buttons.
- **Transitions:** Touch selectors for **Launch on** unit, **Transition** kind, and **Length** (beats).

### Collapsed Sections (Tap to Expand)

- **Fly-through (Move / Look):** Reuses `stage/panel/fly.js` to provide side-by-side 2D touch pads for **Move** (`lane_x`, `lane_y`) and **Look** (`look_x`, `look_y`), double-tap to center, **Fly On/Off**, **Center**, **Speed**, and **Roll** for the active 3D model clip.
- **Theme & Show:** Full Show (`showpilot`) Start/Stop/Hand back, Calm/Flow/Peak style, scene cadence, optional Assistant theme prompt (when enabled), and saved show loader.
- **Tempo & Sound:** Big **TAP**, **RESYNC**, **1/2**, **2x**, BPM display, and compact sound/onset meter.
- **Status, Telemetry & Pairing:** Detailed health & Lean readout, configurable telemetry rate (`2 / 4 / 8 / 15 Hz`, automatically lowered to `<= 0.5 Hz` when the browser tab is hidden), manual on-demand output snapshot button, **Projector QR** toggle, and **Rotate token**.

### Low-Overhead & Safe-Retry Guarantees

- **No heavy media by default:** Phone mode disables continuous `/monitor/*.jpg` polling and `/thumb/*` fetches on load, keeping Wi-Fi traffic and GPU readback minimal.
- **Throttled telemetry:** Defaults to `4 Hz` (`?rate=N` to override on launch, `1..15 Hz`), dropping to `>= 2000 ms` intervals while hidden.
- **Safe action retries:** Idempotent state-setting actions (`set`, `blackout` with explicit `on`/`off`, `freeze` with explicit `on`/`off`, `showpilot`, `settings`, `bpm`) are safely retried if a packet drops; timing-sensitive actions (`go`, `launch_cell`, `tap`, `resync`) and non-idempotent toggles/edits are never replayed late.

---

## 5. Verification Status

| Area | Verified by Automated Tests | Status on Target Hardware |
|---|---|---|
| Pure-Python QR encoder (Versions 1–10, ISO/IEC 18004 RS + BCH decode) | `tests/stage/test_stage_phone_pairing.py` | **UNTESTED ON THE TARGET** (real camera scan) |
| LAN address selection, token redaction, `PairingState` | `tests/stage/test_stage_phone_pairing.py` | **UNTESTED ON THE TARGET** (real hotspot subnet) |
| LAN `StageServer.url`, `?phone=1` redirect, pairing API, token rotation, zero log leaks | `tests/stage/test_stage_phone_server.py` | **UNTESTED ON THE TARGET** |
| Headless flags (`--headless`, `--qr-overlay`), fullscreen display choice, QR overlay hook, phone disconnect survival | `tests/stage/test_stage_phone_headless.py` | **UNTESTED ON THE TARGET** (real Dell Venue 11 Pro / Mini-HDMI) |
| Phone mode detection, telemetry throttling/hidden rate/backoff, safe retry, Fly pad mapping, defensive Lean formatting | `tests/stage/test_stage_phone_logic.py` | **UNTESTED ON THE TARGET** |
| Phone panel assets, static security checks, JS syntax, contract commands | `tests/stage/test_stage_phone_ui.py`, `tests/stage/test_stage_panel_static.py` (static subset) | **UNTESTED ON THE TARGET** (real mobile Safari/Chrome touch) |
