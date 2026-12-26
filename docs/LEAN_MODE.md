# Lean Mode

Lean Mode adapts EntheoLoom Stage to run live projection shows on tiny, low-power laptops and tablets with weak integrated graphics (or no discrete GPU). The projector machine runs **headless** — fullscreen directly to the projector with no local browser or preview — while you run the show from a **smartphone browser** over Wi-Fi or a phone hotspot. Features that fit the hardware run live (capped to tight resolution, frame-rate, VRAM, triangle, and RAM budgets); heavier visual scenes and effects are offered as **pre-baked looping video clips** built offline on a faster machine and transferred in a verified **Lean Pack**.

When Lean Mode is **OFF** (`--lean off`, or `--lean auto` on capable hardware), Stage behaves identically to standard mode.

> [!IMPORTANT]
> **Honesty & target status:** Automated tests verify profile selection, budgets, mesh decimation, capability gating, OpenGL 4.3 fallbacks, QR encoding/decoding, LAN pairing & token rotation, phone UI logic, offline bake recipes/queues, and Lean Pack bundling/verification without a GPU.
> **Partially verified on the physical target device (Dell Venue 11 Pro 7130, `i5-4210Y`, Intel HD Graphics 4200, 4 GB RAM, Win10 Pro `19045.6466`):** hardware probe & `--lean auto` selection, OpenGL 3.3/4.3 S3TC/HAP audit, a **6-minute sustained 3-layer 1280×720 HAP soak** (`30.2–30.4 FPS`, `34.0 ms` p95, `2.9–6.2%` CPU, `386–388 MB` steady Stage RSS, `1.68–1.74 GB` free RAM, `0` throttling), live WASAPI loopback alongside 3 active 720p HAP layers (`30.0 FPS`), and local `/?phone=1&k=<token>` cookie auth have all been verified on hardware.
> **Still UNTESTED ON THE TARGET:** Mini-HDMI external projector fullscreen output, real GPU baking with HAP `ffmpeg`, real phone camera QR scan over phone hotspot / Windows Firewall traversal, and mobile Safari/Chrome touch ergonomics.

---

## See it in Lean Mode

[![Lean Mode live demo rendered on a Dell Venue 11 Pro 7130](media/demo_lean_venue11.webp)](media/demo_lean_venue11.mp4)

**[Watch with sound](media/demo_lean_venue11.mp4)** (32 s · `854x480 @ 30 fps` · rendered directly on a physical **Dell Venue 11 Pro 7130** with `Intel(R) HD Graphics 4200`, `4 GB` RAM, `venue11` preset, `RGBA8` working targets, output Flash Limiter ON, 3 simultaneous `1280x720` HAP starter loops, beat-locked `fade`/`iris`/`aperture` transitions, audio-reactive layer opacity + Lean `hue` / `rgb_split` post-FX, and an original 120 BPM soundtrack).

---

## Deep-Dive Guides

- **Projection mapping on the tablet itself (touch, camera scan, speed test, tablet zip):** [`docs/LEAN_MAPPING.md`](LEAN_MAPPING.md) (not run on the target yet)
- **Core profile, budgets, capability gate & OpenGL 4.3 audit:** [`docs/LEAN_CORE.md`](LEAN_CORE.md)
- **Headless launch, QR pairing, token security & phone control surface:** [`docs/LEAN_PHONE.md`](LEAN_PHONE.md)
- **Offline baking, `.glb` mesh decimation & Lean Pack bundler:** [`docs/LEAN_BAKE.md`](LEAN_BAKE.md)

---

## Step-by-Step Setup: Dell Venue 11 Pro 7130

Target hardware: Dell Venue 11 Pro 7130 (Windows 10 Pro, Intel Core i5-4210Y / i5-4310Y 2c/4t, Intel HD Graphics 4200 with OpenGL 4.3, 4 GB RAM shared with iGPU, 128 GB SSD, Mini-HDMI to a 480p/720p projector, phone browser over LAN/hotspot).

> **Target status:** Live 3-layer HAP playback, WASAPI loopback, OpenGL 4.3/S3TC audit, and 6-minute thermal/RAM headroom have been verified on a physical Dell Venue 11 Pro 7130 (`i5-4210Y`). Mini-HDMI projector output, phone hotspot / Firewall traversal, and touch ergonomics remain **UNTESTED ON THE TARGET** — rehearse end-to-end before a live room.

### 1. Bake heavy scenes on a faster workstation (optional, recommended)

On a machine with a discrete GPU and HAP-capable `ffmpeg`, bake heavy 3D models, fly-through worlds, morph pairs, or show chapters into `854x480` @ `30 fps` (`venue11` preset; HAP aligns to `852x480`):

```powershell
# Bake 3D model camera-move x skin variants
entheoloom bake model temple --moves orbit,hero_tilt,low_sweep --skins none,neon-skin --preset venue11

# Bake a 3D fly-through world
entheoloom bake fly city_street --axis 0 --moves cruise,banked --preset venue11

# Bake a seamless roundtrip morph between two clips or models
entheoloom bake morph clip-a clip-b --mode roundtrip --preset venue11

# Bake chapters from a saved show or themed-show JSON
entheoloom bake chapter stage_state/shows/main_set.json --preset venue11
```

If baking is interrupted, re-running the same command resumes from `<library>/.stage/bake_queue.json` and skips finished items.

### 2. Build and verify a Lean Pack

Package your chosen baked clips, skins, decimated `.glb` models (auto-decimated to `50,000` triangles and `1024 px` textures for `venue11`), shows, and credits sidecars into a portable folder within a disk budget. Anything marked private is excluded automatically:

```powershell
entheoloom pack --out dist/venue11_pack `
  --shows stage_state/shows/main_set.json `
  --models temple,city_street `
  --preset venue11 --budget-mb 2048

entheoloom bake verify-pack dist/venue11_pack
```

(`entheoloom pack` and `entheoloom lean-pack` are identical commands.)

### 3. Copy the pack to the Venue 11 and verify checksums

Copy `dist/venue11_pack` over USB to the Venue 11 Pro, then verify every file's SHA-256 checksum on the target machine:

```powershell
entheoloom bake verify-pack venue11_pack
```

### 4. Connect the Venue 11 to your phone's hotspot (no venue Wi-Fi needed)

> **UNTESTED ON THE TARGET**

1. On your control phone, turn on **Personal Hotspot / Mobile Hotspot** with WPA2 or WPA3 security. Mobile data can stay off (EntheoLoom runs fully offline).
2. On the Venue 11 Pro (Windows 10), join the phone's hotspot and check **Connect automatically**.
3. Open **Windows Settings -> Network & Internet -> Wi-Fi -> [Your Hotspot]** and set the network profile to **Private** so Windows Firewall allows inbound connections on port `8770`. When prompted by Windows Defender Firewall, allow `python.exe` on **Private networks** only.

### 5. Plug in the projector and launch Stage headless in Lean Mode

Connect the Mini-HDMI cable to the projector, verify Windows sees it as display `1` (optional: `entheoloom devices`), then launch:

```powershell
entheoloom --lean on --lean-preset venue11 --headless --qr-overlay --library venue11_pack/library
```

What this single command does:
- Activates the `venue11` Lean profile (`854x480`, `30 fps` cap, `224 MB` VRAM cache cap, `RGBA8` working targets, preview/monitor/MIDI/assistant/senses/recorder/extras off, microphone and webcam strictly blocked, output flash limiter left as the performer set it, opt-in and off by default).
- Applies `--headless`: binds `--host 0.0.0.0`, disables local browser launch (`--no-browser`), disables MIDI (`--no-midi`), and opens fullscreen on the external projector (or sole display).
- Prints the unencrypted-LAN security warning, the LAN phone URL, and a terminal QR code, and draws the pairing QR overlay on the projector output (`--qr-overlay`).

### 6. Pair your phone and run the show

1. Point your phone's camera at the QR code on the projector (or terminal).
2. The link (`http://<lan-ip>:8770/?phone=1&k=<token>`) sets an `HttpOnly` cookie and immediately strips `k` from the browser address bar while opening the mobile-first phone panel (`/?phone=1`).
3. Tap **Status, Telemetry & Pairing -> Projector QR** (or press `Q` on the Venue 11 keyboard) to hide the QR overlay from the audience.
4. Confirm the blue **LEAN · venue11 · 854x480 · 30 fps** banner and its **Capability Gate** summary appear at the top of the phone panel.
5. Perform using **BLACKOUT / RESTORE**, **FREEZE / UNFREEZE**, **Master**, **GO / NOW / CANCEL**, **Scene** columns, color-tinted **Clip** chips, **Transitions**, and the collapsed **Fly-through**, **Theme & Show**, and **Tempo & Sound** sections.

### 7. Disconnect recovery & token rotation

- If your phone locks or drops off Wi-Fi, Stage keeps rendering uninterrupted on the projector (verified in automated disconnect tests; real Wi-Fi/hotspot behaviour is **UNTESTED ON THE TARGET**).
- Unlocking the phone shows the sticky **Stale / Reconnecting** banner and automatically resyncs with exponential backoff (or tap **Retry now**).
- If someone else sees a pairing link or QR, open **Status, Telemetry & Pairing -> Rotate token** to invalidate every other device immediately while keeping your phone connected.

---

## Commands Reference

### Live playback (`entheoloom` / `entheoloom play` / `python -m stage`)

| Flag | Default | Purpose |
|---|---|---|
| `--lean on\|off\|auto` | `auto` | Enable/disable Lean Mode (`auto` stays off unless hardware is weak, low-RAM, or software GL). |
| `--lean-preset venue11\|lean-generic\|off` | auto | Select a named Lean profile (`venue11`: `854x480 @ 30 fps`, `224 MB` cache; `lean-generic`: `960x540` @ `0.85` scale, `256 MB` cache). |
| `--fps-cap N` | preset (`30` in Lean) | Hard frame-rate cap (`15`–`60`, e.g. `24` or `30`). |
| `--allow-audio-input` | off | Opt-in to allow microphone / external USB DJ mixer line-in audio inputs in Lean Mode (strictly off by default). |
| `--host 0.0.0.0` | `127.0.0.1` | Bind the panel to LAN interfaces so a phone can connect. |
| `--no-browser` | off | Do not launch a local browser window. |
| `--headless` | off | Projector-only shorthand: `--host 0.0.0.0` (unless `--host` given), `--no-browser`, `--no-midi`, fullscreen on projector. |
| `--qr-overlay` | off | Display the phone pairing QR overlay on the projector at startup (`Q` or phone hides it). Hidden while BLACKOUT is on. |
| `--no-qr` | off | Do not print the QR code in the terminal. |

### Baking, decimation, and Lean Pack

| Command | Purpose |
|---|---|
| `entheoloom bake model NAME [options]` | Bake a 3D `.glb` model across `--moves` and `--skins` into looping clips. |
| `entheoloom bake fly NAME [options]` | Bake a 3D fly-through world (`--axis 0\|1\|2`, `--moves`, `--skins`). |
| `entheoloom bake morph A B [options]` | Bake A-to-B morph loop (`--mode roundtrip\|ab` or `--pairs`). |
| `entheoloom bake chapter FILE.json [options]` | Bake chapters from a themed-show or Stage show JSON. |
| `entheoloom bake status [--json]` | Show persistent queue progress and remaining library size budget. |
| `entheoloom bake decimate IN.glb OUT.glb` | Pure-NumPy `.glb` mesh decimation + Pillow embedded texture resize (keeping skin UVs). |
| `entheoloom pack --out DIR [options]` | Alias for `entheoloom lean-pack`: bundle clips, decimated models, shows, and credits with manifest + SHA-256 checksums. |
| `entheoloom bake verify-pack DIR` | Verify every file size, path safety, SHA-256 digest, and budget in a Lean Pack. |
| `entheoloom lean-pack verify DIR` | The same check under the other name. |
| `entheoloom lean status [--preset NAME] [--library DIR] [--json]` | Look only: the saved Lean setting, the preset's limits, every feature as ON, DEGRADED or OFF with the reason, and each clip and 3D model as `live-ok`, `baked-only` or unavailable. |
| `entheoloom lean check [--preset NAME] [--library DIR \| --pack DIR] [--json]` | The same as a yes or no: it exits 1 when something must be baked first or a pack is damaged. Run it on a pack before you travel. |

---

## What Works Live, Degraded, Baked-Only, or Unavailable (`venue11`)

Every feature and item below is classified by `stage.lean.gate.CapabilityGate` and exposed in `/api/live`, `/api/meta`, `/api/lean`, MCP `stage_state`, and the phone panel's Capability Gate readout.

| Feature / Item | Status in `venue11` | Class | Notes |
|---|---|---|---|
| **Output flash limiter** | unchanged | `live-ok` | Lean never switches it on or off: it stays the performer's opt-in switch (off by default). When on, Lean never weakens it and keeps its floating-point measurement targets. |
| **Hap / baked video loops** (<= 480p, within clip VRAM cap) | **ON** | `live-ok` | Up to `3` active layers, `224 MB` texture cache cap (`RGBA8` working targets). |
| **Output resolution & frame rate** | **DEGRADED** | `live-ok` | Capped to `854x480` at `30 fps` (or `--fps-cap 24`). |
| **Projection mapping** | **ON** | `live-ok` | Surfaces are drawn within `960x540` and stretched once; looks, layers and that size are turned down before pictures come late, the mapping never ([LEAN_MAPPING.md](LEAN_MAPPING.md)). **Verified on Venue 11 Pro (`1280x720` Mini-HDMI):** holds `29.3–29.4 fps` up to 3 loops + 4 flat surfaces + simple room look. |
| **Cheap single-pass post-FX** (color/key/hue/etc.) | **DEGRADED** (`cheap-only`) | `live-ok` | Max `2` effects per owner; multi-pass & feedback effects blocked. |
| **3D `.glb` models & skins** | **DEGRADED** (`single-pass`) | `live-ok` | Single-pass shading (aura shells & model bloom off); `<= 50,000` triangles (auto-decimated via pure NumPy), `<= 1024 px` textures, `150,000` draw-triangle cap, background corridor search off. |
| **Basic transitions** (`cut`, `fade`, `iris`, `aperture`) | **ON** | `live-ok` | Run live normally. |
| **Heavy transitions** (`morph`, `soup`, `dive`, `blocks`) | **DEGRADED** (`-> fade`) | `live-ok` | Degrade cleanly to crossfade (`fade`) live; bake with `entheoloom bake morph` when you want true morphs. |
| **Heavy post-FX** (`glow`, `blur`, `blur_dir`, `blur_radial`, `fly_torus`, `trails`, `infinite_zoom`, `kaleido_polar`) | **OFF** | `baked-only` | Blocked live; bake into a loop or pick a `baked` library clip. |
| **Heavy procedural 3D scenes** (`ascend_portal`, `glass_torus`, `hilbert_torus`, `twirl_tunnel`, `sacred_lotus`, `hyper_cube`, `plasma_nebula`, `fractal_temple`) | **OFF** | `baked-only` | Blocked live; capability gate links matching `baked`-tagged library loops. |
| **Live fluids** (generators `liquid`, `smoke`; effects `ripples`, `apart`) | **DEGRADED** (`-> flow-lean`) | `live-ok` | Small fields, budget 8 ms each (estimated, not measured on the tablet); step down by themselves: `lean`, `lean-light`, `lean-least`. See [FLOW_SCENES.md](FLOW_SCENES.md). |
| **Other live smoke / particle effects** (morph smoke) | **OFF** | `baked-only` | Use pre-baked particle/smoke Hap loops. |
| **Oversized clips / un-decimatable models** (> 400k source tris or over clip VRAM cap) | **OFF** | `baked-only` | Gate reports exact reason + baked alternative; `BakeQueue` refuses over-budget bakes before rendering. |
| **Relief / bump skins** | **OFF** (`flat-skin`) | `unavailable` | Forced flat (`relief = 0.0`) to save iGPU fillrate. |
| **Depth selections & depth maps** | **OFF** (`-> all`) | `unavailable` | Degrades to `all` selection to save depth-map VRAM. |
| **Local preview & monitor thumbnails** | **OFF** | `unavailable` | Disabled to avoid extra FBO passes and GPU readbacks; phone panel skips `/monitor/*.jpg` and `/thumb/*` polling. |
| **MSAA** | **OFF** | `unavailable` | Stage uses `samples=0`; kept `0` in Lean Mode. |
| **MIDI, local LLM / Assistant, Senses, Recorder, Extra outputs, Spout output** | **OFF** | `unavailable` | Disabled by default in `venue11` to keep RAM under `1200 MB` and CPU free. MIDI starts when somebody chooses an instrument on the Play along card ([PLAY_ALONG.md](PLAY_ALONG.md)). |
| **Live hands** | **OFF** | `unavailable` | Not made at all in Lean Mode: no camera, no model file, no networks. A Lean Pack holds clips and models only; the view says "Live hands needs the full program". |
| **Microphone & webcam access** | **OFF (strictly blocked by default)** | `unavailable` | The camera is never opened in Lean Mode, unless you allow it for mapping: per session, with a notice, off again by itself ([LEAN_MAPPING.md](LEAN_MAPPING.md)). The microphone in the same way for [Play along](PLAY_ALONG.md) only. Otherwise microphones/line-in are blocked by default (saved mic inputs are sanitized to `none`); pass `--allow-audio-input` explicitly to enable external USB DJ mixer line-in. |

---

## Measured Numbers vs. Untested on the Target

| Metric | Value / Evidence | Scope |
|---|---|---|
| Procedural scenes on discrete GPU (existing baseline in `README.md`) | 2–5 ms/frame for 6 scenes; 12–17 ms/frame for `hyper_cube` & `fractal_temple` at `1280x720` on GTX 1650 Ti | Measured on GTX 1650 Ti (not the Venue 11 Pro) |
| Phone live packet `lean` block size | Compact JSON summary (< 3.5 KB verified in `tests/stage/test_stage_lean_gate.py`) | Measured in unit test |
| Phone telemetry polling rate | `4 Hz` default (`250 ms`), configurable `1–15 Hz`; drops to `>= 2000 ms` when tab is hidden (`tests/stage/test_stage_phone_logic.py`) | Measured in Node unit test |
| Pure-Python QR encoder | ISO/IEC 18004 Versions 1–10 verified against an independent GF(256) RS + BCH decoder (`tests/stage/test_stage_phone_pairing.py`) | Verified in unit test |
| Pure-NumPy `.glb` decimation | Reduces synthetic 800–3,200 triangle meshes cleanly to target budget while preserving UVs, unit normals, colors, and glows (`tests/stage/test_stage_lean_budgets.py`, `tests/stage/test_stage_bake_decimate.py`) | Verified on synthetic meshes; production meshes **UNTESTED ON REAL ASSETS** |
| Real GPU baking (`StageCompositorRenderer` + HAP `ffmpeg`) | Structural fake-Compositor / fake-`Popen` tests only | **NOT RUN ON GPU** |
| Dell Venue 11 Pro 7130 OpenGL 4.3 / S3TC / HAP audit & hardware probe | `Intel(R) HD Graphics 4200` (`OpenGL 3.3.0 - Build 20.19.15.4835`), `0.210 ms/pass` micro-bench (`gpu_score=1.67`, `cpu_score=4.0`), all 13 GL audit checks green (`s3tc_hap=ok`, `GL_MAX_TEXTURE_SIZE=16384`, `GL_MAX_ARRAY_TEXTURE_LAYERS=2048`), `--lean auto` auto-selected `venue11` | **Verified on physical Venue 11 Pro 7130** (`i5-4210Y`, 4 GB RAM, Win10 Pro `19045.6466`) |
| Dell Venue 11 Pro 7130 live 3-layer 720p HAP soak (6 min + 15s crossfades + Flash Limiter + 4 Hz phone poll) | `30.24–30.36 FPS` mean (`29.7–29.9` p05, `28.5` min), `34.0 ms` mean p95 frame time, `2.9%` steady / `6.2%` crossfade 4-thread CPU, `210.9 / 224 MB` VRAM cache, `0` API errors; live WASAPI loopback + 3 active 720p HAP layers verified at `30.00 FPS` (`audio_level_mean=0.804`) | **Verified on physical Venue 11 Pro 7130** (headless hidden GL window; Mini-HDMI fullscreen still **UNTESTED ON THE TARGET**) |
| Whole-process RSS under `< 1.2 GB` on 4 GB Windows 10 shared RAM | `386–388 MB` steady Stage `python.exe` RSS (`545 MB` transient clip-preload peak, zero leak over 6 min), `1,680–1,741 MB` mean system Free RAM (`1,583 MB` min) | **Verified on physical Venue 11 Pro 7130** |
| Haswell-Y (`i5-4210Y`) thermal throttling under 6-min 3-layer live load | `1,500 MHz` locked across 21/22 samples (`0` throttled samples via Win10 `CallNtPowerInformation`) | **Verified on physical Venue 11 Pro 7130** (with AC power + ThrottleStop `-40 mV` / `PL1=10W`) |
| Real phone camera QR scan, phone hotspot / Windows Firewall, finger mapping ergonomics (`touchmap.js`), tablet camera room scan | Localhost `/?phone=1&k=<token>` cookie auth (`200 OK`), static security, and Node logic tests verified; `1280x720` Mini-HDMI projection mapping speed test verified (`29.3–29.4 fps` up to 3 loops + `room`); field Wi-Fi/hotspot, touch mapping, and camera scan pending | **UNTESTED ON THE TARGET** |
