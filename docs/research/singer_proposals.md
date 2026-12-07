# Additive Proposals for Stage: Johnathan Singer-Style Visionary Live Visuals

*Prepared as Part B of `research/neon_singer/`. Every proposal below is strictly **additive** and **optional** — no existing effect, generator, driver, transition, file format, or workflow in Stage or Loop Studio is altered or broken.*

*GPU target: NVIDIA GTX 1650 Ti (4 GB VRAM, laptop Max-Q class), 1920×1080 @ 60 Hz (16.6 ms frame budget; aiming for ≤ 3–6 ms per real-time generative world and ≤ 0.5–1.5 ms per post effect so 2–3 layers + glow + flash limiter hold 60 fps comfortably).*

---

## Ranking Summary

| Rank | Proposal | Category | Size | Implemented in `code\`? |
|---|---|---|---|---|
| **1** | `gen:fractal_temple` + 6-DOF Free-Fly Camera (`camera_fly.py`) | Generator + Camera Integrator | M | **Yes** |
| **2** | Waypoint Journey System (`journey.py`) + `journey` Driver | Transport / Composition Add-on | M | **Yes** |
| **3** | `gen:sacred_portal` — Focal-Anchor Sacred Geometry & Nebula World | Generator | M | **Yes** |
| **4** | `hall_grade` — Dark-Hall Fog, Velvet Black, Split-Tone & Vignette | Effect | S | **Yes** |
| **5** | `soup_warp` — Organic "Psychedelic Soup" Curl Relief & Symmetry | Effect | S | **Yes** |
| **6** | `breath` Driver — 2nd-Order Spring Sub-Bass & Organic Drift | Driver Kind | S | **Yes** |
| **7** | Loop Studio Look: `fractal_vault` (Exact-Closing 3D Temple Loop) | Loop Studio Look | S | **Yes** |
| **8** | `luma_soup` Transition — Multi-Scale Curl-Warped Luma Dissolve | Transition | M | Design only |
| **9** | "Pilot" Touchscreen Flight Pad & Gamepad Bridge | Panel View + Input | M | Design only |
| **10** | Smooth MIDI Flight Targets & 7-Bit De-Stepping Filter | MIDI Extension | S | Design only |
| **11** | Ambient Free-Phrase Mode & Long Seconds Transitions | Clock / Panel Preset | S | Design only |
| **12** | Bus A↔B Auto-Glide & Generator Safe-World Failover | Transport / Safety | S | Design only |

---

## Proposal 1: `gen:fractal_temple` — Real-Time 3D Raymarched Fractal Cathedral + 6-DOF Free-Fly Camera

- **Singer technique:** Perpetual forward/inward travel through deep 3D architectural/fractal spaces with slow glides, organic detail zooms, and atmospheric depth (`research.md` §3.2 #2, #5; §5 Julius Horsthuis Mandelbox/KIFS fractal cinema).
- **What the performer sees and does:** Places `gen:fractal_temple` in any grid cell just like `gen:rings`. On screen: an infinite, cathedral-like folded 3D fractal architecture carved with glowing geometric veins receding into dark, tinted atmospheric fog. The performer can either let it cruise gently forward on the beat/seconds clock, steer freely in 6-DOF (`yaw`, `pitch`, `roll`, forward/reverse `speed`, strafe) from a gamepad, MIDI knobs, or touch XY pad, or morph the entire geometry continuously (`fold`, `morph`, `scale`) from airy gothic arches into dense alien filigree — zero loop seams, zero disk/VRAM clip decoding cost.
- **Where it plugs into Stage:**
  - `stage/effects.py`: add `"fractal_temple"` to `GENERATORS`.
  - `stage/render/shaders.py`: add `"fractal_temple"` GLSL fragment body to `GENERATORS`.
  - `stage/render/compositor.py`: in `_gen_draw()`, pass `cam_pos` (`vec3`) and `cam_rot` (`vec3`, yaw/pitch/roll) from draw dict (falling back to the generator's own `cam_x..roll` params if no camera integrator is attached).
  - `stage/camera_fly.py` (new pure-Python module): `FlyCamera` class storing inertial 6-DOF state, ticked inside `Transport._advance()` (or per-slot state in `Transport._Play`) whenever a slot uses a free-fly generator.
- **Data added:**
  - **Generator params** (`clip/<d>/<l>/<c>/gen/<name>`):
    - `speed` (`-4..4`, default `0.35`): cruise speed along look vector (units per 4 beats)
    - `cam_x` (`-16..16`, default `0.0`), `cam_y` (`-16..16`, default `0.0`), `cam_z` (`-16..16`, default `0.0`): camera offset / position
    - `yaw` (`0..1`, default `0.0`, `wrap=True`), `pitch` (`-0.24..0.24`, default `0.0`), `roll` (`-0.5..0.5`, default `0.0`): look orientation in turns
    - `fov` (`0.4..1.8`, default `1.05`): vertical field of view in radians
    - `fold` (`0.65..1.45`, default `1.02`): KIFS folding scale (controls architectural openness vs. intricate density)
    - `morph` (`0..1`, default `0.25`): continuous structural twist & pillar-to-vault morph
    - `fog` (`0.05..1.0`, default `0.48`): exponential distance fog density (keeps dark negative space)
    - `glow` (`0..1.5`, default `0.65`): volumetric proximity/edge emission intensity
    - `hue` (`0..1`, default `0.58`, `wrap=True`): primary palette hue anchor
    - `palette_spread` (`0..1`, default `0.45`): colour harmony span (0 = monochrome temple, 0.45 = indigo/gold/teal)
    - `detail` (`0..1`, default `0.65`): iteration/step quality dial (lets operator trade detail for framerate on dense stacks)
  - **Commands:** `fly_steer {layer, throttle?, strafe_x?, strafe_y?, yaw_rate?, pitch_rate?, roll_rate?, brake?}` (transient velocity input, non-undoable, decays smoothly with damping); `fly_reset {layer}`.
  - **Plan fields:** optional `camera: {pos: [x,y,z], yaw, pitch, roll}` on generator draws.
- **Performance cost (GTX 1650 Ti @ 1080p):** Estimated **2.5–6.5 ms** at 1080p depending on `detail` (48–72 adaptive raymarch steps with Lipschitz-safe over-relaxation and early fog bailout; measured ranges reported in `SUMMARY.md` after running `code/render_check.py`). Zero extra VRAM (reuses `C0`).
- **Risks:** Raymarching into a solid wall produces flat close-up fog; mitigated by a smooth camera collision repulsion / radial corridor carve (`min_clear`) around the camera ray origin AND gentle near-clip fade so the view never hits black polygons. High `detail` stacked with 3 other heavy layers could exceed 16.6 ms at 1080p; mitigated by the drivable `detail` param and running Stage at 720p program size when multi-layering.
- **How to test:** Compile and render on hidden moderngl context (`code/render_check.py`), verify non-NaN/non-black frames across `fold`/`morph`/`yaw`/`pitch`/`detail` sweep, visually inspect `sheets/fractal_temple.png`, benchmark 720p/1080p GPU time, and unit-test `FlyCamera` inertia, clamping, roll auto-level, and serialization (`code/test_singer_addons.py`).
- **Size:** **M** (1–2 days to integrate with transport & panel controls).

---

## Proposal 2: Waypoint "Journey" System (`stage/journey.py`) + `journey` Driver

- **Singer technique:** Multi-minute continuous visual narratives (10–60 minutes) gliding organically between worlds, where the performer rides the pace by ear — slowing to near-stillness during ambient breaks, pushing forward on builds, or reversing briefly on scratches (`research.md` §3.1, §3.2 #1, #6, #7; §6).
- **What the performer sees and does:** Defines a named **Journey** made of 2–32 **Waypoints** (snapshots of any subset of Stage control paths: camera coordinates, fractal `fold`/`morph`, `hue`, `hall_grade` darkness, layer opacities). During a live set, instead of manually juggling 12 sliders at once, the performer rides ONE **Throttle/Rate** fader (`-4..4`, default `1.0`, or `0` to hover in a beautiful spot) or scrubs **Position** (`0..1`) directly. Waypoints interpolate via C1-continuous Catmull-Rom splines (with shortest-arc wrapping for cyclic controls like `yaw` and `hue`!). Touching any driven slider by hand temporarily takes over that parameter cleanly; pressing `Release` glides it back onto the journey curve over 2 seconds.
- **Where it plugs into Stage:**
  - `stage/journey.py` (new pure-Python module, parallel to `stage/timeline.py`): `Journey`, `Waypoint`, `JourneyPlayer`.
  - `stage/drivers.py`: add optional `"journey"` driver kind reading `signals["journey:<name>:<channel>"]` (or direct base-value override in `Transport.tick()`, identical to `timeline.py` automation takeover!).
  - `stage/model.py` / `stage/engine.py`: store optional `journeys` list in show JSON (default `[]`; old shows load unchanged), plus commands `journey_add/set/remove`, `journey_waypoint_add/update/remove`, `journey_play/pause/rate/seek/capture`.
- **Data added:**
  - **Journey object:** `{id, name, mode: "beats" | "seconds", loop: "clamp" | "loop" | "pingpong", rate: -4..4 (default 1.0), position: 0..1, tension: 0..1 (default 0.5), waypoints: [{id, name, pos: 0..1, hold: 0..1, values: {path: float}, wrap_paths: [path]}]}`.
  - **Commands:** `journey_capture {id, name, paths[]}` (snapshots current live control values into a new waypoint in one tap!), `journey_rate {id, rate}`, `journey_seek {id, position}`, `journey_jump {id, waypoint_id, glide_s}` (smoothly glides to any named world over N seconds).
  - **Live packet key:** `journey: {active_id, playing, position, rate, current_waypoint, next_waypoint, progress_to_next, overrides: [path]}`.
- **Performance cost (GTX 1650 Ti @ 1080p):** Pure Python spline evaluation on 8–32 parameters takes **< 0.05 ms CPU** per frame, **0 ms GPU**.
- **Risks:** Conflicting with `stage/timeline.py` if both automate the same control path; mitigated by the same manual-takeover rule (`timeline` / hand wins if touched later) and documenting Journey as an alternative free-paced mode to bar-locked Timeline.
- **How to test:** Pure-Python unit tests (`code/test_singer_addons.py`): Catmull-Rom endpoint/midpoint accuracy, shortest-arc wrap across `0.95 -> 0.05` for hue/yaw, forward/reverse/pause rate integration, pingpong & loop boundaries, hold plateaus, hand-override & smooth release, and JSON round-trip.
- **Size:** **M** (1–2 days including panel UI strip).

---

## Proposal 3: `gen:sacred_portal` — Focal-Anchor Sacred-Geometry Sanctuary & Volumetric Nebula World

- **Singer technique:** Compositional stillness at the central sacred anchor while luminous internal veins and cosmic mist breathe around it (`research.md` §3.2 #3, #4, #5; §2.1 Mettle Mantra / FLUX volumetric nebulae).
- **What the performer sees and does:** Places `gen:sacred_portal` in a grid cell (often on Layer 2 with `add` or `screen` over `gen:fractal_temple` or a dark video loop, or solo during a seated ambient opener). On screen: a translucent 3D raymarched sacred-geometry shrine — nested rotating golden-ratio polyhedral/toroidal rings and an iridescent glowing mandala core suspended inside layered volumetric cosmic mist against deep obsidian darkness. The centre holds steady (no seasick camera tumbling) while internal energy pulses gently with bass (`breathe`) and symmetry/complexity (`symmetry`, `rings`, `nebula`, `morph`) evolve smoothly.
- **Where it plugs into Stage:**
  - `stage/effects.py`: add `"sacred_portal"` to `GENERATORS`.
  - `stage/render/shaders.py`: add `"sacred_portal"` GLSL fragment body to `GENERATORS`.
- **Data added:**
  - **Generator params** (`clip/<d>/<l>/<c>/gen/<name>`):
    - `speed` (`-4..4`, default `0.4`): slow inward pulse & rotation rate (cycles per 4 beats)
    - `symmetry` (`3..16`, default `8`, `kind="int"`): radial fold order of the sacred shrine
    - `morph` (`0..1`, default `0.35`): blends between crystal torus-knot cathedral and lotus-starflower lattice
    - `nebula` (`0..1`, default `0.55`): volumetric cosmic mist density behind and around the anchor
    - `breathe` (`0..1`, default `0.30`): radial expansion / contraction amplitude (ideal target for the `breath` driver!)
    - `depth` (`0.5..3.0`, default `1.4`): camera pullback distance (pull in to fly *through* the portal!)
    - `tilt_x` (`-0.5..0.5`, default `0.0`), `tilt_y` (`-0.5..0.5`, default `0.0`): gentle parallax orbit angles
    - `glow` (`0..1.5`, default `0.75`): core & filigree radiance
    - `hue` (`0..1`, default `0.78`, `wrap=True`), `hue_span` (`0..1`, default `0.35`): cohesive two-colour harmony
    - `darkness` (`0..1`, default `0.55`): outer negative-space falloff for dark-hall projection
- **Performance cost (GTX 1650 Ti @ 1080p):** Estimated **1.8–4.5 ms** at 1080p (compact 36-step volumetric + SDF accumulation loop, no heavy 4D noise; measured in `SUMMARY.md`). Zero extra VRAM.
- **Risks:** Over-bright centre if stacked additively at `glow > 1.2`; mitigated by Stage's existing `soft_highlights` shoulder in `FINAL` and keeping default `glow = 0.75` with generous dark margin.
- **How to test:** Compile and render contact sheets via `code/render_check.py` (`sheets/sacred_portal.png`), verify smooth symmetry transitions, velvet-black edges (`darkness=0.8`), and benchmark at 720p/1080p.
- **Size:** **S–M** (a few hours to drop into `effects.py` + `shaders.py`).

---

## Proposal 4: `hall_grade` Effect — Dark-Hall Atmospheric Fog, Velvet-Black Grading & Theatre Vignette

- **Singer technique:** Treating darkness and negative space as primary artistic materials in a dark concert hall (like Arlene Schnitzer), holding a cohesive multi-minute colour narrative, and melting the rectangular screen edges into the venue architecture (`research.md` §1, §3.2 #5, #6).
- **What the performer sees and does:** Drops `hall_grade` onto `comp/fx` (master output chain) or any individual layer. Four musical gestures in one cheap pass: (1) **Black Lift/Toe (`velvet`)** crushes muddy dark-grey video noise into true projector obsidian without eating mid-tones; (2) **Split-Tone Narrative (`shadow_hue`, `highlight_hue`, `grade`)** pulls shadows toward deep indigo/plum/teal and highlights toward warm amber/gold/cyan so disparate clips immediately look like one unified world; (3) **Theatre Vignette (`vignette`, `vig_soft`)** softly feathers the outer rectangle into darkness; (4) **Atmospheric Haze (`fog`, `fog_depth`)** adds soft distance fog — automatically using the clip's depth map (`sel_depth`) when a depth selection is active, or radial vanishing-point distance otherwise!
- **Where it plugs into Stage:**
  - `stage/effects.py`: add `"hall_grade"` to `EFFECTS`.
  - `stage/render/shaders.py`: add `"hall_grade"` body to `EFFECTS`.
  - `stage/render/compositor.py`: add neutral early-out in `NEUTRAL["hall_grade"]`.
- **Data added:**
  - **Effect params:** `velvet` (`0..1`, default `0.25`), `grade` (`0..1`, default `0.35`), `shadow_hue` (`0..1`, default `0.66`, `wrap=True`), `highlight_hue` (`0..1`, default `0.11`, `wrap=True`), `fog` (`0..1`, default `0.20`), `fog_hue` (`0..1`, default `0.64`, `wrap=True`), `vignette` (`0..1`, default `0.45`), `vig_soft` (`0.1..1.0`, default `0.65`), `warmth` (`-1..1`, default `0.0`), `mix` (`0..1`, default `1.0` — auto-appended by `effects.py`).
- **Performance cost (GTX 1650 Ti @ 1080p):** **0.18–0.35 ms** at 1080p (single texture fetch + ~25 ALU ops). Zero extra VRAM.
- **Risks:** Over-crushing `velvet` (> 0.8) can clip subtle dark details in dim clips; keep default gentle (`0.25`) and use a smooth cubic toe curve (`smoothstep`) instead of a hard linear subtract.
- **How to test:** Render contact sheet (`sheets/hall_grade.png`) on a rich test image with bright highlights, midtones, and noisy dark shadows; verify exact black preservation, smooth edge feathering, split-tone hue accuracy, and neutral bypass (`mix=0`).
- **Size:** **S** (2–3 hours).

---

## Proposal 5: `soup_warp` Effect — Organic "Psychedelic Soup" Liquid Flow, 3D Relief & Smooth Symmetry

- **Singer technique:** Bringing static 2D visionary paintings (Alex Grey, MARS-1, Luke Brown) or flat video loops to life as breathing, rippling, kaleidoscopic 3D surfaces — Stage's real-time counterpart to Mettle FreeForm Pro / Mantra (`research.md` §2.1, §3.2 #1, #3).
- **What the performer sees and does:** Drops `soup_warp` on any still image clip (imported via `loopkit.ingest`) or video loop. Unlike `displace` (which uses raw value noise that shears and tears straight lines), `soup_warp` computes a **divergence-free 2D curl field** (the perpendicular gradient of smooth multi-octave periodic noise) so pixels swirl like living liquid mercury or oil-light projections without tearing or stretching artifacts. It adds optional **breathing magnification**, **subtle 3D embossed specular relief** (making paint brushstrokes catch moving directional light!), and a **continuous symmetry crossfade** (`symmetry` `0..1` smoothly folds the picture toward bilateral or N-fold reflection without a hard pop!).
- **Where it plugs into Stage:**
  - `stage/effects.py`: add `"soup_warp"` to `EFFECTS`.
  - `stage/render/shaders.py`: add `"soup_warp"` body to `EFFECTS`.
  - `stage/render/compositor.py`: integrate `phase` from `u_speed * fs["dbeat"]` in `_effect()` (exact same 4 lines as `displace` at `compositor.py:1366`), and add neutral check in `NEUTRAL`.
- **Data added:**
  - **Effect params:** `flow` (`0..1`, default `0.35`), `scale` (`0.5..12`, default `2.8`), `speed` (`-4..4`, default `0.35`), `relief` (`0..1`, default `0.30`), `light_angle` (`0..1`, default `0.15`, `wrap=True`), `symmetry` (`0..1`, default `0.0`), `folds` (`2..12`, default `2`, `kind="int"`), `breath` (`-0.5..0.5`, default `0.0`), `mix` (`0..1`, default `1.0`).
- **Performance cost (GTX 1650 Ti @ 1080p):** **0.45–0.85 ms** at 1080p (1 curl-advected main lookup + 3 small-offset relief luminance lookups when `relief > 0`). Zero extra VRAM.
- **Risks:** High `flow` (> 0.8) combined with high `scale` can smear fine text/faces; keep default `flow = 0.35`, `scale = 2.8`, and use `mirror_uv` so borders never clamp-smear.
- **How to test:** Render contact sheet (`sheets/soup_warp.png`) on a detailed high-contrast geometric/mandala test image across `flow`, `relief`, and `symmetry` (`0 -> 0.5 -> 1.0`, `folds=2` bilateral and `folds=6` mandala); verify zero border smear and zero NaNs.
- **Size:** **S** (3–4 hours).

---

## Proposal 6: `breath` Driver — 2nd-Order Spring Sub-Bass Follower & Organic Drift

- **Singer technique:** Smooth, musical breathing that follows Tipper's sub-bass swells and slow ambient phrases without the jittery, mechanical bounce of raw 1st-order audio followers or rigid sine LFOs (`research.md` §3.1, §3.2 #4, #7).
- **What the performer sees and does:** Picks **Breath** in the Sound/Driver editor on any parameter (e.g., `sacred_portal/breathe`, `fractal_temple/glow`, `soup_warp/flow`, `hall_grade/fog`, or `clip/scale`). Instead of instant sharp jumps, a **critically/under-damped second-order spring** (`mass-spring-damper` with natural frequency `inertia_s` and `damping`) turns sub-bass (`low`/`band0`/`level`) into velvet-smooth, inertia-laden swells, blended with a slow **irrational-harmonic organic drift** (`sin(t) + 0.5*sin(1.618*t) + 0.25*sin(2.718*t)`) so the visual never freezes dead during silent ambient passages.
- **Where it plugs into Stage:**
  - `stage/drivers.py`: add `"breath"` to `KINDS`, `default_spec()`, `validate()`, and `DriverRuntime._breath()` (keeping state `self._vel` for velocity!).
  - `stage/panel/drivers.js`: add `"breath"` option to the driver kind selector with 5 plain-language controls (`Listen to`, `Weight / Smoothness`, `Bounce / Damping`, `Idle Drift`, `Gain`).
- **Data added:**
  - **Driver spec:** `{kind: "breath", source: "low"|"level"|"mid"|"high"|"band0".."band7"|"flux", gain: 0..8 (default 1.2), floor: 0..0.95 (default 0.05), inertia_s: 0.08..6.0 (default 0.65), damping: 0.35..2.0 (default 0.95), drift: 0..1 (default 0.25), drift_period_s: 4..120 (default 18.0), seed: 0..9999 (default 0), mode, amount, depth, lo, hi, curve, invert, enabled}`.
- **Performance cost (GTX 1650 Ti @ 1080p):** **< 0.002 ms CPU** per driver instance (sub-stepped semi-implicit Euler spring integration, 4 ops), **0 ms GPU**.
- **Risks:** Very low damping (< 0.4) with large `dt` spikes could overshoot; mitigated by clamping `damping >= 0.35`, sub-stepping when `dt > 1/30`, and clamping output smoothly to `[0, 1]`.
- **How to test:** Unit tests (`code/test_singer_addons.py`): step response is C1-smooth (zero instantaneous velocity jump on a step input), settles without exploding under large `dt=0.5`, converges cleanly under silence to the organic drift wave, stays strictly within `[0, 1]`, and passes `validate(validate(x)) == validate(x)` idempotence.
- **Size:** **S** (2–3 hours).

---

## Proposal 7: Loop Studio Look `fractal_vault` — Seamless 2x-Supersampled 3D Temple Loop

- **Singer technique:** Hybrid pre-authored high-detail content + live mixing (`research.md` §2.1, §2.4) — letting the performer pre-render ultra-crisp, 2x-supersampled 3D fractal cathedral loops into the Hap Q library so Stage can layer 3–4 simultaneous fractal worlds at < 0.4 ms/frame!
- **What the performer sees and does:** Runs `python -m studio.export fractal_vault --library library --beats 16 --seeds 1,2,3 --palettes neon,gold,midnight` to populate the Stage clip library with exact-closing (`loop_closure: "exact"`) 3D raymarched temple loops. Each seed changes the architectural fold symmetry and filigree density; each palette gives a cohesive multi-minute colour world ready to mix in Stage with `soup_warp` and `hall_grade`.
- **Where it plugs into Stage / Loop Studio:**
  - Drop two files into `studio/looks/`: `fractal_vault.json` and `fractal_vault.glsl` (zero changes to `studio/` Python code!).
- **Data added:** Look JSON with params `speed` (rate, cycles per bar, default `0.25`), `fold` (`0.75..1.35`, default `1.04`), `twist` (`-1..1`, default `0.15`), `fog` (`0.1..0.9`, default `0.45`), `glow` (`0..1.2`, default `0.65`), `sway` (`0..0.35`, default `0.12`), `pal_rate` (rate, default `0.125`), variation axes `["fold", "twist", "glow"]`.
- **Performance cost (GTX 1650 Ti @ 1080p):** Offline Loop Studio export: ~3–6 ms/frame at 720p ss1 (~10–18 ms at 720p ss2, exporting a 120-frame loop in ~12 s). Playback in Stage as Hap Q: **< 0.3 ms/frame**!
- **Risks:** Periodic Z-cell wrap must match exact lattice period `CELL_Z` so frame 0 == frame N with zero seam jump; verified automatically by Loop Studio's seam test (`mad_lowres_v1 <= 1.5`) and our `render_check.py` closure check!
- **How to test:** Render phase `0.0` vs `1.0` in `code/render_check.py` (max pixel diff must be 0), render 6-phase contact sheet (`sheets/fractal_vault.png`), and run `pytest tests/studio` after drop-in.
- **Size:** **S** (3–4 hours; already written in `code/`).

---

## Proposal 8: `luma_soup` Transition — Multi-Scale Curl-Warped Luminance Dissolve

- **Singer technique:** "Psychedelic soup" organic transitions where World B emerges out of the dark negative space and luminous veins of World A over 8–32 beats with zero hard cuts or gritty noise (`research.md` §3.2 #1, #6).
- **What the performer sees and does:** Selects `luma_soup` as a layer or clip transition (alongside `fade`, `iris`, `aperture`, `dive`, `morph`). When launching a new clip or column on a 16-beat or 12-second transition, both outgoing and incoming worlds gently swirl along a shared low-frequency curl field while the incoming world's brightest structures bloom cleanly through the dark shadows of the outgoing world, then gradually claim the highlights.
- **Where it plugs into Stage:**
  - `stage/model.py`: add `"luma_soup"` to `TRANSITIONS`.
  - `stage/render/shaders.py`: add `BLEND_LUMA_SOUP` fragment shader and register `"blend_luma_soup"` in `all_fragments()`.
  - `stage/render/compositor.py`: add `"luma_soup"` to `REVEALS` and dispatch in `_finish_draw()` (reusing quarter-res blur buffer `G1b` optionally or analytical smooth curl noise).
- **Data added:** Uses existing `transition` dict fields (`kind="luma_soup"`, `beats`/`seconds`, `soft` controls dissolve feathering `0.15..0.6`). No schema break.
- **Performance cost (GTX 1650 Ti @ 1080p):** **0.35–0.55 ms** active only during transitions.
- **Risks:** At `progress=0` and `progress=1`, shader MUST return exact outgoing and exact incoming frames so there is no pop when the transition ends (`compositor.py` stops drawing `out`). Enforce `if (prog <= 0.0) frag = texture(lay, uv); else if (prog >= 1.0) frag = texture(src, uv) * op;`.
- **How to test:** Add `"luma_soup"` row to `stage/render/sheet.py` transitions sheet and pixel-verify exact `0.0` / `1.0` boundary identity in `tests/stage/test_stage_render.py`.
- **Size:** **M** (1 day).

---

## Proposal 9: "Pilot" Touchscreen Flight Pad & Gamepad Control Mode

- **Singer technique:** Continuous, two-handed live flight and expressive mood riding without clicking tiny menus (`research.md` §2.3, §3.1, §6).
- **What the performer sees and does:** An optional `PILOT` toggle in the top-right region (beside `GRID | TIMELINE | MAPPING`) that turns the upper workspace into a dark-booth instrument surface:
  - Left large XY touch pad: **Flight / Drift** (Y = throttle/forward speed, X = lateral drift/roll), spring-return toggleable ("Cruise hold" vs "Return to hover").
  - Right large XY touch pad: **Camera Look / Morph** (X = yaw, Y = pitch — or mapped to any two controls like `fractal_temple/fold` & `morph`).
  - Bottom strip: large vertical touch faders for **Journey Rate**, **Symmetry**, **Darkness/Fog**, and **Glow**, plus 6 large **Waypoint / World** glide buttons.
  - Optional browser Gamepad API listener (`navigator.getGamepads()` in `pilot.js` — zero Python dependencies!) mapping an Xbox/PlayStation/8BitDo controller's twin sticks + triggers straight to `fly_steer` and `journey_rate`!
- **Where it plugs into Stage:**
  - `stage/panel/pilot.js` + `stage/panel/pilot.css` (new files), registered as a view pane beside `timeline_view.js` in `stage/panel/main.js`.
  - Uses existing `POST /api/cmd` (throttled to 30 Hz with one gesture id `g`, matching `DESIGN.md` panel contract).
- **Data added:** Client-side pad assignment prefs in `localStorage` (optional show-level `pilot_map` dict later). Sends standard `set`, `fly_steer`, and `journey_*` commands.
- **Performance cost (GTX 1650 Ti @ 1080p):** **0 ms GPU**; negligible browser Canvas/SVG pointer handling.
- **Risks:** Browser Gamepad API sends tiny stick drift near center (`±0.06`); enforce a configurable `0.10` radial deadzone with quadratic fine-control curve (`sign(x) * x^2`).
- **How to test:** Playwright / browser pointer tests + unit tests for deadzone/curve math and command throttling.
- **Size:** **M** (1–2 days).

---

## Proposal 10: Smooth MIDI Flight Targets & 7-Bit De-Stepping Filter

- **Singer technique:** Playing visual camera flight, symmetry angles, and slow colour shifts via physical MIDI controllers without visible 128-step staircasing (`research.md` §2.3, §3.1).
- **What the performer sees and does:** In `stage/midi.py`, binds any MIDI knob/fader/encoder to `camera:throttle`, `camera:yaw`, `camera:pitch`, `camera:roll`, `journey:rate`, or `journey:position`, and enables optional per-binding **Smoothing (`smooth_ms`: `0..1000`, default `0` for existing bindings, `80 ms` recommended for flight/hue/opacity)**. Turning a 7-bit CC knob slowly produces butter-smooth 60 fps camera turns and colour glides instead of 128 discrete jumps.
- **Where it plugs into Stage:**
  - `stage/midi.py`: add optional `smooth_ms` field to binding schema (defaults to `0`, backwards-compatible with `midi.json` v1), add an exponential smoother step in `MidiControl.tick(dt)`, and add `camera:*` / `journey:*` target handlers.
- **Data added:** Optional `smooth_ms` float (`0..2000`, default `0`) per MIDI binding in `midi.json`.
- **Performance cost (GTX 1650 Ti @ 1080p):** **< 0.01 ms CPU**, **0 ms GPU**.
- **Risks:** Smoothing on panic controls (`blackout`, `master`) would feel sluggish; explicitly disallow `smooth_ms` on actions and default `comp/master` to `0 ms`.
- **How to test:** Pure-Python unit tests in `tests/stage/test_stage_midi.py` with `MemoryBackend`: verify step CC input ramps smoothly over `smooth_ms`, settles to exact target, and preserves `smooth_ms=0` bit-identical legacy behavior.
- **Size:** **S** (3–4 hours).

---

## Proposal 11: Ambient "Free-Phrase" Mode & Long Seconds-Based Transition Presets

- **Singer technique:** Seated ambient concert-hall performances (like Tipper's April 20, 2018 Arlene Schnitzer set) with no audible 4/4 kick grid, where motion breathes on 12–45 second arcs and scene transitions dissolve over 8–32 seconds (`research.md` §1, §3.1, §3.2 #7).
- **What the performer sees and does:** One optional **Ambient** pill beside `TAP` in the midbar. Toggling it on does NOT disable the clock — it switches `Launch on` to `now`, defaults new transitions to `unit: "seconds"` with quick-tap buttons (`4s`, `8s`, `16s`, `32s`), and exposes a `phrase_s` (`8..60 s`) free-running breath clock signal (`ambient_phase` in `0..1`) that `lfo` and `breath` drivers can follow even when BPM is ignored or paused.
- **Where it plugs into Stage:**
  - `stage/clock.py`: publish `ambient_phase` (monotonically wrapping `0..1` over `ambient_period_s`, independent of `paused` or `tap`).
  - `stage/panel/midbar.js` + `stage/panel/layer_panel.js`: add quick seconds-mode chips (`4s`, `8s`, `16s`, `32s`) — note that `model.py` ALREADY supports `transition.unit = "seconds"` up to `60 s`!
- **Data added:** Optional `ambient_period_s` (`4..120`, default `24.0`) in `settings.json`; `ambient_phase` signal in `ClockState.signals()`.
- **Performance cost (GTX 1650 Ti @ 1080p):** **0 ms GPU**, negligible CPU.
- **Risks:** Leaving `Launch on: now` active when switching back to uptempo beat-synced tracks; make toggling Ambient off restore the previous `launch_unit` (e.g., `"bar"`).
- **How to test:** Unit test `Clock.update(dt)` for `ambient_phase` continuity across `pause()` / `tap()` / `resync()`.
- **Size:** **S** (2–3 hours).

---

## Proposal 12: Roland V-800HD-Style Bus A↔B Auto-Glide & Generator "Safe World" Failover

- **Singer technique:** Hardware video-mixer A/B bus dissolving (`Roland V-800HD`) combined with zero-panic show redundancy (`"one extra of everything"`, `research.md` §2.3, §4 #6).
- **What the performer sees and does:**
  1. **Bus A↔B Auto-Glide:** A one-tap `GLIDE A↔B` button (with duration `4s / 8s / 16s / 32s`) next to Stage's existing `comp/crossfade` slider that smoothly animates `comp/crossfade` along a cosine S-curve from A to B (or B to A) while leaving both hands free to steer camera/effects. Touching the crossfader manually cancels the glide immediately.
  2. **Generator Safe-World Failover:** Extends `settings.fallback_clip` (already built in `stage/safety.py`!) to accept `"gen:sacred_portal"` or `"gen:fractal_temple"` so even if every video file on disk fails or a Spout sender dies, Stage seamlessly falls back to a living, zero-file GPU visionary world instead of black!
- **Where it plugs into Stage:**
  - `stage/transport.py` / `stage/engine.py`: add `crossfade_glide {to: 0..1, seconds: 0.5..60}` command ticked inside `Transport.tick()`, cancelled immediately on any manual `set comp/crossfade`.
  - `stage/safety.py` + `stage/app.py`: allow `fallback_clip` to start with `gen:` (bypassing file-existence lookup, emitting a generator draw dict).
- **Data added:** Command `crossfade_glide {to, seconds}`; live packet `crossfade_glide: {active, to, progress}`.
- **Performance cost (GTX 1650 Ti @ 1080p):** **0 ms GPU** for glide; failover generator runs only if a clip actually fails.
- **Risks:** `crossfade_glide` fighting a driver on `comp/crossfade`; pause/cancel glide if `comp/crossfade` has an enabled `range` driver.
- **How to test:** Pure-Python transport tests verifying S-curve endpoints, manual-set cancellation, and `safety.py` substitution with `"gen:sacred_portal"`.
- **Size:** **S** (3–4 hours).
