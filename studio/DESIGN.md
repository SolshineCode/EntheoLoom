# Loop Studio: engine and export

Status 2026-12-06: engine, look format, first looks, palettes and batch export are built and tested. There is no
user interface yet (gate G6-UI: wireframes first). Program 2 of `docs/plans/2026-12-06-three-program-split.md`.

## 1. The model

A look is a picture as a function of two things only: the loop phase `p` in [0, 1) and a seed. There is no clock.
Frame `i` of an `N`-frame loop is phase `i / N`, so frame `N` is phase 1 and must equal frame 0. That holds by
construction when every periodic thing in the look completes a whole number of cycles per loop:

| Thing | How it closes |
|---|---|
| Motion (spin, travel, pulses, waves) | rates are authored in cycles per bar (4 beats); `phase.loop_cycles` turns them into whole cycles per loop (a non-zero rate never rounds to zero). On screen the speed follows the tempo, not the loop length. |
| Rotation of a symmetric figure | turn by `1/n` of a turn per cycle where `n` is the figure's symmetry order (petal steps, sixth-turns). Everything drawn must then really have that symmetry; the seam test caught two places where it did not. |
| Noise | `lnoise` / `lfbm` sample 4D gradient noise with the last two coordinates on a circle; `tnoise` is noise on a torus (periodic around and along a tunnel). |
| Palettes | cyclic gradients in a repeat-wrapped texture; `palc` shifts by `p_pal_rate` whole cycles. |
| Things that pass by (tunnel rings, tiles, star layers) | travel by whole periods per loop; anything keyed to "which ring / tile / layer instance" uses that index modulo the periods passed per loop. |
| Randomness | pure functions of the seed (`u_seed` offsets into the hashes, `phase.seed_unit` for variation values). |
| Discontinuous choices (`floor`, nearest neighbour) | must not change colour or width where they flip, or a float rounding change after a whole-period shift flips isolated pixels (found in `kene`; fixed by evaluating both neighbours and taking the max). |

Feedback looks (trails, zoom tunnels) depend on history. `Renderer.frames(N)` clears the history to black,
renders whole passes of the loop, and compares frame 0 of each pass with the pass before on 1/8-scale luma
(`phase.Convergence`, threshold 0.35 of 255, cap 12 passes). It records the pass after the picture settles. Because
each frame is a contraction (decay below 1) of the previous one plus a periodic emitter, the history converges to a
periodic orbit whatever the zoom or rotation. Per-frame amounts are per beat times `u_step_beats`, so a feedback look
behaves the same at any frame rate. Typical: 2 to 3 passes.

## 2. Pipeline

`studio/render.py`, on a hidden standalone moderngl context (never a window):

1. Look pass: full-screen triangle, the look's fragment shader into a half-float target at `supersample` times the
   output size per axis. Two targets ping-pong so a feedback look can read the previous frame.
2. Output pass: box filter down in linear light; a hue-preserving soft shoulder above 0.85 instead of a hard clip; a
   fixed (not animated) 1 LSB triangular dither that fades to nothing toward black, so blacks stay exactly 0 and the
   dither adds no frame-to-frame noise (which would cost HAP compression and the seam metric); for alpha output,
   straight alpha from brightness: `a = max(r, g, b)`, colour `rgb / a`. Additive compositing of that clip gives back
   the opaque picture exactly.
3. Readback to `(h, w, 4)` uint8, row 0 at the top.

Shader assembly (`build_source`): prelude (uniforms), one `uniform float p_<name>` per look parameter, the shared
library `studio/glsl/lib.glsl`, `#line 1`, the look source, `main`. Compile errors name the look and give line
numbers in the look's own file.

## 3. Writing a look

Two files in `studio/looks/`: `<name>.json` and the GLSL file it names. The shader defines

```glsl
vec3 look(vec2 p, vec2 uv)   // p: centred, y from -1 to 1, x scaled by aspect; uv: 0..1
```

and returns linear-ish display colour on black (values above 1 are soft-clipped). Available: `u_phase`, `u_seed`,
`u_beats`, `u_step_beats`, every `p_<param>`, and the library:

- phase: `ang(c)`, `cyc(c)`, `wave(c, off)`, `swave(c, off)` (pass whole cycles: the `p_` rate parameters already are)
- hashes (Hoskins): `hash11/12/13/22/32/44`, seeded `shash11/12/22/32`
- noise: `gnoise4`, looping `lnoise(p, cycles, radius)`, `lfbm(p, cycles, radius, octaves)`, torus `tnoise(a, z, Ra, Rz)`
- palettes: `pal(t)`, `palc(t)` (cycled)
- mappings: `polar`, `kfold(p, n)` (mirror kaleidoscope), `krep(p, n)`, `krep_id`, `tunnel(p)`, `ground(p, hy, h)`,
  `plane_tilt(p, ax, ay, cam)`
- distances (Quilez): `sd_circle`, `sd_ring`, `sd_segment`, `sd_box`, `sd_tri`, `sd_ngon`, `sd_hex`
- anti-aliasing: `fill(d)`, `aa_line(d, hw)` for distances in look units; `fillw`, `aa_linew` for warped spaces;
  `gridline`, `gridline_fw` for periodic lines that fade to their mean coverage; `fw_turns(q)`, the footprint of an
  angle without the spike on the wrap ray; `detail(x)`; `glow(d, k)`
- sizes: `PX720` is one pixel of a 720p frame. Give widths in `PX720` units so a look looks the same at any output
  size and supersampling; use `px()` (one real pixel) only for anti-aliasing widths.
- feedback: `prev(uv)`, `p_to_uv(p)`

Rules: multiply `u_phase` only by whole numbers. Never let a colour or width depend on a `floor` result that can flip
at a tie. In perspective mappings (tunnels, floors), compute line widths in pixels from the footprint and clamp
them, so near lines stay thin and far detail fades into fog. Run the tests (every look is checked for closure,
seam, brightness and true black automatically) and a contact sheet:

```
.venv/Scripts/python.exe -m pytest -q tests/studio
.venv/Scripts/python.exe -m studio.sheet <name> --full     # test_frames/studio/<name>.png and <name>_full.png
```

JSON fields are documented at the top of `studio/looks.py`. Why JSON + GLSL and not Python modules: a look is data
(a shader and a parameter table). JSON can be listed, validated and edited by a UI without running code, a look is
added by dropping two files, and the GLSL stays a plain shader file.

## 4. Export

```
python -m studio.export LOOK --library library --beats 8 --bpm 120 --seeds 1,2,3 --palettes neon,gold
                       --size 1280x720 --fps 30 [--alpha] [--codec hap|hap_q] [--supersample N] [--set name=value]
```

One clip per (seed, palette). Variation axes take values from the seed; `--set` overrides. Codec: the look's own
(`hap`, or `hap_q` for looks with smooth gradients), Hap Alpha with `--alpha` (only for looks marked transparent).
Sidecar: `loop_closure: "exact"`, measured seam, thumbnail (frame N/4, 320 px), tags (look tags, `loopstudio`, the
palette, `alpha`), the palette's stops, provenance (`program: loopstudio`, look, seed, studio version, hash of the
shader source, closure detail, and `extra` with the parameters, palette, uniforms, warm-up record and a sha256 key
over everything that decides the pixels). Restart-safe: a variation whose key is already in the library is skipped.
A clip is only ever written into a freshly reserved folder (`loopkit.library.unique_slug`), so nothing made by
another program is touched; a failure removes the reserved folder.

## 5. What a future UI needs from this engine

- Live preview: `Renderer(ctx, size, supersample=1)` + `set_look(...)` + `render(phase)` for plain looks, which is
  a pure function, so scrubbing is just calling it with any phase in any order. Feedback looks need history: a
  preview should either run them forward continuously or call `frames(N)` once and cache the frames for scrubbing.
  Changing a parameter is a uniform update (`set_look` with new values); changing the look compiles once per source
  (programs are cached).
- Metadata: `Look.metadata()` gives name, family, description, tags, palette, beats, parameters (kind, range,
  default, doc) and variation axes as plain JSON. `palettes.names()`, `palettes.lut(name)` and
  `palettes.hex_colours(name)` for palette pickers.
- Timing: `Renderer.gpu_ms()` measures the look pass plus output pass with GL timer queries. Costs below.
- For a preview window the UI owns the context (glfw, hidden or not) and passes it in; the renderer never opens one.
  It would draw the output texture to its own framebuffer instead of reading back (`render` reads back; a UI path
  without readback is a small addition).

### Per-frame GPU cost

`python -m studio.bench`, 2026-12-06, GTX 1650 Ti Max-Q, other agents using the GPU at the same time, so these are
min..median over three rounds of 20 frames and can be higher under load. Look pass plus output pass, no readback.
"ss1" is what a live preview would run; "export" uses the look's own supersampling (x2 = four times the pixels).

| Look | 720p ss1 | 1080p ss1 | 720p export | 1080p export |
|---|---|---|---|---|
| beadwork | 0.38 ms | 0.83 ms | 0.52 ms x2 | 1.13 ms x2 |
| domain_warp | 9.2..9.3 ms | 21.1..21.3 ms | same | same |
| feedback_tunnel | 0.27..0.29 ms | 0.60..0.65 ms | same | same |
| flower_of_life | 0.39 ms | 0.84..0.88 ms | 1.13..1.20 ms x2 | 2.70..2.74 ms x2 |
| grid_flyover | 0.24 ms | 0.52..0.53 ms | 0.51 ms x2 | 1.14..1.52 ms x2 |
| kene | 0.26..0.29 ms | 0.57..0.60 ms | 0.60..0.76 ms x2 | 1.32..1.63 ms x2 |
| light_trails | 0.43..0.44 ms | 0.95..1.06 ms | same | same |
| lotus_mandala | 0.59..0.60 ms | 1.43..1.44 ms | 2.25..2.37 ms x2 | 4.99..5.14 ms x2 |
| metatron | 2.66 ms | 6.16..6.22 ms | 10.6..10.7 ms x2 | 24.1..24.3 ms x2 |
| polygon_tunnel | 0.26..0.27 ms | 0.58 ms | 0.62..0.63 ms x2 | 1.39..1.55 ms x2 |
| ring_tunnel | 0.23..0.24 ms | 0.51..0.52 ms | 0.49..0.51 ms x2 | 1.16..1.30 ms x2 |
| sri_yantra | 0.67..0.74 ms | 1.69..1.78 ms | 2.55..2.56 ms x2 | 5.90..5.91 ms x2 |
| starfield | 2.57..2.65 ms | 5.82..5.96 ms | 9.5..10.1 ms x2 | 22.6..22.8 ms x2 |
| turing_cells | 2.08..2.16 ms | 4.70..4.88 ms | 8.2..8.3 ms x2 | 18.7 ms x2 |
| wormhole | 1.82..1.93 ms | 4.31..4.39 ms | same | same |

Every look previews at 60 fps at 1080p with supersample 1 except domain_warp (about 21 ms: fine at 30 fps at 720p,
or preview it at half resolution). The expensive ones are loops over many primitives per pixel (metatron's 78
lines, the starfield's 8 layers x 9 cells) or many noise octaves (domain_warp: 20 calls of 16-corner 4D noise).
A preview should run at supersample 1; export time is dominated by readback and encoding, not shading (a 120-frame
720p clip exports in 7 to 14 s).

## 6. Starter set (exported 2026-12-06)

24 clips in `library/clips/`, 8 beats at 120 BPM, 1280x720, 30 fps (120 frames), seed 1, all `loop_closure: exact`.
The library scan reports no errors and no warnings. Seam scores (mad_lowres_v1; 1 is a clean loop, 1.5 the pass
bound) range from 0.93 to 1.10, so all 24 pass the seam check (gate G6 needs ten; playback in Stage not yet checked).
Re-measured on frames decoded from two of the HAP files, the scores agree (1.035 and 1.000).
