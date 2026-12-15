# 3D morphs: one model re-forming into another (TDD plan)

Goal: object A is structurally re-formed into object B (no cross-fade): contours bend and reconnect, holes open and
close, the middle opens to show the next form, it flows like a thick liquid and sets again, glowing lines guide the
change, the colour drifts, the view moves forward, symmetric copies change together, the timing rushes and then locks.

## Design (and where it differs from the first suggestion)

- **Distance fields** (`stage/sdf.py`, pure numpy, worker thread, cached on disk and in memory). Each model becomes
  a 96 cubed signed distance volume plus a colour volume. Sign comes from a flood fill from outside (not from
  winding), with a thin shell added to every surface, so an open or leaky scan becomes a thin solid skin instead of
  vanishing or turning inside out.
- **Ray march into the model pictures** (`stage/render/morphs.py`, `shaders.MORPH_*`). The march writes the same two
  pictures the triangle pass writes (lit surface; normal and distance), so the existing look pass (edges, rim,
  iridescence, scan, glow/bloom), the skin and the compositor work unchanged. Difference from the suggestion: instead
  of marching the whole frame at reduced resolution and scaling up, a coarse cone march at a third of the size finds
  the distance, then a full-size pass refines a few steps from it. Silhouettes stay sharp and the cost stays low.
- **Modes**: 0 reform (field interpolation with a warp), 1 melt (sags and flows from the top), 2 unfold (the change
  sweeps round the upright axis), 3 evert (the middle opens and the next form grows inside).
- **Three ways in**: (1) transition kinds `morph3d`, `melt3d`, `unfold3d`, `evert3d` between two model clips on a
  layer (anything else falls back to a fade); (2) the slot option `morph` (command `slot_morph`): a chain of up to 4
  more models the clip travels through with the `morph` control (hand, LFO, sound, MIDI) and `morph_speed`;
  (3) the Full show picks a 3D morph when a model follows a model on a layer.
- **Controls** appended to `effects.MODEL` (append-only, all inert without a morph): `morph`, `morph_speed`,
  `morph_mode`, `morph_snap`, `morph_flow`, `morph_lines`, `morph_color`, `morph_dive`, `morph_wave` (bass),
  `morph_shiver` (highs).
- **Safety**: every change is continuous in time and smooth in space; the colour drift and the line glow are scaled
  by how far into a change the form is (nothing on a finished form). There are no rate or gain caps of its own: the
  protection is the existing output flash limiter, which runs after it as after everything else.

## Steps (red, green, refactor each)

1. `sdf`: sphere and box fields are right to a voxel; an open hemisphere stays a thin shell; a leaky box stays
   solid; colour volume carries the nearest surface colour; deterministic; disk cache round trip and invalidation.
2. `morph` (pure): elastic easing (ends exact, monotone at snap 0, holds near forms, bounded overshoot), chain
   position (wraps, segments), blending two clips' controls, parsing a draw's `morph`.
3. Model, engine, transport: `morph` slot option and `slot_morph`; transition kinds; the single merged draw of a
   morph transition and its fallback; chain draws; warm-up hints. Old shows load unchanged.
4. Renderer (GL tests, run when the graphics card is free): t = 0 and t = 1 match each model's own field; a morph of
   a model into itself is still; halfway differs from both and is not their average picture; no morph is pixel
   identical to before; skin and its gain show; frame-to-frame change stays within the flash limits; cost gate.
5. Panel, MCP, assistant, mock server, Full show; session log check.
6. Docs (add only): README, WALKTHROUGH, AGENTS, DESIGN. Measure on the GTX 1650 Ti. Demo video.

## Addendum: the perception family (2026-12-14)

After seeing the first family the user asked for changes that play on depth and on how a form is read. Built test
first, in this order: (1) `percept_plan` and `percept_ease` (pure): exact ends, no jumps, a hold on each form;
(2) kinds `hollow3d flat3d pivot3d nest3d`, modes 4 to 7, Full show lists; (3) GL: ends equal the plain models, never
blank, never a jump between frames, skin in every mode, mirrored copies, a chain held in a mode, a model still
loading, a flash guard; (4) cost bench and flash numbers on the GTX 1650 Ti; (5) panel, assistant, docs, video.
Design and numbers: stage/DESIGN.md "Perception morphs".
