# Curved mapping: the design

How EntheoLoom Stage maps pictures onto things that are not flat: domes, columns, curved walls, leaves, objects.
Three ways lead to a curved surface: bending it by hand, starting from a shape, and measuring it with a camera.
**All three end in the same thing**, an ordinary mapping surface whose grid you can edit. So:

- hand mapping is complete by itself: no camera, no scan, no extra package;
- automatic mapping is a full feature, and its result is a starting point you can edit like any other;
- both can be used side by side in one room.

Status words below: **built** (in the code, tested), **planned** (not in the code yet). Only the
webcam check, the scan, its test grids, one map from several scans and the Room look have run on a real projector ([what has been tried](RIG.md)); the rest only in simulation.

| Part | Status | How to |
|---|---|---|
| Curved surfaces, starting shapes, curve tools | built | [Walkthrough, section 16](WALKTHROUGH.md#16-projection-mapping) |
| Automatic mapping, room check, unattended runs | built | [Measuring a wall with a webcam](RIG.md) |
| True outlines of things, from several scans | built | [One map from several camera positions](RIG.md#one-map-from-several-camera-positions) |
| Roles, borders and dark margins, light that follows the outlines | built | [Walkthrough](WALKTHROUGH.md#light-that-follows-the-real-things) |
| The room in 3D, and films made from the projector's place | built, command line | [The room in 3D](RIG.md#the-room-in-3d) |
| 3D shapes, pictures on their faces | built | [Mapping a 3D object](MAPPING_AN_OBJECT.md) |
| Warps that move with the music | planned | |
| A clip of its own for each surface or face | planned | |
| Lining up several projectors from one scan | planned, may stay a design | |

[![Moving preview: a picture bent by handles, by pins, cut to a star, and with another part of the picture chosen](media/curve_tools.webp)](media/curve_tools.mp4)

*[The curve tools](media/curve_tools.mp4) (24 s, no sound): the picture Stage sends out.*

![The four starting shapes, on a clip and on the test grid](img/curved_shapes.jpg)

## One model

A surface has four corners on the projector. A curved surface also has a `warp`:

```
"warp": {"on": true, "cols": 4, "rows": 4, "curve": "smooth" | "straight",
         "shape": {"kind": "dome", "amount": 0.5} | null,
         "pts": [[u, v], ...]}
```

`pts` are places in the surface's own square, not on the projector. The corners' perspective puts them there. That one
choice gives the rest: a moved corner carries the curve with it, a flat grid is exactly the plain quad, and the same
warp can be copied to a surface of another size.

Every source goes through the same three steps:

| Step | What | Where |
|---|---|---|
| 1. Make | by hand, a starting shape, a 3D shape seen from a viewpoint, a scan | commands that write a `warp` |
| 2. Keep | the surface in `mapping.json`: undo, copy, autosave, one file per room | `stage/mapping/warp.py`, `surfaces.py` |
| 3. Draw | warp -> fine mesh -> two lookup pictures -> the normal surface shader | `stage/mapping/warp_render.py` |

Step 3 never knows who made the warp. Masks, soft edges, glow, edge blending, several outputs, the calibration aids and
the flash limiter's weights work on the result, so they work for every source.

**Old files.** A surface without `warp` is saved and drawn exactly as before. New keys are only ever added, and a missing
key means "as before". A `warp` that cannot be read leaves the plain quad and a copy of the file.

Everything beyond an even grid is one more optional key of `warp` (`stage/mapping/warp_layers.py`):

| Key | What it adds |
|---|---|
| `us`, `vs` | columns and rows at any place, not evenly spaced |
| `handles` | Bezier handles of single points |
| `fine` | a second grid of small offsets on top; it stays when the big shape changes |
| `pins` | single places pulled by an offset, the picture between them bending like a thin plate |
| `cut` | a free outline of 3 to 24 points in the picture, so it bends with it |
| `input` | a grid on the picture's side: which part of the picture is shown at each place |

They add up to one function from picture place to surface place. Drawing, folds, picking, the limiter's weights and the scan's
measuring all use that one function. Curves are cubic pieces through the points; without handles, and with even lines, they are
exactly the plain grid's curves, so older files look the same.

## What is kept so that measuring and editing mix (built)

A surface made by a scan also keeps `auto`: which scan, and `found`, its shape as measured (`stage/mapping/measured.py`). The difference between
`pts` and `found` is what the person changed. A new scan can then offer, for each surface:

- **Keep mine**: nothing changes.
- **Take new**: the new measurement, hand edits dropped.
- **Take new, keep my changes**: the new measurement plus the old difference.

Nothing is applied without a tap, surfaces made by hand are never offered for change, and it is all one undo step.

## Stages

**1. Bending by hand.** Built: grids from 1 x 1 to 16 x 16 cells, smooth or straight, changed without losing the shape;
drag, multi-select, nudge, symmetry, resets; column, dome, arch, wave; rows and columns anywhere; fine offsets on top of a
coarse shape; soft pulls; Bezier handles; free outlines and pins; bending the input side; even spacing and a stretch map; named
warps, copy and paste, A/B. Not built: a different clip or layer for each surface (each shows the program, a part of it, a glow,
a colour or black).

**2. Automatic mapping (required).** Built, tested in simulation only: all of the steps below in the panel, several things
with outlines, the webcam's lens bend, re-scans that keep hand edits, the drift check, and an unattended runner
(`stage/rig`, [how to](RIG.md)). The steps:

1. *Check the room.* Right display at its own resolution, camera sees the whole picture, focus, exposure, darkness, stillness.
2. *Scan.* Only after a tap on a page that warns about changing patterns, never during a show. Stripes fade in and out
   slowly, at most two large changes a second. Gray code plus phase shift, each pattern also inverted, frames averaged,
   frames with movement or changed light thrown away.
3. *See what was found.* A confidence picture, then proposed surfaces, outlines and warps drawn over the photo.
4. *Accept, edit or reject* each one. Then save.

If a scan is poor, it says why in plain words and keeps what it did find as a starting point for bending by hand. The
result of a scan is a map from camera pixels to projector pixels; a warp fitted to it makes the picture straight **from
the camera's position**. A quick check of three pictures reports how far things moved and offers a correction. Lining up
several projectors from one scan may stay a design only.

This extends `tools/room_scan.py` (stripes, decoding, leaves), `stage/mapping/objscan.py` (the scan's file format) and the
draft pull request on mapping leaves; it does not replace them. It is developed against a simulated room with known
geometry, noise, room light and lens distortion, so its error is known in pixels.

**3. 3D shapes.** Built, tested in simulation only: box, column, ball, dome, stairs and room corner from measurements, or a `.glb`
([how to](MAPPING_AN_OBJECT.md)); matched by points, by dragging edges, or found in a webcam scan; every face with its own part of the
picture; brightness evened out for slant and distance; an inset that keeps light off the wall behind. Not built: a picture drawn right for one viewpoint across several faces.

**4. Warps as performance (planned).** Morphs between saved warps on the beat; slow breathing, ripples and twists that follow
the music; wipes that follow the surfaces. Off by default, bounded, and never written into the saved calibration: they are a
separate layer added while drawing, with one button back to the calibrated shape.

## Drawing

For each edit, not each frame, a mesh of at least 96 x 96 pieces is drawn into a float picture that holds, for every
projector pixel, its place in the surface; a second one holds the distance to the curved outline. After that a frame costs
one lookup and one texture read per pixel. A flat grid gives the quad's own places, because the mesh carries the
perspective divisor. A folded grid cannot tear or double the picture: each pixel holds one place. Folded cells are listed
for the editor. If the GPU refuses the pictures, that surface is drawn as its plain quad and the log says so.

Memory: 16 bytes per pixel of the surface's box, about 33 MB for a full 1920 x 1080 frame; 24 bytes (50 MB) with a bent input side. At most 16 curved surfaces per output.

## Next to Resolume Arena and MadMapper

Read on 2026-12-21 from the makers' public pages. "Not described" means only that: we did not find it on those pages, not
that the program cannot do it.

| | Resolume Arena ([output transformation](https://resolume.com/support/en/output-transformation)) | MadMapper 6 ([manual](https://docs.madmapper.com/)) | EntheoLoom |
|---|---|---|---|
| Perspective corners | yes, not on poly slices | see note | yes |
| Grid with added points | yes, "more points horizontally and vertically" | mesh warping | built |
| Curves | Bezier handles, "not available on poly slices" | Bezier mesh ([guide](https://madmapper.com/files/05-Mesh%20Warping.pdf)) | smooth curve through the points, and Bezier handles: built |
| Rows and columns anywhere, fine offsets that outlive a change of the big shape, pins | not described | not described | built |
| Curves on a surface cut to a polygon | not described | not described | built |
| Starting shapes with an amount | not described | not described | built |
| 3D surfaces | not described | listed | built, in simulation only |
| Camera measuring | not described | "Space Scanner auto-calibration" listed | built, in simulation only |
| Warps that move with the music | not described | not described | planned |
| Hand edits kept through a new scan | not described | not described | built, in simulation only |

Note: the MadMapper manual's pages for warping, 3D surfaces and the Space Scanner list these features by title; their text
could not be read, so its limits are unknown to us. MadMapper does have camera calibration, so measuring alone is not
"beyond" it. Both programs have been used on real walls for years; ours has only been tried in simulation, so we make no claim to be
ahead. What the pages above do not describe, and this design sets out to do, is the lower half of the table.

## Safety

- A scan starts only from a person's tap or command, with a warning about changing patterns, and never by itself.
- Camera pictures stay on the computer that took them and are never part of a show file or the repository.
- Mapping permissions are unchanged: the Assistant cannot send `surf`, and no MCP grant allows it.
- Performance layers sit after the flash limiter's picture, so they are bounded in speed and the limiter's weights
  must follow them before they ship.
