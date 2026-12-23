# Mapping a 3D object

Putting a 3D model's picture exactly onto the real thing it was made from: a box, a plaster cast, a 3D print. Stage
works out where the projector stands relative to the object, then draws the model from that very spot, so every edge
of the picture lands on the matching edge of the object.

[![Moving preview: a loop on the faces of a box, stairs, two walls and a column, with light along their edges](media/objects_3d.webp)](media/objects_3d.mp4)

*[Watch the clip](media/objects_3d.mp4) (30 s, no sound). A **simulated** projector, webcam and room.*

**What has and has not been tried.** Everything on this page was built and tested against a simulated projector and
a simulated camera, and every picture is from that simulation. It has **not yet been tried on a real projector**. The numbers below come from the simulation;
the first real session will show how well they hold. Each claim says which it is.

**Is a flat outline enough?** For a plant, a cushion or a vase you may not need a 3D model at all. A cut-out surface with its outline, by hand or from webcam
scans, can carry the film, a border of light or a look of its own: see [Light that follows the real things](WALKTHROUGH.md#light-that-follows-the-real-things).
This page is for solid objects whose faces should each carry their own picture.

## What you need

- A rigid object that will not move, and a 3D model (`.glb`) with the same proportions. Size and units do not
  matter. Only the shape must match.
- A matte, light-coloured surface. Dark, glossy or bronze objects return little light. (Not tested on a projector.)
- Something dark behind the object. A white wall behind it shows the projector's grey "black" rectangle.
- A room that is dim but not dark while you calibrate, so you can still see the object itself.

In the projector's own menu, switch **keystone, auto keystone and digital zoom off**, and set the aspect to native.
These bend the picture after Stage has drawn it. Mark the zoom ring's place with a pencil. Put the projector where
it will stay.

## First night: a box

A box comes first because its shape is certain: you can measure it.

1. Pick a cardboard or wooden box, 20 to 50 cm a side. Measure width, height and depth to the millimetre.
2. Make its model: start Stage on the projector, press **MAPPING**, and find the **Object** card on the right. Open **Make a shape
   from measurements**, choose **Box**, type the three sides in millimetres and press **Make this shape**.

   (The same without Stage: `python tools/make_box_model.py 300 200 150 library/models`.)
3. **Mark the centre of each face** on the real box with two pencil diagonals. In the simulation, seven corners
   alone were not enough for the accuracy wanted; the seven corners plus the three face centres the projector sees
   were. (Measured: with one pixel of placing error, 2.1 px typical error from 7 corners, 1.6 px from 10 points.)
4. Stand the box 1.5 to 2.5 m from the lens, turned so the projector sees three faces, one corner towards it.
5. Choose the box under **Model**, if it is not chosen already.
6. Press **Start**. The show dims and crosshairs can now appear on the projector.
7. For each point: tap a ringed dot on the little model in the card (drag to turn it). A crosshair appears on the
   projector. **Look at the real box, not the screen**, and walk the crosshair onto the same corner or face centre:
   - tap on the big picture of the projector for the rough place,
   - arrow keys move one pixel, **Shift** ten, **Ctrl** a tenth,
   - **Tab** goes to the next point.
8. From the sixth point on, each new crosshair starts where Stage expects the point. If it starts far off, an
   earlier point is on the wrong corner.
9. Read the numbers under the list (see below), then press **Accept**.
10. Put the box model in a grid cell. In the Clip panel, under 3D MODEL, switch **Stand at the projector** on. Set
    `speed` to 0, `fill` to 0, `edges` to 1 and launch it: the lines should sit on the box's edges.

After **Accept**, do not touch the projector or the object. One centimetre at two metres is about five pixels.
Draw a pencil outline round the object's base so you can put it back.

## Other shapes

**Make a shape from measurements** also makes a column, a ball, a dome, two walls (a room's corner) and stairs. **Make this shape** puts
it into the library's 3D models and chooses it. Then press **Start** as above. A `.glb` of your own works the same way.

![Make a shape from measurements: stairs of 800 by 600 by 900 millimetres with 3 steps, just made](img/object_make_shape.jpg)

![A white box, stairs, a column and a dome, each also with a test card and with a glowing loop on its faces](img/objects_simulated.jpg)

*Four objects in the **simulated** room, found by themselves in a webcam scan: under plain light, with a test card on every face, and with a
loop and light along the edges. The labels say how far the picture lies from its place, in projector pixels.*

## Putting it right by its edges

Once Stage knows roughly where the object is (from six points, a scan, or an earlier calibration), the model's lines appear on the
projector and on the big picture. Press **Drag edges** and pull each line onto the real edge, looking at the object: near its middle
to move it, near an end to turn it. How far *along* the edge a line lies does not matter. Arrow keys move the chosen line by one
pixel, Shift ten, Ctrl a tenth. Delete takes it out.

![The Mapping view with a model of stairs drawn as lines, crosshairs on its corners, and three edges laid in green](img/walkthrough_object.jpg)

*Blue lines are the model where Stage thinks it is. Green lines were laid by hand.*

This is the quick way back when an object was put down again a little beside its old place: **Start**, drag a few edges, **Accept**.
(Simulated, with each line end placed one pixel off: the picture then lay 0.4 to 0.9 px from its place on a box, stairs and two walls.)

## Letting the webcam find it (optional)

1. Stand the object in place, half a metre or more in front of the wall, and make a wall scan with **Automatic...** above the picture
   (see [Measuring a wall with a webcam](RIG.md); it warns about its changing stripes).
2. In the Object card choose the model, press **Start**, then **Find it in the scan**. It takes up to a minute.
3. It places ordinary points. Look at the real object, correct what is off with the arrow keys or **Drag edges**, then **Accept**.

Expect it to be a pixel or two off, more at single corners, so finish by hand. (Simulated, with noise and a bent webcam lens: typically
0.0 to 1.5 px off on a box, stairs, two walls, a column and a dome, and up to 6 px at the worst corner of the stairs.)

It says when nothing fits, when the measurements look wrong, and when the object could be standing another way. A box or column looks
the same from several sides: then the side that faces the projector becomes the front. What it cannot see: the wall must be
visible beside the object's outline. An outline with the object's own shadow behind it says nothing, so a wrong width can go unnoticed
there. Models over 15,000 triangles are matched by hand.

## What each face shows

Under **What each face shows** choose a face, or all of them, then a picture, a colour or nothing; which part of the clip; how it
fits; turned or mirrored; how bright. Pictures stand upright and keep their proportions. It is saved with the room.

A clip of the model uses this when its **mapping** control is 4. The picture is the clip's skin. On a real object also set:

- **Stand at the projector** on, `speed` 0, `fill` 1.
- `unlit` 1: no drawn light and shade, the real object has its own.
- `even_light` up, if faces turned away from the projector look too dark beside the others.
- `inset` (2 as it comes): the picture ends this many projector pixels inside the object's outline and fades in over two more. A
  calibration is never perfect, and without this the light that misses the object draws a line on the wall behind. Turn it up
  if you still see one, or to 0 to light right up to the outline. Edges between faces are not touched. The bloom (`glow`) and the shells
  (`echo`, `xray`) are meant to leave the object and still do.

![A box and stairs with glowing edges. Without the inset a thin line of light runs along the wall behind; with it the line is gone, but for short faint pieces behind the stairs](img/objects_inset.jpg)

*Why the inset is there, in the **simulated** room. Left: 0. Right: 2. The stairs were matched less well, so three faint pieces are left:
4 clears them, and so does dragging the edges.*

Three lights know the shape, all off until you turn them up: `edge_glow` (soft light along the edges), `sweep` (a band of light
that crosses the object in eight beats) and `face_beat` (one face at a time comes up, a new one every two beats). They rise and fall
smoothly.

## Reading the numbers

The card says how far each point lands from where you put it when the fit is made **without** that point. That is
the honest number: a fit always agrees with the points it was made from.

| Each point lands | At 2 m that is about | Meaning |
|---|---|---|
| 1.5 px off or less, worst 3 px | 3 mm, worst 6.5 mm | Edge lines sit on the edges |
| up to 4 px off | up to 9 mm | Fine for skins and glow. Edge lines sit visibly beside the edges: redo the worst point |
| more than 4 px off | over 9 mm | Something is wrong: find it before going on |

The millimetre figures assume a short-throw lens (one pixel is about 2.2 mm at 2 m) and are not measured. For a
box made with `make_box_model.py` the card works the millimetres out itself from the box's name.

## A second object, and one face only

Accepting the first object also saves **this projector's lens**. A later object then needs only **four points**,
and they may all be on one face.

- The lens is only kept when the points pin it down. Points that are nearly flat give a pose that fits them but a
  lens that is a guess; the card says so and does not keep it. (Simulated: a kept box lens put a second object's
  corners 2 to 3 px off; a lens from nearly flat points 4 to 5 px off, sometimes 17.)
- Four points on one flat face can sometimes be read two ways, tilted towards you or away. When both readings fit
  about equally the card says **"this face can be read two ways"**: add a point on another face. (Simulated: 3 of
  300 tries still picked the wrong reading, and all 3 showed the warning.)
- If you moved the zoom ring or changed projector, press **Forget the lens** and start with six points again.

## Taking the points from a camera scan

Walking ten crosshairs by hand takes a while. A stripe scan gives each point a starting place from a tap in a photo.

**Flashing stripes.** The scan fills the whole projector picture with black and white stripes that change about
twice a second, for under a minute. They flash. Make sure nobody who is photosensitive (sensitive to flashing light
or to stripes) is watching, and say so in the room before you start.

1. Close Stage, or keep it off the projector: the scan needs the projector to itself.
2. Put a webcam on a stand, off to one side, seeing the whole object. Darken the room. Nothing may move.
3. Run the scan and prepare it (the capture opens the camera, video only, for under a minute):

   ```
   python tools/room_scan.py capture stage_state/objscan --monitor 1
   python tools/room_scan.py points stage_state/objscan
   ```

4. Start Stage again. In the Object card press **Start**, then **Use a scan**. The photo appears.
5. Tap a point on the model, then tap the same spot in the photo. The crosshair is placed for you.
6. Finish each point with the arrow keys, looking at the real object.

A scan point is good to about two pixels, and worst right at the object's edges, where a camera pixel sees half
object and half background. Stage refuses a tap that falls on such an edge: tap a little inside the object. The scan
has been run only on a simulated room, never on a real one.

## If it goes wrong

| What you see | Likely cause | What to do |
|---|---|---|
| "Add 6 more points" | No lens is saved yet | The first object needs six points on more than one face |
| "The points are on one face" | All points share a plane and no lens is saved | Add points on another face |
| A point "would be behind the projector" | A point is on the wrong spot, or the picture is mirrored | Check each point. For rear projection or a mirror setting, switch the mirroring off |
| "Keystone seems to be on" | The projector bends the picture itself | Switch keystone and digital zoom off in the projector's menu, then calibrate again |
| "The lens seems to have changed" | The zoom ring moved, or another projector | Nothing to do: Stage found the lens again. Check the numbers |
| "This face can be read two ways" | Four points on one flat face | Add a point on another face |
| Lines right at the corners, bowing away between them | Lens distortion | Not corrected in this version. Photograph it and report it |
| Lines beside the edges everywhere | The object or projector moved, or the model's proportions are wrong | Put the object back on its outline; measure the box again |
| "Not exact now" in the card or Clip panel | Mapping surfaces, a different window shape or a second output window move the picture | Use no surfaces, or one full-frame surface; one output window |
| The model file "changed since it was calibrated" | The `.glb` was replaced by another shape | Calibrate that model again |

Effects that move the picture (mirror, kaleidoscope, zoom, trails and the like) take a calibrated model off its
object. The Clip panel warns when one is on. Colour effects are fine.

The projector cannot light what it cannot see. Sides facing away from it stay dark, and someone standing elsewhere
sees those unlit sides. That is physics, not a setting.

## For AI agents

An agent can see which objects are calibrated and can switch **Stand at the projector** like any clip control. It
may calibrate only when you start the MCP server with the mapping grant (`--allow-mapping`, or `!mapping`). See
[AGENTS.md](AGENTS.md).
