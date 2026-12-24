# Measuring a wall with a webcam

A projector shows slowly changing stripes, a webcam photographs them, and from that EntheoLoom works out which projector
pixel lights each spot of an uneven wall. It can then bend a picture so that it looks straight from where the camera stands.
The result is an ordinary curved surface that you can go on editing by hand.

You never need this: mapping by hand works without a camera (see [the walkthrough](WALKTHROUGH.md#16-projection-mapping)).

**What has been tried.** Everything here was built and tested in a simulated room, and every picture on this page is from that
simulation. The `entheoloom rig` check, scan, test grids, `merge` and `show` have also run on **one real projector**, with a laptop's own
webcam, in the corner of a room with a hanging cloth, furniture and plants:

- On the cloth, the largest clear area, test dots landed about 0.2 camera pixels from their places with an 8 x 8 grid, and 0.4
  with four corners alone. In an earlier run something had shifted after the scan, and they were 3 pixels off.
- One map from three scans, made from two camera places, put every wall and nearly every thing in its place: 98 to 100% of each place was lit, with 0.0 to
  0.1% beside it, as the webcam saw it. The corner of two walls and the ceiling closed in one point.
- That first map also had false stems on bare wall, where a leaf had hidden the wall from every camera position. Since then a thing needs
  proof (its shadow, or light that landed on it), and `merge` says what no camera saw. The new map has been on the wall: no false stems.
- A webcam's picture creeps while it warms up, about 0.2 photo pixels a minute here. Scans follow that now. A camera that is knocked is still
  noticed, and the scan is made again.
- With only the plants lit and a dark margin round them, the wall beside them got about a tenth of the light that an earlier hand-made mask let through.
- The Room look (lines, eyes, looks for leaves and objects) ran at 60 frames a second on that map. That was for short tests, not a show.
- Plants moved by up to 10 projector pixels between scans an hour apart. Scan again shortly before a show.

Not tried on a real wall: the coded pattern for phone photos (`pattern`, `photo`), and the changes since the first session to the check for
movement and to its advice on aiming.

The guided steps in the control panel have not yet been tried on a real projector.

There are two ways to use it: the guided steps in the control panel, for mapping a wall, and the `entheoloom rig` commands, for
trying many mappings unattended.

## Before you start

- **Flashing.** The stripes fade in and out, at most two changes a second, but they are high in contrast. Do not run this
  where anyone who is sensitive to flashing light or to stripes can see it.
- **Privacy.** The webcam photographs whatever is in front of it. The photos stay in a folder on your computer,
  `EntheoLoom_rig` in your user folder. No sound is recorded.
- It needs `opencv-python` (`pip install opencv-python`; the Windows setup file brings it) and ffmpeg, which EntheoLoom uses anyway.

## Set up

1. Put the projector where it will stay. In its own menu switch keystone, auto keystone and digital zoom **off**.
2. Plug it in, press **Windows+P** and choose **Extend**. In Windows' display settings give it its own resolution and 100 %
   scale.
3. Put the webcam to the **side** of the projector, at least 25 cm away for every metre to the wall, so that it sees the
   whole projected picture with a dark margin all round. Fix it so that it cannot move.
4. Switch the lights off, close the curtains, and leave the picture.

## In the control panel

1. Open **MAPPING** and press **Automatic...** above the picture. Nothing starts yet.
2. Read the warning and tick the box. It asks again each time.

   ![The Get ready step: three things to set up, a warning about stripes and the webcam, and a box to tick](img/automap_ready.jpg)

3. **Check the room** (optional, about a minute) says what to put right.
4. **Scan the wall** takes about a minute. The show is replaced meanwhile, and other output windows are dark. **Stop** or
   **BLACKOUT** ends it at once and changes nothing. It refuses to start while the timeline, the Full show, the autopilot or
   a recording is running, and while FREEZE or BLACKOUT is on.
5. **Choose.** The photo shows what was found: the wall, and each thing that stands out from it. For each one:
   - **Use** or **Leave out**.
   - Drag the points of its outline.
   - **The picture**: *Corner to corner* fits a flat face, *Straight for the webcam's place* fills it upright, and *Straight,
     cut to its outline* suits round or odd shapes.
   - **Grid**: how finely it follows bumps.
   - **Show them on the wall** draws them there, so you can see whether they fit.

   ![The Choose step: a simulated photo of a wall with a box and a round plate, each outlined and listed](img/walkthrough_automap.jpg)

   ![What the projector then shows: the wall, the box and the plate as coloured grids](img/automap_on_the_wall.jpg)

   *Above: what a scan of the simulated room found. Below: the picture **Show them on the wall** sends to the projector.*
6. **Put into the mapping.** They are now ordinary surfaces, and one **Undo mapping** takes them all back.

**Scanning again.** Things you already have are recognised. Those you changed by hand are kept unless you say otherwise: **Keep
mine**, **Take the new one**, or **New one, with my changes**. Surfaces you made yourself are never touched.

**Has anything moved?** takes a few seconds. If the projector was bumped, **Put the picture back** moves every surface back
onto its place, also those you made by hand. If only the webcam moved, it says so and changes nothing. On a wall
without any marks it cannot tell which of the two it was, and asks you to look.

The last scan's photo and numbers are kept beside Stage's state, or in `EntheoLoom_rig` in your user folder when the state
lies inside a copy of the code. A new scan replaces them.

## Check

```
entheoloom rig check
```

It takes about a minute of projector time, and says OK, WARN or FAIL for each point with what to do about it: the projector's resolution and how smoothly
its window runs, the camera, stillness, exposure, darkness, focus, what the camera misses, where it stands, and whether
anything moved. The photo `check.jpg` shows the area it can use, outlined in green. Fix what failed and check again.

![A photo of a lit wall outlined in green, and a list of checks: most OK, three warnings, and focus failed](img/rig_check.jpg)

*A check in the simulated room with things wrong on purpose: the webcam is out of focus, misses the top of the picture, and there is
some light in the room.*

If it picks the wrong device: `entheoloom rig devices` lists them, then add `--display 1` or `--camera 1`.

## Run

```
entheoloom rig run --until 06:30
```

It scans the wall, tries grids from four corners up to 16 x 9 cells, photographs test patterns through each and measures them.
Until the time you gave, it waits for more experiments. At the end, and after any crash, the wall is **black**, not your
desktop. Press Esc in the black window, or switch the projector off.

- `entheoloom rig status` shows every result and the best so far.
- `entheoloom rig stop` ends it early.
- `entheoloom rig add flatten --set cols=10 --set rows=6 --why "finer across"` queues another try, also while it runs.
- `entheoloom rig review 7 keep "lines straight, right edge soft"` records what you saw in the photos of run 7. The best result
  is marked as unseen until somebody has looked at it.

If you walk through the picture, it waits until nothing moves and takes the spoiled photos again. If the computer restarts,
run the same command: finished work is kept. It stops by itself when the projector or the camera disappears, when the disk is
nearly full, or when the graphics card stays too hot.

## One map from several camera positions

Scan, move the camera (not the projector and not the things), scan again. Then:

```
entheoloom rig merge RUN1 RUN2 --out room.json      # the folders of the finished scans
entheoloom rig show room.json                       # on the wall: colours, a grid, each surface alone; photographed and checked
```

`merge` first checks that the scans belong together, then finds the walls and, from the light that does not reach them, the outlines of
what stands in front: leaves with their holes, stems, furniture. `room.png` beside the file shows the result. Name the **newest** scan
first: things that moved since the older ones are put where it has them. What no camera could see is treated as wall, reported, and
hatched in red in the picture; a scan from another side settles it.

## The room in 3D

```
entheoloom rig room RUN1 RUN2 RUN3 --out myroom --export
```

From scans made at two or more webcam places, with the projector not moved in between, this measures the projector's and the webcam's lenses, where the
webcam stood, and how far away every lit place is. Nothing about the lenses has to be known.

![Two views of a room made of points: two walls and a ceiling, with an orange, a green and a pink box before them, and black where nothing was lit](img/room_model.jpg)

*A **simulated** room, seen from two places where the projector never stood. Black is what the projector's light did not reach.*

- **How far to trust it.** The answer says how large the usual miss is, between which values the lens may lie, and how far apart the webcam's places
  were. Move the webcam a good step to the side between scans, at least a fifth of its distance to the wall; a third place helps.
- **It refuses, with the reason,** when there is one scan only, when the scans were made from nearly the same place, or when everything seen is one flat
  wall. Two scans from the same place agree with each other and still give a wrong lens.
- **Square walls.** Three walls that measure within 5 degrees of right angles are drawn at right angles, and the answer says ASSUMED SQUARE. The points stay
  as measured. `--not-square` switches this off.
- **Metres.** Without help the model has no unit. `--tape 400,300,1500,320,1.85` says that the places lit by those two projector pixels are 1.85 m
  apart. A second `--tape` is only compared, and is the one check that does not come from the scans themselves.

**For films made in Blender.** `--export` also writes `room.glb` (walls, a front-side skin of the things, and the projector) and `room_blender.py`. Open the
script in Blender's Scripting tab and run it: its camera then sees exactly what the projector lights, lens shift included. Render at the projector's
resolution, import the film, start Stage with `--program-size` of the same size, and set the surfaces' **Picture** to **From the projector**. Blender is a
separate program; nothing else here needs it.

**For people who do not sit at the projector.** A film rendered from the projector's place looks right from there only. `--seen RIGHT,UP,FRONT` with `--export` also writes `room_blender_seen.py`, whose camera stands where people sit; the three
numbers are those under **Room look, SEEN FROM**. Set the surfaces' **Picture** to **From the viewers' place**, and Stage carries the film onto each wall for that place. Anything deep behind the wall is still right from this one place only.

**What has been tried.** On three scans of one real room (made from two places) the walls and the ceiling came out at 87 to 88 degrees to each other with nothing
assumed. A grid drawn through that model on the real walls had even squares, and its corner lines lay in the room's corners. No tape was used, so the
size of the errors in metres is not known. In a simulated room the lenses come out within 1%. The camera was compared with the measured projector in Blender 4.5
(under 0.01 pixel). No film exported by these commands has been played this way yet.

**Limits.** Things have a front only. A film fits as long as the projector and the things have not moved, and nothing warns you yet when they have. The files show
your room: they stay in the folder you name, and are private like the scans.

## A tree trunk, a bush, rocks

```
entheoloom rig form --use STATE        # STATE: Stage's state folder
```

This measures the true form of things that have no flat side, indoors or outdoors after dark, for the Room looks **Lamp**, **Waves** and **Crystals**
([how they look](WALKTHROUGH.md#light-that-follows-the-real-things)). Close Stage first: the scan needs the projector and the webcam. It scans once, asks you to carry the webcam to the other side of the
projector, and scans again. Each scan takes about 70 seconds and says beforehand how long; with everything it is about four minutes. The room's light must not change meanwhile.

- **It can say NO.** A plain, well lit surface must be measured nearly everywhere; where it is not, the scan is wrong and not the wall. Then it scans once more, and if that is no better it says why, and Stage keeps
  the form it had. The same goes for scans that do not fit together. `--anyway` overrules it.
- **In a wind** it changes to a quick scan by itself, or at once with `--quick`: under a minute, never waiting for things to keep still, less exact. What moved gets soft edges, and leaves that swung far stay dark.
- **What it says.** How well the scans fit together (under 0.6 photo pixels is good; over 1.2, do not use it), how exact the distances are, what was left out, and what is wrong with the light or the surface.
- **`form.png`** shows what was found, with a number on each piece. To use some of them only, run it again on the finished scans: `entheoloom rig form SCAN1 SCAN2 --only 1 --use STATE`.
- **Walls and ground** that are flat and large are left out (`--walls` keeps them), and no light falls where nothing was measured.
- **Gaps between leaves** up to 4 % of the picture's width get light too, with a rough depth, unless something behind was seen through them. `--gap 0.05` closes more, `--gap 0` none.
- **One place is enough** when the lenses are known: `--places 1 --lens lens.json`. The first scan writes that file, and a `room.json` works as well. It is right as long as the projector's zoom is not touched.
- **Dark, wet or shiny things** throw little light back. The scan looks at them a second time with a longer exposure (about 20 seconds more), takes neighbouring spots together for a rough distance, and
  says where a part stayed without answers.

**What has been tried.** The whole way in a simulated yard with a trunk, a bush of single leaves and a rock: trunk 98 % and bush 94 % lit; half of the trunk within 0.1 % of its true distance, of the bush within 0.3 %. On two scans of a real room made
earlier the things came out whole, without the walls. The first quick scan with a real webcam had a large hole on a bright white wall and did not say so;
it was rebuilt, and the new one has met that webcam's faults (bands, its own tones, drifting light) in simulation only. **Not yet tried:** anything outdoors.

Try it without a projector: `entheoloom rig form --sim yard --sim-small`.

## The whole room, for shadows and the sanctuary

```
entheoloom rig space SCAN1 SCAN2 --use STATE        # finished scans from two places or more; --lens room.json if you have it
```

The Room looks **Shadows of light**, **Sanctuary** and **Two lamps** ([how they look](WALKTHROUGH.md#light-that-follows-the-real-things)) need the whole room as one depth picture, walls, cloth and leaves together. This makes it from scans you already
have, in a few minutes, without projector or webcam; the projector must not have moved between them. The sanctuary is right from one place: the one where the scan was made that saw the most, or the one you name with `--seat N`. The file
shows your room, and is private like the scans.

Map the leaves and the cloth first: with `--use`, the outlines in Stage's map make thin stems and the edges of leaves exact. After mapping anew, run it again.

**What has been tried.** One real room, scanned from four places, looked at on the screen only. The looks have not been on a real wall yet.

## A phone photo from another place

`entheoloom rig pattern` puts a still pattern of small squares on the wall. Photograph it from anywhere, without flash, and give the
photos to `entheoloom rig photo a.jpg b.jpg`. It says whether they fit the last scan and what they add. JPEG, PNG and WebP up to 200
megapixels work; HEIC does not. Only the picture is kept, not where or with what it was taken. The same is on the panel's automatic
mapping page, also on a phone when Stage was started for phones.

## Reading the numbers

All in pixels of the camera's photo, from white dots that were not used to make the mapping:

| Number | Meaning |
|---|---|
| dots ... px off | how far the dots lie from where they belong, on average (rms), and the worst one |
| straight | how far the dots of a row or column lie from a straight line |
| evenly spaced | how far they lie from an even grid |
| held-out pattern | the same for a second pattern that never decides anything. Much worse than the first: do not trust the result |
| edges, spill | how far the picture's edge is from where it should be, and light outside it |

Good numbers can still look wrong. Open `grid.jpg` in the run's folder before you believe them.

![Two photos of a test grid with a circle on a bumpy wall: wavy on the left, straight on the right](img/rig_corners_vs_grid.jpg)

*A **simulated** bumpy wall seen by the webcam: four corners only (left), and a grid fitted to the scan (right).*

## Try it without a projector

```
entheoloom rig check --sim uneven
entheoloom rig run --sim uneven --hours 2
```

`flat` is an even wall, `uneven` has bumps, `ledge` also a 12 cm step.

## Limits

- **The webcam's lens.** Webcams bend straight lines. In the control panel this is worked out from the scan and corrected; the
  page says by how much, or that it could not be measured. Then lines are straight in the webcam's own picture and may curve
  a little on the wall. The correction knows one simple bend, which real lenses only roughly follow. The `rig` commands correct it
  too, and then all their numbers are of the straightened photo. `--set lens=false` on an experiment leaves it out, to compare.
- **Do not lock the computer.** Behind the lock screen, or once Windows has switched the screens off, nothing Stage draws can be
  seen and pictures come a few times a second. The check, the scan and the night run notice both, say so and stop.
- "Straight" is always as seen from where the webcam stands.
- Glossy, black or see-through surfaces return too little light to be measured.
- One projector: the one that shows Stage's main window.
- Things are told from the wall by standing out from it. A poster or a painted shape is not found, and something only a
  centimetre or two thick may not be. Outlines have at most eight points.
- 3D objects have a page of their own: [Mapping a 3D object](MAPPING_AN_OBJECT.md). The `rig` commands measure pictures on a wall, not on objects.
