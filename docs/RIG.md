# Measuring a wall with a webcam

A projector shows slowly changing stripes, a webcam photographs them, and from that EntheoLoom works out which projector
pixel lights each spot of an uneven wall. It can then bend a picture so that it looks straight from where the camera stands.
The result is an ordinary curved surface that you can go on editing by hand.

You never need this: mapping by hand works without a camera (see [the walkthrough](WALKTHROUGH.md#16-projection-mapping)).

**What has been tried.** Everything here was built and tested in a simulated room. It has **not yet run on a real projector
and camera**. In this version it is a set of commands; the guided version in the control panel comes next.

## Before you start

- **Flashing.** The stripes fade in and out, at most two changes a second, but they are high in contrast. Do not run this
  where anyone who is sensitive to flashing light or to stripes can see it.
- **Privacy.** The webcam photographs whatever is in front of it. The photos stay in a folder on your computer,
  `EntheoLoom_rig` in your user folder. No sound is recorded.
- It needs `opencv-python` (`pip install opencv-python`) and ffmpeg, which EntheoLoom uses anyway.

## Set up

1. Put the projector where it will stay. In its own menu switch keystone, auto keystone and digital zoom **off**.
2. Plug it in, press **Windows+P** and choose **Extend**. In Windows' display settings give it its own resolution and 100 %
   scale.
3. Put the webcam to the **side** of the projector, at least 25 cm away for every metre to the wall, so that it sees the
   whole projected picture with a dark margin all round. Fix it so that it cannot move.
4. Switch the lights off, close the curtains, and leave the picture.

## Check

```
entheoloom rig check
```

It takes about a minute of projector time, and says OK, WARN or FAIL for each point with what to do about it: the projector's resolution and how smoothly
its window runs, the camera, stillness, exposure, darkness, focus, what the camera misses, where it stands, and whether
anything moved. The photo `check.jpg` shows the area it can use, outlined in green. Fix what failed and check again.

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

## Try it without a projector

```
entheoloom rig check --sim uneven
entheoloom rig run --sim uneven --hours 2
```

`flat` is an even wall, `uneven` has bumps, `ledge` also a 12 cm step.

## Limits

- "Straight" means straight in the camera's own picture. A wide webcam bends straight lines itself, and that bend ends up on
  the wall. The simulated camera has such a lens, so the numbers above do not show it.
- Glossy, black or see-through surfaces return too little light to be measured.
- One projector, and one rectangle. Finding several surfaces by itself, and comparing a 3D model's edges with the real
  object's, are not built yet.
