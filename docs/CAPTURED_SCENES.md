# Captured scenes: heavy looks as loops

Moving blocks, a jaguar that pushes out of them, the brick transition and the neon hands are too heavy to draw live on a small computer. Here they are
drawn beforehand, full screen, seen by an ordinary camera from the audience's place. So they look deep on any flat screen or projector, with or
without projection mapping, in normal Stage and in Lean Mode. Nothing measured in a real room is in them. The jaguar and the hands are our own models.

## What is baked, and what listens

| | |
|---|---|
| **Baked to the beat** | All movement: the swell of the blocks, the jaguar rising and sinking, the hands' gestures. It was drawn to a made-up, exact beat. Stage plays a loop in step with its tempo, so the movement stays on the beat at any tempo. It cannot react to your music. |
| **Really listens** | In a set: how much of its second layer is seen. That layer is the extra light of the same picture, and its opacity follows the bass of the live music. |

## Use them

- **A single clip** goes into the grid like any other. The transitions are transparent: put one on a layer above, start it, and change the scene below while the
  wall is whole, from 0.35 to 0.50 of its length (beats 3 to 4 of 8).
- **A set** is two or three clips that lie on each other. **Setup > Sets of loops**: one tap puts it into an empty column, with its mix and its reactions,
  and starts it. A set changes how its layers mix, for every clip on those layers.
- **Harvest a scene** in the same place draws one into your library, at a tempo and size you choose. It takes minutes and shares the graphics card with the
  show. It is refused while a show performs, and in Lean Mode.
- **Your own Room look**: set BLOCKS or NEON as you like them in the Mapping view, then press **Harvest this look as a loop**. The loop shows your look in a neutral
  room of ours; your mapping is not in it. The other looks flow round the outlines of mapped things, so they cannot be harvested without them. If your look holds a 3D
  model of somebody else, its licence is written down as unknown: look it up before you share the loop.
- **In a terminal:** `entheoloom bake scene` lists them; `entheoloom bake scene blocks-corner --size small --bpm 140`.
- **AI agents** have the tool `stage_loops` (list, load, harvest); the assistant has the commands `loopset` and `bake`.

| Size | Picture | For |
|---|---|---|
| `small` | 852 x 480, 30 a second | Lean Mode; larger blocks and thicker lines, and the set that listens |
| `hd` | 1280 x 720, 30 a second | a normal computer, and the starter pack |
| `full` | 1920 x 1080, 60 a second | the full program on a strong graphics card; about 60 MB for every second, a third of that for a quiet dark picture |

## The mudras

`mudra-<name>-soft-set`: one gesture comes slowly out of the dark before a quiet arch, stays, and goes again, in 32 seconds. **The gesture is the lamp**: warm gold sits where thumb and
fingers meet, between the palms in Anjali, in the open palm of Abhaya, Varada and Karana. It falls on the inner sides of the fingers, fades to the wrist and breathes over eight seconds
(`embers` in `stage/bake/casting.py`). The hands are dark otherwise, with a fine rim, and an arm hides what is behind it until nothing of the arm is seen.

These are gestures of living religions and of yoga, not decoration: a clip shows one of them, whole, for 16 seconds or more, and carries its name, its tradition and its meaning. What
each one is, and where that is written, stands in [MUDRAS.md](MUDRAS.md).

A mudra at full size is 570 to 700 MB. In a dark room its soft shine may show faint rings: the film format (Hap) keeps dark gradients in coarse steps.

## How a loop closes

Nothing is blended over at the seam. A look moves by its clock, and in a bake that clock closes: every turning speed is moved to the nearest one that makes
whole turns in the loop, every drift through noise is bent into a circle of the same length, and what follows the music has run for some rounds before
the first picture is kept (`stage/mapping/looptime.py`). In a live show none of this is used.

## Flashing

Every harvest measures it and says so (`stage/bake/flashes.py`): how often a quarter of the picture or more gets brighter or darker together, and how
much of the picture flickers spot by spot. A clip with more than three large changes of light a second, or with more than a quarter of the picture flickering
spot by spot, is marked `flickers`, says so in its description, and does not get into a pack. The brick transitions with
flying blocks are such clips. They stay in the program for those who want them. For the pack there are the **turning blocks**: each block turns in its own place, so that every
point of the picture changes once on the way in and once on the way out (`stage/bake/turning.py`). The measurement protects nobody by itself: a projector, a room and another layer change it.
