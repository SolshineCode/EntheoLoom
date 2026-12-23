# Films for a room that follow the music (design, not built yet)

> **Planned.** Nothing on this page exists yet, apart from what is named as today's. It is stage 6 of [the plan for agents](AGENTS.md#build-order), and it needs the measured 3D room, which is in work as a
> pull request of its own. Numbers are marked *measured* or *estimated*.

A film rendered for one room can look far better than anything drawn live: real shadows in the real corner, stone, glass, soft light. But it is finished. Its lights blink where they were
rendered, whatever the band plays. The aim here is both: **pictures of film quality whose light, timing and drop follow the music that is playing now.**

Three ideas do it: the light is kept apart from the picture, the film is cut into phases instead of one time line, and what never moves is stored once.

## 1. Layers

| Layer | What it holds | Moves? |
|---|---|---|
| **Base** | the scene under its quiet, steady light | usually |
| **Light passes**, up to six | the same scene lit by *one* group of lights only: seams, lamps, a glowing model, the glow round real things, a flash from behind | often not |
| **Depth** | how far away each point is, for fog and light that travels through the room | as the base |
| **Masks** | which pixels belong to which real thing or model | real things never |

**Why light can be mixed afterwards.** Light adds up: a scene under two lamps is the scene under the first plus the scene under the second. Turning a pass up or down is turning that lamp up or down, with its true shadows and reflections. This holds only in
*linear* light and *before* a film look is applied. So:

- Passes are rendered without a film look (no AgX, no contrast curve) and stored with an ordinary sRGB curve.
- Stage gets a mixer of its own for films: undo the curve, add base and passes with their strengths, apply the film look, encode. The normal **add** blend does not do: it works on finished pictures, and would come out flat or burnt.
- The whole film is **one clip in one cell**, not six layers of the grid. It can be cued, faded, masked and mapped like any clip.
- Blender's fast renderer has no light groups, so each pass is a render of its own. The slow one (Cycles) gives all of them from one render.

**What moves the light.** Each pass has a strength and a colour, as ordinary controls. So everything there is today works on them: **Sound** sources (kick, snare, hat, bands, level, voice), MIDI, macros, the timeline, the assistant. A film arrives with a
suggestion (seams on the kick, lamps on the bass, glow on the level), one slider for how strongly it all reacts, and **Reset**.

**Stored once.** The projector does not move, so neither does the point of view. Light on something that stands still needs *one picture*, not a video: the lamps on a stone wall are a still, and the music plays them. Only passes in which something moves are videos.

## 2. Phases

```
          +--------+   bar   +----------+  drop   +---------+         +-----------+   bar   +---------+
  start ->| QUIET  |-------->| BUILD-UP |-------->| OPENING |-------->| OPEN      |-------->| CLOSING |--> QUIET
          | loop   |         | loop     |         | once    |         | loop      |         | once    |
          +--------+         +----------+         +---------+         +-----------+         +---------+
```

- **Quiet, build-up and open are loops** of whole bars and can last as long as the music does. **Opening and closing play once.**
- **The build-up is a loop as well.** Nobody knows live how long a build lasts. What rises is a control, **Tension**: light, colour and small movement grow with it, over 4, 8 or 16 bars or by hand. It can wait at the top.
- **All of them begin and end in one of two states,** *closed* or *open*, so any phase that may follow another joins it exactly.
- **Changes come on the bar** (or the beat, or at once: the usual **Launch on**), at the live tempo. A phase plays between 0.8 and 1.25 times its own tempo; further off it takes twice or half the bars.
- **Who changes the phase:** you (five pads in the clip panel, on the phone and on MIDI), the energy of the music, or an agent within [its limits](AGENTS.md#how-much-it-may-do-by-itself-one-fader-proposal-to-be-chosen). A pad you press always wins.

### The drop, honestly

- **From a known track** it is exact: beats and drop are found beforehand, and a person confirms the drop.
- **Live it is uncertain and it is late.** Stage hears a drop only when it has happened: today's detector waits for a jump in the sound or a second kick, up to a bar. It can also be fooled, for instance by a filter sweep or a DJ's cut; how often has not been counted. An opening that starts by itself comes after the moment.
- So the best way is a hand: a large **DROP NOW** pad (panel, phone, MIDI). Pressed just before the drop it opens on the next beat; pressed on it, at once.
- When Stage hears a drop by itself, light answers immediately, since that needs no film, and the opening follows on the next bar. This is off by default, and the panel says *may come late or by mistake*.

## 3. No seams, no jumps

- **Loops close by construction.** Everything in a loop turns or travels a whole number of times. The last frame leads to the first in position *and* in speed. The check compares the step across the seam with the ordinary step between two frames, for every layer; a larger one is refused.
- **Light swells.** In a first film for a real room, lights that snapped on with the beat lit up the whole picture within one frame, more than three times a second. Kicks alone come 2.9 times a second at 175 beats a minute, so with the snares a fast track is over that line at once.
- **Every pass knows how much it lights.** When it is made, Stage measures which share of the picture a pass changes by a tenth or more at full strength.
  - *Small* passes (seams, a lamp, the edge of a leaf) may follow single kicks.
  - *Wide* passes (a quarter of the picture or more) follow the level and the bar, with a rise of at least half a second. You can change that; the panel then says what it means.
- **Measured twice.** *Before playing:* the film is mixed off screen against a hard test rhythm at its fastest tempo with the settings it has, and counted with the same meter as the flash limiter. *While playing:* the live count is shown, because nobody can foresee every knob.
- **More than three flashes a second:** a warning with the pass that causes it, and the offers **Soften this pass** and **Switch the flash limiter on**. The limiter stays opt-in. Nothing switches it on for you.

### What a real wall taught

A first film, made by hand in the measured room and with one fixed time line, has been on the real corner it was made for. Judged by eye:

- **It sat on the corner very well.** Points from the scan and stone on the walls fitted best: they belong to the real surface.
- **Bright stone washed out the middle.** A solid of light and a white sun behind it lost against the lit stone round them. A projector cannot make black: light on one part of the wall also brightens the rest of the room. So what matters most
  needs *darker surroundings*, not only more light of its own. For a film this means: the base is dark, the stone gets its light from passes, and while the middle is open the passes round it go down.
- **Thin gold bars read poorly from where people stand.** Lines that carry a shape must be thicker and brighter than looks right on a screen.

What follows from it for the tools:

- **A wall preview.** A test frame is shown as the wall will show it: with the room's own grey added and the wall's colour, both known from the scan, and at the size it has from the viewer's place.
- **Three more checks,** on test frames and before the long render: the middle of attention against its surroundings (a warning under about 4 to 1 on the wall, *a first guess*); lines thinner than about 4 projector pixels that carry a shape (*also a guess*); and how much of the
  picture is bright at once. The numbers get their values from rounds on a real wall.
- **Which pass matters** is said in the scene's description, so that Stage can lower the others when it opens, and keep doing so when the music pushes them up.

## 4. What the panel says

One line at the top of the film's card, never hidden:

| Line | Means |
|---|---|
| **LOCKED TO ONE TRACK:** *name of the track* | one time line made for this track. With other music its picture does not fit. An ordinary rendered film is always this |
| **FOLLOWS ANY MUSIC** | phases and light follow what is playing |
| **LIGHT FOLLOWS, TIMING FIXED** | layers, but one time line: the lights react, the drop does not move |

It also shows for which room it was made, and warns when the projector or the room has changed since.

## 5. What it costs

*Measured* on 40 frames each of a real room film, scaled to 1920 x 1080 (it was rendered at 1280 x 720, so true 1080p detail will be somewhat larger):

| Format | Dark scene | Bright scene | Use |
|---|---|---|---|
| Hap Q, 1920 x 1080 | 1.2 MB a frame | 1.6 MB | base: plain Hap shows steps in dark gradients, which a projector in a dark room makes visible |
| Hap, 1920 x 1080 | 0.6 MB | 0.9 MB | |
| Hap, 960 x 540 | 0.2 MB | 0.25 MB | light passes that move, depth |

*Estimated* from that, for 40 bars at 175 beats a minute (55 seconds of phases, which play for as long as you like), bright scene:

| | On disk | To read |
|---|---|---|
| **Plain:** base, four passes and depth, all full size at 60 frames a second | 20 GB | 370 MB/s |
| **Lean:** base at 30, passes and depth in half size at 30 | 5 GB | 85 MB/s, twice that while one phase hands over to the next |
| **With stills:** as lean, but passes on standing things are stills | about 3 GB | about 60 MB/s |

- **"Lean, with stills" is the plan.** The light itself is worked out 60 times a second from the live sound, whatever the film's frame rate. That is where the eye sees the rhythm. Slow movement at 30, blended between frames, is enough for stone, smoke and a turning solid; an opening with fast parts can be 60.
- **Graphics memory:** films stream through a ring of frames, as long clips do today, not as a whole. The next phase's first second is loaded beforehand, or a drop would stutter.
- **Render time:** a film like it took 1.2 seconds a frame at 1280 x 720 on the test laptop (*measured*: 2,633 frames in 52 minutes, GTX 1650 Ti). At 1080p with four half-size passes, 55 seconds at 30 frames come to about two and a half hours (*estimated*), much less with stills.
- **Not measured yet: the frame time.** Mixing six textures in one pass should be cheap; reading, unpacking and uploading several streams at once is the risk. It is the *first* thing to be built and measured, before any film is made. The bar is 60 frames a second at 1920 x 1080 with 95 % of frames under 14 ms on the test laptop, through a change of phase, with mapping on. If that is not met: fewer moving passes, then a base at 720p.
- **Lean Mode:** one stream and stills only.

## 6. The alternative: draw it live

The same stone walls and temple can be real 3D models that Stage draws 60 times a second in the measured room, with simpler light.

| | Layered film | Drawn live |
|---|---|---|
| **Looks** | true soft shadows, light bouncing between walls, reflections, glass, smoke, fine stone | hard or roughly softened shadows, no bounced light, simple reflections. Good at glowing lines, solids and clear shapes. Beside the film it looks like a game from some years ago |
| **Follows the music** | light: completely. Timing: in phases, on the bar. Movement: as rendered | everything at any moment, movement too. A drop needs no preparation |
| **Change of mind** | render again: minutes to hours | at once |
| **Another room** | render again | measure the room, done |
| **Disk** | 3 to 5 GB for each | a few MB |
| **Graphics card** | a steady load, mostly reading and uploading (*not measured*) | today's 3D scenes add 1.5 to 3.5 ms a frame at 1280 x 720 on the test laptop (*measured*, without shadows). With shadows and walls at 1080p perhaps 6 to 10 ms (*guess*) |
| **Work to build** | mixer, phases, export script, checks | shadows and lights in the model renderer, stone materials |
| **Goes wrong when** | the disk is slow, or the room was moved | the graphics card is weak, or the eye compares it with a film |

**Best together.** They share the room and the projector's place, so they can share a picture: the *film* gives stone, shadow and light passes as stills and short loops, and *live* 3D gives what has to answer at once: the hypercube, sparks, light running
along a seam. Depth decides what is in front. This also answers the largest weakness of each: the film's movement, and the live picture's flat light.

**Suggested order:** the player with a base and still passes first. It already gives film-quality stone whose lamps play the music, needs little disk, and is the smallest thing to build. Then live models on top, then phases, then moving passes. After
the first two, compare on a real wall with the owner of the wall as the judge, before the costly parts are built.

## 7. Build order, within stage 6

| | Step | Done when |
|---|---|---|
| 6a | **Measure:** a bare player with made-up layers | the frame time above is known, for 1 to 6 streams |
| 6b | **Film clip and mixer:** base and light passes, stills or videos, strengths as controls | the sum of all passes at full strength matches a normal render of the whole scene within what the eye can tell; BLACKOUT, Master, FREEZE and undo work as for any clip |
| 6c | **Checks:** seam, black and frozen frames, brightness jumps, flashes, the share each pass lights; contrast of the middle, thin lines; the wall preview | each finds a fault put in on purpose |
| 6d | **Export script for Blender:** the described scene to layers, test frames first | a simulated room, from description to playing, without a hand in between |
| 6e | **Live models in front of and behind the film** | a model is hidden by the film's stone where it should be, to a pixel |
| 6f | **Phases,** pads, Tension, DROP NOW, the line in the panel | any allowed change joins without a visible step, at 90 and at 175 beats a minute |
| 6g | **By themselves:** energy and agents choose phases | the false and late drops are counted on real music, and the numbers are on this page |

**Still open:** whether films are described scenes only, or whether a script of one's own may be used as well ([why it matters](AGENTS.md#films-for-the-room)). Layers and phases are the same either way: a film of your own only has to deliver these files.
