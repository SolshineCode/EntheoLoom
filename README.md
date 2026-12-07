# EntheoLoom

**A live visual instrument for projection at music events.** Pick loops from a library, layer them, bend them with
effects, and let any control follow the sound, the beat or your hands. Built for one performer with a laptop, a
projector or two, and a touchscreen, playing psychedelic and visionary visuals in the dark.

EntheoLoom is the sister project of [EntheoControl](https://github.com/SolshineCode/EntheoControl), a generative
projection-mapping engine. EntheoControl makes pictures from code and sound. EntheoLoom weaves finished loops,
generators and live sources into a show. They talk to each other over Spout.

> **Status: pre-alpha, not show-ready.** It runs, it is heavily tested, and it has been demonstrated on a projector,
> but it was written in a few intense days and has known open issues, including one in the photosensitive flash
> limiter (see [Known limits](#known-limits)). Do not run it in front of an audience yet.

![Loop Studio looks](docs/img/loop_studio_looks.jpg)

*Six of the fifteen looks that Loop Studio renders as seamless loops. Every frame above was drawn by this code.*

## What is in the box

| Part | Folder | What it does |
|---|---|---|
| **Stage** | `stage/` | The live performance program: a grid of clips in layers and columns, a browser control panel, sound analysis, effects, transitions, timeline, MIDI, OSC, recording, projection mapping. |
| **Loop Studio** | `studio/` | Makes the loops. A look is a shader plus parameters, driven only by loop phase and a seed, so every loop closes exactly. Batch export by seed and palette. Engine and command line only for now. |
| **loopkit** | `loopkit/` | The loop library both programs share: the clip format, seam checking, and import of any outside video or image (crossfade, ping-pong or exact loops; cut-outs and depth maps). |

## Stage

### The idea

A clip grid like the ones in professional VJ software, with one rule added: **every control is drivable**. Opacity,
an effect's amount, a kaleidoscope's angle, a generator's colour: each can follow a sound band, a drum hit, the
beat, an LFO, a step sequence, a macro dial, the clip's own position, or the progress of a transition. Up to four
drivers per control, combined in a fixed order.

### What it can do today

- **Grid, decks, layers, columns.** Cue a column or a single cell, then GO on the next beat, bar, phrase or right
  now. Nine launch steps on one shared grid, with a per-clip and per-column override.
- **LIVE and NEXT.** Flip one switch and every dial edits what is cued instead of what is on screen.
- **17 blend modes** (the W3C separable set, plus add, luma key and its inverse).
- **37 effects**, each with a wet/dry mix and a per-pixel **selection** that limits it to part of the picture: by
  brightness, hue, a radial or band region, another layer as a matte, or the clip's **depth map**.
- **Flights**: wrap any clip into a tunnel, fly over it as a plane, look around inside it as a sphere, or fall into
  it forever.
- **10 generators** that need no file: gradients, noise, tunnel lines, rings, grid, stripes, starfield, spectrum.
- **Transitions**: cut, fade, iris, aperture, dive and morph, in beats or seconds, per layer or per clip.
- **Clip play modes**: loop, bounce, random, once and clear, once and hold. In and out points. Toggle and
  hold-to-play triggers. An optional per-layer autopilot that is off at every start.
- **Floating objects**: send copies of an image through the scene from any side, or from the centre toward you.
- **Timeline**: arrange clips, column cues, automation lanes, markers and hold sections, and record your moves.
- **Sound**: loopback or microphone capture, eight bands, a tempo estimate, and kick / snare / hat detection by a
  tiny neural network (optional, see [Drum detection](#drum-detection)).
- **MIDI**: learn from any control, set up a controller by touching it, clock in. Nine controller profiles are
  included; none has been verified on hardware yet.
- **OSC** in and out, off by default.
- **Projection mapping**: corner-pinned quads and polygon masks, feathering, calibration aids, edge blending, and
  up to three output windows from one render.
- **Live sources**: Spout senders and cameras in a grid cell.
- **Recording** of the output with the sound it reacted to.
- **Safety net**: blackout and freeze that work from the output window's keyboard with no browser, a fallback clip,
  a health readout, and an output **flash limiter** that holds back full-screen flashing above three per second.
- **Assistant** (off until you enable it): an AI helper that knows every control and can coach, suggest or act. It
  can never touch master brightness, blackout, the flash limiter, show files, recording or mapping. Enabling it
  sends clip names, tags and a show summary to the AI service you choose.

![Effects on a mandala](docs/img/effects_on_a_mandala.jpg)

*Some of the effects on a Loop Studio mandala, weak to strong from left to right.*

![Generators](docs/img/generators.jpg)

*The ten generators, three settings each.*

## Quick start

Tested on Windows 11 with Python 3.11 and an NVIDIA GTX 1650 Ti (4 GB). Nothing here is Windows-only by design
except Spout and loopback capture, but no other platform has been tried.

```powershell
git clone https://github.com/SolshineCode/EntheoLoom
cd EntheoLoom
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

You also need a full **ffmpeg** build on your PATH that includes the Hap encoder (the gyan.dev "full" build does;
the one bundled with imageio-ffmpeg does not).

Make some loops, then play them:

```powershell
# 1. render a few seamless loops into the library
.\.venv\Scripts\python.exe -m studio.export metatron --library library --beats 8 --bpm 120 --palettes gold,ultraviolet
.\.venv\Scripts\python.exe -m studio.export ring_tunnel --library library --beats 8 --bpm 120 --palettes neon

# 2. or turn any video or image into loops
.\.venv\Scripts\python.exe -m loopkit.ingest path\to\video.mp4 --library library --bpm 120 --beats 4,8

# 3. play
.\.venv\Scripts\python.exe -m stage --windowed
```

Stage prints the address of its control panel. Open it in a browser on the same machine. Useful options:
`--monitor 1` (full screen on the second display), `--library PATH`, `--no-midi`, `--osc-in PORT`,
`--program-size 1920x1080`.

Keys in the output window work even if the browser is closed: **B** blackout, **F** freeze, **Space** GO, **Enter**
GO now, **Backspace** cancel, **1-0** cue a column, **T** tap tempo, **H** show the key list.

Run the tests (the browser tests need Chrome installed):

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\stage tests\loopkit tests\studio
```

## How it is built

- **Python 3.11, moderngl and GLSL.** One render thread owns the GL context and the whole show state. Everything
  else (the browser, MIDI, OSC, the assistant) sends commands into one queue.
- **Loops live in video memory.** Clips are Hap (DXT) frames held as compressed texture arrays, decoded by a small
  parser of our own, so launching a clip never waits on a video decoder.
- **The playhead is locked to the beat clock**, not to wall time. A loop that is 8 beats long is 8 beats long at
  any tempo.
- **The control panel is plain ES modules** served by the Python standard library. No framework, no build step, no
  network resources.
- **Every contract is written down** in [`stage/DESIGN.md`](stage/DESIGN.md), [`loopkit/FORMAT.md`](loopkit/FORMAT.md)
  and [`studio/DESIGN.md`](studio/DESIGN.md).

## Drum detection

The kick / snare / hat detector is a 2,819-weight network that runs in numpy in under a millisecond per audio block.
Its weights are **data under their own licence** (CC BY-NC-SA 4.0), kept in `stage/models/` apart from the AGPL
code, because they were trained on research datasets licensed for non-commercial use. Delete that folder and Stage
still runs; only the Kick, Snare and Hat triggers go quiet. The model, its training and its honest evaluation are
described at [huggingface.co/Solshine/tiny-drum-onset-detector](https://huggingface.co/Solshine/tiny-drum-onset-detector).

## Known limits

Read these before trusting it with a room full of people.

- **Flash limiter gap.** An independent review found that a fine pattern (stripes, a checkerboard) inverting several
  times a second can pass the limiter, because it measures brightness on a coarse grid. A fix is in progress. Until
  it lands, treat the limiter as a help, not a guarantee, and do not drive the stripes or checker generators fast.
- **Kick detection on electronic music is unproven.** The first version caught about one kick in eight on a real
  trance track. A reworked version scores well on a synthetic club-music test set but has not been re-checked on
  real tracks yet, and it fires more false kicks on rock. Until it is, prefer the bass band follower.
- **Nothing has been verified on two real projectors.** Multi-output and edge blending are tested with hidden
  windows on one display only. A five-minute hardware checklist is in `stage/DESIGN.md`.
- **No MIDI controller profile has been verified on hardware.**
- **Many newer features have no control in the panel yet** (clip play modes, the new blends and effects pickers,
  generators, output effects, OSC and output setup). They work through the command API and are documented in
  `stage/DESIGN.md`.
- **Loop Studio has no screen.** It is an engine and a command line.
- **Cut-outs** pick the wrong subject in busy scenes; point at the subject by hand.
- A few timing-sensitive tests fail when the machine is under heavy load and pass when run alone. One test
  (`test_h17_depth_ids_skip_live_sources`) fails in this snapshot: its fix is part of the renderer round that is
  still in progress.

## Credits and how this was made

Designed and directed by [SolshineCode](https://github.com/SolshineCode). The code was written in pair-programming
sessions with Claude (Anthropic), using teams of AI agents under human direction, with independent reviews by
Gemini. Every review finding was reproduced with a failing test before it was fixed.

Inspiration: the live visual journeys of Johnathan Singer and the clip-grid workflow of professional VJ tools. No
code, footage or artwork from either is included. Notes on what we learned from studying Singer's published
interviews are in [`docs/research/`](docs/research/).

## Licence

- **Code:** [GNU Affero General Public License v3.0 or later](LICENSE). You may use, study, change and share it. If
  you distribute a changed version, or run one for others over a network, you must share your changes under the
  same licence and keep the attribution notices.
- **Drum detector weights** (`stage/models/*.json`): CC BY-NC-SA 4.0. See `stage/models/README.md`.
- **Third-party libraries** keep their own licences: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Copyright (C) 2026 SolshineCode and contributors. See [NOTICE.md](NOTICE.md).
