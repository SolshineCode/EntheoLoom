![EntheoLoom](docs/img/banner.jpg)

# EntheoLoom

*An instrument for making mind visible.*

Music has always had its instruments. The visions it calls up never did. They lived behind closed eyes, in the
space between the beat and the body, and vanished when the song ended.

EntheoLoom is a loom for those visions. It spins light from loops and living cameras, from shaders and generated
dreams, and throws it onto walls, trees and the people dancing in front of them, moving as the music moves.

It can be played by a human hand, by a machine mind, or by both at once: two kinds of consciousness improvising
together in the dark, each listening to the music and to each other.

**In plain terms:** a live visual instrument for projection at music events. Pick loops from a library, layer them, bend them with
effects, and let any control follow the sound, the beat or your hands. Built for one performer with a laptop, a
projector or two, and a touchscreen, playing psychedelic and visionary visuals in the dark.

EntheoLoom is the sister project of [EntheoControl](https://github.com/SolshineCode/EntheoControl), a generative
projection-mapping engine. EntheoControl makes pictures from code and sound. EntheoLoom weaves finished loops,
generators and live sources into a show. They talk to each other over Spout.

> **Status: pre-alpha.** It runs, it is heavily tested, and it has been demonstrated on a projector. The Full show
> has played unattended for a whole night (8.7 hours, no errors or restarts, on a laptop with no projector attached).
> It has not yet been played in front of a room or on two real projectors. Read [Known limits](#known-limits) and the
> [open issues](https://github.com/SolshineCode/EntheoLoom/issues) before you trust it with a room.

![Loop Studio looks](docs/img/loop_studio_looks.jpg)

*Six of the fifteen looks that Loop Studio renders as seamless loops. Every frame above was drawn by this code.*

## Vision

*Psychedelic* means "mind-manifesting" and *entheogenic* means "bringing forth the divine within". EntheoLoom
takes both literally: an instrument for making mind visible, human and non-human, as the visual half of a duet
with music. It is built to be played by a human pilot, by an AI agent pilot, or by the two together as co-pilots,
with the AI sensing intent and helping make the human's expression more immersive. Cameras, generated images and
video, and real-time AI models are all part of where it is going.

**[Read the vision and roadmap](docs/ROADMAP.md).** AI agents can already co-pilot Stage over MCP, on one screen or a
fleet of them: **[connect your agent](docs/AGENTS.md)**. Contributions toward the vision are warmly welcome, and so are new
directions of your own: they are merged when they fit the vision and its principles (the performer stays in
charge, the audience stays safe, the show runs offline). Looks, loop packs and docs count as much as code.

## What is in the box

| Part | Folder | What it does |
|---|---|---|
| **Stage** | `stage/` | The live performance program: a grid of clips in layers and columns, a browser control panel, sound analysis, effects, transitions, timeline, MIDI, OSC, recording, projection mapping. |
| **Loop Studio** | `studio/` | Makes the loops. A look is a shader plus parameters, driven only by loop phase and a seed, so every loop closes exactly. Batch export by seed and palette. Engine and command line only for now. |
| **loopkit** | `loopkit/` | The loop library both programs share: the clip format, seam checking, and import of any outside video or image (crossfade, ping-pong or exact loops; cut-outs and depth maps). |
| **`entheoloom`** | `entheoloom/` | One command for all of it: play, make loops, import, list, check the machine, stop. See [The command](#the-command). |

## Stage

### The idea

A clip grid like the ones in professional VJ software, with one rule added: **every control is drivable**. Opacity,
an effect's amount, a kaleidoscope's angle, a generator's colour: each can follow a sound band, a drum hit, the
beat, an LFO, a step sequence, a macro dial, the clip's own position, the progress of a transition, or **breath**:
a slow, weighted follower that swells with the music and settles like an exhale, with a little wander of its own so
a quiet passage never sits dead still. Up to four drivers per control, combined in a fixed order.

### What it can do today

- **Grid, decks, layers, columns.** Cue a column or a single cell, then GO on the next beat, bar, phrase or right
  now. Nine launch steps on one shared grid, with a per-clip and per-column override.
- **LIVE and NEXT.** Flip one switch and every dial edits what is cued instead of what is on screen.
- **17 blend modes** (the W3C separable set, plus add, luma key and its inverse).
- **33 effects**, each with a wet/dry mix and a per-pixel **selection** that limits it to part of the picture: by
  brightness, hue, a radial or band region, another layer as a matte, or the clip's **depth map**.
- **Flights**: wrap any clip into a tunnel, fly over it as a plane, look around inside it as a sphere, fall into
  it forever, or fly round the inside of a torus lined with it (the way ahead curves off to one side instead of
  pointing at the middle of the frame; the picture becomes the walls, with its brightness as relief).
- **10 generators** that need no file: gradients, noise, tunnel lines, rings, grid, stripes, starfield, spectrum.
- **8 procedural scenes** drawn live on the graphics card, no video file needed: Ascend Portal, Glass Torus, Hilbert
  Torus, Twirl Tunnel, Sacred Lotus, Hyper Cube, Plasma Nebula, Fractal Temple. Each has the same 13 controls (zoom,
  tilt, spin, twist, speed, detail, layers, colour, kaleidoscope, mirror, echo, shockwave, prism), 33 presets in all,
  a **Randomize scene** button (one undo step) and **Save preset** into Looks.
  Hyper Cube and Fractal Temple are heavy: about 12 to 17 ms a frame at 1280x720 on a GTX 1650 Ti (the others 2 to
  5 ms), so with other layers playing the show drops below 60 fps on a card of that class.
- **Transitions**: cut, fade, iris, aperture, dive, morph and **soup** (the new picture seeps through the old one
  along its own brightness and a drifting flow, so both are on screen at once for a while), in beats or seconds, per
  layer or per clip.
- **Clip play modes**: loop, bounce, random, once and clear, once and hold. In and out points. Toggle and
  hold-to-play triggers. An optional per-layer autopilot that is off at every start.
- **Full show**: one button and Stage plays the set by itself. It changes scenes on the phrase lines, follows the
  energy of the music and hands the controls back the moment you touch one. It needs no AI service.
- **Co-pilot**: proposes the next look into PREVIEW once per phrase. You take it with GO or let it pass.
- **Senses**: Stage can hear a voice in the music, and read movement from a camera that is playing, as sources any
  control can follow. Lyrics to text and raised hands are experimental and off by default.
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
- **3D models**: `.glb` files in the library's `models` folder play in a grid cell like a clip, drawn live on a
  transparent background so they float over the layers below. They turn with the beat and can lean, wobble and
  grow. They can be lit, drawn as glowing outlines of their edges and creases, given a rim glow, coloured in one hue,
  in rainbow colours by the way each face points, or in their own material colours. They can burst apart into
  tumbling faces, shrink into separate faces, twist, ripple, repeat round a ring into a mandala, turn see-through,
  throw echo shells, glow with real bloom, shimmer like oil on water, or carry depth bands toward you.
  **Skins:** any loop from the library can be wrapped onto a model (box, sphere, cylinder, or the model's own texture
  layout), tiled and scrolled, playing in time with the beat. Every look is a control that can follow the music.
  **Fly-through:** switch `fly` on and the camera goes inside the model and flies along it, the model repeated end
  to end without end and fading into the layer below: streets between buildings, tunnels, shafts
  (`tools/make_demo_models.py` writes three to try).
  The models are made elsewhere, for example by an AI agent driving a CAD tool such as
  [Sculta](https://github.com/wrong-nebula/sculta), and are only played here. A file written again under the same
  name shows its new shape within two seconds. The Assistant and AI agents over MCP can place models and skins.
  See [3D models](docs/WALKTHROUGH.md#3d-models) in the walkthrough.
- **Recording** of the output with the sound it reacted to.
- **Safety net**: blackout and freeze that work from the output window's keyboard with no browser, a fallback clip,
  and a health readout. An output **flash limiter** holds back flashing above three per second. It is
  always in force while Full show, the co-pilot or an AI agent is playing; for your own playing you switch it on in Setup (or start with `--flash-limit on`).
- **Assistant** (off until you enable it): an AI helper that knows every control and can coach, suggest or act. It
  can never touch master brightness, blackout, the flash limiter, show files, recording or mapping.
- **AI agents over MCP**: Claude Code, Hermes, agy or your own client can see the show and cue into PREVIEW
  (`entheoloom mcp`, see [docs/AGENTS.md](docs/AGENTS.md)).

### What leaves your computer

Nothing, while the Assistant is off, the co-pilot and Full show do not use the AI, and no MCP agent is connected.
The show runs offline.

- **Each time you ask the Assistant something**, this is sent to the AI service behind the tool you chose (Claude
  Code or Antigravity), under your own login: the words you type, the names and tags of up to 40 library clips, and
  a summary of the show. The summary holds the names of layers, decks and clips, effects and control values, the
  tempo, the sound levels, whether a voice is heard, and, while a camera plays, the room's movement and crowd
  numbers.
- **The co-pilot set to AI or Both, and Full show with "Let the AI set direction"**, send a short note when they
  ask for an idea: the sound energy, tags of what plays and of the library, and the names of the looks to choose from.
- **An MCP agent** you connect can read the same summary and can look at small pictures of the output and the
  preview. If a camera is on the output, the agent sees that picture.
- **Lyric lines** (the experimental Lyrics sense) are shown in the panel. They are sent to the AI service, or given
  to an MCP agent, only if you switch on **Share lyrics with AI** in Setup, under Senses. It is off by default.
- **Sound and camera pictures** are never saved and never sent by Stage.

![Effects on a mandala](docs/img/effects_on_a_mandala.jpg)

*Some of the effects on a Loop Studio mandala, weak to strong from left to right.*

![Generators](docs/img/generators.jpg)

*The ten generators, three settings each.*

![3D models](docs/img/models.jpg)

*3D models: neon edges, oil-slick shimmer, a mandala of copies, faces bursting apart, a skin with glow, a skinned
ring of copies.*

![Procedural scenes](docs/img/scenes_1.jpg)

![More procedural scenes](docs/img/scenes_2.jpg)

*The eight procedural scenes.*

The walkthrough has [a tour of the panel](docs/WALKTHROUGH.md#4-a-tour-of-the-panel) and shows
[how to cue and GO](docs/WALKTHROUGH.md#6-cue-then-go).

## Learn it

- **[Your first show](docs/WALKTHROUGH.md)**: install, get loops, start Stage on a projector, cue and GO, layers,
  effects that follow the sound, importing your own videos, saving, MIDI, mapping and recording, step by step with
  screenshots.
- **[Troubleshooting](docs/TROUBLESHOOTING.md)**: a black projector, a clip that does not show, a refused panel link,
  imports, sound, MIDI and frame rate.

## Quick start

Tested on Windows 11 with Python 3.11 and an NVIDIA GTX 1650 Ti (4 GB). Nothing here is Windows-only by design
except Spout and loopback capture, but no other platform has been tried.

```powershell
git clone https://github.com/SolshineCode/EntheoLoom
cd EntheoLoom
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\entheoloom doctor
```

You also need a full **ffmpeg** build on your PATH that includes the Hap encoder (the gyan.dev "full" build does;
the one bundled with imageio-ffmpeg does not). `entheoloom doctor` checks this and everything else, and says what
to do about anything missing.

Get the free starter loops (about 1 GB: 50 ready-made loops), or make your own, then play them
([more on getting loops](docs/WALKTHROUGH.md#2-get-some-loops)):

```powershell
# 0. download the starter loops (sacred geometry, tunnels, wormholes, kene, flights, show recordings)
.\entheoloom starter

# 1. render a few seamless loops into the library
.\entheoloom make metatron --palettes gold,ultraviolet
.\entheoloom make ring_tunnel --palettes neon

# 2. or turn any video or image into loops
.\entheoloom import path\to\video.mp4 --bpm 120 --beats 4,8

# 3. play
.\entheoloom --windowed
```

It prints the address of the control panel. Open it in a browser on the same machine. Useful options:
`--monitor 1` (full screen on the second display), `--library PATH`, `--no-midi`, `--osc-in PORT`,
`--program-size 1920x1080`. [Starting Stage on a projector](docs/WALKTHROUGH.md#3-start-stage) explains the display
numbers.

To type `entheoloom` from any folder, add the EntheoLoom folder to your PATH. The command uses the `.venv` next to
it when there is one, and `python` otherwise. `python -m entheoloom` does the same on any platform.

Keys in the output window work even if the browser is closed: **B** blackout, **F** freeze, **Space** GO, **Enter**
GO now, **Backspace** cancel, **1-0** cue a column, **[** and **]** previous and next deck, **T** tap tempo, **H**
show the key list. See
[BLACKOUT, FREEZE and Master](docs/WALKTHROUGH.md#12-blackout-freeze-and-master).

Run the tests (the browser tests need Chrome, Edge or Playwright's Chromium, and are skipped without one; the full
run takes about 20 minutes):

```powershell
.\entheoloom test
```

## The command

`entheoloom help` lists everything, and `entheoloom help COMMAND` explains one command.

| Command | What it does |
|---|---|
| `entheoloom` or `entheoloom play` | Start the live program. Options such as `--windowed` and `--monitor 1` go straight after it. |
| `entheoloom status` | Say whether the live program is running. |
| `entheoloom stop` | Close the running program cleanly. It writes the automatic backup; press Save first to keep the show under its name. `--force` ends it at once. |
| `entheoloom mcp` | Let AI agents see and play Stage over MCP. See [docs/AGENTS.md](docs/AGENTS.md). |
| `entheoloom looks` | List the Loop Studio looks and colour palettes. `--long` describes each look. |
| `entheoloom make LOOK` | Render seamless loops of a look: `--beats`, `--bpm`, `--seeds 1,2,3`, `--palettes a,b`, `--size`, `--alpha`. |
| `entheoloom starter` | Download the free starter loops into the library (`--list` to see them first, `--only a,b`, `--force`). Clips you already have are skipped. |
| `entheoloom import FILE` | Turn a video or image into loops: `--bpm`, `--beats 4,8,16`, `--closure`, `--name`, `--tag`. Camera and phone video (29.97, 59.94, 23.976 frames a second) is cut to the nearest frame, at most 1 % off the tempo. |
| `entheoloom from-recording FILE` | Cut loops from a recording made by the loop recorder. |
| `entheoloom bake ...` | Bake 3D models, fly worlds, morphs or show chapters into Lean looping clips (`model`, `fly`, `morph`, `chapter`, `decimate`, `status`, `verify-pack`). |
| `entheoloom lean-pack` / `entheoloom pack` | Bundle baked clips, decimated models, credits and shows into a verified Lean Pack folder. |
| `entheoloom cutout CLIP` | Cut the subject out of a clip (needs torch and a GPU). |
| `entheoloom depth CLIP` or `--all` | Write depth maps for clips (needs torch and a GPU). |
| `entheoloom library` | List the loops in the library, with size, codec, tags and whether each has alpha or depth. `--check` lists problems. |
| `entheoloom preview looks` / `effects` | Render contact sheets of looks, or of every effect on your own clips. |
| `entheoloom doctor` | Check Python, packages, ffmpeg with Hap, OpenGL, the library, the drum weights and sound capture. |
| `entheoloom devices` | List displays (for `--monitor`), sound devices and MIDI ports. |
| `entheoloom test` | Run the tests; pytest options pass through, for example `entheoloom test -k soup`. |
| `entheoloom bench` | Time how fast Loop Studio renders on this machine. |
| `entheoloom drums`, `entheoloom soundcheck` | Train and score the drum detector; measure what the sound analysis hears. |
| `entheoloom version` | Print the version and where it is installed. |

`doctor`, `devices`, `library`, `looks` and `status` take `--json` for scripts. Loop commands use the `library`
folder next to the program unless you pass `--library FOLDER`, so they work from any folder. Only one live program
runs per state folder: a second `entheoloom` says so and stops. When something does not work,
[Troubleshooting](docs/TROUBLESHOOTING.md) starts from `doctor` and `devices`.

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

## Lean Mode (low-power & headless projector setups)

For tiny laptops or tablets with weak integrated graphics (such as a Dell Venue 11 Pro 7130 with Intel HD 4200 and
4 GB RAM), **Lean Mode** runs Stage headless directly to the projector while you control the show from a smartphone
browser over Wi-Fi or a phone hotspot:

- **Profiles, budgets & capability gate (`--lean on|off|auto`, `--lean-preset venue11`, `--fps-cap 30`):** caps
  resolution (`854x480`), frame rate, VRAM cache (`224 MB`), model triangles (`50,000`, auto-decimated in pure NumPy),
  and working buffer format (`RGBA8`), switches off unused subsystems and strictly blocks microphones/webcams, keeps
  the output flash limiter untouched, and degrades or routes heavy scenes/effects to pre-baked loops. Lean OFF leaves
  standard behaviour unchanged.
- **Headless launch & phone panel (`--headless`, `--qr-overlay`):** binds the LAN control panel (`--host 0.0.0.0`,
  `--no-browser`), displays a scannable pairing QR code with token rotation, and serves a mobile-first phone UI
  (`/?phone=1`) showing live controls, Fly pads, and the Lean capability gate.
- **Offline baking & Lean Pack (`entheoloom bake`, `entheoloom pack`):** bakes heavy 3D models, fly-through worlds,
  morphs, and show chapters into 480p Hap/H.264 loops and packages them with decimated models, credits sidecars, and
  SHA-256 checksums.

See **[docs/LEAN_MODE.md](docs/LEAN_MODE.md)** for the complete setup guide, commands, and feature matrix (note:
real Dell Venue 11 Pro 7130 hardware, real GPU baking, and phone hotspot field use are currently **UNTESTED ON THE
TARGET**).

## Drum detection

The kick / snare / hat detector is a tiny network (about 4,200 weights, 24 hidden units) that runs in numpy in under
a millisecond per audio block.
Its weights are **data under their own licence** (CC BY-NC-SA 4.0), kept in `stage/models/` apart from the AGPL
code, because they were trained on research datasets licensed for non-commercial use. Delete that folder and Stage
still runs; only the Kick, Snare and Hat triggers go quiet. The first version of the model (2,819 weights), its
training and its honest evaluation are described at
[huggingface.co/Solshine/tiny-drum-onset-detector](https://huggingface.co/Solshine/tiny-drum-onset-detector). The
weights here are a later retrain with club-style synthetic data added; that page does not describe them yet.

## Known limits

Read these before trusting it with a room full of people.

- **Flashing.** This is an instrument for strobing, flashing visuals. The flash limiter is always in force while
  Full show, the co-pilot or an AI agent is playing; for your own playing you switch it on in Setup. When on, it
  counts flashes per pixel as well as on a coarse grid, so fine patterns that invert are caught
  too, but it is a help and not a certified photosensitivity filter. Warn your audience as you would for any strobe.
  See [Performing safely](docs/WALKTHROUGH.md#20-performing-safely).
- **Kick detection on electronic music is unproven.** The first version caught about one kick in eight on a real
  trance track. A reworked version scores well on a synthetic club-music test set but has not been re-checked on
  real tracks yet, and it fires more false kicks on rock. Until it is, prefer the bass band follower.
- **Nothing has been verified on two real projectors.** Multi-output and edge blending are tested with hidden
  windows on one display only. A five-minute hardware checklist is in `stage/DESIGN.md`.
- **No MIDI controller profile has been verified on hardware.**
- **The newest panel screens have only been tested against a practice server** in a headless browser, not yet
  against the real program on a touchscreen: clip playback options, layer options and autopilot, the blend and
  effect pickers, generators, output effects, the breath driver, and the Setup sheet for outputs, OSC and the flash
  limiter. The depth-selection warning cannot show yet, because the program does not report missing depth maps to
  the panel.
- **Loop Studio has no screen.** It is an engine and a command line.
- **Cut-outs** pick the wrong subject in busy scenes; point at the subject by hand.
- A few timing-sensitive tests can fail when the machine is under heavy load and pass when run alone.
- `stage/DESIGN.md` lags the code in places (the effect count, the breath driver, the flash-limiter setting).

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
- **Starter loops** (downloaded by `entheoloom starter` from the
  [starter-clips-v1 release](https://github.com/SolshineCode/EntheoLoom/releases/tag/starter-clips-v1)):
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Use them in your shows, paid gigs included; credit
  "EntheoLoom starter loops by SolshineCode" and share changed versions under the same licence.
- **Third-party libraries** keep their own licences: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Copyright (C) 2026 SolshineCode and contributors. See [NOTICE.md](NOTICE.md).
