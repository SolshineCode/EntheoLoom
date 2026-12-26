# Your first show

This walkthrough takes you from a fresh download to playing loops on a projector. You need a Windows laptop with a
graphics card, a projector on a second display output, and some music playing on the laptop or into a microphone.

Something not working? See [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

Steps 1 to 20 are your first show. After them: [the timeline](#21-the-timeline), [generators](#22-generators),
[dials](#23-dials-macros), [clip autopilot](#24-clip-autopilot), [keyboard shortcuts](#25-keyboard-shortcuts), [the session log](#26-the-session-log),
[updating](#27-update-to-a-new-version) and [macOS and Linux](#28-macos-and-linux).

## 1. Install

### With the setup file

> **Not released yet.** There is no public download of the setup file so far. Until there is, install
> [from the source](#from-the-source).

You need 64-bit Windows 10 or 11, a graphics card with a current driver, and about 500 MB of free space (about 1.8 GB more
for the free loops).

1. Download `EntheoLoom-Setup-<version>.exe` from the
   [Releases page](https://github.com/SolshineCode/EntheoLoom/releases) and double-click it.
2. Windows shows a blue box, **"Windows protected your PC"**. The file is not signed, so Windows does not know who made it. If
   you downloaded it from the Releases page, press **More info**, then **Run anyway**. If you got it from anywhere else,
   do not.
3. Leave the box about the **faster graphics chip** ticked if you have a laptop with two (it does nothing on other computers).
   You can change it later in Windows Settings > Display > Graphics; the uninstaller takes it away.
   Press **Install**. It does not ask for an administrator password.
4. **EntheoLoom** is now in the Start menu, and on the desktop if you left that box ticked.

Open it. After some seconds a window with the picture appears, and the control panel opens in your browser. The first time,
the panel shows the **first steps**:

1. **Where should the picture go?** It lists your screens. **Show the numbers** puts a big number on each one, so you see which
   is which. Press **Show the picture here** for the projector. If you do not press **Yes, keep it**, the picture goes back by
   itself after 20 seconds. With one screen the picture stays in a window.
2. **Get something to show.** It says how big the free loops are and how much space you have, then downloads them. You can go on
   as soon as the first few are there, and you can stop and go on later.
3. **Play a show.** Play some music on the computer and press the button. The [Full show](#19-full-show) does
   the rest.

**Skip** closes the first steps at any point. To open them again press **?** at the bottom, then **First steps**.

In the Start menu, in the folder EntheoLoom:

| Entry | What it does |
|---|---|
| EntheoLoom | Opens it. When it is open already, opens its control panel again. |
| Close EntheoLoom | Saves the show and closes it. Closing the window with the picture does the same. |
| EntheoLoom files | Your loops, shows, recordings and settings (`%LOCALAPPDATA%\EntheoLoom`). |
| Check this computer for EntheoLoom | Says whether anything is missing (this is `entheoloom doctor`). |
| Uninstall EntheoLoom | Removes the program. It asks whether to delete your files too; **No** keeps them. |

Where this walkthrough says `.\entheoloom ...`, type `%LOCALAPPDATA%\Programs\EntheoLoom\entheoloom.cmd ...` instead.
The setup file has no MCP server, no voice sensor, no cut-outs or depth maps and no tests: those need the source.

### From the source

You need:

- **Python 3.11** or newer.
- **A graphics driver with OpenGL 3.3.** Any recent NVIDIA, AMD or Intel driver has it.
- **A full ffmpeg build with the Hap encoder** on your PATH, for example the gyan.dev "full" build. You need it to make
  and import loops. Playing loops works without it.

Then, in PowerShell:

```powershell
git clone https://github.com/SolshineCode/EntheoLoom
cd EntheoLoom
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\entheoloom doctor
```

`entheoloom doctor` checks Python, every package, ffmpeg with Hap, OpenGL, the loop library, the drum weights and sound
capture. It says what to do about anything missing. Optional parts (MIDI, Spout, cameras) only switch their feature off
when they are missing.

**Optional: a local model for the co-pilot.** The co-pilot (step 18) can let a small AI model that runs on this
computer pick among its ideas, with nothing sent anywhere. Stage works without it. To set it up:

1. Install [Ollama](https://ollama.com/download), the free program that runs the model. EntheoLoom never installs it
   for you.
2. Run `.\entheoloom model`.

It checks that Ollama is running and that this computer has the disk space and free memory, says what it is about to
fetch, and then downloads it with `ollama pull`: the model **LFM3-VL 2B** by Liquid AI
(`hf.co/LiquidAI/LFM3-VL-2B-GGUF:Q4_K_M`), about 1.3 GB, from
[Hugging Face](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF). The model comes under the **LFM Open License v1.0**:
free to use, change and share, also commercially, unless you or your organisation has a yearly revenue of 10 million
US dollars or more, in which case commercial use is not licensed. That is a summary;
[read the licence](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/blob/main/LICENSE) before you rely on it. Run the
command again and it downloads nothing. `--check` only says whether the model is there, `--model NAME` fetches another
Ollama model (then start with `.\entheoloom --local-model NAME`). The EntheoLoom repository holds no model files.

For a weak machine there are smaller ones: `.\entheoloom model --list` shows the measured models with size, licence and result,
`.\entheoloom model --pick LFM2-700M` fetches the small one (0.47 GB), and `.\entheoloom model --use LFM2-700M` makes it the one
that is asked from the next start (`--use default` goes back).

## 2. Get some loops

Stage plays loops from the `library` folder (the first steps can fill it for you). Pick any of these:

- **The starter loops.** About 50 ready-made loops, about 1 GB, free to use in your shows (CC BY-SA 4.0).

  ```powershell
  .\entheoloom starter
  ```

  The pack has further groups that come only when you ask for them, such as [captured scenes](CAPTURED_SCENES.md) with depth: tick them on
  the first-run screen, or use `--list` to see them and `--group depth` to get one. On a small computer take `--group depth-small`.

  Or, once Stage is running, press **Get starter loops** in the Library. It is in the middle of an empty library, and
  in the **Filters** menu when you already have loops. It asks before it downloads. Clips you already have are skipped,
  so running it again only fetches what is missing.

  ![The Library tab with its Filters menu open](img/walkthrough_library.jpg)

- **Make your own** with Loop Studio. `entheoloom looks` lists the looks and palettes.

  ```powershell
  .\entheoloom make metatron --palettes gold,ultraviolet
  ```

- **Import a video or image.** See [step 11](#11-bring-in-your-own-videos-images-and-gifs).

## 3. Start Stage

Plug in the projector first, then run:

```powershell
.\entheoloom devices
```

It lists your displays with a number for each. Display 0 is usually the laptop screen and display 1 the projector.
Then start Stage:

```powershell
.\entheoloom --windowed       # the output in a normal window, for trying things out
.\entheoloom --monitor 1      # the output full screen on display 1 (the projector)
```

Stage remembers the display for next time. `--windowed` forgets it and opens a window again.

You can also choose the screen while Stage runs: press **?** at the bottom, then **First steps**. The picture moves there at
once and goes back by itself after 20 seconds unless you keep it.

Stage opens the control panel in your browser. The console also prints the address, a line like
`[stage] control panel: http://127.0.0.1:8770/?k=...`. The part after `?k=` is a token that is new every time Stage
starts, so an old bookmark will not work. Use the new address.

On a new installation the panel opens the [first steps](#with-the-setup-file). In a browser that has not seen the panel
before it shows a six-step quick start. Press **?** at the bottom (or the ? key) to open it again. Point at any
control and the hint bar at the bottom of the screen says what it does.

## 4. A tour of the panel

![The whole panel](img/walkthrough_panel.jpg)

**The tabs along the top.** **Stage** is the page to perform on. The others are for one job each: **Timeline**, **Mapping**, [**Figures**](FIGURES.md), **Library** (the browser with
room to look), **AI** (the Assistant, and who changed what), **Sound & MIDI**, and **Setup**. Alt+1 to Alt+8 switch between them. Each tab has an
address of its own (`#mapping`), and a reload opens the tab you were on. [Where everything is](PANEL_MAP.md) lists every place.

**Always there, whatever the tab.** At the top right: **who plays** (you, or the AI, with **TAKE OVER**), tempo and TAP, pause, **Master**, **FREEZE** and
**BLACKOUT**. At the bottom: what the control under the pointer does, the MIDI lamp, undo, the show files and recording.

On Stage, from top to bottom:

- **The clip grid.** Each row is a **layer** and each column is a **scene**. Layers stack: layer 1 is at
  the bottom, higher layers draw on top of it. The column numbers along the top cue a whole scene at once.
- **The AI lane**: AUTO PILOT, FULL SHOW and CO-PILOT, what the AI is doing now, what it will do next, its idea with **Take**, **Skip** and
  **Next idea**, and the last change with who made it. What an AI does is violet everywhere in the panel.
  ![The AI lane: the co-pilot has an idea, with Take, Skip and Next idea, and the last change on the right](img/walkthrough_ailane.jpg)

- **The middle bar** holds the decks, the beat, Launch on, Transition, ADJUST, the A / B crossfader, Dials and the sound meters.
- **OUTPUT · AUDIENCE** is what the projector shows right now, and **PREVIEW · ONLY YOU** what is cued: what the audience will see after
  you press GO. **GO, NOW and CANCEL** sit under them. In a tall window they are at the bottom left, on a laptop to the left of the grid.
- **Layer and Clip panels** show the settings and effects of the selected layer and clip.
- **The browser** (bottom right) has your loops (Library), Effects, Sources and Looks.

**Who changed what** is on the AI tab, for you and for every AI:

![The AI tab: the Assistant, the ways to share the show, and the list of who changed what](img/walkthrough_ai_tab.jpg)

The grid colours: **orange** is playing, **blue** is cued and goes live on GO, **dashed orange** is counting down to go
live, **white** is selected, and a **dimmed row** is a layer that does not show on the output. Point at the small
legend in the grid's corner to see this list in the panel.

![The clip grid: Kene Slow plays on layer 1, Ocean is cued in column 2](img/walkthrough_grid.jpg)

## 5. Put clips on the grid

Drag a loop from the Library onto a grid cell. Or tap the loop, then tap a cell. Use **+ Layer** for more layers and
the **+** at the end of the column numbers for more columns.

## 6. Cue, then GO

Cueing is a preview. Nothing changes for the audience until you press GO.

| Do this | What happens |
|---|---|
| Tap a clip | It is cued: it shows in PREVIEW and turns blue. |
| Tap a cued clip again | It is taken out of the cue. |
| Tap a column number (or press 1 to 9) | Every clip in that column is cued. |
| Press **GO** (or Space) | Everything cued goes live on the next beat, bar or phrase, as **Launch on** says. |
| Press **NOW** (or Shift+Space, or hold GO) | Everything cued goes live at once, whatever Launch on says. |
| Press **CANCEL** (or Esc) | The cue is dropped. The output does not change. |
| Double-tap a clip | It launches straight away, on the Launch on timing. |

![OUTPUT, PREVIEW and the GO row](img/walkthrough_monitors.jpg)

**Launch on** in the middle bar sets when GO lands: now, the next beat, bar, 4 bars or phrase. A clip that is counting
down shows a dashed orange border and the beats left.

**ADJUST: LIVE / NEXT** in the middle bar (or the Tab key) picks what the dials edit. On LIVE they change what is on
screen. On NEXT they change what is cued, and the changes land with GO.

## 7. Build a scene with "Cue only this clip"

A normal cue only changes the layers you cued. The others keep playing. Sometimes you want one clip to be the whole
next scene. For that:

- **Alt-tap** the clip, or
- right-click it (or hold it on a touchscreen) and choose **Cue only this clip**.

Every other layer stops when you press GO. The layer strips say so: "stops on GO" appears under the layer name.

![Cue only this clip: layer 1 stops on GO](img/walkthrough_cue_only.jpg)

To take a single layer back out of the cue, tap its cued clip again, or right-click it and choose **Take out of the
cue**. GO then leaves that layer as it is.

## 8. Layers

Each layer strip on the left of the grid has:

- **The opacity fader.** At 0% the layer is invisible, even when its clip plays.
- **B** (bypass): hide this layer without losing its clips or settings.
- **S** (solo): show only this layer, and any other soloed layers.
- **X** (stop): take the clip off this layer, on the Launch on timing.
- **A / B / A B**: which side of the crossfader the layer is on. Tap to change it. The **A / B** fader in the middle bar
  blends side A against side B. A layer on "A B" ignores the crossfader.

Select a layer (tap its name) to see more in the Layer panel. **Blend** sets how it mixes with the layers below it: Add
brightens, Normal covers (except through see-through parts), Multiply darkens, and there are 17 modes in all. **+ FX layer** adds a layer that holds only
effects, which change everything below it.

## 9. Effects, and making things follow the sound

Open the **Effects** tab in the browser. Press **+ Layer** or **+ Clip** next to an effect, or drag it onto the Layer
or Clip panel. **Output effects** under the GO row act on the whole output.

Every slider has a **Sound** button. Press it and add a source:

![The Sound sheet for a clip's Speed](img/walkthrough_sound.jpg)

| Source | What the control does |
|---|---|
| Sound band | Follows how loud one part of the sound is. |
| EQ band | Follows any frequency window you choose. Drag the two handles on the live spectrum, or tap Sub, Kick, Snare, Vocal or Hats. It can follow the level or jump on each hit. |
| Sidechain | Follows a second sound input (a microphone, a drum machine, a line from the DJ) instead of the music. Choose it under **Sidechain** in the sound meters menu; until you do, it costs nothing. |
| Hit | Jumps on each kick, snare, hat or beat, then falls back. |
| Wave | Swings up and down by itself, in time or free. |
| Steps | Walks through steps you draw, in time with the beat. |
| Clip curve | Follows a curve over the playing clip. |
| Dial | Follows one of the eight dials (the **Dials** button in the middle bar). |
| Transition | Follows a transition as it runs. |
| Breath | Follows a sound band like breathing: weighted, slow to let go, never quite still. |

A **Wave** can swing one way from the slider, or both ways around it (**Direction**), and has quick rates from a
quarter bar to four bars. **MIDI Learn** in the same sheet binds the control to a knob in one tap.

Up to four sources per control. The sound meters in the middle bar (Level, Low, Mid, High, and the K, S, H lights for
kick, snare and hat) show what Stage hears. **Tap the meters** to choose the sound input: "What this laptop is playing"
(loopback) or a microphone or line input.

**Music that is not playing from this laptop** (a DJ's sound system, a band, a renegade wall at a festival): tap the
meters and pick a microphone, or a line input fed from the mixer. A line feed is far cleaner than a microphone. With a
microphone, put it where the music is louder than the crowd. Stage remembers the choice, so switch back to "What this
laptop is playing" at home. A recording made this way records what the microphone hears, voices included.

### A voice in the music

A Sound band or Breath source can listen to **Voice (singing or speech)** instead of a band: it rises while someone
sings or speaks and falls back between phrases, and drums or pads do not move it. A Hit can fire on **Singing starts**.
The Full show uses the same signal to leave room for a singer (calmer, less busy scene changes while it hears vocals).

Voice is **on by default**. It needs `onnxruntime` (in `requirements.txt`) and one more step for the model file:
`pip install --no-deps silero-vad` (`--no-deps` keeps pip from fetching torch, which Stage does not need for this).
Without them the source reads 0 and Setup says what is missing. It runs on this computer; no sound is saved or sent
anywhere. To switch it off: **Setup**, **Senses**, **Voice**.

**Lyrics (experimental, off by default).** In **Setup**, under **Senses**, switch on **Lyrics** to turn finished sung
phrases into text, shown in that card. It needs `pip install faster-whisper`, which downloads a small speech model
the first time. The sound never leaves this computer and only the last few lines are kept, in memory.

The text stays on this computer too, unless you say otherwise. The Assistant's AI service and connected AI agents
get the lyric lines only when **Share lyrics with AI** is on (Setup, Senses). It is off by default. With a microphone as
the sound input, the lines can hold whatever was said near it, so leave sharing off unless you want that.

### The Senses settings

The **Setup** tab has a **Senses** card with four switches:

| Switch | At first start | What it does |
|---|---|---|
| Voice | on | listens for singing or speech in the music |
| Lyrics (experimental) | off | turns sung phrases into text; needs Voice |
| Room | on | reads movement from a camera while that camera plays |
| Raised hands (experimental) | off | looks for raised hands in the camera picture; needs Room |
| Share lyrics with AI | off | lets the Assistant and AI agents read the last lyric lines; needs Lyrics |

Your choices are remembered.

What leaves the computer: sound and camera pictures never do. The numbers (sound levels, "a voice is heard", the
room's movement and crowd) are part of the show summary. That summary is sent to the AI service each time you ask
the Assistant something, and a connected AI agent can read it. With the Assistant off and no agent connected,
nothing is sent.

### The room, through a camera

While a camera plays in the grid (Sources tab, **Look for cameras**, put it in a cell and launch it), the Sound sheet
offers a **Room (camera)** group: **Room: movement**, **Room: crowd energy** (a slow average), **Room: movement
left-right** and **up-down**, and **Room: sway with the beat**. Let a glow follow the crowd, or slide a picture toward
where people move. The Full show blends a little crowd energy into its own.

Room is **on by default** and does nothing until a camera plays. To switch it off: **Setup**, **Senses**, **Room**.
Stage reads only numbers from the picture, about ten times a second: no frame is stored or sent anywhere. The
numbers are part of the show summary (see "The Senses settings" above). Point the camera at the people, not at the
projection, or the projection's own light counts as movement. **Raised hands** is an experimental extra (Setup,
Senses) that needs a pose model file; Setup says where to put it.

## 10. Tempo

![The top bar: the tabs, who plays, tempo, TAP, pause, Master, FREEZE and BLACKOUT](img/walkthrough_midbar.jpg)

- **TAP** (or T) along with the music, four taps or more. The number is the tempo in BPM. Tap it to type a tempo.
- **RESYNC** (or R) makes this moment beat 1 of the phrase, without changing the tempo.
- **−** and **+** nudge the beat earlier or later while you hold them. **½** and **2×** halve or double the tempo.
- **MIDI clock**: if a controller or DJ software sends MIDI clock, Stage follows it. Turn this off with **Follow MIDI
  clock** in the MIDI settings. While a MIDI clock is driving the beat, TAP does not change the tempo.
- **Pause** (the button next to TAP) holds the beat. Clips that follow the tempo and waiting launches wait, while free
  clips keep running. Press it again to carry on from the same beat.
  While a MIDI clock is driving the beat, Pause does not hold it.
- **Ableton Link** shares the tempo, the beat and the bar with DJ software and musicians on the same network. See below.

Loops are locked to the beat, so an 8-beat loop stays 8 beats long at any tempo.

### In time with DJs and musicians: Ableton Link

Many music programs can do Link: Ableton Live, Traktor, Serato, rekordbox, a lot of phone and tablet apps, and other visual
software. All programs on one network that have Link on are one group, with one tempo and one bar. There is nothing to
connect and nobody is in charge: whoever changes the tempo changes it for everybody.

Press **LINK**, left of RESYNC, and switch it on. The same switch is on the MIDI page, and on the phone page under
**Tempo & Sound**. It is off until you do this, and Stage remembers it. To switch it on for one evening only, start Stage with
`--link on`.

> **Ask first.** The others can see that somebody joined, and a tempo change in Stage is a tempo change for the whole band.

What it says:

- **On, looking for others**: nobody else is there. Stage keeps its own tempo.
- **Sliding into time**: somebody is there. Stage has their tempo at once and moves into their bar a little faster or slower,
  for two bars at most. The picture never jumps.
- **In time: 2 others, 124.0 BPM**: done. The number on the LINK button is how many others there are.

Whoever was there first sets the tempo. If Stage joins a running group it takes theirs. If the others join Stage, they get
Stage's.

What the tempo buttons do while others are in the group:

| Button | For everybody | Only in Stage |
|---|---|---|
| Typing a BPM, **½**, **2×** | changes the tempo | |
| **TAP** | changes the tempo, from the fourth tap on | your taps do not move the beat |
| **RESYNC** | nothing | your 16-beat phrase starts at the nearest bar line of the group, and a nudge is taken back |
| **−** and **+** (nudge) | nothing | the picture runs a little before or after the others, and stays there. Good for a slow projector |
| **Pause** | nothing | your beat stops. When you go on, it slides back into their bar |
| **Bar 1 now, for everybody** (in the LINK sheet, asks first) | this moment is beat 1; their beat jumps | |

The group knows the bar, not the phrase. Press RESYNC when a new phrase begins, so that "Next phrase" and drops land where the
music turns.

**Follow their start and stop** is a second switch, also off at first. When the others press stop, Stage holds its beat;
when they press start, it goes on. It works from the next start after you switched it on, and Stage never starts or stops the others.

**MIDI clock and Link together:** MIDI clock leads while it runs. Link stays connected and leads when the MIDI clock stops. As long
as MIDI clock leads, nothing you do in Stage changes the group's tempo.

**When the others leave or the network fails**, Stage goes on from the same beat at the same tempo, and tells you. If a computer
drops out without a goodbye that takes about six seconds.

The Full show never changes a shared tempo. The Assistant and other AI agents can see how Link stands. They cannot switch
it on, and they can change the tempo only where you let them control the live show.

A pad on a MIDI controller can switch Link on and off: **Actions** on the MIDI page. Link works in Lean Mode too.
If the others do not show up, see [Ableton Link does not find the others](TROUBLESHOOTING.md#ableton-link-does-not-find-the-others).

## 11. Bring in your own videos, images and GIFs

Press **Add video or image** in the Library, or drop files onto the browser from your desktop. You can also use
`entheoloom import FILE` from the command line.

- **Videos** (.mp4, .mov, .m4v, .mkv, .webm, .avi) are cut into loops. Pick the loop lengths (4, 8, 16 beats), the
  tempo to cut at and how the loop closes (Auto, Crossfade, Bounce or None), then press **Start**.
- **Still images** (.png, .webp, .jpg, .tif, .bmp) become one clip. Transparency is kept, so a PNG cut-out floats over
  the layers below it.
- **Neon from a picture.** Add a drawing and pick *How to show it: As neon*. Black lines become glass tubes in the colours
  beside them, large black areas become outlines, flat colours get an outline of their own, and everything else is black. With
  *light runs along the tubes* it is a loop of 8 beats. Drawings, logos and comics work best, white lines on black too; a photo gives
  only its edges. A picture with no lines or edges is refused, and says so. In a terminal: `python -m loopkit.ingest fish.png --neon`
  or `--neon=run`.

  ![A leaf as in a photo, a pencil drawing, a white drawing on black and a fish with thick black outlines, each beside itself as neon tubes](img/neon_from_picture.jpg)
- **Animated GIFs** become loops and keep their transparency. So do videos with real transparency (ProRes 4444,
  WebM with alpha). A GIF that is too short for the lengths you picked keeps one loop of the longest length that fits.
- **Where is this from?** The import sheet asks this for each file: **I made it**, **I own it or have rights**, or
  **From somewhere else** (the default). Add an optional **Credit / source**, such as the artist's name or a link. The
  answer is recorded in the clip, so a clip from somewhere else is never put in a published pack by mistake. To change
  it later, run `entheoloom library --set-origin SLUG made|owned|external --credit "TEXT"`.

Files can be up to 2 GB. Importing needs ffmpeg with Hap (step 1).

### 3D models

Stage plays 3D models (`.glb` files) live, like a clip. It does not make them: build or download them elsewhere (an
AI agent driving a CAD tool such as [Sculta](https://github.com/wrong-nebula/sculta), Blender, or any program that
exports glTF binary) and put them in the library's `models` folder (`library/models/temple.glb`). Names are lower
case letters, digits, `-` and `_`.

1. Open the **Sources** tab in the browser. Under **3D models**, press **Refresh** to list the files.
2. Drag a model onto a grid cell, or tap it and then tap a cell. The cell shows a **3D** tag. Cue it and press GO as
   for any clip. The model is drawn on a transparent background, so the layers below show around it.
3. Select the cell. The Clip panel shows **3D MODEL · NAME** and its controls:
   - **Motion:** speed (turns per 4 beats, negative turns the other way), tilt, wobble (a rock on the beat), size.
     To face the object by hand: **turn** sets the heading about its upright axis (-1 to 1 is half a turn each way,
     and it adds to the spin: with speed 0 it holds it there), **tilt** leans it towards you and **roll** banks it
     like a plane (clockwise, half a turn each way). Heading comes first, then tilt, then roll, so tilt and roll
     always mean "towards me" and "round the view" whichever way it faces. In a fly-through turn does nothing.
   - **Drawing:** fill (lit surface), edges (glowing outlines of edges and creases), width, rim, hue, saturation,
     rainbow (colour by the way each face points), own colors (the file's material colours, and its own photo
     texture when it has one, as museum 3D scans do: only a base colour picture inside the `.glb` is shown, a skin
     replaces it).
   - **Looks:** explode (faces fly apart and come back: drive it with the bass), shrink (gaps between faces), twist,
     ripple (a bulge travelling up the model), copies and spread (a ring of copies: a mandala; spread 0 gives a
     star), xray (see-through), echo (shells flying outward, one per beat), glow (bloom on lines and rim),
     iridescence (oil-on-water colours), scan (depth bands moving toward you).
   - **Skin:** skin (how much the skin covers the colour), mapping (0 box, 1 sphere, 2 cylinder, 3 the file's own
     texture layout), skin scale (repeats), skin scroll (slides it along), skin gain (the skin's brightness, 1 as
     it is), skin floor (the surface is never darker than this share of the model's own colour).
   - **Fly-through:** fly (the switch), fly speed (model lengths per 4 beats, negative flies backwards), axis (0 along
     Z, 1 along X, 2 up Y), lane x and lane y (where the camera is across the model), look x and look y (steer), roll,
     fov, fog (how far you see before it fades into the layer below) and gap (space between repeats).
   - **Exploring inside a fly-through** (the last three controls): fly glide (the time the camera takes to follow lane,
     look, roll, fov, reach, along and fly speed: 0 at once, 1 about three seconds, eased in and out, and it banks into
     a sideways move, so a knob thrown over is a smooth turn), reach (how far lane x and lane y go: 1 stays in the
     clear middle, up to 4 takes the camera out of it, into a side chamber or right up to a far wall; it stops just
     short of anything solid and moves aside for what comes up as it flies, so it never goes through a wall) and along (moves the camera further along the model: with fly speed 0
     you stop at a detail and place yourself by hand). To go into a detail: turn fly glide up to about 0.7, slow fly
     speed down, turn look x towards the side, then push lane x over with reach above 1. The preset buttons **Fly: along
     the left wall**, **Fly: along the right wall**, **Fly: low over the floor**, **Fly: into the left side**, **Fly:
     into the right side** and **Fly: back to the middle** do those moves in one tap.
   - **Close flight** (the last seven controls; the model stays an object and the camera comes to it): close (brings
     the camera from its usual place down to just above the surface), aim x and aim y (the spot it flies to and looks
     at, across and up the model: a face, a crown), graze (lays the view over so you look along the surface instead
     of straight down at it), glide (how long the camera takes to follow those four and orbit: 0 at once, 1 about three
     seconds; it eases in and out and banks into sideways moves, so a knob thrown over or a preset is a smooth flight,
     never a jump) and cruise (flies on by itself: the model pitches under the camera, once round in 32 beats at 1,
     negative backwards; back at 0 the model comes upright again) and orbit (carries the camera round the spot it is
     aimed at, half a turn each way, so you circle a hand or a face rather than the model's middle; put a saw LFO
     on it with **Sound** to keep circling). One tap does it: the preset buttons **Fly low over
     it**, **Orbit close** and **Skim round and over** glide the camera down into a flight, and **Fly back out**
     brings it home. With speed the model also turns under you. The camera follows the ground and does not go inside the model's resting shape (explode, ripple, twist, copies and spread move the surface and can
     reach the camera, so keep them off while you are close).

   An AI agent or the Assistant can fly it too ([flying round 3D models](AGENTS.md#flying-round-3d-models)); a clip
   that does is in [the demo clips](DEMO_CLIPS.md#4-flying-over-the-gwaneum).

   Every control can follow the sound like any other (step 9). **Randomize look** picks a new motion, colour and
   glow, but never breaks the model apart and never changes the skin.
4. **Skin it.** In the Clip panel's **Skin** row, drag a loop from the Library onto the row, or tap a loop in the
   Library and press **Use the tapped loop**. The loop plays on the model's surface, one loop per its own length in
   beats. **Clear** takes it off. Like any clip setting, a skin on a playing clip waits in NEXT until GO.

   **When a skin leaves the model too dark** (a loop of thin lines on black, or any dark loop on the walls of a
   fly-through, where you are inside and little light reaches): turn **skin floor** up first (0.5 keeps the shapes
   in half their own colour wherever the loop is black), then **skin gain** (2 doubles the loop's brightness),
   then **edges** and **glow** for lit outlines. In a fly-through, less **fog** shows more of what is ahead, and
   **skin** under 1 lets the model's colours through everywhere. A busy bright loop that washes the shapes out
   wants the opposite: **skin** down to 0.6, **edges** up. **mapping** 0 (box) suits flat walls and stairs; 2
   (cylinder) suits round tunnels and caves, and stretches on flat faces seen end on.

5. **Fly through it.** A model made as a tileable segment (a street, a tunnel, a shaft whose two ends match) can be
   flown through. Run `python tools/make_demo_models.py library/models` to write three: `city_street`, `tunnel_ribs`
   and `shaft`. Press **Refresh**, put one in a cell and switch **fly** on. The camera goes inside and flies along the
   model, repeated end to end for ever and fading into the layers below. Set **axis** to 0 for the street and the
   tunnel and 2 for the shaft. With fly on, **roll** is the barrel roll (-1 to 1 is half a turn each way: a saw LFO on
   it spins the view for ever; **speed** does nothing), **wobble** sways the lane
   with the beat, **copies** stand round the way you fly (a kaleidoscopic tunnel), and tilt, size, rim, xray and echo do
   nothing. The camera starts in the open street, and parts of the model with a glow (emissive) material
   light up with **own colours** on. Randomize look leaves every fly control alone.

Save the file again under the same name and the new shape shows within two seconds, without touching the show.
Files must be self-contained `.glb` (not `.gltf` with separate files), without Draco or meshopt compression, at most
2 million triangles and 256 MB. Simple models cost well under a millisecond a frame; many copies, echo and glow on a
detailed model cost the most. If a model does not show, see [Troubleshooting](TROUBLESHOOTING.md#a-3d-model-does-not-show).

**Scenes: several models in one space.** A model cell can hold up to three more models. They share one depth, so
they cross in front of, behind and through each other.

1. Select the model's cell. The Clip panel has a **Scene** row.
2. Drag a model from the 3D models list onto that row, or tap one in the list and press **Add the tapped model**.
   The **x** on a name takes it out, and **Clear** takes them all out. Like a skin, a change on a playing clip
   waits in NEXT until GO.
3. Pick a ready-made look: **Drift through**, **Phase in turn**, **Crossing light**, **Ghosts**, **Kick scatter**,
   **Sometimes bump** or **Bumper cars**.

| Control | What it does |
|---|---|
| scene bounce | the share of meetings that bounce. 0 (the default) always passes through, 1 always bounces |
| scene drift | how fast they wander |
| scene kick | how hard each kick drum pushes them |
| scene phase | the models dissolve and come back in turn (0 is off) |
| scene glow | a line of light where two surfaces cross (0 is off) |

They follow the sound like any other control. A smaller **size** gives them more room, so they overlap less. A cell
with no extra models plays as before. Scenes cost more graphics time than one model, so watch the frame rate.

**Making models: shape-forge.** The [`shape-forge`](../shape-forge/README.md) folder is a separate workspace for
making models, not part of the show. It needs Node.js (`npm ci` in that folder installs Sculta) and Python with
numpy, pytest and Pillow.

- `python -m shape_forge.build --install ../library` builds every scene in `shape-forge/scenes` with Sculta,
  checks it (a fly segment must be exactly one repeat long, with matching ends and a clear path for the camera)
  and copies it into the library's `models` folder.
- **Museum scans:** `python -m shape_forge.smithsonian search life mask` lists 3D scans from the Smithsonian's
  Open Access collection that are CC0 (free to use, change and show). `fetch 3d_package:ID --name NAME --install
  ../library` downloads one, with a note of where it came from. Searching wants a free api.data.gov key in
  `SI_API_KEY`; without one only a few searches an hour are allowed.
- A Sculta scene can start from a scan (`load("scans/NAME.glb") | remesh(...)`) and change it: twist it, cut it,
  ring it with copies. `scenes/lincoln_mandala.sculta` is an example.
- The agent skill `shape-forge/skills/entheoloom-shapes/SKILL.md` teaches Claude Code or Hermes the whole workflow:
  copy it into the agent's skills folder, and add Sculta's MCP server (`node shape-forge/node_modules/sculta-3d/bin/sculta-mcp.mjs`).

**Onto the real object.** If the model is a model of a real thing in the room (a box, a cast, a print), Stage can
draw it from where the projector stands, so its picture lands on the thing itself. The switch is **Stand at the
projector** in the Clip panel; it needs the object calibrated first. See [Mapping a 3D object](MAPPING_AN_OBJECT.md).
This has been tested against a simulated projector only.

### Fly a 3D model by hand

You can fly the 3D model that is playing with the keyboard, or with two pads on the screen. Press **V**, or the
**FLY** button in the corner of the OUTPUT monitor. The button turns orange and says what the keys move:
**FLY: CAMERA** or **FLY: MODEL**. Press **V** again to switch it off.

| Key (while FLY is on) | Camera, in a fly-through | Camera, round a single model | Model |
|---|---|---|---|
| W / S | forward / back along the route | in close / back out | larger / smaller |
| A / D | left / right | round it, left / right | turn left / right |
| Q / E | down / up | aim lower / higher | roll |
| Left / Right arrow, or J / L | look left / right | aim left / right | turn left / right |
| Up / Down arrow, or I / K | look up / down | look along the surface, more / less | tilt |
| Shift (hold) | twice as fast | | |
| Z (hold) | a third of the speed, for fine moves (Ctrl also works in the output window) | | |
| Space | stop where it is | | |
| R | put back what you moved | | |
| C | switch between camera and model | | |
| V | FLY off | | |

- **It moves smoothly.** A key does not jump the picture: the speed builds up, and when you let go it coasts to rest
  in about a second. It is the same at any frame rate. Close up it turns slower, so a face that fills the picture does
  not whip round. The fastest turn (a model, with Shift) is 72 degrees a second.
- **Which model.** The one that is playing; with several, the one on the highest layer. With none playing the keys do
  nothing. A model with **Fly** on is flown through; any other model is flown round.
- **The pads.** Press the **FLY** button for the same controls on the screen: drag in **Move** or **Look** (further
  from the middle is faster, let go and it rests), hold **Up** or **Down**, choose **Slow**, **Normal** or **Fast**,
  and press **Stop**, **Put back**, **Camera** or **Model**.
- **Space and R change meaning while FLY is on.** They are Stop and Put back, not GO and Resync. Use the GO button
  (or Enter in the output window) to launch while you fly; T, B, F, H and the number keys work as always. Switch FLY
  off and Space is GO again. Keys do nothing while you type in a text field.
- **With the Full show.** Flying by hand does not pause the Full show. While you fly, its camera leaves that model
  alone and it does not replace that model's clip; the other layers change scenes as usual. After you stop touching
  the keys for the time in **Full show waits** (8 seconds unless you change it; 4 seconds to 1 minute), its camera
  carries on from where you left it.
- **What it changes.** The same controls you see in the clip panel (Close, Orbit, Aim, Turn, Size and so on), so
  what you flew stays, can be undone, and is saved with the show. **Put back** returns them to where they were before
  you moved them.
- **On the projector.** The FLY sign shows only in the panel. Tick **Show the FLY sign on the output** to also draw it
  in the corner of the output window. It is never in a recording.
- **If the panel or window goes away while a key is down** (the connection drops, you switch to another program),
  the keys are let go for you within a second and a half and the flight coasts to rest.
- **Fast close-ups can flicker.** Flying is gentle at normal speed. Holding Shift with several keys at once on a
  close-up can sweep bright bands across the whole picture; switch the flash limiter on (see
  [Performing safely](#20-performing-safely)).
- **The flash limiter follows your switches.** It is off by default and flying does not switch it on. With **Also
  limit while an automatic performer plays** on in Setup, it is in force while you fly (Setup shows "on while you
  fly a 3D model by hand") and goes back to your switch a few seconds after your last move. Close
  to a surface, Shift adds less and less, and with the camera pushed right into a corner it creeps.
- **Put back remembers one model.** If another model becomes the one you fly (the scene changes, or you launch one
  on a higher layer), **Put back** forgets the first: it then puts back only what you moved on the new one. Undo
  still takes the earlier flight back.
- **With a menu open** (Load, a clip's menu), W A S D and the arrows belong to the menu; Space and R still stop and
  put back. In the FLY panel all the keys fly.
- There is no gamepad support in Stage yet, so there is no stick mapping.

### 3D morphs: one model becoming another

A 3D model can re-form into another one. This is not a fade between two pictures: the first form bends and stretches,
holes open and close, and it sets again as the next form. There are three ways to use it.

**Perception morphs.** Four more kinds sit after them in the transition list: **3D hollow flip**, **3D flatten**,
**3D pivot**, **3D nested**. They do not blend the two shapes; they change how the picture is read (its depth turned
inside out, a sheet of contour lines, one solid with two outlines, a model made of small copies of the next). Set 8
beats or more so each can be read. On a cell with a Morph row, the presets **Morph: hollow flip / flatten / pivot /
nested** (or `morph_mode` 4 to 7) hold or drive them by hand, LFO or sound like the others: `morph_flow` is how far
the view sways, `morph_lines` the contour lines, `morph_wave` and `morph_shiver` the bass waves and the fine tremble.
With `copies` at 4 or 6 the picture is a mirrored ring that changes as one.

**Smoke and mercury.** **3D smoke** and **3D mercury** are in the same list (presets **Morph: smoke**, **Morph:
mercury**). Smoke comes apart into drifting matter that the air draws into the next form; mercury is liquid metal with
necks and drops. Turn **morph_fluid** up for more of either, **morph_chrome** up for a mirror finish on mercury (or on
re-form, melt, unfold, evert).

**1. As a transition.** Put two models in two cells of the same layer. Open the layer's settings and set its
transition to **3D morph** (or **3D melt**, **3D unfold**, **3D evert**), 4 to 8 beats. Now cue the second model and
press GO: the first re-forms into it. A clip can have its own transition too (Clip panel, Launch options), and GO in
the middle bar can take one for a single launch. If one of the two clips is not a 3D model, these transitions are a
plain fade of the same length.

**2. As a chain you play.** Tap a model in the 3D models list, then in the Clip panel of a model cell press
**Add the tapped model** in the **Morph** row (or drag the model onto the row). Add up to four. The clip now travels
through them in order and back to its own form:

| Control | What it does |
|---|---|
| morph | where along the chain the form is: 0 its own model, then each model in turn, 1 its own again. Turn it by hand, or put an LFO or the sound on it |
| morph speed | travels by itself, forms per 4 beats |
| morph mode | 0 re-form (every contour bends across), 1 melt (it sags and flows from the top down, then sets), 2 unfold (the change opens round the upright axis), 3 evert (the middle opens toward you and the next form grows inside) |
| morph snap | the timing: 0 is even; higher holds each form, rushes through the change, runs a little past and locks |
| morph flow | how liquid it is on the way |
| morph lines | glowing lines over the surface where it is changing (raise **glow** to make them bloom) |
| morph color | how far the colour drifts, like oil on water, during a change |
| morph dive | how far the view moves in during a change |
| morph wave | slow large waves, as strong as the bass |
| morph shiver | a fine tremble of the surface, as strong as the highs |

The row of presets has five ready-made ones: **Morph: re-form**, **melt**, **unfold**, **evert** and **hold**.

**3. In the Full show.** See [section 19](#19-full-show).

Things to know:

- **The skin works.** A loop in the Skin row wraps the changing form, with the same **skin** amount, **skin scale**
  and **skin scroll**. A form has no texture coordinates of its own, so mapping 3 uses the box mapping.
- **Copies** make a symmetric form: every copy is the mirror of its neighbour and all of them change together.
- **Colours, edges, rim, glow, iridescence and scan** all apply. **Own colors** shows each model's own colours (a
  museum scan's photo colours, softer than on the model itself) and blends them as the form changes.
- **Not during a morph:** explode, shrink, twist, ripple, x-ray, echo, the fly-through and a Scene. A cell that has
  both a Scene and a Morph chain shows the morph.
- **The first time** a model takes part, Stage works out its shape as a block of distances. That takes 1 to 5 seconds
  per model in the background, and the result is kept in a `.morph-cache` folder beside the models. Until it is ready
  the plain model is shown. Stage prepares the models of a layer in advance when the layer's transition is a 3D
  morph, and a cued model while it waits in PREVIEW.
- **Open scans** (a relief with no back, a bowl, a sheet) become a thin shell, about a fiftieth of the model's size
  thick, so they still morph. Very fine detail (thin fingers, lettering) is smoothed: the block is 96 steps each way.
- **A transition swaps the picture twice**: from the model's triangles to the changing form at the start and back at
  the end. With fine or photo-textured models you can see a small softening at those two moments. A chain does not
  have this: it is always drawn as a form.
- **Safety.** Every change is continuous (nothing blinks on and off), but a fast morph with the lines, colour and
  waves turned up is as busy a picture as a fast-spinning model. What protects the audience is the same output flash
  limiter as for everything else in Stage; it is off by default, so switch it on in Setup for a fast morph.
- **A morph does not sit on a mapped object.** A model with **Projector** on and a calibrated pose is drawn in the
  plain view while it morphs (any kind): the morph uses the clip's own camera, not the projector's. On a mapped
  object use a fade.


### Anchors: make faces meet eye to eye

When one face becomes another, it looks best if the eyes turn into the eyes and the mouth into the mouth. For that a
model can carry three **anchors**: the two eyes and the mouth. If both models of a morph have them, Stage turns,
sizes and moves the new model so the three points lie on the old model's for the whole change, and lets it settle
into its own pose by the end. Without anchors a morph works as before: each model in its own pose.

**Nothing is placed unless you ask.** An agent can find the anchors for you, but it uses your Claude Code sign-in
and its credits and runs the `claude` command line, so Stage never starts it by surprise. You ask in one of two ways:

- **One model:** in the model's Anchors sheet press **Place anchors with an agent**. Stage draws the model, asks the
  agent where the eyes and the mouth are, checks the answer and saves it, in the background. One model takes 20 to
  80 seconds and two to five calls.
- **Every model you put in a Morph row, for this run:** start Stage with `--anchor-agent on`. Models that join a
  morph chain without anchors are then placed in the background.

Stage counts every placing with the agent, yours and an AI helper's alike, and stops at 15 per run. The sheet shows
the count ("Placings with the agent this run: 3 of 15"). At the limit the button is greyed and **Allow 15 more agent
placings** appears; press it, then **Yes, spend the credits: allow 15 more**. Only you can do that.

The agent sees one picture of the model and nothing else: not your library, not your files, not the model's name.

If `claude` is not installed the button looks at the shape alone, which is often wrong.

**Check them, place them with the agent, or place them yourself:**

1. Select the 3D model clip. On its **Morph** row press **Anchors**.
2. The sheet shows the model. **Front, Right, Back, Left, Top, Bottom** turn it.
3. It says how the anchors were placed and how sure the agent was. If the numbered marks sit on the eyes and the
   mouth, press **Done**.
4. To place them: press **1 Eye on the picture's left** and click that eye in the picture, then **2** and the other
   eye, then **3** and the mouth. On a skull use the two eye sockets and the front teeth or the nose opening.
5. Press **Save**.

- **Place anchors with an agent** asks the agent for this model (again, if it has anchors). **From the shape** uses
  the shape alone and asks nobody.
- **Remove anchors** takes them away. The file that was there is kept beside the model as
  `<name>.anchors.json.bak`, so one step back is never lost.
- If the sheet says **The two eyes look swapped**, the first point is not on the picture's left eye. Place the three
  again in order. (Swapped eyes turn the face round in a morph.)
- An AI helper cannot change or remove anchors you placed by hand.
- For something that is not a face choose **Something else** and mark three points A, B, C; mark the matching three
  on the other model. Two models line up only when both are marked the same way.
- **Morph anchor** in the clip's controls switches the lining up off (0) or on (1) for that clip.
- To place a whole library at once: `python -m stage.anchor_agent --models <library>/models` (it asks before more
  than 15 models).

What to expect: the agent placed 8 of the 10 models of our face set correctly; for the other two (two sculpted
animal heads) it was wrong or unsure, once while saying it was sure. So look at the marks of a new model once. A
whole figure with a small face against a large head only half lines up: the faces meet in place and angle, not in size.

## 12. BLACKOUT, FREEZE and Master

- **BLACKOUT** (Shift+B in the panel, B in the output window) takes the picture dark at once. It turns into
  **RESTORE**: press it again to bring the picture back to the level it had. Nothing at all is lit meanwhile, not even the test
  grid, the key list (**H**) or the pairing QR code. They appear again when it ends. Only RESTORE ends a blackout: a Master
  fader moved meanwhile, on screen or on a controller, sets the level that comes back.
- **FREEZE** (F in the output window) holds the output picture still while everything else keeps running. Press it
  again to let go. A blackout also lets go of a freeze.
- **Master** is the brightness of the whole output, mapped surfaces with a plain colour or an edge glow included. Test pictures and other
  calibration aids do not follow it.

The output window has its own keys that work even if the browser is closed: **B** blackout, **F** freeze, **Space**
GO, **Enter** GO now, **Backspace** cancel, **1 to 9, 0** cue column 1 to 10, **[** and **]** previous and next deck,
**T** tap, **R** resync, **H** show the key list.

## 13. When the audience sees nothing

The panel tells you why the output is dark, or why a cue will not show.

On **OUTPUT**, a red bar appears when:

- **"MASTER is at 0: the audience sees nothing."** Press **Raise master** on the bar. The Master fader also gets a red
  outline while it is down.
- **"BLACKOUT is on: the audience sees nothing."** Press **Restore**. BLACKOUT is truly black: the test grid, outlines, test pictures, the
  key help and the pairing QR code are hidden too, and appear again when it ends.
- A clip plays on a layer that does not show, for example "Tunnel Gates plays on Layer 2, which is at 0% opacity: it
  does not show."

![MASTER is at 0: red bar on OUTPUT and a red outline on the Master fader](img/walkthrough_master_dark.jpg)

On **PREVIEW**, an amber bar appears when a cue lands on a layer that will not show: one at 0% opacity, bypassed,
soloed out, or on the far side of the crossfader. The cued cell also gets a **! hidden layer** badge, and the layer's
row is dimmed. Raise the opacity, un-bypass, change the solo or move the crossfader before you press GO.

![A cue on a layer at 0%: amber bar on PREVIEW and a hidden layer badge](img/walkthrough_hidden_cue.jpg)

## 14. Save the show

Press **Save** at the bottom and type a name. A star after the show name means unsaved changes. **Load** opens a
saved show and **New** starts an empty one. Both ask first. Stage also keeps its own backup while you work, and
`entheoloom stop` writes that backup when it closes Stage. The backup is not the named show: press **Save** to keep
your changes under the show's name.

## 15. MIDI controllers

Plug in a controller. It shows up within a few seconds. Press **MIDI** at the bottom, or the **Sound & MIDI** tab, to see it.

- Profiles are included for the APC mini mk2, APC40 mk2, Launchpad (Mini mk3, X, Pro mk3, in Programmer mode),
  Launch Control XL, MIDI Fighter Twister, nanoKONTROL2 and LPD8. None has been checked on real hardware yet.
- A controller Stage does not know gets a default: CC 1 to 8 are the opacities of layers 1 to 8, except CC 7, which is
  master (so layer 7 has no knob), and pads launch clips row by row.
- **Set up by touching** assigns controls in the order you touch them: knobs and faders first (master, crossfader,
  layer opacities, dials), then pads (GO, CANCEL, TAP, BLACKOUT, then the grid).
- **Learn MIDI**: right-click a slider, or right-click (or hold) a button such as GO, CANCEL or TAP, and choose **Learn
  MIDI**. Then move a knob or press a pad. The **MIDI** button in a control's Sound sheet does the same.

Learn works on a clip's generator and 3D model controls too.

MIDI needs the `mido` and `python-rtmidi` packages (in `requirements.txt`). `--no-midi` starts Stage without it.

## 16. Projection mapping

Open the **Mapping** tab (or the M key). Press **+ Quad** to add a surface, then drag its corners onto the real
wall, screen or object. Everything outside the surfaces is black. With no surfaces, the picture goes to the projector
as it is. Test pictures and calibration aids show on the projector only.

![The mapping view with two surfaces](img/walkthrough_mapping.jpg)

Mapping belongs to the room, not to the show. It is saved by itself, apart from your shows, so loading another show
keeps the surfaces where they are. The top of the view says **Saved** or **Saving...**, and says so if it could not
save.

**Add and remove surfaces** with the buttons above the picture:

- **+ Quad**: a surface with four corners.
- **+ Polygon**: a surface cut to a shape with 3 to 8 points that you can drag. **+ Point** and **- Point** (in the
  side card) add and remove points.
- **Duplicate** copies the selected surface. **Remove** takes it away (tap twice). **Clear all** asks first and takes
  every surface away.

**First, focus the lens.** Press **Focus chart** (on the Mapping tab under Calibration aids, in Setup, or on the phone page under Status, so that you can
stand at the projector). It covers the show with letters, rings and fine lines, sharp to the pixel. Turn the lens until the smallest letters are
sharp in the middle and in the corners, then press it again. There is a dim one for dark rooms, a black on white one, and one with a grid and circles
that shows keystone. It is never recorded, and Stage never starts with it on.

**Line them up.** Drag a corner onto the real corner, or drag inside a surface to move the whole thing. For fine work,
pick a corner and use the arrow keys: one pixel at a time, ten with Shift. **Undo mapping** and **Redo mapping** (or
Ctrl+Z and Ctrl+Y while this view is open) work on the mapping only, not on your show.

**The Surfaces list** selects a surface and switches it **ON** or **OFF**. Surfaces lower in the list are drawn on
top: **Draw earlier** and **Draw later** change the order.

**The selected surface** has these settings:

| Setting | What it does |
|---|---|
| Name | The name on the list and on the outlines. |
| Shows | **Picture**, **Edge glow** (a steady glow round the edge), **Colour** (a plain colour) or **Black**. Edge glow and Colour follow the Master fader, like the picture. |
| Picture | **Whole frame** squeezes the whole picture into the surface. **Own part** shows only a part of it (X, Y, W, H in percent). **Spanned** makes all spanned surfaces windows onto one picture, so it runs on from one to the next. **From the projector** is for a film made from the projector's own place (see [the room in 3D](RIG.md#the-room-in-3d)): it lands exactly where it was made for. |
| Shape | **Four corners** or **Polygon**. |
| Opacity, Brightness | How see-through and how bright the surface is. Lower the brightness of surfaces that reflect more, such as white walls. |
| Extra light | For a dark cloth or object: lifts the darker parts of the picture, up to four times, without burning out the bright ones. Not used while the flash limiter is on. |
| Soft edge | Fades the picture out over up to 200 pixels at the edge. |
| Rotate | Turns the surface to an exact angle. |
| Square it up, Level it | Makes it the nearest rectangle. **Level it** also takes the tilt out. |
| Full frame | Puts the surface back to the whole projector picture (tap twice). |

**Curved surfaces.** For a column, a dome or a bent wall, first drag the four corners onto the real thing. Then, in the
**Curve** card, set **Surface** to **Curved: a grid**.

![The Mapping view: a surface bent into an arch, its grid points, and the Curve card on the right](img/walkthrough_warp.jpg)

*The Curve card, with the starting shape Arch.*

The starting shapes, on a clip and on the test grid:

![One picture flat, as a column, a dome, an arch and a wave, with the test grid of each below](img/curved_shapes.jpg)

1. Choose a **Shape** to start from: Column, Dome, Arch or Wave. **Amount** sets how strong it is, and below zero it bends
   the other way. Skip this if you would rather start flat.
2. Switch the **Grid** test picture on. On a curved surface it bends with the picture, so you can see on the wall whether
   its lines look straight.
3. Drag the round grid points until they do. **Symmetry** moves the mirror point too. **Across** and **Down** set how
   many cells there are (1 to 16). The shape stays when you change them, so begin with few and add more.

To move several points together, press **Select several** and tap them, or drag a box round them (Shift does the same).
**Whole row** and **Whole column** choose the rest of a line. Arrow keys move the chosen points by one pixel, ten with
Shift, and Esc lets go of them. **Reset chosen** and **Reset all** put points back on the flat grid. Moving a corner carries
the whole curve with it. **Smooth** bends evenly through the points, **Straight** keeps straight edges between them.

How many cells do you need? In a simulated room with a round pillar, four corners alone left the picture up to 58 pixels
off, a grid of 4 x 4 cells at most 2, and 8 x 8 at most half a pixel:

![Simulation: a test grid on a round pillar, with four corners, the Column shape, a 4 x 4 grid and an 8 x 8 grid](img/curved_column_simulation.jpg)

If the grid folds over itself, those cells turn red. The picture is still drawn, but part of it is squeezed or hidden.
**Flat: four corners** switches the curve off and keeps the grid for later. Not yet tried on a real projector.

**Curve tools**, the card below, go further.

[![Moving preview: a picture bent by handles, by pins, cut to a star, and with another part of the picture chosen](media/curve_tools.webp)](media/curve_tools.mp4)

*[Watch the clip](media/curve_tools.mp4) (24 s, no sound). This is the picture Stage sends out, not a photo of a wall.*

**Drag** says what dragging on the picture changes:

![The Curve tools card with Drag set to Pins, and a surface bent by three pins](img/walkthrough_curve_tools.jpg)

*Three pins on a curved surface. The four corners hold still.*

| Drag | What it is for |
|---|---|
| Grid points | As above. **Soft pull** takes the neighbours along, less the further away they are. **+ Column here** or **+ Row here**, then a tap on the picture, puts a line exactly there; **- Column** and **- Row** take the chosen point's line away. **Even spacing** stops the picture from bunching up along a curve. |
| Handles | Choose one point and drag its green handles to bend the lines that leave it. The opposite handle turns along unless **Split** is on. |
| Fine points | **Add fine grid** puts a second, finer grid on top for small corrections. They stay when you change the big shape. |
| Pins | Tap to put a pin, then drag pins. The picture between them bends softly and the corners hold still. Delete removes one. |
| Outline | Press **Draw**, tap 3 to 24 points, press **Finish**: the picture is cut to that shape and the shape bends with it. |
| Picture part | **Bend picture part**, then drag the points in the small picture to choose what the surface shows. |

**Keep as B** remembers the curve as it is; **Swap A and B** switches between that and what you did since. **Keep** saves a
curve under a name for this room, **Use** gives it to the selected surface, and **Copy** and **Paste** carry one across. All of this
can be undone, except **Forget**, which removes a kept name.

**Stretch map** colours curved surfaces by how much they enlarge the picture: green 1 to 1, yellow twice, red four times,
blue where detail is lost. Like the calibration aids, it shows on the projector only and is not saved.

![Eight pictures: handles, soft pull, fine grid, pins, free outline, picture part, and the stretch map of a column before and after Even spacing](img/curve_tools.jpg)

*What each tool does to a picture, as Stage sends it out. The last two show the stretch map of a column before and after **Even
spacing**.*

**Automatic, with a webcam (optional).** Press **Automatic...** above the picture. The page explains what to set up and warns
about the changing patterns; nothing starts until you agree. After a scan of about a minute it shows what it found on the wall:

![The Choose step: a photo of a wall with a box and a round plate, each outlined, and a list to use or leave out each one](img/walkthrough_automap.jpg)

*Choosing among the things a scan found. The photo is from a **simulated** room.*

Take, change or leave out each one, then **Put into the mapping**. They are ordinary surfaces from then on. A later scan keeps
what you changed by hand. In the control panel this has only been tried in a simulated room so far; the scan itself has run on a real
projector. **The whole room from several scans** combines scans from different webcam places into one map. More in [Measuring a wall with a webcam](RIG.md).

**Calibration aids** help you line up. BLACKOUT hides them until it ends. **Grid** draws a test grid over the whole projector picture, **Outlines** draws
each surface's outline, number and name on the wall, and **Surface grid** (with Outlines on) draws a grid inside each
surface. Under **Test picture**, **Black level** shows dark bars and **Find edges** a plain white frame. These never
show in PREVIEW or in a recording, and are not saved.

**Edge blend**, for two projectors whose pictures overlap: for each edge set **Width px** (use the same width on the
two facing edges), **Gamma** (2.2 suits most projectors) and **Black lift** (match it with the Black level picture).

**More than one projector.** The **Setup** tab adds output windows for a second or third projector. For
each one you can set a name, the display it goes to, full screen or a window, and a size. **Two projectors side by
side** has **Span the picture**, which spreads one wide picture over two or three projectors with a blended overlap.
Some of these changes take effect at the next start, and Setup says which. The Mapping tab edits the surfaces of
the main output only. It has no control for picking another output.

**An object.** The **Object** card in the MAPPING view puts pictures on the faces of a real thing: a box, a column, stairs.

[![Moving preview: a loop on the faces of a box, stairs, two walls and a column, with light along their edges](media/objects_3d.webp)](media/objects_3d.mp4)

*[Watch the clip](media/objects_3d.mp4) (30 s, no sound). A **simulated** projector, webcam and room.*

1. **Get a model.** Open **Make a shape from measurements** and type what the tape measure says, or choose a `.glb` of your own under
   **Model**.
2. **Line it up.** Press **Start**. Tap points on the little model and walk a crosshair onto the same points of the real object. Six
   points are the least, ten are better. Then **Drag edges** pulls the model's lines onto the real edges. With a webcam, **Find it in
   the scan** can place the points for you. Press **Accept**.
3. **Dress it.** **What each face shows** gives each face a picture, a colour or nothing.

![The Mapping view with a model of stairs drawn as lines, crosshairs on its corners, three edges laid in green, and the face settings](img/walkthrough_object.jpg)

*Lining up stairs. Blue lines are the model, green ones were laid by hand.*

The steps in full, the numbers to look for and what to do when it goes wrong are in [Mapping a 3D object](MAPPING_AN_OBJECT.md). Not
yet tried on a real projector.

**What a surface is.** **In the room** says whether the selected surface is a wall, the ceiling, a cloth or an object. Looks respect it. *By itself* takes a
surface that lies on another for an object. A map made from several scans fills this in.

**What lies round it.** Under **Around it**, **Border of light** puts a soft rim on the wall behind a thing. **Dark margin** keeps the light off the wall
beside it, so that only the thing itself is lit. **Inset** draws a surface a little smaller, against light that spills over its edge.

![A plant, a vase and a stool with a soft golden rim round each outline](img/surface_border.jpg)

*Border of light. This and the next three pictures show what Stage sends to the projector, on an invented room.*

**Extra light** lifts a dark cloth or object, up to four times, without burning out the bright parts. It rests while the flash limiter is on.

### Light that follows the real things

In the MAPPING view, switch **Room look** on. Bands of colour flow from the outlines of what you have mapped. Without a mapping they flow from the
border of the picture. Used on one real projector so far, for short tests.

![Bands of colour that flow round a plant, a vase, a stool and a hanging cloth](img/room_look_lines.jpg)

- By itself, a surface that lies on another keeps the film, and the walls around it show the lines. Change that for the selected surface
  under **Room look**: the film, flowing lines, eyes, or the film with lines round it.
- **Spacing**, **Speed** (left of the middle the lines flow inwards) and **Follow the music** change it most. The rest is under **MORE**.
  Each slider has a **Sound** button, can be learned by a MIDI knob, and is saved with the show. Which surface shows what is saved with
  the mapping.
- **Ready looks** are the quickest way: one press sets everything, whatever was there before. **Eye**, **Mandala**, **Mandala with hands**, **Sanctuary**, and **Off** for the film alone. They come on the beat chosen in **Launch on**, softly within four beats. Where people sit (**SEEN FROM**) is left alone;
  everything else in this card is set anew, so note numbers you want to keep. A dark cloth gets more light with them: the surface whose **In the room** is **Cloth**, or, as long as you have not said what it is, one whose name has the word cloth, curtain, blanket, tapestry or sheet in it. What you set yourself under
  **Extra light** on a surface is not changed; it counts again with **Off**, and the sliders **Extra light on the cloth** and **Extra light elsewhere** (**MORE**) change it meanwhile. A pad or a key can hold a look: right-click the button, or MIDI, **WALL LOOKS**. The assistant and other agents can use them by name;
  the small local model can only cue one, and it comes when you press GO.
- **Eyes** instead of **Lines** opens eyes wherever one fits whole on a wall, clear of the things in front of it, with threads of light
  between them. They all watch the same point. Under **EYES**: how many, how often they blink, and what they watch (a wandering point, a
  point that jumps with the music, or one you set). **Colours from the film** shows the film in the largest eye of each surface. A
  surface marked as **Cloth** gets one great eye with rays of light, and the film is its iris. Finding
  the places needs OpenCV (`opencv-python`); without it only the threads are drawn.

  ![Eyes all over two walls and the ceiling, and one great eye with golden rays on the cloth](img/room_look_eyes.jpg)

- **On things too** gives every leaf and object a look of its own: light that runs from the foot to the tip, veins, scales, stripes, contour
  lines, water that rises, the film, or an eye. With **Eyes** on, the things get eyes as well. For one surface, choose a look under **Room
  look** in its settings. The walls step back meanwhile, because leaves and cloth throw back far less light: **Walls beside the things**
  under **MORE** sets how far. **Colour of the things** starts at the yellow-green that real leaves show best. This needs OpenCV; without
  it the things keep the film.

  ![Leaves with veins, stripes, contour lines, running light and an eye, a vase with scales, and dimmed walls](img/room_look_things.jpg)

- **Neon in depth** draws lines along the true form of the room: on every leaf from its stem to its tip, in a leaf with lobes into every
  lobe, long sweeps down the folds of a cloth with fine ones between them. Sparks run along threads on the wall, go behind the plant and
  come out again, and a wave of light travels from what is near to what is far. Under **NEON IN DEPTH** you set how bright near and far
  things are, how strong the wave is and how many bars it takes. It needs a scan of the room and outlines of the things in the mapping (kind
  *object*); without a scan it takes the outlined things to be round. After a scan or a change of the mapping the lines are worked out
  anew beside the show, for about a minute or two; until then the show is seen.
- **Lamp**, **Waves** and **Crystals** are for trunks, bushes, rocks and roots, also outdoors after dark. They use the true form of the thing: a lamp wanders round it and
  its bark throws shadows and swells, bands of light bend over it, or crystals grow out of its surface. They look right for whoever stands near the projector. First
  [scan the form](RIG.md#a-tree-trunk-a-bush-rocks) (`entheoloom rig form`, about three minutes); a running Stage takes it over at once. Without a scan, draw a polygon round the thing: its form is then
  taken to be round, like a pillar. **Spacing** sets the size, **How far they push** (under **BLOCKS**) the strength of the relief. Not drawn in Lean Mode, and only by the main window.

  ![A simulated tree trunk with a branch, a rock and a bush: lit from the side, with bands of light, and covered in crystals](img/room_look_forms.jpg)

  *What Stage sends to the projector for a **simulated** trunk, rock and bush.*

- **Shadows of light**, **Sanctuary** and **Two lamps** play on your real room, once it is [measured as a whole](RIG.md#the-whole-room-for-shadows-and-the-sanctuary). In **Shadows of light** the room is dark, and a golden and a blue plant of light step out from behind your real one, wander over wall and cloth and
  pass through each other. In **Two lamps** a warm and a cool lamp that are not there are carried past the plant, each in its own pool of light, and the plants' shadows sweep over the wall. In **Sanctuary** a surface marked as **Cloth** opens on a long hall of light, and light runs up in the stems and veins of the plants beside it. It is right from where you sit: with
  **SEEN FROM** at 0 the place the room was scanned from, else the place you set there. **The view sways** and **Light in the plants** are under **SHADOWS AND SANCTUARY**. All three are also sources for a layer of the grid. Not drawn in Lean Mode, and only by the main window.

- **Blocks** instead of **Lines** turns the walls and the ceiling into rows of stone that push out into the room, lit hard from the side, with true shadows. Under **BLOCKS**: how big they are and how far they
  push, and what pushes them: ripples, an eye that looks round and blinks, a **3D model** from your library that turns, or the show's own picture. The bass lifts them, a snare sends a ring outwards, and the level brings light and
  depth; everything swells and nothing jumps. **Follow the music** sets how much. It needs a [measured room](RIG.md#the-room-in-3d), given to Stage with `entheoloom rig room ... --use`; without one, everything is one flat
  wall. The things in front of the walls keep their own picture, with a dark margin.
  **Ready looks** sets everything at once: **One stone**, where only light and shadow show the model, or **Pixel art**, where every block takes the model's own colour. **Rise now** lets the shape come slowly out of the flat wall, stay and
  sink again; **Stand out** ends it; **Rise again** at 1 repeats it.
- The same wall can be a **transition**: see [the brick wall](#the-brick-wall-between-two-scenes).
- **Neon** instead of **Lines** lights only the real outlines, with a pattern of its own on each shape: [see below](#neon).
- **SEEN FROM** says for whose eyes the blocks are drawn. At **0** that is the projector's place, at **1** the place you set. **From a phone photo** finds it: press **Hold the picture**, photograph the whole projection from where
  people sit, and bring the photo here. It is compared with what is on the wall and then forgotten. It says how sure it is, and says no rather than guess: pictures that repeat (rows of blocks, many eyes) are hard to tell apart.
  *Relief near the wall holds from everywhere in the room. What is drawn deep behind the wall is right from that one place only.*
- BLACKOUT, FREEZE and Master act on it. It is drawn on the projector only: the preview and recordings show the film without it.
- With the flash limiter on, it moves and brightens more slowly.

#### The brick wall between two scenes

Choose **Brick wall** as the transition: in the layer's settings, for one clip, or for a single launch in the middle bar. Blocks fly in and cover the old scene one by one. If a shape is chosen under **Room look**, **BLOCKS** (an eye or a
3D model), it pushes out. Then the wall breaks open from that spot outwards, the blocks fall, and the next scene is behind them.

- Take 8 beats or more, or a length in seconds. In beats, the wall breaks open exactly halfway, so a launch on the bar opens on a beat.
- With a [measured room](RIG.md#the-room-in-3d) it runs on the real walls and ceiling, seen from the place you set. Things in front of the walls keep the picture and change with a short fade. Preview and recordings then show that fade, not the
  wall. Without a measured room it covers the whole picture, recordings included.
- If the blocks are on the wall already, it starts with the push, and **Room look** goes off at the end.
- The next scene can bring another **Room look** along. Set the look up, hold the number of a column and choose **Bring the look of now** (or **Take it off** for the film alone). Every launch of that column brings it, also by autopilot. Without
  a column: **Next look** in the **Room look** card, then **Change behind the wall**.
- **Backwards** in the layer's settings plays it the other way round.
- Launch the old clip again before the scene has changed and the blocks leave as they came. Launch another clip later and the wall closes again first.
- One wall serves all layers. In Lean Mode it is a short fade.

### Neon

In the **Room look** card, choose **Neon**. Every mapped shape gets thin bright lines and a pattern of its own (nested lines, rosettes, rings, strands), and everything between them stays black. The more shapes you have
mapped, the better it looks: it draws what is really there.

![Two large hands drawn in thin lines reach out of a leaf-shaped ornament in the middle of a mirrored stage set](img/neon_hands.jpg)

- **Build-up** (under **NEON**) plays the picture like a piece of music. Eight bars are a phrase: it begins nearly dark, opens beat by beat from the middle, or shape by shape, over four bars, stands, and draws a breath before the next one.
  One group of shapes answers each beat. The hands follow over sixteen bars: they cast, let waves run through the fingers, one works alone, they come close together, reach slowly at the viewer, and hold still. At **0** everything is lit
  all the time. It follows the bars of Stage's own tempo, so set the tempo or let it listen.
- Large flat walls get one composed ornament in their largest free place, with lines round it.
- **Spacing** sets the scale of all patterns. Under **NEON**: **Dashes** breaks the lines up, **Pattern** gives all shapes the same one, and **Sweeps** says how often a soft front runs over the picture and gives the shapes their next colour. With
  **Follow the music** up, fronts leave on strong beats. **Lift on dark things** helps cloth, leaves and objects, which throw back little light.
- **Hands** (under **HANDS**) brings one hand or a mirrored pair out of the wall. The arm comes out of an ornament that the wall's pattern is drawn into. The hands hang, move in waves, gather, and cast on strong beats:
  the palms open towards the viewer and a ring of light leaves them. **Hand size** and **Reach** say how large they are and how far they come out, **Liveliness** how much they do.
- They look for a place where the whole hands fit into the picture and between your walls. So they may stand a little to the side of where you put them, and very large ones are made a little smaller, never below 80 percent.
- With several projectors the hands are on the main output only, as the blocks are.
- They reach at the viewer's place: set **SEEN FROM** as for the blocks. It needs a [measured room](RIG.md#the-room-in-3d) to be right on more than one wall.
- **Hand skin** is what is drawn on them: arcs over the back and the knuckles, rings round each finger, or level slices.

  ![The same hands with the three skins: arcs, rings, slices](img/neon_hand_skins.jpg)

- **A 3D shape and hands**: switching the hands on switches a 3D shape off, because it would hide them. If you want both, switch the shape on afterwards; it is then kept small and between the hands.
- They can hold **mudras**, one or several in turn, and poses of your own: [what they are, where they come from and how to use them](MUDRAS.md).

### Drop: dark, then the wall bursts open

Beside the Room look there is a button **Drop**. Press it before the moment in the music: for the last two beats before the next bar the wall goes dark, and on the bar it bursts open. Hands that play go into the wall in the dark and come out on the beat, with a cast of light.

- **Hands that are not playing yet** come out on it as well: select or cue a clip with **Room: hands** first. It is launched only on the beat.
- **Pressed again** before the beat, it is taken back, and nothing has happened. The button counts the beats. When fewer than two beats are left in the bar, it takes the next one.
- **It has to know where the bar is.** Tap the tempo and press **RESYNC** on the one, or follow MIDI or Link. Without that it says so and does nothing.
- **A pad:** learn the action `drop`. The assistant presses it only when you ask for a drop.
- With the flash limiter on, the wall takes a full second to open. **FREEZE** holds it, also in the dark, and afterwards it waits for the next bar. **BLACKOUT** stays black, whatever the drop does.

### Room looks as layers

Neon, the wall of blocks and the hands are also generators: **Room: neon lines**, **Room: wall of blocks** and **Room: hands**. Put one into a cell and launch it like a clip. Each has its own controls in the clip panel, and several can play at once, one over the other.

![Nine pictures from about one second round a drop. First a dark wall of blocks with a round gate of thin blue rings behind it. Fingertips break through the wall, the neon lines light up again round a large rosette, and at the end two big open palms glow in magenta before the wall](img/layers_hands_on_the_drop.jpg)

*About one second round a drop, on a mapped corner of a room: a film, neon lines, blocks and hands, one over the other. This was rendered picture by picture, with the moment set by a script. Live, four layers at once are still too slow on the laptop it was tried on (GTX 1650 Ti Max-Q): play up to three. The clip beneath is from the EntheoLoom starter loops
(CC BY-SA 4.0).*

- A picture to try: a film in layer 1, **neon lines** in layer 2, the **wall of blocks** in layer 3, the **hands** in layer 4. The film and the lines shine through the joints between the blocks, and the hands stand before everything. **Gap** makes the joints wider, and here and there a block is missing. **Act** says how much the blocks take part in the music's eight-bar phrases: they light up from the middle and go dark at the end, as the neon does.
- Near the hands, whatever lies below them dims, so that they are easy to see.
- The layer's opacity, transitions and the blends **alpha**, **add**, **screen** and **multiply** work on them; other blends cover. Effects and masks do not yet.
- They are drawn onto the real walls after the films. So a film in a layer **above** a look still lies below it on the wall. The cell then says **! under a look**, and the strip of its layer says which one.
- They are on the main output only, not in the preview and not in recordings, and not in Lean Mode. At most 4 at once. The **Room look** card is separate: it lies underneath them.

### Fairies behind real things

![Small glowing fairies fly over a mapped corner of a room: one comes out from behind a real leaf, others hover before a drawn mandala on a cloth](img/fairies/on_a_real_wall.webp)

*Filmed with a phone: one projector, a real corner, real plants and a cloth. The neon lines and the fairies are Stage, live.*

Fairies live behind the mapped things. They peek out, fly across to another plant, wave and hide again. Because Stage knows the outline of each thing, they vanish at the edge of the real leaf.

1. Map the room first, so that the plants and other things are surfaces of their own. In **MAPPING**, switch on **Fairies**.
2. **How many**, **Size** and **How shy** set how much happens. Start with three or four.
3. Over neon lines they are easily lost: turn the neon down, or make them larger. In the dark they are seen best.
4. If light falls on the rim of a leaf, raise **Dark edge**.

### Send the picture to another program (Spout)

Other programs on the same Windows PC, such as OBS, Resolume, MadMapper or TouchDesigner, can take Stage's picture live.
Open the **Setup** tab, and in the **Outputs** card, under **To other programs on this computer (Spout)**,
switch **Send over Spout** on. In the other program, add a Spout source and choose **EntheoLoom Stage**. (OBS needs its
Spout plugin for that.) To start Stage with it on for one run: `--spout-out on`, and `--spout-name NAME` for another name.

- **Name**: what the other program sees. If another program already uses it, Stage adds a number and says so.
- **The clean picture** (the usual choice) is the picture before projection mapping, at the program size
  (`--program-size`, 1280x720 unless you change it). If the output window has another shape, the whole picture is
  fitted in with black at the sides. Start with a program size of the same shape as your output to avoid that.
- **With projection mapping (output 1)** is what the main output window shows, at that window's size.

BLACKOUT, FREEZE, Master and the flash limiter (when you have switched it on) act on the sent picture as they do on the
output. The key list (H) and the pairing code are never in it. You can minimise the output window: the picture keeps going.
The line under the switch says whether it is sending, or what is wrong. Switch it on before the show: the picture can
hitch once, for about a tenth of a second, at that moment. After that it cost 1 to 2 ms a frame on the test laptop. Nothing is sent over a network.

Stage does not offer its own output as a live input. Do not send it round through another program back into Stage: the
picture would feed into itself.

It is off by default and not available in Lean Mode. It needs the `SpoutGL` package (in `requirements.txt`), and both
programs must run on the same graphics card. It has been checked with a test program only, not yet with the programs
named here.

## 17. Recording

Press **REC VIDEO** at the bottom right, or Ctrl+R in the output window. Stage records the output with the sound it
reacted to. The arrow next to it has the video settings, the list of recordings and **Open folder**. Recordings go to
`stage_state/recordings/`. In a terminal, `.\entheoloom recordings` lists them and `.\entheoloom report-card FILE` checks one for
repeated and black frames.

When you stop, Stage joins the picture and the sound into one file. For a long recording this takes a while (about
half a minute for 20 minutes of video on the test laptop). You can close Stage meanwhile: the file is finished in
the background. Do not end the process by force from Task Manager while it saves. The Full show keeps playing when
a recording starts or stops.

A recording of a fixed length that stops by itself, with a credits file beside it, is made from the Theme show sheet
(section 19, "A show on a theme").

## 18. Play with a co-pilot

The co-pilot proposes the next look while you play. You stay in charge: it only ever puts an idea into **PREVIEW**,
never onto the audience's screen, and never over a cue you made yourself.

1. Put a few clips on the grid (two or more filled columns work best) and start the music.
2. In the AI lane under the grid, press **CO-PILOT** (beside AUTO PILOT and FULL SHOW).
3. Choose **Propose: every 4 bars** (or 8, 16, 32), **From: Pilot**, **Expires: after 4 bars**, then **Switch on**.
4. Watch the AI lane. On the next bar line a blue bar appears there, and PREVIEW shows the idea: **Co-pilot suggests: Column 3: ...**,
   with a short reason and how many bars it stays.
5. To take it, press **GO** (Space, or **Take (GO)** on the bar). It launches on the beat chosen in Launch on.
6. Not this one? **Next idea** (key N) gives another at once. **Skip** (key X) clears it.
7. Or just keep playing: the idea goes away by itself when it expires, and a new one comes before the next phrase.

If you cue something yourself, your cue stays: the co-pilot's idea shows as grey words only ("your cue stays") and
waits until your cue is gone. If you change its cue, the cue is yours and the co-pilot leaves it alone. Let
three ideas go in a row and it proposes half as often (up to every 32 bars); take one and it goes back to your
setting. The popover counts what you took and what you let go. While the Full show plays, the co-pilot waits
("waiting: the Full show is playing").

The co-pilot's keys, in the panel: **Space** takes the idea (GO), **N** asks for the next idea, **X** skips it.

**From: AI** lets the Assistant pick among the pilot's best ideas and say why; **Both** lets the AI set the mood while
the pilot proposes. Both need the Assistant switched on (on the AI tab). Without it the co-pilot uses its
own ideas and says so. With AI or Both, each request sends the sound energy, the tags of what plays and the names of
the looks to choose from to the AI service. MIDI: learn the actions `copilot_skip` and `copilot_next` to a pad.

**From: Local model** lets a small model on this computer pick among the pilot's best ideas (up to four). Nothing
leaves the computer. Set it up once with `.\entheoloom model` (step 1). It is off until you choose it.

- **What it can do.** Only choose one of the ideas the pilot already made, and those only ever go to PREVIEW. It is
  never offered GO, a launch, a stop, the Full show or co-pilot switches, the tempo, BLACKOUT, FREEZE or Master, so
  nothing it answers can do any of those. When it is asked, and whether an idea is shown at all, is decided by Stage's
  own rules (the phrase, your own cue, the Full show), not by the model. You still press GO.
- **It stays out of the show's way.** It runs on the processor, never the graphics card, on at most four threads, at
  below normal priority, and only when at least 4 GB of memory stays free. It answers on its own thread, so the picture
  never waits for it. On battery it is asked for every other idea only.
- **It stands aside.** When the frame rate drops below nine tenths of what this run has held, or the sound input was
  dropped, three seconds in a row, it stops being asked for 30 seconds (longer each time, up to 10 minutes). The
  popover says **Local model: standing aside for N s: the frame rate dropped** and the pilot proposes meanwhile.
- **When it is missing** the popover says **Local model: not on this computer. run: entheoloom model** (or that
  Ollama is not running), and the pilot proposes. Stage never downloads a model by itself.
- **Let it look at the output** (off unless you tick it): for one idea in four it is shown one small still of the
  OUTPUT and says how busy the picture is and whether it has a clear subject; how bright it is gets measured, not
  guessed. Never a camera picture, and no still at all while a camera is open. A look takes several seconds.
- **What to expect.** A pick among the co-pilot's four ideas took 2 to 4 seconds on a laptop processor here (longer
  lists took 5 to 7, and the first pick waits a few seconds more while the model loads), so the idea appears a little
  after the bar line. See "How well the local model does" below for what was measured, and what was not.
- **The Assistant can use it too.** On the **AI** tab the **Tool** list shows **Local model** once
  the model is installed. Nothing is sent anywhere with that tool. It is slower and weaker than the other tools (see
  below), and its commands go through the same checks, limits and PREVIEW rules as theirs.

### How well the local model does

Measured on one laptop (16 processor threads, the model on 4 of them, no graphics card), in December 2026. These are
small tests on shows we made up. They say whether the model does what it is asked, not whether it has taste. The
scripts are in `tools/eval/`; the raw results, one file for each number below, are in
[docs/research/local_model_eval](research/local_model_eval/README.md).

- **Picking from a list** (what the co-pilot uses it for). Ten plain requests, a list of 23 possible moves, each
  request asked in three different orders of the list: LFM3-VL 2B picked the right move 30 times in 30, LFM3 1.7B 27,
  LFM2.5 2.6B 22. The median pick took 6.7, 8.0 and 5.6 seconds. A wider test, 31 requests from a list of 31 moves in two orders: LFM3-VL 2B
  56 in 62, median 5.2 seconds (layers 8 of 8, effects 8 of 8, sound reactions 6 of 6, 3D looks 6 of 6, tempo 4 of 4,
  generators, selections and transitions 2 of 2 each, launches 7 of 8, 3D flight 7 of 8, pilots 3 of 4, sweeps 1 of 2).
- **It has no restraint.** Asked "that's perfect, don't touch anything" it chose "press GO on what is cued" both times
  (0 in 2), and twice mixed up GO with starting the auto-pilot. This is why the co-pilot never lets it decide whether
  to act and never shows it GO, a launch, a stop, a pilot switch, the tempo or a safety control: it only chooses among
  ideas that go to PREVIEW.
- **Matching the energy.** Asked for the idea whose energy is closest to the music's, it picked the closest of four
  11 times in 16 (7 in 16 when asked which idea "fits the music best"), in 2 to 4 seconds. The pilot's own choice already uses the energy, so expect the local model to pick differently from
  the pilot now and then, not better.
- **Writing commands itself** (the Assistant's tool **Local model**). With a short manual of commands the small
  models could not do it (LFM3 1.7B 1 right in 10, LFM2.5 2.6B 3 in 10; Claude Haiku with the full manual 9 in 10). When Stage writes out only the commands that apply
  to the show as it is, with its real layer numbers, and three worked examples, LFM3 1.7B and LFM3-VL 2B got 9 in 11
  on the requests that text was first written around. On requests written afterwards, on two made-up shows:
  LFM3-VL 2B 12 in 18 and 12 in 16, LFM3 1.7B 12 in 18 and 12 in 16, at 7 to 15 seconds an answer. So about two
  requests in three come out right, and a wrong one is usually "nothing happened" or the wrong control, never a
  command outside the list. Those numbers are from before the next point: the model could still launch, stop and
  change the tempo.
- **It only prepares NEXT.** Whatever you aim the request at, the Local model tool works in **NEXT**: it cues a clip
  or a column and edits what is cued, and a launch, a stop or a tempo change in its answer is refused, in Suggest
  mode too. Look at PREVIEW and press GO yourself. Kept to that, LFM3-VL 2B got 9 of 18 and 9 of 16 of the same
  requests: two in each set (a tempo change, a stop) cannot be done in NEXT at all, and twice it cued the clip that
  was asked for where the test expected a launch. So expect about half of what you ask to come out as you meant.
- **It stands aside and it stops.** While the show is struggling (the same rule as for the co-pilot) the tool answers
  "the local model is standing aside" and does not run. **Stop** ends its work at once.
- **The Assistant with the Local model tool** only knows the everyday moves on what is in the show now: opacity,
  blend, effects on and off, cueing a clip or a column, a 3D model's camera and size, a pulse on the drum, a slow
  sweep. For anything else (tempo, starting and stopping clips at once, the timeline, new layers, clips from the
  library, questions about the panel) choose Claude Code or Antigravity as the tool.

## 19. Full show

The Full show plays the whole set by itself. It needs no AI service and no network.

What it needs: clips on the grid and sound coming in. Two or more filled columns work best: it then plays your own
columns as scenes. With fewer, it builds scenes from single cells, and on a sparse deck it puts library clips into
empty cells. It launches only what can be seen (not bypassed layers, not layers at 0).

A layer whose opacity only opens with the sound (a low slider with a **Sound** source on it) is an accent layer. A
scene made only of accent layers is a sparse, pulsing picture, so the Full show keeps those for the quiet parts:
intros, breaks and calm passages, and only while the sound that opens the layer is there. In loud parts and on a drop
it picks scenes with a layer that always shows.

1. In the AI lane under the grid, press **FULL SHOW** (beside AUTO PILOT and CO-PILOT).
2. Press **Start**. The line below says what it is doing: the style, bars until the next scene, the energy it hears.
3. Leave it, or play along.

The four settings:

- **Style**: **Calm** (one layer at a time, quiet clips, long fades), **Flow** (follows the music, one or two layers,
  medium fades) or **Peak** (two or three layers, lively clips, short fades).
- **Change**: a new scene every 4, 8, 16 or 32 bars, on the phrase line. A drop in the music brings the change
  forward. After about two bars without sound the line says **No sound: slow changes** and scenes change four
  times slower; a new scene comes in on the next bar when the sound is back. If the line says no clip would show,
  every clip is on a layer that is at 0, bypassed, soloed out or on the far side of the crossfader: raise a layer.
- **After you touch**: what happens when you take the controls (below).
- **Let the AI set direction**: every few phrases the Assistant's AI picks the style, a mood and tags to favour, and
  the Full show carries it out. This needs the Assistant switched on, and sends the sound energy and the tags of what
  plays and of the library to the AI service. Without it the Full show runs fully offline.

Taking the controls back: touch any control and the Full show stops acting at once. The
line says **Paused: you took the controls**. Press **Hand back** when you are done, or set **After you touch** to
8, 16 or 32 bars and it takes over again after that long without a touch. **Stop** switches it off and puts back the
values it had changed.

It never touches Master or BLACKOUT. Between scenes it moves a layer's opacity or an effect's mix a little, never
below 60 % opacity, and never a strobe, invert, threshold or solarize effect. The flash limiter is
off by default, also while the Full show plays: switch it on in Setup, or switch on **Also limit while an automatic
performer plays** to have it in force only while the Full show, the co-pilot or an AI agent plays.

While the Full show plays, the co-pilot (step 18) waits. Pause or stop the Full show to get its ideas again.

### The Full show flies 3D models

When a 3D model plays (see [3D models](#3d-models)), the Full show also moves its camera: in close, slowly round the
spot it looks at, a drift to another spot, back out. The switch is **Fly 3D models** in the Full show popover. It is on
unless you switch it off.

- **Slow, on the phrase.** A new move starts every 8 bars (16 in Calm). The camera then moves one small step a beat
  with **Glide** turned up, so it never jumps. Loud music brings it closer more often; quiet music and breaks pull it
  back.
- **Which controls.** Only the model's **Close**, **Aim** (left-right and up-down), **Orbit**, **Graze** and
  **Glide**. It leaves the model alone while **Fly** (fly-through) is on.
- **Your hand wins.** Touch any of those controls and the camera is yours: the Full show leaves that model alone for
  16 bars and puts nothing back under your hand. The control you touched stays where you put it, in a saved show
  too; the others go back to the clip's own values when the Full show stops or the clip ends, and a saved show always
  holds the clip's own values for them. (Touching a control also pauses the Full show, as always.)
- **Scenes change behind it.** For the first 32 bars a model plays, the Full show does not replace it: it changes the
  scenes on the other layers, cell by cell, and the model flies on in front. After that the model's layer is the Full
  show's again. To keep a model for a whole set, put it on a layer with **Ignore column** on, or give the Full show
  only the other layers: it is then flown for as long as it plays and never replaced.
- **When it stops.** Stop the Full show, switch **Fly 3D models** off, or let the model stop playing, and the clip gets
  its own camera values back (Glide a few beats later, so the way home is smooth too). A saved show always holds the
  clip's own values, never the flight.
- The popover shows what the camera is doing (**Camera: in close: the music is loud**). With the co-pilot alone
  (no Full show), a model is flown only after you pressed GO on a co-pilot idea that brought it on.

### The Full show morphs 3D models

When the Full show changes a layer from one 3D model to a different 3D model, the first re-forms into the second
instead of fading: a melt or a re-form over 8 beats in Calm, a re-form, unfold or melt over 4 beats in Flow, an evert,
re-form or unfold over 2 beats in Peak. A drop still cuts. Anything else on the other layers fades for the same
length. The switch is **Morph 3D models into each other** in the Full show popover; it is on unless you switch it
off. The clip autopilot needs no switch: it launches with the layer's (or the clip's) transition, so set that to a
3D morph.

The Full show may also pick the perception kinds. **3D pivot** and **3D nested** need time to be read, so it gives
those two at least 8 beats, whatever the style.

### A show on a theme

Open the Full show popover and press **Theme show...**. Type a theme, for example **Human Evolution**, choose how
many chapters and how long each lasts, and press **Make storyboard**. Nothing on the output changes yet.

Stage looks through your library's tags and names and through your 3D models (their file names, and the title and
tags in the `.json` file beside a model, if there is one) and makes a list of chapters: one 3D model in front and one
clip behind for each. For some themes it knows the order of the story; for Human Evolution the ape skulls come
first, then the human face, then the portrait. The line above the list says how many things are on the theme and
how many are **fillers**: things that do not fit, used because nothing else was there. If most of it is fillers, tag
some clips, or add words to a model's `.json` file (`"tags": ["skull", "ape"]`), and make the storyboard again.

Change what you like: a chapter's title, its style (Calm, Flow, Peak), its length, the order (Up, Down), or remove
it. Each chapter also has two lists, its 3D model and its clip: choose any model and any clip you have, whatever
their tags say (the clip list holds the first 200 of your library by name). **Add a chapter** puts an empty one at
the end; a chapter must show something before you can save. Press **Save changes**, then **Start**. Stage puts the chapters into empty columns of the grid (your own cells
are left alone) and the Full show plays them in order. When a 3D model follows another one, the first re-forms into
the second. **Previous**, **Next** and **Hold** steer it while it plays, Up and Down in the list change the order at
once, and **Stop** ends the theme show (the Full show itself keeps playing: stop it with its own button). You can
still fly a model by hand; a chapter change then leaves that model on until you let go.

**Record a video**: set the length in seconds, type the music's credit line if there is music, and press **Record a
video**. Stage fits the story to the length, plays it once from the start and records the output. The recording
stops by itself. Beside the video (in `stage_state/recordings/`) there is a text file with the same name ending in
`.credits.txt`: what was shown, each licence, and a plain sentence if something may not be used commercially. Keep
it with the video. The credits are not written into the picture. Two things to know: play the show through once
before you record (a 3D model is loaded the first time it is shown, which can hold the picture for a moment), and
keep your hands off the controls during the take: touching them pauses the Full show as always, and the story then
waits on the chapter it is at while the recording runs on.

**Faces to the camera.** A 3D model that has anchors (its Anchors sheet: two eyes and the mouth) is shown still,
face-on or a little to one side, and the camera stays near its front. A model without anchors turns round as
usual, because Stage cannot know where its face is; the line under the storyboard says how many of those there are.

The Assistant can make a storyboard for you and, when you ask for a theme show in your own words, start it. Use
the words "theme show" ("start a theme show about oceans"): "start a story show about oceans" is refused, and so is
anything that only mentions a theme ("make the theme darker"). It
cannot record: **Record a video** is yours to press.

If a local model is set up (section 18), the sheet also offers **Ask the local model**: it picks which of your
library's own words fit the theme. It can pick nothing else, and when it picks nothing the rule is used.

## 20. Performing safely

EntheoLoom can strobe and flash hard. The **flash limiter** holds back full-screen flashing above three flashes a
second. It is off by default, and nothing switches it on by itself, whoever is playing. To use it, open **Setup** and
switch on **Flash limiter**, or start Stage with `--flash-limit on`. Optionally, switch on **Also limit while an
automatic performer plays** (or start with `--flash-limit-auto on`): then it is in force while the Full show, the
co-pilot, the assistant or an AI agent plays, or while you fly a 3D model by hand, and your own switch is not changed. While it holds a flash back, FLASH LIMIT shows on the OUTPUT monitor. It helps, but it is not a
certified photosensitivity filter. Warn your audience as you would for any strobe.

Two more safety nets:

- **A fallback loop.** In the Library, open a loop's **⋮** menu and choose **Use as fallback when a clip fails**. If a
  playing clip cannot be shown, this loop plays instead of black.
- **Keys in the output window** keep working if the browser tab dies (step 12).

When you are done, close the output window or run `entheoloom stop`.

## 21. The timeline

The grid is for playing by hand. The timeline is for arranging a set ahead: which clip plays on which layer, on which
bar. Open the **Timeline** tab (or press G). **Stage** (or G again) takes you back.

![The timeline: clips on the tracks of their layers, against bars and beats](img/walkthrough_timeline.jpg)

Each layer is a track, with bars and beats running from left to right. The timeline is saved with the show.

**Put clips on it.** Drag a loop from the Library onto a track, or tap the loop and then tap the track. If that layer
has no cell with this loop, Stage puts it in the first empty cell of the layer. Then:

- Drag a block to move it, or drag an edge to make it longer or shorter.
- **Delete** removes the selected blocks. **Ctrl+D** copies each one to right after itself. Shift-click picks several.
- Where two blocks on one track overlap, the one that starts later takes over. When a block ends with nothing after
  it, the layer stops.
- **Cues** (the row under the ruler): click it and pick a column number to add a cue that launches that column on that
  beat.

**Play it.** **PLAY** starts from the playhead and **STOP** pauses there (the P key does both). The layers keep playing
what they are playing. While stopped, click the ruler to move the playhead. You can still play the grid by hand: a
clip you launch on a layer stays until that layer's next block.

**Move around.** The wheel scrolls sideways over the ruler (or with Shift), **Ctrl** and the wheel zooms, and **+** and
**-** do the same. **FOLLOW** keeps the playhead in view. **Snap** sets where edits land: Off, 1/4 beat, Beat or Bar.

**Markers.** Double-click the ruler, type a name and press Enter. Click a marker to jump there (on the Launch on timing
while the timeline plays, at once when it is stopped). Drag it to move it. Click it and press Delete to remove it.

**Sections and loops.** Drag across the lower half of the ruler to pick a range. **LOOP** or **Loop this** repeats it,
and LOOP again switches that off. **Make section** gives the range a name. A section with **HOLD** on repeats until you
press **RELEASE**, which is handy when you do not know how long a part of the night will last. Double-click a section
to rename it, change HOLD or remove it.

**Record your moves.** Switch on **REC MOVES** and press PLAY. The clips you launch and the controls you move are
written into the timeline. It does not record video: that is REC VIDEO (step 17).

**Automation lanes** draw a curve for one control over time. Open a track with the small arrow on it, press **+ lane**
and pick a control. Click the lane to add a point, drag a point to move it, and double-click or right-click it for
**Hold**, **Linear**, **Smooth** or **Remove point**. The arrow beside **Cues** holds the lanes for the whole show. If
you move a control that a lane drives while the timeline plays, your hand wins until you press **RELEASE** on the lane, the next block on that layer starts, or you press PLAY again.

The timeline has its own undo: the **Undo** and **Redo** buttons in its bar, or Ctrl+Z and Ctrl+Y while it is showing.

## 22. Generators

Generators are pictures made live, with no file. They are at the top of the **Sources** tab in the browser. There are
10 simple ones (colour, gradients, noise, tunnel lines, rings, grid, stripes, starfield, spectrum) and 8 3D and
fractal scenes (Ascend Portal, Glass Torus, Hilbert Torus, Twirl Tunnel, Sacred Lotus, Hyper Cube, Plasma Nebula,
Fractal Temple).

Drag one onto a grid cell, or tap it and then tap a cell. The cell shows a **GEN** tag, and you cue it and press GO like
any clip. Select the cell and the Clip panel shows its **GENERATOR** controls. Each has a **Sound** button (step 9).
Every generator has **Randomize scene** and **Save preset** (which adds it to the Looks tab). The 8 scenes also have
preset buttons.

Hyper Cube and Fractal Temple are heavy. Try them with your other layers before a show, and watch the frame rate on
the OUTPUT monitor.

### Liquid and smoke: scenes you play

**Liquid** and **Smoke** flow by themselves and answer to a player. Put one into a cell, launch it, then press **Sound** on **hit** and choose the kick,
or learn a MIDI pad to it: every rise is a hit. Give **where** the pitch, **stream** a held note and **stir** the loudness. **symmetry** 6 makes a mandala of it.
Under effects, **Ripples** puts water over any clip and **Apart and together** breaks it to splinters that find their way back. All controls:
[FLOW_SCENES.md](FLOW_SCENES.md).

### Text: names, titles and tickers

**The quick way.** Press **Text** under GO, type a name or a title (several lines are fine), pick a style and press
**Put it on** (Ctrl+Enter). It comes up over everything on your launch unit, in a layer called **Text** that is made
on top of the others the first time. Press **Text** and **Take it off** to fade it away. Each new text goes into the
next free cell of that layer, so you can type tonight's names beforehand and launch them like clips. Launching a
column and the Full show leave that layer alone (its **Ignore column launches** is on), so a title stays while the scenes
change under it. Ctrl+Z takes back the whole step.

![Eight examples: a name, a title card, a ticker, outlined, hollow and glowing letters, several lines, and accents, Greek, Cyrillic and Japanese](img/text_styles.jpg)

**As a clip.** Drag **Text** from the generators onto any cell. It is empty and shows nothing until you type into the
box in the Clip panel. Set its layer's blend to **Normal** when dark letters or outlines must cover the picture (the
quick way does this for you); on an **Add** layer black is invisible.

The Clip panel has the words, the font, how the lines are aligned, the colours, and:

- **Size**, **X**, **Y**, **Spacing** (letters), **Line** (lines), **Opacity**.
- **Outline**, and **Fill**: at 0 the letters are open and only the outline shows. **Glow** and **Glow size**.
  **Shadow**, how soft it is and where it falls.
- **Animation**: none, ticker, scroll up, typewriter, words on the beat, one word at a time, gentle fade. **Speed** 1
  puts a word on every beat; 0.5 every second beat. **Repeat** starts it again when it is done.

Every slider has its **Sound** button: try the kick on Size, or a slow LFO on Glow. At first nothing moves.

**Fonts.** The list shows the fonts of your computer. The ones marked with a star (Montserrat, Bebas Neue) come with
EntheoLoom, so a show with them looks the same on another PC. If a show asks for a font that is not there, the standard
one is used and the Clip panel says so. A letter your font does not have is taken from another font.

**Heard lyrics** (off; experimental) shows the last sung line instead of the typed text. It needs **Lyrics** switched
on in Setup ([The Senses settings](#the-senses-settings)).

What you type stays on this computer. It is saved in your show file, left out of the session log, and not part of what
the Assistant's AI service or an agent is told about the show. An agent you connected that may look at the output picture
sees the text there while it is on, as your audience does.

`entheoloom play --text "OPENING NIGHT"` starts with a title on.

### ISF shaders: more effects and generators from files

[ISF](https://isf.video) is an open format for shaders with controls, used by VDMX, MadMapper and others. Stage plays them.

1. Add the free set that comes with EntheoLoom: `entheoloom isf starter`. Or put your own `.fs` files (with their `.vs`
   and pictures, if they have any) in the `isf` folder of your library.
2. If Stage is open, press **Refresh** beside **ISF shaders** in the **Sources** tab. The note there says how many are
   effects, how many are generators, and names each file that is left out, with the reason.
3. The filters are now in the **Add effect** list under **ISF shaders** and in the **Effects** tab. They work like the
   built-in effects: on a clip, a layer or the output, with **Mix** and **Applies to**. The others are at the end of the
   generators.

![The twenty shaders of the starter set: fifteen effects on a loop, five generators](img/isf_starter_set.jpg)

Every input is a slider or a switch with a **Sound** button. **Clock speed** is Stage's own: how fast the shader's time
runs, 0 to freeze it. A button in the shader (an "event") fires each time its switch goes on, so a kick trigger works.

`entheoloom isf check` draws each file and prints what a frame costs on your graphics card. Do this before a show: a
shader is only stopped when it is very slow (over 30 ms a frame), and several cheaper ones add up. A show that uses an ISF
shader keeps its settings when the file is missing, and plays without it.

## 23. Dials (macros)

A dial is one knob that moves several controls at once. There are eight. **Dials** in the middle bar shows or hides
them.

1. On each control you want to move, press **Sound**, add a source of kind **Dial**, and choose which dial.
2. Turn the dial. Every control that follows it moves.

A dial does nothing until a control follows it. Point at a dial to see what it moves, type over its name to rename it,
and double-tap it to put it back to 0. The names are remembered in this browser only, not in the show file. To put a
dial on a hardware knob, right-click the dial and choose **Learn MIDI**.

## 24. Clip autopilot

The clip autopilot moves a layer along its own row of clips. It is a simpler thing than the Full show (step 19): it
only does what you set on a layer or a clip. Think of a playlist: there is no AI in it, and it does not listen to the music.

1. Select a layer. In the Layer panel open **LAUNCH OPTIONS** and set **Autopilot, this layer** to **Then: next clip**,
   **previous clip**, **random clip** or **first clip**.
2. Set **after** how many loops of the clip, or bars of music.
3. Press **AUTO PILOT** in the AI lane under the grid. It is off at every start.

A single clip can do something else: select it, open **PLAYBACK** in the Clip panel and set **Autopilot, this clip**
(**Follow the layer**, **Hold this clip**, or its own next step). The next clip launches on its Launch on timing, so it
can come a little after the count is up. Switching AUTO PILOT off takes back a launch it had waiting.

## 25. Keyboard shortcuts

**In the control panel.** Keys do nothing while you are typing in a text field. While a sheet is open (Sound,
import, a question), only Esc works. On the AI, Sound & MIDI and Setup tabs the keys of the show (Space, Shift+B, T, R, Esc) work, and
those that change cells or columns do nothing. On a Mac, use Ctrl: the panel ignores the Command key.

| Key | What it does |
|---|---|
| Alt+1 to Alt+8 | The tabs: Stage, Timeline, Mapping, Figures, Library, AI, Sound & MIDI, Setup |
| Space | GO, on the Launch on timing |
| Shift+Space | NOW: launch at once |
| Esc | Close what is open, or leave AI, Sound & MIDI or Setup; else cancel the cue |
| 1 to 9 | Cue column 1 to 9 |
| T | Tap the tempo |
| R | Resync: this moment is beat 1 |
| Tab | Switch ADJUST between LIVE and NEXT |
| Shift+B | BLACKOUT / RESTORE |
| Ctrl+Z | Undo |
| Ctrl+Y or Ctrl+Shift+Z | Redo |
| Ctrl+S | Save the show |
| Ctrl+C, Ctrl+X, Ctrl+V | Copy, cut, paste the selected cell |
| Delete | Clear the selected cell or cells |
| Enter | Tap the focused cell (cue it, or take it out of the cue) |
| F2 | Rename the focused layer |
| G | Timeline, and back to the grid |
| M | Projection mapping, and back to the grid |
| N, X | Co-pilot: next idea, skip (while it shows an idea) |
| V | FLY: fly the playing 3D model by hand, on and off |
| ? | Quick start and key list |

With the mouse: **Alt-tap** cues only that clip (every other layer stops on GO, step 7), **Shift-tap** picks several cells, and dragging a cell moves it (hold
**Ctrl** to copy, **Alt** to swap).

**While FLY is on** (press V; see [Fly a 3D model by hand](#fly-a-3d-model-by-hand)), these change, in the panel and
in the output window:

| Key | What it does |
|---|---|
| W, A, S, D | Forward, left, back, right |
| Q, E | Down, up |
| Arrow keys, or J, L, I, K | Look or turn |
| Shift (hold) | Fast |
| Z (hold) | Slow. In the output window Ctrl also works |
| Space | Stop where it is (not GO) |
| R | Put back what you moved (not Resync) |
| C | Switch between camera and model |
| V | FLY off |

**While the timeline is showing**, these change:

| Key | What it does |
|---|---|
| P | PLAY / STOP the timeline |
| Delete or Backspace | Remove the selected items |
| Ctrl+D | Copy the selected blocks |
| Ctrl+Z, Ctrl+Y | Undo and redo timeline edits |
| + and - | Zoom in and out |
| Esc | Drop the selection or picked range first |

**While the mapping view is showing**, the arrow keys move the chosen corner or grid points (ten pixels with Shift), Esc
lets go of grid points, Ctrl+Z and Ctrl+Y undo and redo the mapping, and Delete does nothing.

**In the output window** (these work with the browser closed):

| Key | What it does |
|---|---|
| B | Blackout, press again to restore |
| F | Freeze the picture, press again to let it go |
| Space | GO, on the Launch on timing |
| Enter | GO now |
| Backspace | Cancel the cue |
| 1 to 9, 0 | Cue column 1 to 10 |
| [ and ] | Previous and next deck |
| T | Tap the tempo |
| R | Resync |
| Ctrl+R | Start or stop a video recording |
| H | Show the key list. Hold it to peek, tap it to keep the list up |
| V | FLY: fly the playing 3D model by hand, on and off (the keys in the FLY table above) |

Esc does nothing in the output window.

## 26. The session log

Stage writes down what happens in a set: every control change and who made it (you at the panel, the keyboard, a MIDI
controller, OSC, the Assistant, an AI agent, the co-pilot, the Full show, the clip autopilot), and about once a second a
small picture in numbers of what was playing and how loud the sound was. You can look at a set afterwards with it, and
the same files can later teach a small model to play.

- **Where.** One text file per run in `stage_state/sessions/`, named `session_<date>_<time>_<number>.jsonl`. Each line
  is one event.
- **It is on unless you switch it off.** The file is small text (a few megabytes for a long night), it stays on your
  computer, and a set that was not written down cannot be brought back afterwards. The **LOG** badge in the corner of
  the OUTPUT monitor shows that it is on; it reads **LOG OFF** when it is not.
- **Switch it off, or open the folder:** Setup, then **Session log**. The switch is remembered. To decide for one run
  only, start with `.\entheoloom stage --session-log off` (or `on`).
- **What is never in it:** no sound, no lyric lines, no camera pictures, no passwords or panel keys. File names are
  kept without their folders. Nothing is sent anywhere.
- **Pictures** are off. If you switch on **Pictures** in the same card (or start with `--session-thumbs`), Stage also
  keeps a small picture of the output every 10 seconds. It keeps none while a camera is open.
- **Recording.** While REC VIDEO runs, every line also holds its time in the video, so you can find the moment an
  agent or you did something.
- **Space.** A file is closed and a new part begun at 16 MB. The folder is kept under 512 MB: the oldest sessions are
  deleted first. If the disk is full the show goes on and the log counts what it could not write.
- The Assistant and AI agents cannot switch the log off, open it or delete it.
- The card shows the folder as text with a **Copy** button (there is no button that opens a folder window): paste
  it into your file manager.
- **Also written down:** each camera move the Full show makes on a 3D model and why (`flight`), and each pick of the
  co-pilot's local model with the model's name and how long it took (`local`).
- **Flying by hand** (`humanfly`): when a hand took the controls of a 3D model and when it let go, with who it was
  (panel, keyboard or an agent), camera or model, and where the controls were left. The small steps in between are
  not written one by one.

To read one:

```powershell
.venv\Scripts\python tools\showlog.py summary stage_state\sessions
.venv\Scripts\python tools\showlog.py at stage_state\sessions --seq 412
.venv\Scripts\python tools\showlog.py export stage_state\sessions -o train.jsonl --actors human
```

`summary` says who sent how many commands, how the Assistant and the co-pilot did, and which recordings were made.
It also counts the Full show's camera moves on 3D models and the local model's picks with their mean time.
`at` says where a line is in the recorded video. `export` writes one line per command with what its sender could see
just before it (state, actor, action), for training. A folder means its newest session.

## 27. Update to a new version

**With the setup file:** run the newer setup file. It closes EntheoLoom if it is open (your show is saved), replaces the
program and leaves your loops, shows and settings as they are.

**From the source:** you installed with `git clone`, so update the same way. Press **Save** and close Stage (`.\entheoloom stop`). Then, in
PowerShell, in the EntheoLoom folder:

```powershell
git pull
.\.venv\Scripts\pip.exe install -r requirements.txt
.\entheoloom doctor
```

The second line picks up anything new that Stage needs. Your loops (`library/clips`) and your shows, settings and
mapping (`stage_state`) are not part of the download, so `git pull` leaves them as they are. If you changed one of the
program's own files, `git pull` may stop and name it. `.\entheoloom version` prints the version you have.

## 28. macOS and Linux

EntheoLoom is developed and tested on Windows 11. **macOS and Linux are untested.** What follows comes from reading the
program, not from running it there.

To try it, use the Python module in place of the `entheoloom` command, which is a Windows file:

```bash
git clone https://github.com/SolshineCode/EntheoLoom
cd EntheoLoom
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m entheoloom doctor
.venv/bin/python -m entheoloom --windowed
```

`requirements.txt` also lists two Windows packages, `SpoutGL` and `pywinpty`. If pip stops on either, delete its line
and install again. You still need an ffmpeg with the Hap encoder on your PATH.

Not expected to work outside Windows:

- **Spout sources and the Spout output.**
- **Cameras**, and so the Room sense. Stage opens them through DirectShow, which only Windows has.
- **Keeping the display awake.** Switch off sleep and the screen saver yourself before a show.
- **Open folder** for recordings. Look in `stage_state/recordings/`.
- **The Antigravity choice for the Assistant**, which needs `pywinpty`.

Untested: everything else, including the output window, capturing what the computer is playing (only tried on Windows:
if the meters stay still, choose a microphone or line input), MIDI, several projectors and recording.

## 29. Stage lights (Art-Net and sACN)

Stage can drive DMX lights, LED strips and LED panels over the network, so the room takes on the colours of the picture.
It is off until you switch it on. It has not been tried on real lights yet (see the known limits in the README), so test
your own before a show.

Open **Setup** and find the **Lights** card.

![The Lights card: six lamps, an LED strip and an LED panel previewed in the picture's colours](img/walkthrough_lights.jpg)

1. **Try it with nothing connected.** Choose a fixture type, how many, and press **Add**. The lamps below show what each
   light would do, live, with its channel values. Nothing is sent.
2. **Set the addresses.** Tap a lamp to change it. **Universe** and **Channel** must match what is set on the light. Stage
   puts new fixtures at the next free channels and refuses two that would share a channel.
3. **Say where they are.** Under **Protocol** choose Art-Net or sACN, whichever your light or DMX interface understands,
   and type its **Address** (it is in its menu or its manual). If your computer has more than one network, choose the one
   the lights are on.
4. **Switch on "Send to the lights".**

**What a light follows.** *The picture: average* is the calm choice. *The picture: strongest colour* is more vivid.
**Area** is the part of the picture it looks at: several pars added together share the picture from left to right. An LED
strip lies on a line in the picture, a matrix on an area. *One colour* ignores the picture.

**Brightness moves with** adds the music: the bass, the kick, the loudness, a slow wave, one of the dials. It starts at half
strength; **How much** sets it.

**Smoothing** is how long a colour change takes: 0.6 seconds for lamps and 0.25 for strips when you add them. Raise it if
the lights feel nervous. **Boost** helps when the picture is dark, and **Vivid** when its
colours come out grey.

**Your own fixture.** Choose *My own channels* and write its channels in order, for example
`dimmer16, red, green, blue, white, strobe, fixed:255`. `16` is a coarse and fine pair. `fixed:255` is a value that never
changes, for example a mode channel. It goes to 0 in a blackout, because it could be a light; write `fixed:255:keep` if it
must stay.

**Safety.**

- **BLACKOUT** darkens the picture and the lights at once. **BLACKOUT LIGHTS** darkens only the lights. **Master** dims
  both, **Lights master** only the lights. **FREEZE** holds both.
- A strobe channel stays at 0 until you give it a value.
- The flash limiter is off unless you switch it on. While it is on, it also holds back lights that flash faster than three
  times a second, and strobe channels stay at 0.
- Switching the lights off, and closing Stage, sends a blackout first. If Stage or the computer is cut off, it cannot, and
  most lights keep their last colour.
- *Everyone (broadcast)* and *Everyone (multicast)* reach every device on that network. Use them only if you must.
- `--lights off` starts Stage with nothing sent, whatever was saved.

**A lighting desk can drive Stage.** Open *A lighting desk drives Stage* at the bottom of the card, choose the network it
is on, its universe, and what each channel moves: the master, a layer's fader, a dial, GO, blackout and so on. A channel
does nothing until it moves, so connecting a desk with its faders down does not darken the show.

The patch is saved with this computer's settings, not with a show: it belongs to the room.

## 30. From a terminal

A terminal on the same computer can play the show too, also over SSH: `.\entheoloom ctl list` shows the actions,
`.\entheoloom ctl state` what is playing, and `.\entheoloom ctl cue --column 2` cues a column. It prepares PREVIEW and NEXT. GO and
live edits need `--allow-live`, blackout and freeze need `--allow-safety`. See
[Control Stage from a terminal or over SSH](AGENTS.md#control-stage-from-a-terminal-or-over-ssh).
