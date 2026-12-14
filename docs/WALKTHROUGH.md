# Your first show

This walkthrough takes you from a fresh download to playing loops on a projector. You need a Windows laptop with a
graphics card, a projector on a second display output, and some music playing on the laptop or into a microphone.

Something not working? See [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## 1. Install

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

## 2. Get some loops

Stage plays loops from the `library` folder. Pick any of these:

- **The starter loops.** About 50 ready-made loops, about 1 GB, free to use in your shows (CC BY-SA 4.0).

  ```powershell
  .\entheoloom starter
  ```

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

Stage opens the control panel in your browser. The console also prints the address, a line like
`[stage] control panel: http://127.0.0.1:8770/?k=...`. The part after `?k=` is a token that is new every time Stage
starts, so an old bookmark will not work. Use the new address.

The first time, the panel shows a six-step quick start. Press **?** in the middle bar (or the ? key) to open it again. Point at any
control and the hint bar at the bottom of the screen says what it does.

## 4. A tour of the panel

![The whole panel](img/walkthrough_panel.jpg)

- **OUTPUT · AUDIENCE** (top left) is what the projector shows right now.
- **PREVIEW · ONLY YOU** shows what is cued: what the audience will see after you press GO.
- **GO, NOW and CANCEL** sit under the monitors.
- **The clip grid** (top right). Each row is a **layer** and each column is a **scene**. Layers stack: layer 1 is at
  the bottom, higher layers draw on top of it. The column numbers along the top cue a whole scene at once.
- **The middle bar** holds the decks, tempo, Launch on, sound meters, the A / B crossfader, Master, BLACKOUT, FREEZE,
  recording, undo and the show files.
- **Layer and Clip panels** (bottom left and middle) show the settings and effects of the selected layer and clip.
- **The browser** (bottom right) has your loops (Library), Effects, Sources, the Assistant and Looks.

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

**Setup** (under the GO row) has a **Senses** card with four switches:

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

![The middle bar: tempo, Launch on, meters, crossfader, Master, BLACKOUT, FREEZE, recording and show files](img/walkthrough_midbar.jpg)

- **TAP** (or T) along with the music, four taps or more. The number is the tempo in BPM. Tap it to type a tempo.
- **RESYNC** (or R) makes this moment beat 1 of the phrase, without changing the tempo.
- **−** and **+** nudge the beat earlier or later while you hold them. **½** and **2×** halve or double the tempo.
- **MIDI clock**: if a controller or DJ software sends MIDI clock, Stage follows it. Turn this off with **Follow MIDI
  clock** in the MIDI settings.

Loops are locked to the beat, so an 8-beat loop stays 8 beats long at any tempo.

## 11. Bring in your own videos, images and GIFs

Press **Add video or image** in the Library, or drop files onto the browser from your desktop. You can also use
`entheoloom import FILE` from the command line.

- **Videos** (.mp4, .mov, .m4v, .mkv, .webm, .avi) are cut into loops. Pick the loop lengths (4, 8, 16 beats), the
  tempo to cut at and how the loop closes (Auto, Crossfade, Bounce or None), then press **Start**.
- **Still images** (.png, .webp, .jpg, .tif, .bmp) become one clip. Transparency is kept, so a PNG cut-out floats over
  the layers below it.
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
     texture layout), skin scale (repeats), skin scroll (slides it along).
   - **Fly-through:** fly (the switch), fly speed (model lengths per 4 beats, negative flies backwards), axis (0 along
     Z, 1 along X, 2 up Y), lane x and lane y (where the camera is across the model), look x and look y (steer), roll,
     fov, fog (how far you see before it fades into the layer below) and gap (space between repeats).

   Every control can follow the sound like any other (step 9). **Randomize look** picks a new motion, colour and
   glow, but never breaks the model apart and never changes the skin.
4. **Skin it.** In the Clip panel's **Skin** row, drag a loop from the Library onto the row, or tap a loop in the
   Library and press **Use the tapped loop**. The loop plays on the model's surface, one loop per its own length in
   beats. **Clear** takes it off. Like any clip setting, a skin on a playing clip waits in NEXT until GO.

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

## 12. BLACKOUT, FREEZE and Master

- **BLACKOUT** (Shift+B in the panel, B in the output window) takes the picture dark at once. It turns into
  **RESTORE**: press it again to bring the picture back to the level it had.
- **FREEZE** (F in the output window) holds the output picture still while everything else keeps running. Press it
  again to let go. A blackout also lets go of a freeze.
- **Master** is the brightness of the whole output.

The output window has its own keys that work even if the browser is closed: **B** blackout, **F** freeze, **Space**
GO, **Enter** GO now, **Backspace** cancel, **1 to 9, 0** cue column 1 to 10, **[** and **]** previous and next deck,
**T** tap, **R** resync, **H** show the key list.

## 13. When the audience sees nothing

The panel tells you why the output is dark, or why a cue will not show.

On **OUTPUT**, a red bar appears when:

- **"MASTER is at 0: the audience sees nothing."** Press **Raise master** on the bar. The Master fader also gets a red
  outline while it is down.
- **"BLACKOUT is on: the audience sees nothing."** Press **Restore**.
- A clip plays on a layer that does not show, for example "Tunnel Gates plays on Layer 2, which is at 0% opacity: it
  does not show."

![MASTER is at 0: red bar on OUTPUT and a red outline on the Master fader](img/walkthrough_master_dark.jpg)

On **PREVIEW**, an amber bar appears when a cue lands on a layer that will not show: one at 0% opacity, bypassed,
soloed out, or on the far side of the crossfader. The cued cell also gets a **! hidden layer** badge, and the layer's
row is dimmed. Raise the opacity, un-bypass, change the solo or move the crossfader before you press GO.

![A cue on a layer at 0%: amber bar on PREVIEW and a hidden layer badge](img/walkthrough_hidden_cue.jpg)

## 14. Save the show

Press **Save** in the middle bar and type a name. A star after the show name means unsaved changes. **Load** opens a
saved show and **New** starts an empty one. Both ask first. Stage also keeps its own backup while you work, and
`entheoloom stop` writes that backup when it closes Stage. The backup is not the named show: press **Save** to keep
your changes under the show's name.

## 15. MIDI controllers

Plug in a controller. It shows up within a few seconds. Press **MIDI** in the middle bar to see it.

- Profiles are included for the APC mini mk2, APC40 mk2, Launchpad (Mini mk3, X, Pro mk3, in Programmer mode),
  Launch Control XL, MIDI Fighter Twister, nanoKONTROL2 and LPD8. None has been checked on real hardware yet.
- A controller Stage does not know gets a default: CC 1 to 8 are the opacities of layers 1 to 8, except CC 7, which is
  master (so layer 7 has no knob), and pads launch clips row by row.
- **Set up by touching** assigns controls in the order you touch them: knobs and faders first (master, crossfader,
  layer opacities, dials), then pads (GO, CANCEL, TAP, BLACKOUT, then the grid).
- **Learn MIDI**: right-click a slider, or right-click (or hold) a button such as GO, CANCEL or TAP, and choose **Learn
  MIDI**. Then move a knob or press a pad. The **MIDI** button in a control's Sound sheet does the same.

MIDI needs the `mido` and `python-rtmidi` packages (in `requirements.txt`). `--no-midi` starts Stage without it.

## 16. Projection mapping

Press **MAPPING** above the grid (or the M key). Press **+ Quad** to add a surface, then drag its corners onto the real
wall, screen or object. Everything outside the surfaces is black. With no surfaces, the picture goes to the projector
as it is. Test pictures and calibration aids show on the projector only.

**Setup** (under the GO row) adds output windows for a second or third projector, and has **Two projectors side by
side** for one wide picture with a blended overlap.

## 17. Recording

Press **REC VIDEO** in the middle bar, or Ctrl+R in the output window. Stage records the output with the sound it
reacted to. The arrow next to it has the video settings, the list of recordings and **Open folder**. Recordings go to
`stage_state/recordings/`.

When you stop, Stage joins the picture and the sound into one file. For a long recording this takes a while (about
half a minute for 20 minutes of video on the test laptop). You can close Stage meanwhile: the file is finished in
the background. Do not end the process by force from Task Manager while it saves. The Full show keeps playing when
a recording starts or stops.

## 18. Play with a co-pilot

The co-pilot proposes the next look while you play. You stay in charge: it only ever puts an idea into **PREVIEW**,
never onto the audience's screen, and never over a cue you made yourself.

1. Put a few clips on the grid (two or more filled columns work best) and start the music.
2. In the middle bar, press **CO-PILOT** (beside AUTO PILOT and FULL SHOW).
3. Choose **Propose: every 4 bars** (or 8, 16, 32), **From: Pilot**, **Expires: after 4 bars**, then **Switch on**.
4. Watch **PREVIEW**. On the next bar line a blue bar appears at the bottom: **Co-pilot suggests: Column 3: ...**,
   with a short reason and how many bars it stays.
5. To take it, press **GO** (Space, or **Take (GO)** on the bar). It launches on the beat chosen in Launch on.
6. Not this one? **Next idea** (key N) gives another at once. **Skip** (key X) clears it.
7. Or just keep playing: the idea goes away by itself when it expires, and a new one comes before the next phrase.

If you cue something yourself, your cue stays: the co-pilot's idea shows as grey words only ("your cue stays") and
waits until your cue is gone. If you change its cue, the cue is yours and the co-pilot leaves it alone. Let several
three ideas go in a row and it proposes half as often (up to every 32 bars); take one and it goes back to your
setting. The popover counts what you took and what you let go. While the Full show plays, the co-pilot waits
("waiting: the Full show is playing").

The co-pilot's keys, in the panel: **Space** takes the idea (GO), **N** asks for the next idea, **X** skips it.

**From: AI** lets the Assistant pick among the pilot's best ideas and say why; **Both** lets the AI set the mood while
the pilot proposes. Both need the Assistant switched on (browser, Assistant tab). Without it the co-pilot uses its
own ideas and says so. With AI or Both, each request sends the sound energy, the tags of what plays and the names of
the looks to choose from to the AI service. MIDI: learn the actions `copilot_skip` and `copilot_next` to a pad.

## 19. Full show

The Full show plays the whole set by itself. It needs no AI service and no network.

What it needs: clips on the grid and sound coming in. Two or more filled columns work best: it then plays your own
columns as scenes. With fewer, it builds scenes from single cells, and on a sparse deck it puts library clips into
empty cells. It launches only what can be seen (not bypassed layers, not layers at 0).

A layer whose opacity only opens with the sound (a low slider with a **Sound** source on it) is an accent layer. A
scene made only of accent layers is a sparse, pulsing picture, so the Full show keeps those for the quiet parts:
intros, breaks and calm passages, and only while the sound that opens the layer is there. In loud parts and on a drop
it picks scenes with a layer that always shows.

1. In the middle bar, press **FULL SHOW** (beside AUTO PILOT and CO-PILOT).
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
always in force while Full show, the co-pilot or an AI agent is playing; for your own playing you switch it on in Setup.

While the Full show plays, the co-pilot (step 18) waits. Pause or stop the Full show to get its ideas again.

## 20. Performing safely

EntheoLoom can strobe and flash hard. The **flash limiter** holds back full-screen flashing above three flashes a
second. It is always in force while Full show, the co-pilot or an AI agent is playing; for your own playing you switch it on in Setup: open **Setup** and switch on **Flash limiter**, or start Stage with
`--flash-limit on`. While it holds a flash back, FLASH LIMIT shows on the OUTPUT monitor. It helps, but it is not a
certified photosensitivity filter. Warn your audience as you would for any strobe.

Two more safety nets:

- **A fallback loop.** In the Library, open a loop's **⋮** menu and choose **Use as fallback when a clip fails**. If a
  playing clip cannot be shown, this loop plays instead of black.
- **Keys in the output window** keep working if the browser tab dies (step 12).

When you are done, close the output window or run `entheoloom stop`.
