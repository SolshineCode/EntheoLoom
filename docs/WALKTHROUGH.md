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

The first time, the panel shows a six-step quick start. Press **?** in the bottom bar to open it again. Point at any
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
| Hit | Jumps on each kick, snare, hat or beat, then falls back. |
| Wave | Swings up and down by itself, in time or free. |
| Steps | Walks through steps you draw, in time with the beat. |
| Clip curve | Follows a curve over the playing clip. |
| Dial | Follows one of the eight dials (the **Dials** button in the middle bar). |
| Transition | Follows a transition as it runs. |
| Breath | Follows a sound band like breathing: weighted, slow to let go, never quite still. |

Up to four sources per control. The sound meters in the middle bar (Level, Low, Mid, High, and the K, S, H lights for
kick, snare and hat) show what Stage hears. **Tap the meters** to choose the sound input: "What this laptop is playing"
(loopback) or a microphone or line input.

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

## 12. BLACKOUT, FREEZE and Master

- **BLACKOUT** (Shift+B in the panel, B in the output window) takes the picture dark at once. It turns into
  **RESTORE**: press it again to bring the picture back to the level it had.
- **FREEZE** (F in the output window) holds the output picture still while everything else keeps running. Press it
  again to let go. A blackout also lets go of a freeze.
- **Master** is the brightness of the whole output.

The output window has its own keys that work even if the browser is closed: **B** blackout, **F** freeze, **Space**
GO, **Enter** GO now, **Backspace** cancel, **1 to 9, 0** cue column 1 to 10, **T** tap, **R** resync, **H** show the
key list.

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
`entheoloom stop` saves the show when it closes Stage.

## 15. MIDI controllers

Plug in a controller. It shows up within a few seconds. Press **MIDI** in the middle bar to see it.

- Profiles are included for the APC mini mk2, APC40 mk2, Launchpad (Mini mk3, X, Pro mk3, in Programmer mode),
  Launch Control XL, MIDI Fighter Twister, nanoKONTROL2 and LPD8. None has been checked on real hardware yet.
- A controller Stage does not know gets a default: knobs 1 to 8 are layer opacities, knob 7 is master, and pads launch
  clips row by row.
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

## 18. Performing safely

EntheoLoom can strobe and flash hard. The **flash limiter** holds back full-screen flashing above three flashes a
second. It is **off unless you switch it on**: open **Setup** and switch on **Flash limiter**, or start Stage with
`--flash-limit on`. While it holds a flash back, FLASH LIMIT shows on the OUTPUT monitor. It helps, but it is not a
certified photosensitivity filter. Warn your audience as you would for any strobe.

Two more safety nets:

- **A fallback loop.** In the Library, open a loop's **⋮** menu and choose **Use as fallback when a clip fails**. If a
  playing clip cannot be shown, this loop plays instead of black.
- **Keys in the output window** keep working if the browser tab dies (step 12).

When you are done, close the output window or run `entheoloom stop`.
