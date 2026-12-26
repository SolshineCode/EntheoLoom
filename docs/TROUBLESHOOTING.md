# Troubleshooting

Each section lists what you see, why it happens and what to do. New to EntheoLoom? Start with
[WALKTHROUGH.md](WALKTHROUGH.md).

Two commands answer most questions:

- `entheoloom doctor` checks Python, packages, ffmpeg with Hap, OpenGL, the library, the drum weights and sound capture,
  and says what to do about anything missing.
- `entheoloom devices` lists your displays (with the numbers `--monitor` uses), sound devices and MIDI ports.

Also watch the console Stage runs in. Problems are printed there as lines starting with `[stage]`.

Installed with the setup file? There is no console: the same lines are in `stage.log` (Start menu, **EntheoLoom files**, folder
`logs`), and `entheoloom doctor` is **Check this computer for EntheoLoom** in the Start menu.

## The setup file

| What you see | Why | What to do |
|---|---|---|
| "Windows protected your PC" | The setup file is not signed, so Windows does not know who made it. | If it came from this project's Releases page: **More info**, then **Run anyway**. If not, delete it. |
| "The graphics driver of this computer is missing or too old" | EntheoLoom needs OpenGL 3.3. | Install the newest driver from the maker of the graphics card or laptop, restart, try again. In a remote desktop session or a virtual machine it may not work at all. |
| "EntheoLoom is still open" during an update | The program did not close in time. | Start menu, **Close EntheoLoom**, then run the setup file again. |
| "EntheoLoom stopped because of a problem" | Something else went wrong. | Open it again. If it happens again, send the file the message names with your question. |

## The projector or output is black

The panel flags most of these on its own: a red bar on OUTPUT says why, with a button to fix it. Check in this order.

| Cause | How to tell | Fix |
|---|---|---|
| Master is at 0 | Red bar "MASTER is at 0: the audience sees nothing." The Master fader has a red outline. | Press **Raise master**, or drag Master up. |
| BLACKOUT is on | Red bar "BLACKOUT is on: the audience sees nothing." The button reads RESTORE. | Press **Restore** on the bar, or RESTORE at the top right (Shift+B in the panel, B in the output window). |
| The playing layer is at 0% opacity | Red bar "... plays on Layer N, which is at 0% opacity: it does not show." The row is dimmed. | Drag that layer's opacity fader up. |
| The layer is bypassed | The bar says "is bypassed". **B** is lit on the layer strip. | Press **B** again. |
| Another layer is soloed | The bar says "is hidden by a solo". **S** is lit on another layer. | Press **S** on the soloed layer, or solo this one too. |
| The crossfader is on the other side | The bar says "is on side A with the crossfader at B" (or the reverse). | Move the **A / B** fader, or set the layer's side button to **A B** (both). |
| Nothing is playing | OUTPUT shows nothing and no cell is orange. The GO button says "nothing cued". | Cue a clip and press GO. See [Cue, then GO](WALKTHROUGH.md#6-cue-then-go). |
| FREEZE is on | The picture does not move. FREEZE is lit. | Press FREEZE again (or F in the output window). |
| Windows went to sleep or locked itself | The projector is black after a quiet spell, and the laptop asks you to sign in when touched. | Sign in. Stage asks Windows to stay awake while its output window is up (not with `--hidden`), but it cannot stop you closing the lid, pressing the power button or locking it yourself. On a long unattended show, plug in the charger and set the lid to do nothing. |
| The output is on the wrong display | The panel's OUTPUT monitor shows a picture, but the projector does not. | Press **?** in the panel, then **First steps**, and choose the screen there. Or run `entheoloom devices`, then restart with the projector's number: `entheoloom --monitor 1`. |
| The window is on the wrong screen | You ran with `--windowed`, or the remembered display is not connected (Stage then opens a window on the main display and prints a line). | Drag the window to the projector, or restart with `--monitor N`. `--windowed` forgets a remembered display. |
| A clip file is missing or broken | The grid cell of that clip gets a warning mark with the reason. | Fix or re-import the clip. Set a fallback loop (a loop's **⋮** menu, **Use as fallback when a clip fails**) so a broken clip shows something instead of black. |

The panel cannot judge a control that follows the sound. If Master or a layer's opacity has a **Sound** source on it,
check that the music is reaching Stage (see [Nothing reacts to the music](#nothing-reacts-to-the-music)). BLACKOUT is
always fully dark, also when Master follows the sound.

### The test grid, the key help or the pairing QR code does not show

BLACKOUT hides them too. The panel says **Hidden while BLACKOUT is on** next to their switches, and the terminal says so for the QR code. What is
switched on appears when the blackout ends. To pair a phone meanwhile, use the link or the QR code in the terminal.

### A surface with a plain colour or an edge glow became dimmer

These follow the Master fader now, as the picture always did. In a show saved with Master below 100% they are dimmer than in earlier versions:
raise Master, or the surface's own brightness.

## A clip doesn't show when I cue it

Cueing is only a preview. The clip shows in PREVIEW, not on the output, until you press **GO** (or Space). Then:

- **Launch on waits.** With Launch on set to Next bar or Next phrase, GO lands on the next bar or phrase. The cell shows
  a dashed orange border and the beats left. Press **NOW** (or Shift+Space, or hold GO) to launch at once.
- **The layer will not show.** If PREVIEW has an amber bar ("... is cued on Layer N, which is at 0% opacity: it will not
  show after GO") and the cell has a **! hidden layer** badge, the layer is at 0%, bypassed, soloed out or on the far
  side of the crossfader. Fix it as in the table above.
- **You tapped it twice.** A tap on a cued clip takes it out of the cue. Tap it once more.
- **It was cancelled.** CANCEL and Esc drop the whole cue.
- **The layer only follows the sound, and its slider is at 0.** A **Sound** source set to **Scale the slider**
  multiplies the slider, and 0 times anything is 0, so the layer never shows. Raise the slider (it becomes the
  brightest the layer gets), or switch the source to **Add to the slider**. The Sound sheet says so too.
- **A layer above covers it.** Higher layers draw on top. Lower their opacity, change their **Blend** (Add lets the
  layers below show through), or stop them with **X**.

## "A fragmented file" or "its index is compressed"

Stage plays Hap clips whose index is stored in the ordinary way. EntheoLoom, and nearly every other program, writes them like
that. A Hap file from somewhere else can have its index in pieces (fragmented) or compressed. Older versions of Stage
played such files; now the clip is refused with this message. Convert it once. No quality is lost, because the pictures
are copied as they are:

```powershell
ffmpeg -i old.mov -c copy -movflags +faststart new.mov
```

Then put `new.mov` in place of the old file and press Rescan. With the setup file, type
`& "$env:LOCALAPPDATA\Programs\EntheoLoom\ffmpeg\bin\ffmpeg.exe"` in place of `ffmpeg`. Importing such a file
(**Add video or image**) works without this step.

## A 3D model does not show

A model cell that cannot be drawn stays empty on the output; the panel does not yet say why. Check:

- **It is not in the list.** The Sources tab lists only `.glb` files directly in the library's `models` folder, with
  lower case names (letters, digits, `-`, `_`). Press **Refresh** after adding one.
- **"3D model file missing"** on the cell: the file was moved, renamed or deleted after it was put in the grid.
- **The file cannot be read.** Only self-contained binary glTF 2.0 (`.glb`) works: not `.gltf` with separate
  `.bin` or image files, not Draco or meshopt compression (export without compression), at most 2 million triangles
  and 256 MB. Open it in another viewer (Blender, or any glTF viewer) to see whether it is broken.
- **It is there but tiny, black or hidden.** Raise **size**, **fill** or **edges**; with fill and edges both at 0
  only the rim draws. A model's own colours can be dark: switch **own colors** off. Layers above it may cover it.
- **A scanned model is a flat colour, not its photo.** Switch **own colors** on. Stage shows the base colour
  picture only when it is a PNG or JPEG inside the `.glb` (not a separate image file, not KTX2/WebP), and only one
  picture per model: when it has several, the one covering most of it. Pictures bigger than 2048 pixels are scaled down. Anything it cannot
  use falls back to the flat colour, and the reason is listed with the model's issues.
- **The skin does not show.** The skin is a library loop: it shows once that loop has loaded (a moment after it is
  set). **skin** at 0 hides it. Under ADJUST: NEXT a skin on a playing model waits for GO.
- **Fly is on and you see a wall or nothing.** The camera is inside the model: it needs a hollow one, such as a street
  or a tunnel, flown along the right **axis** (0 Z, 1 X, 2 Y). The demo models come from
  `python tools/make_demo_models.py library/models`. **fog** at 1 hides everything but what is close; lower it to see
  further. A visible seam as you fly means the model's two ends do not match.

## A 3D model does not land on its real object

"Stand at the projector" is on and the picture sits beside the object. See the table at the end of
[Mapping a 3D object](MAPPING_AN_OBJECT.md). The short list:

- **Nothing changed when you switched it on.** The model has no calibration in this room. The Clip panel says
  "needs a calibrated object": MAPPING, Object, Start.
- **Everything is off by the same amount.** The object or the projector moved. Put the object back, or calibrate
  again (four points are enough once the lens is saved).
- **The Clip panel says "Not exact now".** Mapping surfaces, a second output window or an effect that moves the
  picture is in the way. Remove it, or use one full-frame surface.
- **Right at the corners, wrong between them.** Lens distortion, which this version does not correct.

## Only one of two clips shows

- **One layer is at 0% opacity.** The two clips are on two layers and one layer's fader is all the way down. Its row is
  dimmed. Drag the fader up.
- **Both clips are in the same row.** A row is one layer, and a layer plays one clip at a time. The second clip
  replaces the first. Put the clips in different rows.
- **The top layer covers the bottom one.** With the Normal blend, an opaque clip hides what is under it. Use Add, Screen
  or another blend, or lower the top layer's opacity.
- **Cue only this clip was used.** Alt-tap or **Cue only this clip** stops every other layer on GO. The other layers
  show "stops on GO" before you press it.
- **The clip's own Opacity is at 0.** Select the clip and check Opacity in the Clip panel.

## The panel link says 403 or "forbidden"

The link carries a token after `?k=`, and the token is new every time Stage starts. An old bookmark or a link from an
earlier run is refused.

- Use the address Stage just printed in the console: `[stage] control panel: http://127.0.0.1:8770/?k=...`.
- If 8770 was busy, Stage picks another port. Use the port in the printed line.
- To use the panel from a phone or tablet, start Stage with `--host 0.0.0.0` and open the printed address with this
  computer's network address in place of `127.0.0.1`. The link travels unencrypted, so share it only on a network you
  trust.

## I can't import a file

- **Wrong kind of file.** Stage takes videos (.mp4, .mov, .m4v, .mkv, .webm, .avi) and images or GIFs (.png, .webp,
  .jpg, .jpeg, .tif, .tiff, .bmp, .gif). Anything else is refused with "Stage cannot read that kind of file."
- **Too big.** The limit is 2 GB a file.
- **No ffmpeg with Hap.** Importing writes Hap video, so it needs a full ffmpeg build with the Hap encoder on your PATH.
  Run `entheoloom doctor`.
- **"no usable loop".** The video is too short for the loop lengths you picked at that tempo. Pick shorter lengths
  (4 beats), a faster tempo, or a longer video. A short animated GIF keeps one loop of the longest length that fits.
- **The background is not transparent.** Transparency is kept only when the file really has it: PNG, WebP and other
  images with alpha, animated GIFs, ProRes 4444 and WebM with alpha. An MP4 (H.264) has no transparency. Also check
  the layer's **Blend**: Normal shows the layers below through the transparent parts.
- **"The computer has no room left for this file."** Free some disk space.
- **"Too many videos are waiting."** Let some imports finish first.

## The starter download fails

- **"Could not reach the starter pack."** The computer is offline, or GitHub cannot be reached. Check the connection and
  try again, from the panel or with `entheoloom starter` in a terminal.
- **It stopped half way.** Run it again. Clips you already have are skipped, so it only fetches what is missing.
- **Some clips say FAILED.** Run it again. `entheoloom starter --only name1,name2` fetches just those, and `--force`
  downloads them again even if they are there.
- **The clips are not in the panel.** The panel rescans by itself after a download from the panel. After
  `entheoloom starter` in a terminal, press Rescan (the round arrow) in the Library.

## The local model (co-pilot, From: Local model)

It is optional. Without it the co-pilot uses its own ideas and everything else works.

- **"Local model: not on this computer. run: entheoloom model."** Run `.\entheoloom model` in a terminal. It needs
  [Ollama](https://ollama.com/download) installed first, which EntheoLoom does not install for you, and about 1.3 GB.
- **"Ollama is not running."** Start the Ollama app (or `ollama serve` in a terminal), then try again.
- **`entheoloom model` says there is not enough disk space or memory.** Free some and run it again. It wants the
  model's size plus 1 GB on the disk, and memory for the model with 4 GB left over for the show. `--force` downloads
  anyway.
- **The download stopped.** Run `.\entheoloom model` again: Ollama carries on where it stopped.
- **"Standing aside: the frame rate dropped" (or "the sound is falling behind").** The show was struggling, so the
  model is not asked for a while and the pilot proposes. It comes back by itself. If it happens all the time, this
  computer is too busy to run a model next to the show: use **From: Pilot**.
- **Its picks come late.** A pick among four ideas took 2 to 4 seconds on a laptop processor here, and the first one
  a few seconds more while the model loads. Use **Propose: every 8 bars** or more.
- **The Assistant's Local model tool refuses a launch, a stop or the tempo.** It only prepares NEXT. Press GO
  yourself, or choose Claude Code or Antigravity as the tool for those.
- **I want another model.** `.\entheoloom model --model NAME`, then start with `.\entheoloom --local-model NAME`. Only
  the default has been tried in shows here. `.\entheoloom model --list` shows the others that were measured, with size, licence
  and result; `--pick NAME` fetches one, and `--use NAME` makes it the one that is asked from the next start (`--use default`
  goes back). Close Stage before `--use`.
- **To remove it:** `ollama rm hf.co/LiquidAI/LFM3-VL-2B-GGUF:Q4_K_M`.
- **The Assistant with the tool "Local model" answers "Holding" and does nothing, or changes the wrong thing.** That
  happens for about one request in three with a model this small. Say it with the words the panel uses ("the 3D
  model", the clip's name, "layer 2"), ask for one thing at a time, keep it aimed at NEXT, or choose another tool.
- **"Local model" is not in the Assistant's Tool list.** The list shows it only when Ollama is running and the model
  is installed (`.\entheoloom model --check`). It can take a few seconds to appear after Stage starts.

## Nothing reacts to the music

- **Check the meters.** If the Level, Low, Mid and High meters in the middle bar do not move, no sound reaches Stage.
  **NO SOUND** shows next to them.
- **Pick the right input.** Tap the meters. Choose "What this laptop is playing" (loopback) when the music plays on this
  computer, or a microphone or line input when it comes from a mixer. "This input is not working" means that device
  failed: pick another.
- **List what Stage sees.** `entheoloom devices` lists the sound devices. Loopback capture has only been tried on Windows.
- **You started with `--no-audio`.** Restart without it.
- **The control has no sound source.** A slider only follows the music after you add a source with its **Sound**
  button.
- **The K, S, H lights stay dark.** The kick, snare and hat detector needs its weights in `stage/models/`. Kick detection
  on electronic music is unproven: a **Sound band** on Low is often more reliable.

## My MIDI controller is not detected

- **Install the MIDI packages.** `pip install mido python-rtmidi` (both are in `requirements.txt`). Without them Stage
  runs, and the MIDI screen says how to install them.
- **You started with `--no-midi`.** Restart without it.
- **Check the port.** `entheoloom devices` lists MIDI in and out. If your controller is not there, Windows does not see
  it: try another cable or USB port, and close other programs that may hold the port.
- **Give it a few seconds.** Stage looks for new ports every 3 seconds. Look at **MIDI** at the bottom: the dot is lit
  when a controller is connected.
- **DAW and "MIDI Through" ports are ignored** on purpose.
- **It is found, but the pads do the wrong thing.** None of the profiles has been checked on real hardware yet.
  Launchpads must be put in Programmer mode by hand. Use **Set up by touching** in the MIDI screen to assign controls in
  your own order.
- **The tempo jumps.** A controller or app is sending MIDI clock. Set **Follow MIDI clock** to "Never follow it" in the
  MIDI screen.

## Ableton Link does not find the others

The LINK button says "On, looking for others" and stays that way.

- **Is Link on in the other program too?** Most have a small Link button near the tempo.
- **Are both on the same network?** The same Wi-Fi name, or the same router by cable. A phone on mobile data is not. A VPN can
  also be in the way: switch it off.
- **The Windows Firewall.** The first time, Windows may ask whether Python or EntheoLoom may use the network. Allow it for private
  networks. If you said no at that moment: Windows Security, *Firewall & network protection*, *Allow an app through firewall*,
  and tick the Python that runs Stage. A network marked as "public" in Windows is blocked more strictly; for your own router choose "private".
- **Guest and venue Wi-Fi.** Many keep the devices apart from each other (it is called client isolation or AP isolation). Then no
  setting in Stage helps. Use a small router of your own or a cable. Ask the DJ, too: musicians often bring a network for Link.
- **Try it on one computer.** Start another program with Link beside Stage. If they find each other, Stage is fine and it is the network.
- **"A package is missing"**: `pip install LinkPython-extern`. The Windows setup file brings it.
- **It is in time, but the picture looks late.** The projector or the video link needs time. Hold **+** (nudge) until it looks
  right: that moves Stage only. RESYNC takes it back.
- **The tempo jumps between two values.** Two people are changing it, or MIDI clock comes and goes. While it runs, MIDI clock
  leads: set **Follow MIDI clock** to "Never follow it" if you want Link.

## It is slow, or the frame rate is low

The OUTPUT monitor shows the frame rate and frame time in its corner, amber when frames arrive late. The console prints a
line when the frame time stays above 20 ms for a few seconds.

- **Use the graphics card.** On a laptop with two GPUs, set Python to use the high-performance GPU in Windows graphics
  settings, and keep the laptop plugged in. Update the graphics driver.
- **Put the output on the screen your graphics card drives.** On many laptops the built-in screen is wired to the
  integrated GPU and the HDMI or DisplayPort socket to the graphics card. A Stage output window on the built-in
  screen then has to copy every frame between the two, and the frame rate can fall to 6 to 20 frames a second
  however simple the show is. Put the output on the projector (`--monitor 1`) and keep only the panel on the laptop
  screen. Measured on a GTX 1650 Ti laptop: about 12 fps in a window on the laptop screen, 60 fps with the same show
  on the card's own output.
- **Make the picture smaller.** `--program-size 1280x720` is the default size of the picture that projection mapping
  warps onto the projector. A smaller size is faster.
- **Use smaller clips.** Big clips (4K) cost more graphics memory and time to draw. Scale big videos down before you import
  them.
- **Use fewer layers and effects.** Each layer and effect draws the full picture again.
- **Graphics memory.** The small bar next to the frame rate shows how much of the clip budget is in use. `--vram` sets the budget
  in MB (default 1200). On a 4 GB card, leave room for the rest of the program.
- **Close other programs** that use the graphics card, such as browsers playing video, games or screen recorders.
- **It slows down some minutes into a show nobody is touching.** At the screen timeout some laptops drop into a
  low-power standby under the show. While Stage has a window it asks Windows to keep the display and the computer awake,
  so your power settings can stay as they are. Closing the lid or pressing the power button still sends it to sleep.
- **Everything gets slower at once, with nothing else running.** A laptop that is hot, or saving power, slows its
  processor down, and then every part of the picture takes longer together. Stage reads the processor's speed from
  Windows: the console line then says so ("the processor is running at 35% of its speed"), the frame rate's
  tooltip on the OUTPUT monitor says the computer is holding the processor back, and agents see `cpu speed` in the
  health readout (1 is its nominal speed; under 0.6 it is held back). Measured on a GTX 1650 Ti laptop on mains
  power: 60 fps fell to about 25 while the processor ran at 35%, after some minutes of work, and came back by
  itself. Give the laptop air (raise it off the table, clear the vents, a cooler room), keep it plugged in, and
  choose the best performance power mode. Nothing in the show needs changing.
- **Recording costs time too.** Stop a recording, or pick a lower quality in its settings, if frames drop while
  recording.

## `entheoloom ctl` does not do what I ask

- **"EntheoLoom is not running" (exit 3).** Start the show with `entheoloom`. If it was started with `--state FOLDER`, give ctl
  the same option.
- **"ctl does not have the panel's key" (exit 4).** `entheoloom` keeps it for ctl while the show runs; `python -m stage` does
  not. Set `ENTHEOLOOM_TOKEN` to the part after `k=` in the panel address.
- **It refuses (exit 2).** ctl may only touch PREVIEW and NEXT until you add `--allow-live` (GO and live edits), `--allow-safety`
  (blackout and freeze), `--allow-camera` or `--allow-mapping`. The message names the one that is missing.
- **"ctl only reaches a Stage on this computer".** Run it on the computer that plays the show, for example
  `ssh stage-pc entheoloom ctl state`.

## A clip will not play in Lean Mode

`.\entheoloom lean status` lists what Lean Mode reduces or switches off and names every clip and 3D model that has to be baked
first, with the reason. It only looks. `.\entheoloom lean check --pack DIR` checks a pack before you travel.
