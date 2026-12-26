# Where everything is in the control panel

The panel has eight tabs along the top. **Stage** is the page to perform on; the others are for one job each. Nothing of the panel as it
was before the tabs is gone: `tests/stage/panel_controls_before_tabs.json` lists its 448 controls (recorded screen by screen), and
`tests/stage/test_stage_panel_tabs.py` fails when one of them can no longer be found.

## On every tab

| Where | What |
|---|---|
| Top left | the tabs. **Alt+1** to **Alt+8**, or the arrow keys when a tab has the focus. **G** goes to the timeline and back, **M** to mapping and back |
| Top right | **who plays** (you, the AI, a playlist) with **TAKE OVER** / **HAND BACK**, tempo and **TAP**, pause the beat, **master**, **FREEZE**, **BLACKOUT**. Always at the same place |
| Bottom | the hint line, the **MIDI** lamp, **Undo** / **Redo**, the show's name with **Save**, **Load**, **New**, **?** (quick start and keys), **REC VIDEO** and its settings (record) |

**BLACKOUT, FREEZE and who plays can always be pressed**, also while a sheet, a question, the quick start or a menu is open, and on the phone page however far
it is scrolled. **Shift+B** works then too, except while you type.

**Space** (GO), **Shift+B** (BLACKOUT), **T**, **R**, **N**, **X**, **V** and **Esc** work on every tab (Esc on AI, Sound & MIDI and Setup first goes back to the tab you came from). Keys that change cells or columns (Delete, Ctrl+C / X / V, 1 to 9, Tab)
do nothing on AI, Sound & MIDI and Setup, where the grid is out of sight.

The tab is part of the address (`…/#mapping`): it can be linked, it survives a reload, and the browser's Back goes to the tab before.
Names: `#stage`, `#timeline`, `#mapping`, `#figures`, `#library`, `#ai`, `#sound`, `#setup`.

## Tab by tab

| Tab | What is there |
|---|---|
| **Stage** | the clip grid with its layer strips; the **AI lane**; the bar with decks, **LINK** (Ableton Link), RESYNC, nudge, half and double tempo, the phrase strip, Launch on, Transition, ADJUST LIVE / NEXT, the A / B crossfader, Dials and the sound meters; OUTPUT and PREVIEW with FLY, GO, NOW, CANCEL, Output effects and Text; the Layer and the Clip panel; the browser (Library, Effects, Sources, Looks) |
| **Timeline** | the same, with the timeline in place of the grid |
| **Mapping** | projection mapping, as large as the window allows, beside the monitors and GO |
| **Figures** | [figures that play with your mapped room](FIGURES.md): the room to tap in, figures and scenes under it, the rules as sentences at the right, **Put it on the wall**. Ctrl+Z, Ctrl+Y and the digits belong to the scene here |
| **Library** | the browser large, beside the grid, the Layer and the Clip panel |
| **AI** | the AI lane, the **Assistant**, the three ways to share the show, the Theme show, **Who changed what** |
| **Sound & MIDI** | the eight dials, large meters, the sound input and the sidechain input, controllers and MIDI learning |
| **Setup** | output windows, the focus chart for the lens (also on Mapping and on the phone), OSC, lights, the flash limiter, the senses, phone and pairing, the session log |

## Where the old screens went

| Before | Now |
|---|---|
| clip grid and clip controls (clip) | Stage |
| GRID / TIMELINE / MAPPING, the small switch over the grid | the tabs Stage, Timeline, Mapping |
| browser: Library, Effects, Sources, Looks; filters | Stage (compact) and Library (large) |
| browser: Assistant | the AI tab |
| AUTO PILOT, FULL SHOW, CO-PILOT and their menus | the AI lane, on Stage, Timeline and AI |
| the co-pilot's idea, on the PREVIEW picture | the AI lane, with larger buttons; the PREVIEW picture says **AI IDEA** |
| sound input (tap the meters) | the same on Stage, and open on Sound & MIDI |
| text, fly, output effects | under and on the monitors, as before |
| theme show | the Full show's menu, as before, and the AI tab |
| the MIDI sheet | Sound & MIDI; the MIDI lamp at the bottom goes there |
| the Setup sheet | the Setup tab |
| undo, show files, record | the bottom line, on every tab |

## The AI lane

From left to right: the three modes; **AI NOW**, what it is doing; **NEXT**, what it will do and when, or the co-pilot's idea with **Take (GO)**, **Skip** and
**Next idea**; and the last change with who made it.

- **Violet is the AI.** Orange stays "on the output", blue stays "preview, next".
- **TAKE OVER** pauses the Full show, switches the playlist (AUTO PILOT) off and stops a repeating Assistant. What plays stays on and nothing new starts; a scene that is already
  counting down still comes, unless you press CANCEL. Touching any control also takes over from the Full show, as before.
- **HAND BACK** lets the Full show go on, and the playlist if it was stopped in the same browser. A repeating request to the Assistant has to be asked again.
- **Who changed what** goes by what each sender says about itself: the panel, the keys of the output window and MIDI are *you*. A program that does not say is shown as *another
  program*, never as you. The words of texts are not shown. For the whole evening there is the [session log](WALKTHROUGH.md).
- An empty place beside the three buttons, and one on the AI tab, are kept for the [AI CONTROL fader](AGENTS.md#how-much-it-may-do-by-itself-one-fader-proposal-to-be-chosen).

## Sizes

- **Tall windows:** monitors at the bottom left. **Under 860 px high** (most laptops): monitors beside the grid, so that both stay usable.
- **Up to 1100 px wide:** one column that scrolls; the top bar stays in sight.
- **Phones** get their own page, with BLACKOUT, FREEZE, who plays and TAKE OVER held at its top.
