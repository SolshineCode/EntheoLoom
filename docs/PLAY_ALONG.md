# Play along: play an instrument, and the picture follows

Somebody plays an Orba 2, a MIDI keyboard or any instrument in the room, and the picture answers each hit. It works in Lean Mode on a small
tablet and in the full program.

**Nobody has tried this with a real Orba 2, a real microphone or the tablet yet.** Everything was tested with made-up notes. The last section
says what to look at first.

## In two minutes

1. Start EntheoLoom: `.\entheoloom tablet` on the tablet, or as usual on a computer.
2. Open **Play along**. On the tablet and the phone it is on the first page, under PLAY A SHOW. In the full panel press **Setup**: it is at the top.
3. Tap what you play: **Orba**, **Other MIDI** or **Microphone**.
4. Hit something. The round lamp lights and the number goes up with every hit. If it does, it works.
5. Tap a scene: **Ripples**, **Mandala**, **Apart and together** or **3D object**. Tap another one at any time.

Choosing an instrument changes nothing in the picture. Only tapping a scene does. BLACKOUT stays black, whatever is played.

## Connect an Orba 2

**Use the USB cable first.** Shops describe the Orba 2 as an instrument that a computer recognises over USB-C without a driver.

1. Switch the Orba on and plug it in. The tablet has one USB port, so a hub is needed if something else must be plugged in too.
2. Tap **Orba**. It is found by its name, also when you plug it in later.
3. Not found? Tap **Other MIDI**: it takes every instrument that is not a known controller. If more than one is there, a list lets you choose.
4. Still not found? Close other music programs. On Windows one program at a time can hold a MIDI instrument.

**Bluetooth:** a shop writes that Windows 10 does not offer Bluetooth MIDI to ordinary programs, so do not count on it. We have not tried it.

**The Orba's own sound over USB:** if Windows shows the Orba as a sound input, tap **Microphone**, allow it, and choose the Orba in the list
"Which one". That is better than a microphone, because the room is not in it. With MIDI you get more: which pad, pressing and movement.

EntheoLoom never makes a sound. You hear the Orba from its own speaker or your loudspeakers.

## With the microphone

Tap **Microphone**, tick that everybody knows about it, and allow it.

- Nothing is recorded, kept or sent. The sound becomes a few numbers at once: hits, pitch, loudness, brightness.
- A notice stays on every page while the microphone may be used, with a button that switches it off.
- It goes off by that button, when you choose something else, after ten minutes without a hit, and at every restart.
- An assistant, an AI agent and the automatic show can never switch it on.

Put the microphone near the instrument. It adjusts to loud and quiet by itself. It hears *everything*: talking and clapping are hits too.

What it can and cannot hear, measured on made-up notes with a room's noise and echo (`python tools/play_sound_check.py`):

| Playing | Hits missed | Found after (typical) |
|---|---|---|
| Plucked notes, 4 a second, clear of the noise | 1 % | 12 ms |
| Bells, 4 a second, clear of the noise | 4 % | 11 ms |
| Bass notes, 4 a second, clear of the noise | 13 % | 16 ms |
| Notes that swell in slowly, 4 a second | 11 % dry, 20 % with echo | 40 ms |
| Plucked notes, 4 a second, only just above the noise (8 dB) | 10 % | 16 ms |
| Bass or swelling notes, only just above the noise | about half | |
| Plucked notes, 8 a second | 16 % | 15 ms |
| Anything, 12 a second | half: fast hits melt together | |

Over all 28 cases, hard ones included, it missed a third of 2897 notes. Mostly soft notes in the ringing of loud ones are missed. It also heard
58 hits that were not there in about nine minutes of playing, mostly a bass or swelling note counted twice, and one in a minute of the empty room. The pitch
is right for four of five plucked notes at four a second. It is made for one note at a time: chords confuse it.

The times count from the start of the note until it is found. The sound card, the drawing and the projector come on top; that whole way has not
been measured. **MIDI misses nothing and is quicker. Use the cable when you can.**

The listening takes about 5 % of one processor core on the computer it was measured on, about a quarter of what EntheoLoom's own sound analysis
takes there. On the tablet it is not measured.

## Calm and safe

However fast somebody drums, a scene must never flash the whole picture.

- Brightness follows one signal only, `play.light`. It never rises more than 2.5 times a second.
- Every other movement springs up softly and falls back slowly.
- Rings that follow each other quickly are weaker, and a ring fades as it grows.
- Measured with hard drumming at 2.5, 4, 8 and 15 hits a second, in all scenes, for Lean Mode and the full program, with the program's strict flash meter
  (`stage/bake/flashes.py`). It allows 3 swings a second over a quarter of the picture; two swings are one flash. Ripples, Mandala, 3D object and the eye: 0. Apart and together: up to 2.
  Mandala on the wall: 1. Mandala with hands: up to 2.

This does not switch the flash limiter on: that stays your own choice, in Setup. If you change a scene or build your own, the measurement no longer
speaks for it.

## The scenes

| Scene | What it does |
|---|---|
| Liquid | Glossy marbled ink. Each hit drops colour in and pushes it, a held note streams. |
| Smoke | Neon smoke. Each hit sends up a cloud, a held note keeps it coming. |
| Liquid mandala | Ink that flows in six mirrored slices. |
| Water over a mandala | Each hit throws a drop, and its rings run through the whole picture. |
| Shatter | Hits break a mandala into splinters. When you stop they find their way back. |
| Ripples | Each hit starts a ring on dark water. Low notes left, high notes right. |
| Mandala | A round pattern that turns while you play and opens with each hit. |
| Apart and together | A 3D object flies apart and comes back together. |
| 3D object | A 3D object that turns, leans with the pitch bend and grows with each hit. |
| Eye on the wall | One great eye on the mapped wall looks where you play. |
| Mandala on the wall | Neon patterns on the mapped shapes, which breathe and change colour. |
| Mandala with hands | Two large hands reach out of the wall, neon patterns behind them. |

The two 3D scenes take the 3D model that is on the picture when you tap them. Without one they use a crystal that EntheoLoom makes itself.
In the full program the scenes are richer (glow, colours that shift); Lean Mode leaves out what is too heavy.

The three wall scenes need a mapped wall. They are the ready-made wall looks of the Mapping view, moved gently by what is played. Your own settings of
the Room look are not changed by the playing: as soon as you move one of its controls, yours counts and the playing lets go. In Lean Mode there is the eye
alone. A wall look covers the clips on the mapped shapes, so tapping another scene dims it.

Every other scene is an ordinary clip in a layer called "Play along". You can change it like any clip, and Undo takes it away. It takes the place of
whatever was playing, except a text. It also stops the automatic show.

---

# For people who build on it

## The signals

Any control can follow these: the Sound sheet lists them among the sources of "Sound band" and "Breath", and `play.hit` and `play.pad1..8` also under "Hit".

| Signal (0 to 1) | Meaning | MIDI | Sound |
|---|---|---|---|
| `play.hit` | jumps up on each hit, falls away | yes | yes |
| `play.hard` | how hard the last hit was | yes | yes |
| `play.held` | 1 while a note is held | yes | while it sounds |
| `play.since` | time since the last hit, 1 = 4 s or more | yes | yes |
| `play.pitch` | E1 to C7 | yes | yes |
| `play.bright` | dull to bright | from how hard, how high and pressing | yes |
| `play.level` | loudness | from how hard and pressing | yes |
| `play.busy` | hits a second, 1 = 8 or more | yes | yes |
| `play.bend` | pitch bend, 0.5 = none | yes | two semitones either way |
| `play.press` | pressing on (channel or poly aftertouch) | yes | the loudness |
| `play.light` | for brightness: at most 2.5 rises a second | yes | yes |
| `play.turn` | goes round, faster while played | yes | yes |
| `play.age1..5`, `power1..5`, `place1..5` | the last five rings, for the generator Ripples | yes | yes |
| `play.pad`, `play.pad1..8` | which note, numbered in the order they were first hit | yes | no |
| `play.move`, `play.move1..4` | movement controllers (CC), in the order they first moved | yes | no |

No channel, note or controller number of the Orba is assumed: the maker's MIDI table could not be read. Pads and movement are learnt from what
arrives. All channels are one instrument, so MPE works. A note whose end never arrives is let go after 20 seconds of silence about it, on "all
notes off", and when the instrument is unplugged.

An instrument that is played along launches no clips, unless somebody bound its pads by hand. Known controllers keep their jobs.

## Add a scene

One entry in [`stage/play_scenes.json`](../stage/play_scenes.json) is one button. No code.

```json
{
  "id": "smoke",
  "name": "Smoke",
  "words": "Smoke that each hit sends up.",
  "clip": "gen:my_generator",
  "set": {"gen/speed": 0.4},
  "follow": [
    ["gen/hue", "play.pitch", 0.5, 0.9, {"rise_ms": 400, "fall_ms": 400}],
    ["gen/brightness", "play.light", 0.4, 0.8]
  ],
  "effects": [{"type": "kaleidoscope", "set": {"folds": 8}, "follow": [["angle", "play.turn", 0, 1]]}],
  "rich": {"set": {}, "follow": [], "effects": [{"type": "glow", "set": {"amount": 0.3}}]}
}
```

| Entry | |
|---|---|
| `clip` | `gen:<generator>`, `model:any`, `model:<name>`, `loop:<tag>` (a library loop with that tag, for baked pictures), `wall:<look>` (a ready-made wall look, see below), or `null`: the button is there and says "Not in this version yet" |
| `set` | the values a control starts with. `gen/...` are the generator's or model's own controls; without it they are the clip's (`scale`, `x`, `rotate`) |
| `follow` | `[control, signal, value at 0, value at 1, {rise_ms, fall_ms, curve}]`, the values in the control's own units; the last part may be left out |
| `effects` | effects on the clip, each with its own `set` and `follow` (control names without `gen/`) |
| `rich` | added in the full program only |

With `wall:<look>` the controls are those of the Room look (`room_hue`, `room_strength`, ...) without `gen/`, there are no effects, and nothing is written
into the show: the values are moved on their way to the wall, and only while that look is the one that is on. `wall_eye` in the table is an example.

Two rules are checked, and a line that breaks one is left out with a message, without harm to the others:

- a control that makes the picture brighter follows `play.light` and nothing else;
- a signal that jumps with each hit must fall back over 250 ms or more. The live fluids (liquid, smoke, and the effects ripples and apart) keep calm by
  themselves: there `hit` may fall in 60 ms, so that a fast roll stays single hits, and `where` at once.

In Lean Mode a generator or effect that `stage/lean/gate.py` calls too heavy is not used. Afterwards run
`pytest tests/stage/test_stage_playalong.py tests/stage/test_stage_playalong_gl.py`: it draws every scene, checks that a hit is seen, and
counts flashes under fast drumming.

## Where things are

`stage/player.py` the signals. `stage/playsound.py` the listening and the permission. `stage/playalong.py` the choice, the scenes, the
command `play`. `stage/playscenes.py` reads the table. `stage/panel/play_along.js` the card.

## What nobody knows yet

Please try, and write down what you saw:

1. Does Windows show the Orba 2 over USB as a MIDI instrument, and under which name? The card finds names that contain "Orba" or "Artiphon".
2. Do its pads arrive as separate notes? Which movements move `play.move1..4`, `play.bend` and `play.press`? The card says what it has found.
3. Does Windows also show it as a sound input?
4. How late is the picture after a hit, by eye, with the cable and with the microphone?
5. Does the tablet still hold 30 pictures a second with each scene? Does the tablet's microphone hear the Orba at all from a metre away?
