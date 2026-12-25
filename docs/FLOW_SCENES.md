# Liquid, smoke, ripples, apart and together

Four live scenes to play with a drum pad, a small synth, MIDI or the sound itself. Two are generators (**Sources** tab), two are effects.

| Scene | Where | What it is |
|---|---|---|
| **Liquid** (`liquid`) | generator | glossy marbled ink that flows, bends light and mirrors a window |
| **Smoke** (`smoke`) | generator | lit neon smoke with its own shadow and glow |
| **Ripples** (`ripples`) | effect: a clip, a layer, an effect layer, the output | water over the picture: every hit throws a drop, its rings bend what lies under them |
| **Apart and together** (`apart`) | effect | hits break the picture into splinters, or melt it like ink (`pieces` 0). It gathers again exactly as it was |

## The controls

All are ordinary controls (`clip/<deck>/<layer>/<column>/gen/<name>` or `.../fx/<n>/<name>`): a sound, an LFO, a MIDI note or a player's signal can
drive each of them.

| Control | Range | Liquid, Smoke | Ripples | Apart | Give it |
|---|---|---|---|---|---|
| `hit` | 0..1 | a push shaped like a flower, a drop of colour that swells | a drop and its rings | the blast | a drum, a pad, a note's velocity |
| `strength` | 0..1 | how hard a hit is | same | same | the pad's force, or a hand |
| `where` | 0..1 | the place, and the colour of what comes in | the place | the place | the pitch: 0 low left, 0.5 middle, 1 high right |
| `x`, `y` | -1..1 | shift that place | same | same | a pad's place, a tilt |
| `stream` | 0..1 | a steady jet of colour | a finger that keeps dipping | a steady wind | a held note |
| `stir` | 0..1 | how much everything is moved about | rain | a restless flow; it never quite gathers | loudness, or shaking |
| `thickness` | 0..1 | relief and depth; how dense the smoke is | how far the rings bend the picture | how far the pieces turn and rise | a hand |
| `color` | 0..1, wraps | turns all colours together | | the light on the splinters' edges | a slow LFO |
| `settle` | 0..1 | how soon it is calm again | how soon the rings die | how soon it is together | a hand |
| `symmetry` | 1..12 | 1 free; 2 to 12 a mandala of so many mirrored slices | | | a hand |
| `shine` | 0..1 | | the gloss on the water | | a hand |
| `pieces` | 0..80 | | | rows of pieces; 0 (or 1) melts | a hand |

**How `hit` works.** A *rise* is a hit, as big as the rise. A drum's envelope works as it is. A pad may jump to its force and fall back; it has to fall
before the next hit counts, and one frame is enough. A softened signal works too (rise and fall times on the way), but if it falls slower than
about a quarter of a second, a roll faster than ten a second becomes one hit. Holding it does nothing more (that is what `stream` is for). A hit lands over about a twentieth
of a second, not in one frame, and quick hits share: ten a second push, but each is smaller.

**Silence.** Liquid and smoke calm down and drift back to a slowly moving resting picture, never to black. Ripples and Apart end by passing the
picture through untouched, bit for bit, and then cost nothing.

`stage.flow.sound_drivers("clip/0/1/2/gen", "liquid")` returns the commands that let the kick hit, the sound's brightness choose the place and the
loudness stir. Liquid and Smoke have five presets each.

## Cost and Lean Mode

Graphics card time on a GTX 1650 Ti Max-Q, `python -m stage.render.bench_flow`: median of 80 frames, played hard (two hits a second, a stream, stirring).
The 95th percentile was up to 0.6 ms higher. With the card's clock down (it is nearly idle otherwise) the same work took up to three times as long.

| Size | Fields (velocity, ink) | Liquid | Smoke | Ripples | Apart, pieces | Apart, melting | Memory |
|---|---|---|---|---|---|---|---|
| 1920x1080 `rich` | 256x144, 1920x1080 | 1.9 ms | 1.0 | 0.8 | 0.9 | 0.7 | 86 MB liquid, 36 smoke, 17 to 20 the effects |
| 1280x720 `full` | 256x144, 1280x720 | 1.0 | 0.5 | 0.4 | 0.5 | 0.4 | 40, 18, 8 to 10 |
| 854x480 `lean` | 128x72, 640x360 | 0.25 | 0.16 | 0.15 | 0.17 | 0.19 | 7, 5, 2 to 3 |
| 854x480 `lean-light` | 96x54, 480x270 | 0.21 | 0.12 | 0.14 | 0.16 | 0.18 | 5, 3, 2 |
| 854x480 `lean-least` | 64x36, 320x180 | 0.19 | 0.10 | 0.14 | 0.16 | 0.26 | 4, 2, 2 |

The processor's share was about 2 to 3 ms a frame on that laptop, while it was busy with other work: 5 to 16 passes.

**On the Venue 11 (Intel HD 4200): an estimate, not a measurement.** The speed test on the real tablet (`docs/research/venue11_speed_test_2026_12_25.md`) gives the scale:
at 854x480 one loop (three full passes, about 1.6 million texture reads) takes 1.5 ms of graphics time, and each further loop (1.2 million reads) 0.6 to
2.3 ms. That is 0.5 to 1.9 ms for a million reads, about 1 in the middle.

| Scene on `lean` | Million reads a frame | Graphics time, middle of the estimate | Range |
|---|---|---|---|
| Liquid, Smoke | 7.6 | 7.5 ms | 4 to 14 |
| Ripples | 2.9 | 3 ms | 1.5 to 5.5 |
| Apart | 1.4, and the pieces | 2 ms | 1 to 4 |
| Liquid or Smoke on `lean-light` / `lean-least` | 5.6 / 4.5 | 5.5 / 4.5 ms | 3 to 10 |

Two things pull it up: half-float pictures and more arithmetic for each point than a loop needs. One pulls it down: many reads are from very small pictures. The
tablet has about 33 ms a frame, of which one loop with four surfaces uses 11 to 12 altogether, so there is room even near the top of the range. The processor
there is slower than the laptop's: expect some 4 to 8 ms more of its time. `python -m stage.render.bench_flow --lean` on the tablet gives the real numbers.

Lean Mode runs all four live (state `DEGRADED`, budget 8 ms each) on the size `lean`. When the pictures of a live show keep coming late for two seconds the scene
steps down, `lean` → `lean-light` → `lean-least`, and keeps its picture; it does not step up again until it is relaunched. A second scene starts one size
lower, and there is room for three at a time (six in the normal mode). Bakes and video renders never step down.

**Why plain passes and not compute shaders.** They were as fast here (14 pressure rounds at 256x144: 0.069 ms as passes, 0.061 as compute; carrying the ink at
1920x1080: 0.231 against 0.271), and compute shaders need OpenGL 4.3 while Stage asks for 3.3, which is also what the tablet reported. Without half-float
render targets the resting picture stands still and `stats()["flow"]["issue"]` says why.

## Flashing

A swing is a quarter of the picture turning brighter or darker by a tenth of full light. The aim is at most 3 in any second. The scenes keep to it by their own
design, without the flash limiter, which stays the performer's own switch: hits come in softly, quick hits share, speeds have a limit, bands that rush past blur,
splinters turn slowly, and when much goes on (or under moving water) each picture keeps a little of the last one, like a longer exposure, where it is bright.

Most swings in any one second, 60 pictures a second, five seconds each, at 10 and at 2 hits a second with the place walking. "Everything up" is strength, stream, stir
and thickness at 1:

| | Usual settings, 10 / 2 a second | Everything up, 10 / 2 a second |
|---|---|---|
| Liquid | 0 / 0 | 0 / 0 |
| Liquid as a mandala of 6 | 1 / 1 | 1 / 1 |
| Smoke | 0 / 0 | 0 / 0 (a mandala of 8: 1 / 1) |
| Ripples over a flower, a nebula, a liquid mandala | 0 / 0 | 0 / 0 |
| Apart, pieces, over the same | 0 / 0 (strength 1: 0 / 3) | 0 / 1 |
| Apart, melting, over the same | | 3 / 3 |
| **Over hard white and black stripes** | Ripples 0 / 0, Apart 0 / 2, **strength 1: 1 / 5** | **Ripples 0 / 5**, Apart 2 / 1, **melting 6 / 8** |

So with hard white and black stripes underneath, the strongest settings go over the aim: turn `strength` down there. The 18 second demonstration film has 2. This
measures, it does not protect: people, screens and rooms differ. A picture *under* Ripples or Apart that flashes by itself still does.

## How it is made

`stage/flow.py` (hits, sizes, budget; no graphics), `stage/render/flow_glsl.py` (the shaders, with the published methods they follow: Stam's stable fluids, vorticity
confinement, curl noise, a Catmull-Rom lookup, the wave equation), `stage/render/flow.py` (runs them). The pressure starts from the last frame's, so a few
rounds are enough. The ink of Liquid is a *place in the palette*, not a colour, so it never mixes to mud. Each launch of a clip has its own state.
