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
before the next hit counts, and one frame is enough. Holding it does nothing more (that is what `stream` is for). A hit lands over about a twentieth
of a second, not in one frame, and quick hits share: ten a second push, but each is smaller.

**Silence.** Liquid and smoke calm down and drift back to a slowly moving resting picture, never to black. Ripples and Apart end by passing the
picture through untouched, bit for bit, and then cost nothing.

`stage.flow.sound_drivers("clip/0/1/2/gen", "liquid")` returns the commands that let the kick hit, the sound's brightness choose the place and the
loudness stir. Liquid and Smoke have five presets each.

## Cost and Lean Mode

Graphics card time on a GTX 1650 Ti Max-Q, `python -m stage.render.bench_flow`, median of 80 frames with a hit twice a second, a stream and
stirring. The 95th percentile was up to 0.6 ms higher; with the card's clock down (it is nearly idle otherwise) the same work took up to three times as long.

| Size | Fields (velocity, ink) | Liquid | Smoke | Ripples | Apart, pieces | Apart, melting | Memory |
|---|---|---|---|---|---|---|---|
| 1920x1080 `rich` | 256x144, 1920x1080 | 1.5 ms | 0.9 | 0.4 | 0.3 | 0.5 | 70 MB liquid, 36 smoke |
| 1280x720 `full` | 256x144, 1280x720 | 0.8 | 0.6 | 0.2 | 0.3 | 0.4 | 32, 18 |
| 854x480 `lean` | 128x72, 640x360 | 0.17 | 0.24 | 0.10 | 0.10 | 0.17 | 5 |
| 854x480 `lean-light` | 96x54, 480x270 | 0.14 | 0.21 | 0.08 | 0.11 | 0.16 | 3 |
| 854x480 `lean-least` | 64x36, 320x180 | 0.13 | 0.16 | 0.10 | 0.12 | 0.16 | 2 |

**A tablet with an Intel HD 4200: an estimate, not a measurement.** One liquid or smoke scene on `lean` makes about 7.6 million texture reads a frame, most
of them from half-float pictures, in about 17 passes. That chip reads 8 texels a clock at best, half as many from half floats: 1.6 billion a second at a sustained
400 MHz, so about 5 ms, and with the arithmetic and the passes themselves 5 to 8 ms (3 to 5 if it holds 800 MHz). Ripples 2 to 3 ms, Apart 1 to 3. The error may
well be a factor of two. `python -m stage.render.bench_flow --lean` on the tablet gives the real numbers.

Lean Mode runs all four live (state `DEGRADED`, budget 8 ms each) on the size `lean`. When the pictures keep coming late for two seconds the scene steps
down, `lean` → `lean-light` → `lean-least`, and keeps its picture; it does not step up again until it is relaunched. A second scene starts one size
lower, and there is room for three at a time (six in the normal mode). Bakes and video renders never step down.

**Why plain passes and not compute shaders.** They were as fast here (14 pressure rounds at 256x144: 0.069 ms as passes, 0.061 as compute; carrying the ink at
1920x1080: 0.231 against 0.271), and compute shaders need OpenGL 4.3 while Stage asks for 3.3. Without half-float render targets the resting picture stands still and
`stats()["flow"]["issue"]` says why.

## Flashing

The rule: at most 6 swings in any second, where a swing is a quarter of the picture turning brighter or darker by a tenth of full light. The scenes keep to it by
their own design (soft hits, hits that share, a limit on the speed, bands that blur when they rush past, rings that bend less when there are many), without the flash
limiter, which stays the performer's own switch. Measured numbers are in the table below. A picture *under* Ripples or Apart that flashes by itself still does.

FLASH_TABLE

## How it is made

`stage/flow.py` (hits, sizes, budget; no graphics), `stage/render/flow_glsl.py` (the shaders, with the published methods they follow: Stam's stable fluids, vorticity
confinement, curl noise, a Catmull-Rom lookup, the wave equation), `stage/render/flow.py` (runs them). The pressure starts from the last frame's, so a few
rounds are enough. The ink of Liquid is a *place in the palette*, not a colour, so it never mixes to mud. Each launch of a clip has its own state.
