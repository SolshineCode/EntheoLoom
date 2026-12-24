# New in December 2026, in pictures

What was added to Stage in December 2026, with a picture of each and how to switch it on. Click a moving picture for the
video. The first video has sound, the others are silent. All of it is off, or does nothing, until you use it.

- [Footage on the beat](#footage-on-the-beat)
- [Curved surfaces](#curved-surfaces)
- [Light that follows the room](#light-that-follows-the-room)
- [Stage lights](#stage-lights)
- [Text](#text)
- [ISF shaders](#isf-shaders)
- [Spout output](#spout-output)

## Footage on the beat

[![A glass cube bursts open as the drums come in](media/new_footage_sync.webp)](media/new_footage_sync.mp4)

**[Watch with sound](media/new_footage_sync.mp4)** (20 seconds). The drums come in after a second and a half.

In a rendered music video, each clip's own big moments (a cube bursting open, doors swinging, a flash) are timed to land on
the beat. The clip speeds up and slows down between them; the effects step back.

```
entheoloom demo-pilot --offline --audio song.wav --bpm 175 --downbeat 0.21 --clips a,b,c --seconds 36 --out mv.mp4 --footage-sync on
```

Measured on two songs, with the effects off: 95 and 98 % of the clips' key moments came within 50 ms of a beat, against 35 and 30 %
before. The first figures are partly by design, since the program puts the moments there; the overall motion was also found to
follow the beat, which it did not before.

*Limits:* rendered videos only, not the live show. Moments fall on beats, but not especially on the first beat of a bar. Slow, small
movements read softly, and the speed changes can look like surges. More in the [README](../README.md#unattended-demo-pilot).

*Music: ["Devoid Of Gravity"](https://ektoplazm.com/free-music/cybernetika-colossus) by Cybernetika, from the album* Colossus *(Ektoplazm, 2011), [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). A 20-second excerpt with fades at both ends. This video is
shared under the same licence, for non-commercial use.*

## Curved surfaces

[![A picture bending from flat to column, dome, arch and wave](media/new_curved.webp)](media/new_curved.mp4)

For columns, domes and bent walls, a surface can be a grid of up to 16 x 16 cells that you drag by mouse or finger. Start from a
column, dome, arch or wave. No camera is needed.

![One picture flat, as a column, a dome, an arch and a wave, with the test grid of each below](img/curved_shapes.jpg)

In a **simulated** room with a round pillar, a finer grid straightens what four corners cannot:

![Simulation: a test grid on a round pillar, with four corners, the Column shape, a 4 x 4 grid and an 8 x 8 grid](img/curved_column_simulation.jpg)

**Where:** MAPPING, the **Curve** card. [Projection mapping](WALKTHROUGH.md#16-projection-mapping). *Not yet tried on a real projector.*

## Light that follows the room

![Eyes all over two walls and the ceiling, and one great eye with golden rays on the cloth](img/room_look_eyes.jpg)

![Leaves with veins, stripes, contour lines, running light and an eye, a vase with scales, and dimmed walls](img/room_look_things.jpg)

Once walls and things are mapped, by hand or from webcam scans, light can follow their real outlines: bands of colour, eyes that all watch one point,
and a look of its own for every leaf and object. A dark cloth gets one great eye, with the film as its iris.

*The pictures show what Stage sends to the projector, on an **invented** room.*

**Where:** MAPPING, the **Room look** card. [How to](WALKTHROUGH.md#light-that-follows-the-real-things). *Tried on one real projector, at 60 frames a second on
the test laptop; not yet in a show.*

## Neon, and hands that come out of the wall

![Two large hands drawn in thin lines reach out of a leaf-shaped ornament in the middle of a mirrored stage set](img/neon_hands.jpg)

![The same hands in a cast: the palms open towards the viewer and rings of light run outwards](img/neon_hands_cast.jpg)

Only the real outlines light up: thin lines, dashes and rosettes, black between them. A pair of hands can come out of the wall, let waves run through their fingers and cast on strong beats; what the light passes takes a new
colour. They can also hold [mudras](MUDRAS.md):

![Eleven hand gestures of Buddhist and Hindu images and of yoga](img/mudras/all.jpg)

*The pictures show what Stage sends to the projector, on an **invented** set.*

**Where:** MAPPING, the **Room look** card, **Neon**. [How to](WALKTHROUGH.md#neon). *An earlier form of the look was tried on one real projector; the hands as shown here were not yet.*

## Stage lights

[![The picture beside simulated lamps, an LED strip and an LED panel that take its colours](media/new_lights.webp)](media/new_lights.mp4)

Lamps, LED strips and LED panels take their colours from the picture and can move with the music, over Art-Net or sACN. The lights
in the video are drawn from the packets that a separate program received; **no real lights were used**.

![The Lights card: six lamps, an LED strip and an LED panel previewed in the picture's colours](img/walkthrough_lights.jpg)

**Where:** Setup, the **Lights** card. You can try it with nothing connected.
[Stage lights](WALKTHROUGH.md#29-stage-lights-art-net-and-sacn). *Not yet tried on a real light.*

## Text

[![Titles in several styles over a moving picture](media/new_text.webp)](media/new_text.mp4)

Names, titles, credits and tickers over the picture, in ten styles and your own fonts.

![Eight examples: a name, a title card, a ticker, outlined, hollow and glowing letters, several lines, and accents, Greek, Cyrillic and Japanese](img/text_styles.jpg)

**Where:** press **Text** under GO, or drag the **Text** generator onto a cell.
[Text: names, titles and tickers](WALKTHROUGH.md#text-names-titles-and-tickers). *Arabic, Hebrew and Hindi do not come out right yet, and
long lines do not wrap.*

## ISF shaders

[![Free ISF effects and generators on a loop](media/new_isf.webp)](media/new_isf.mp4)

Stage plays effects and generators in the open [Interactive Shader Format](https://isf.video). Twenty free ones (MIT, by Vidvox and
others; [who made each](../stage/isf_starter/CREDITS.md)) come with it:

![The twenty shaders of the starter set: fifteen effects on a loop, five generators](img/isf_starter_set.jpg)

**Where:** run `entheoloom isf starter`, then look under **ISF shaders** in the effects and generators.
[ISF shaders](WALKTHROUGH.md#isf-shaders-more-effects-and-generators-from-files). *ISF transitions are not supported.*

## Spout output

Stage's picture can go straight to another program on the same Windows PC, such as OBS, Resolume, MadMapper or TouchDesigner.

**Where:** Setup, the **Outputs** card, **Send over Spout**, or start with `--spout-out on`.
[Send the picture to another program](WALKTHROUGH.md#send-the-picture-to-another-program-spout). *Checked with a test program, not yet in
the programs named here.*
