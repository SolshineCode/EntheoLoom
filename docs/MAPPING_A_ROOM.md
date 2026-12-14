# Mapping a real room

Projecting onto a curtain, a wall and the plants in front of them. The first two are flat and take a minute by hand.
Leaves stick out from the wall, and need the camera scan further down.

Set the projector and the furniture where they will stay before you start. Everything here depends on nothing moving.

## A flat wall or curtain

1. Press **MAPPING** above the grid, then **+ Quad**.
2. Drag the four corners onto the corners of the curtain, watching the wall and not the screen. **Outlines** (under
   Calibration aids) draws each surface's edge and name on the projector while you work.
3. Name the surface. Under **Shows** choose **Picture**.

For a neon frame round the whole wall, add a second surface over the full frame, set **Shows** to the edge glow, and
pick its brightness. Everything outside the surfaces stays black.

A dark curtain reflects less than white paint. Set the curtain's brightness to 1.0 and turn the wall's down until they
look balanced.

The layout saves itself in `stage_state/mapping.json`. Copy that file somewhere before you change the room around: it
is good again only if the projector goes back to exactly the same place.

## Leaves and other things off the wall

One photo cannot place a leaf 30 cm in front of the wall: light aimed as if it were on the wall lands beside it.
`tools/room_scan.py` finds where each leaf really is. The projector shows a series of stripes, a webcam photographs
each one, and from the stripes every camera pixel learns which projector pixel lights it. Whatever disagrees with the
flat wall stands off it, and the green pieces become leaves.

### You need

- A webcam that sees the whole projected area, standing anywhere that is not right beside the projector lens.
- `ffmpeg` on your PATH, and the packages in `requirements.txt` (OpenCV is one of them).
- A dark room. Nobody walking through, no screens or lamps changing, no moving air on the plant.

The scan takes over the projector for under a minute and uses the camera only, never a microphone. The photographs
stay in the folder you name. They show your room, so do not commit or share them without looking.

### Steps

Close Stage, or point it at another screen: the scan needs the projector to itself. `--monitor 1` is the second
display, the same numbering as Stage.

```
python tools/room_scan.py capture scans/tonight --monitor 1 --camera "Integrated Camera"
python tools/room_scan.py analyse scans/tonight --base stage_state/mapping.json
```

List camera names with `ffmpeg -list_devices true -f dshow -i dummy` (Windows).

Open `scans/tonight/preview.png`: it shows the surfaces in projector pixels, your own ones and one per leaf. Then
start Stage, and send them to it with the address it prints:

```
python tools/room_scan.py apply scans/tonight --panel "http://127.0.0.1:8770/?k=TOKEN"
```

`--base` keeps the surfaces you already made under the leaves. **Without it the leaves replace the whole layout.**
In the panel, **Undo** takes an apply back.

### What the leaves show

`analyse --show` picks it:

| `--show` | The leaves | Follows the music |
|---|---|---|
| `solid` (default) | a steady green | no |
| `glow` | a steady lit edge | no |
| `picture` | a window onto the show, so a pattern runs across them | yes |

Each leaf is an ordinary surface afterwards: change what it shows, its brightness or its points in the Mapping panel.

### If it goes wrong

| What you see | Why | Try |
|---|---|---|
| "too little of the projected picture was decoded" | The room is too bright, or the camera does not see the wall | Darken the room and check the camera's view |
| A leaf is missing | Thin, very dark, or smaller than 400 projector pixels | `--min-area 150`, or add it by hand with **+ Quad** and the polygon shape |
| Pots or furniture are mapped too | You ran `--all-objects` | Leave it off: only green things count without it |
| A leaf that is not green is missing | Only green things count | `--all-objects`, then delete the surfaces you do not want |
| The light misses the leaf slightly | Corners are a few pixels out, or the leaf moved | Drag the points, or scan again |

Stems are too thin for the stripes. The camera sees only the side of a leaf that faces it, so a camera far off to one
side may miss parts the projector can reach.

The scan has been tested against a simulated room. It has not yet been run on a real one.
