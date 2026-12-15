---
name: entheoloom-shapes
description: Make 3D models for EntheoLoom live visuals with Sculta in the shape-forge workspace - objects to spin on stage, tileable fly-through segments (city streets, tunnels, shafts, canyons) that EntheoLoom repeats end to end, and museum scans (Smithsonian Open Access, CC0) fetched as they are or remixed with Sculta. Use when asked to create, change or install shapes, models, scenes, cityscapes or tunnel-scapes for EntheoLoom / Stage, to find or use Smithsonian / museum 3D scans.
---

# EntheoLoom shapes (Sculta + shape-forge)

EntheoLoom plays `.glb` models live; it does not make them. Models are made here, in the **shape-forge** workspace,
with [Sculta](https://github.com/wrong-nebula/sculta) (a GPL-3.0 headless CAD engine, a separate program pinned in
`package.json`). Load the `sculta` skill for the Sculta-Pipe language itself; this skill is the EntheoLoom workflow.

## Workspace

```
shape-forge/
  scenes/<name>.sculta     one model per file; the file name is the model name in EntheoLoom
  out/                     built .glb and 4-view preview .png (not committed)
  shape_forge/             build, checks, raw .glb reader
  tests/                   pytest: the checks, and every scene builds and passes
  scans/                   fetched museum scans <name>.glb + <name>.json (their source record); not committed
  tools/sculta_run.mjs     runs Sculta for the build, reading the files load() names (the npm CLI cannot)
```

Commands (Windows; the venv is `.venv`):

```
.venv\Scripts\python.exe -m shape_forge.build                       # build + preview + check every scene
.venv\Scripts\python.exe -m shape_forge.build city_street           # one scene
.venv\Scripts\python.exe -m shape_forge.build --install C:\path\to\library   # copy checked models into library\models
.venv\Scripts\python.exe -m pytest -q                               # all tests
```

Look at `out/<name>.png` after every build (Read the image): it is the only way to see the shape.

## Rules for every model

- **Name:** lower case letters, digits, `-`, `_` (at most 58). `scenes/neon_bridge.sculta` becomes `model:neon_bridge`.
- **Coordinates:** Sculta is Z up and metres. The `.glb` is glTF Y up: Sculta (x, y, z) becomes (x, z, -y).
- **Parts and colours:** the build exports every named part (`--scene`) with its own material. EntheoLoom's
  **own colors** control shows material colours. Use bright `emissive` materials for the parts that should read as
  light (windows, rings, arches): on a dark stage they carry the look. Name helper parts `_like_this` so they are
  not exported.
- **Budget:** objects 300,000 triangles, fly segments 200,000 (EntheoLoom repeats a segment many times per frame, so
  keep it lean: a few thousand is plenty). EntheoLoom refuses more than 2,000,000.
- **Self-contained:** no external files, no Draco/meshopt (Sculta writes plain `.glb`). A scene may `load()` a
  fetched scan from `scans/`; the built model still carries everything in one file.

## The header line

The first lines of a scene carry one header (Sculta coordinates):

```
# entheoloom: object
# entheoloom: fly travel=y period=12 corridor=x:-2.2..2.2,z:0.4..6.1
```

`budget=N` may be added to either. No header means `object`.

## Fly-through segments

EntheoLoom's fly mode puts the camera inside the model and repeats the segment end to end along its travel axis, so
the flight never ends. Use `travel=y` for streets, tunnels and canyons (it becomes Stage's Z axis, the default
`axis 0`), `travel=z` for vertical shafts (Stage `axis 2`), `travel=x` for sideways (`axis 1`). The checks enforce:

1. **Exactly one period long** on the travel axis (`align(y, min, 0)` everything that spans the whole segment, size
   `period` on that axis). Anything longer or shorter overlaps or gaps at every seam.
2. **Matching ends:** whatever touches one end must touch the other with the same section (a road, walls, a tube).
   Keep buildings, arches, ribs and lamps strictly inside the segment. Avoid overlapping boxes that span the whole
   length (their union can triangulate the two ends differently): place them side by side.
3. **A clear corridor:** the box `corridor=` across the two other axes, over the whole length, must hold no
   geometry. Closed solids across the travel axis (a `cyl` tunnel has end caps) block it: use `pipe` for tubes.
4. **The section's centre is in the corridor:** EntheoLoom finds the open corridor itself when it loads a model
   (it starts the camera in the clear space nearest the section's centre, and lane ±1 reaches that space's edges),
   but a centre inside the corridor makes the start predictable. A tall tower on one side pulls the centre up and
   out: balance the model, or widen the corridor.

When a check fails, the message says which rule and how to fix it. Fix the scene, never loosen the check.

## Making a new scene (test first)

1. Add the name to `test_the_starter_set_is_there` in `tests/test_scenes.py` if it should always exist; run the
   tests and see them fail.
2. Write `scenes/<name>.sculta` with the header, build it, read the preview, iterate until the checks pass and it
   looks good.
3. Run `pytest -q`. Commit the scene (not `out/`).
4. Install into the show's library with `--install`, then in Stage: Sources tab, **3D models**, **Refresh**, put
   it in a cell. For a fly segment switch **fly** on in the Clip panel and set **axis** (0 for travel=y, 2 for
   travel=z, 1 for travel=x); fly speed, lane, look, roll, fov, fog and gap steer the flight. `speed` does not roll
   in fly mode: for a barrel roll drive **roll** with a saw LFO (-1..1 is one full turn, so it is seamless). Turn
   **own colors** on to see the scene's materials; emissive parts then glow and feed **glow**. Wrap a loop onto the walls with the **Skin** row (box mapping suits buildings, cylinder suits
   tunnels).

## Worlds to explore (caves, impossible cities)

`psy_cavern`, `glow_burrow`, `stair_city` and `stair_well` are bigger segments with places off the straight way:
grottoes, side burrows, streets between towers, stairs. Their shapes need thousands of worked-out numbers (a folded
cave wall, hundreds of placed crystals), more than a Sculta script may compute (2,048 macro calls), so each is written
by `tools/make_worlds.py` from a design in Python; Sculta still builds every shape. Change the design there, run
`.venv\Scripts\python.exe tools/make_worlds.py`, then build and test as usual (a test fails if the scene in the folder
is not what the design writes).

- **A cave wall** is one `sheet([[...], ...], closed=true)`: rows of points round the section. Give the first two and
  the last two rows the same section, so both ends are flat and match. Keep `tube` veins 2 cm short of each end.
- **Many small things** (crystals, windows, steps) are one shape placed many times with `inst(shape, at=[...],
  rot=[...], scale=[...], name="...")`: the material goes on the shape, and every `inst` needs its own name.
- **Keep the corridor clear, put the interest beside it.** The straight corridor is only where the camera starts.
  In Stage, **reach** above 1 lets lane x / lane y leave it, **fly glide** makes every move smooth, and the camera
  stops short of walls by itself. Say in the scene's first comment where things are along the segment: the flight
  goes towards -y, so the control **along** is 0.5 - y / period (0.5 + z / period up a shaft).
- **Stay light**: under 80,000 triangles (a test), since several repeats are drawn in every frame.
- **Any loop may be wrapped on it**, so do not count on one skin. Give walls and floors a mid-bright colour of their
  own (0.2 to 0.55, not near black): the VJ's **skin floor** keeps a share of it under a dark loop. Keep the big
  surfaces plain (lit, they take the skin) and make only the small accents emissive (they ignore the skin and stay
  lit): a large emissive face is a flat blob when the camera comes close.
- Designs must be your own: do not copy a print, a building or another artist's scene.

## Museum scans (Smithsonian Open Access, CC0)

The Smithsonian publishes thousands of 3D scans (sculpture, masks, fossils, bones, aircraft, tools) as CC0: free to
use in shows, change and publish, no permission needed. Their website (3d.si.edu) blocks automated browsing; use
the official API through this tool instead, never the website.

```
.venv\Scripts\python.exe -m shape_forge.smithsonian search life mask          # CC0 scans + the file each would use
.venv\Scripts\python.exe -m shape_forge.smithsonian fetch 3d_package:<id> --name lincoln [--install LIBRARY]
.venv\Scripts\python.exe -m shape_forge.smithsonian install lincoln LIBRARY
```

- **Key:** searching needs `SI_API_KEY` (a free api.data.gov key the user signs up for; do not sign up for them).
  Without it the shared `DEMO_KEY` allows about 10 searches an hour. Search results are cached in
  `scans/search.json`, and `fetch` reads from that cache, so fetching needs no key.
- **Files:** the tool takes a plain `.glb` (low resolution first, usually ~100k triangles with a photo texture) or a
  raw `.ply` scan (converted; geometry only). Draco `.glb`, `.usdz`, and zips are skipped. Each fetch writes
  `scans/<name>.json` with the title, museum unit, record link and licence: keep it with the model.
- **Play as is:** install it and play `model:<name>`. Turn **own colors** on to see the scan's own photo texture
  (if this Stage build has scan textures; otherwise it shows as one colour and looks, skins and glow still work).
- **Change it with Sculta:** start a scene from the scan. Scans are open or self-intersecting, so Sculta's strict
  check refuses them until healed with `remesh` in the same statement:

  ```
  # entheoloom: object budget=150000
  mask = load("scans/lincoln.glb", yup=true) | remesh(voxel_size=2.5) | deform("twist", axis=z, angle=40)
         | cut(cyl(16, 400, axis=y), at=(0.37, 0, 52.3))
  halo = torus(120, 3.5) | move(0, 0, 70) | mat("halo", color=(0.6, 0.9, 1.0), emissive=(0.4, 0.8, 1.0), emissive_strength=3.0)
  ```

  (one line per statement in the real file). Pick `voxel_size` from the scan's size (`size=` in Sculta's report;
  about 1% of it keeps detail at ~35k triangles). Scans keep their own units (often mm): size added parts to match.
  If a cut or add fails the strict check, nudge it off-centre slightly, or remesh again after it (sometimes that
  helps, sometimes the first remesh alone is right: try both). `deform`, `bisect`, `mirror`, `radial` and `array`
  are good for psychedelic variations (radial copies of a mask make a mandala). Remeshing drops the photo texture:
  a remixed scan shows its Sculta materials, or a skin.
- **Paths:** `load()` paths are relative to the shape-forge folder. In the Sculta MCP server use absolute paths.
- **Example:** `scenes/lincoln_halo.sculta`. Scenes whose scan is not fetched are skipped by the tests; the skip
  reason says which scan to fetch with `shape_forge.smithsonian`.

## Do not

- Do not copy Sculta's code or binaries into EntheoLoom: it is GPL-3.0 and stays a separate tool.
- Do not install over a model the show is using without saying so: EntheoLoom reloads a changed file within two
  seconds, live.
- Do not use a scan that is not marked CC0 (the tool lists only CC0), and do not scrape 3d.si.edu.
